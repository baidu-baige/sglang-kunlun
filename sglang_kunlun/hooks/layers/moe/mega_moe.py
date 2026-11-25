"""MegaMoE (hydrax) fused MoE for the Kunlun decode path.

Replaces the DeepEP low-latency `dispatch -> grouped GEMM -> SwiGLU -> down GEMM
-> combine` chain with one `int8_int4_mega_moe` call. On by default;
`SGLANG_KUNLUN_MEGA_MOE=0` restores the DeepEP path.

The weight layout, nibble order and scale convention were established against
the real checkpoint (see `文档/性能对标/megamoe接入摸底-1106.md`):

* `l1_weights = (w13, sf13)` with `w13 [E, 2*ffn, hidden // 2] int8` -- two 4-bit
  values per byte along K, logical element `2i` in the low nibble -- and
  `sf13 [E, 2*ffn] float32`.
* `l2_weights = (w2, sf2)` with `w2 [E, hidden, ffn // 2] int8` and
  `sf2 [E, hidden] float32`.
* gate/up rows must be interleaved at the算子包 own
  `MEGA_MOE_L1_INTERLEAVE_GRANULARITY` (256 on 0.1.0+b9eb31e, 32 on
  0.1.0+0a2e126) -- see `interleave_granularity()`.
* scales are raw absmax, i.e. the checkpoint scale times
  `INT4_SIGNED_SCALE_MULT` (7) -- the same convention the Kunlun `moe_fc_v3`
  path already uses. Measured cosine 0.999858 / ratio 0.997 against a torch
  reference built from the production dequant.

Because the MegaMoE layout is not the layout `moe_fc_v3` wants (that one is
K-major and not interleaved) and the expert weights are far too large to hold
twice, a process keeps exactly one layout. So this is only enabled on a
decode-mode server, where every MoE call fits inside
`num_max_tokens_per_rank`; a prefill-sized call raises instead of silently
computing with the wrong layout.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch

from sglang_kunlun.hooks.layers.quantization.compressed_tensors.utils import (
    dynamic_quantize_int8,
)

logger = logging.getLogger(__name__)

# gate/up 交织粒度，必须和算子包一致：hydrax 0.1.0+b9eb31e 是 256，
# 0.1.0+0a2e126 改成了 32。写死一个值换包就会静默算错（实测跨版本输出
# cos 只有 0.29，服务端直接吐乱码），所以从算子包导出的常量里读。
_FALLBACK_INTERLEAVE_GRANULARITY = 256
# sglang_kunlun.hooks.layers.quantization.compressed_tensors.INT4_SIGNED_SCALE_MULT
INT4_SCALE_MULT = 7.0

# One buffer per distinct MoE shape: DSPARK runs a target model (384 experts,
# topk 6) and a draft model (128 experts, topk 3), so a single buffer cannot
# serve both. Each entry keeps its own fixed address for graph capture.
_SYMM_BUFFERS = {}


# 用户用 `--moe-a2a-backend megamoe` 表达"要走 MegaMoE"，
# `hooks/server_args.py: handle_a2a_moe_*_kunlun` 在 arg 解析阶段把它记在这个环境
# 变量里，然后把解析结果改写成 `deepep`（MegaMoE 的 forward 钩子挂在 DeepEPMoE 上，
# 且上游 `megamoe` 后端走的是 NV 自己那条路，kunlun 用不了）。
_BACKEND_ENV = "SGLANG_KUNLUN_MEGA_MOE_BACKEND"


def requested_backend() -> str:
    """用户实际请求的 a2a 后端（改写前的原值），没记就返回空串。"""
    return os.environ.get(_BACKEND_ENV, "").strip().lower()


def mega_moe_enabled() -> bool:
    """是否把 MoE 路由到 MegaMoE。

    默认只认 `--moe-a2a-backend megamoe`：
      * 传 `megamoe`  -> 开（真正的 a2a 由 MegaMoE 算子自己做）
      * 传 `deepep`   -> 不开，就是纯 DeepEP（两者不再混在一起）
      * `SGLANG_KUNLUN_MEGA_MOE=1/0` 可以强制开/关，`=1` 是给还在用
        `--moe-a2a-backend deepep` 的老脚本留的过渡开关

    注意这是**启动期**决定：MegaMoE 的权重布局和 `moe_fc_v3` 的不一样，
    专家权重太大存不了两份，所以不能按 batch 回退。
    """
    force = os.environ.get("SGLANG_KUNLUN_MEGA_MOE", "").strip().lower()
    if force in ("0", "false", "no"):
        return False
    if force in ("1", "true", "yes"):
        return True
    return requested_backend() == "megamoe"


def interleave_granularity() -> int:
    """算子期望的 gate/up 交织粒度。

    优先取 `hydrax.xaccelerator.mega_moe.MEGA_MOE_L1_INTERLEAVE_GRANULARITY`
    （算子包自己导出的值），取不到再退回 256；
    `SGLANG_KUNLUN_MEGA_MOE_INTERLEAVE_GRAN` 可以手动覆盖，用来验证算子包。
    """
    env = os.environ.get("SGLANG_KUNLUN_MEGA_MOE_INTERLEAVE_GRAN", "").strip()
    if env:
        return max(1, int(env))
    try:
        from hydrax.xaccelerator.mega_moe import (
            MEGA_MOE_L1_INTERLEAVE_GRANULARITY as gran,
        )

        return max(1, int(gran))
    except Exception as exc:  # 老算子包没导出，或者 hydrax 根本 import 不起来
        logger.warning(
            "MegaMoE cannot read MEGA_MOE_L1_INTERLEAVE_GRANULARITY from hydrax "
            "(%s: %s); falling back to %d. Set "
            "SGLANG_KUNLUN_MEGA_MOE_INTERLEAVE_GRAN to override.",
            type(exc).__name__, exc, _FALLBACK_INTERLEAVE_GRANULARITY,
        )
        return _FALLBACK_INTERLEAVE_GRANULARITY


def min_experts_for_mega() -> int:
    """Expert count below which a layer stays on DeepEP.

    DSPARK runs two MoE models: the target (384 experts, top-6) and the draft
    (128 experts, top-3). Each distinct shape needs its own symmetric buffer,
    and a second one does not fit -- `get_symm_buffer` for the draft fails with
    `Cannot allocate XLink head/tail and 128 KiB barrier area: L3 flag heap
    full` after the target's buffer is up. The target's VERIFY stage is where
    the MoE cost actually sits, so MegaMoE takes the target and the draft keeps
    the DeepEP path (which also keeps the draft weights in the layout
    `moe_fc_v3` wants).
    """
    try:
        return max(1, int(os.environ.get("SGLANG_KUNLUN_MEGA_MOE_MIN_EXPERTS", 256)))
    except ValueError:
        return 256


def prefill_enabled() -> bool:
    """Whether a prefill-mode server may also convert to the MegaMoE layout.

    Off by default: a prefill call is far larger than a decode one, so the
    symmetric buffer has to be sized for it (`SGLANG_KUNLUN_MEGA_MOE_MAX_TOKENS`)
    or `forward` raises on the first request. Set
    `SGLANG_KUNLUN_MEGA_MOE_PREFILL=1` together with a cap that covers
    `chunked_prefill_size / attn_cp_size` rows.
    """
    return os.environ.get("SGLANG_KUNLUN_MEGA_MOE_PREFILL", "0").strip().lower() not in (
        "0",
        "",
        "false",
        "no",
    )


def max_tokens_per_rank() -> int:
    """Token capacity of the symmetric buffer, rounded up by the op itself.

    Decode on this model needs `cuda_graph_max_bs_decode * draft_token_num`
    rows at most (40 * 6 = 240), so the 384 default covers it with headroom.
    """
    try:
        return max(1, int(os.environ.get("SGLANG_KUNLUN_MEGA_MOE_MAX_TOKENS", 384)))
    except ValueError:
        return 384


def interleave_rows(a: torch.Tensor, b: torch.Tensor, gran: Optional[int] = None):
    """`[N, ...] x2 -> [2N, ...]`: `a[0:gran], b[0:gran], a[gran:2gran], ...`"""
    gran = interleave_granularity() if gran is None else gran
    n = a.shape[0]
    if n % gran:
        raise ValueError(f"MegaMoE interleave needs rows divisible by {gran}, got {n}")
    ab = a.reshape(n // gran, gran, *a.shape[1:])
    bb = b.reshape(n // gran, gran, *b.shape[1:])
    return torch.stack([ab, bb], 1).reshape(2 * n, *a.shape[1:]).contiguous()


def pack_to_mega_int4(packed_int32: torch.Tensor) -> torch.Tensor:
    """`[..., K // 8] int32` (unsigned nibbles) -> `[..., K // 2] int8` (signed).

    `bitwise_xor(0x88)` rebiases both nibbles of every byte from the
    checkpoint's unsigned `value + 8` to signed two's complement, exactly as
    `process_weights_after_loading` does for `moe_fc_v3`. No transpose: MegaMoE
    wants K on the last axis, which is how the checkpoint already stores it.
    """
    return packed_int32.view(torch.int8).bitwise_xor(0x88)


def _interleave_gate_up(t: torch.Tensor, gran: Optional[int] = None):
    """`[E, 2F, ...]` with gate in the first F rows -> gate/up interleaved by `gran`."""
    gran = interleave_granularity() if gran is None else gran
    two_f = t.shape[1]
    f = two_f // 2
    if f % gran:
        raise ValueError(f"MegaMoE interleave needs ffn divisible by {gran}, got {f}")
    tail = t.shape[2:]
    g = t[:, :f].reshape(t.shape[0], f // gran, gran, *tail)
    u = t[:, f:].reshape(t.shape[0], f // gran, gran, *tail)
    return torch.stack([g, u], 2).reshape(t.shape[0], two_f, *tail).contiguous()


def mega_moe_reachable() -> Tuple[bool, str]:
    """Whether this process's MoE forward will actually reach `forward()`.

    The forward hook lives in `hooks/layers/moe/ep_moe/layer.py: forward_impl`,
    which only runs for the DeepEP MoE. With `--moe-a2a-backend none` -- the
    sglang default, and what `launch_server_p.sh` uses -- the layer is a
    different class, so `process_weights_after_loading` would convert the
    weights and then `moe_fc_v3` would compute with the MegaMoE layout:
    **silently wrong output, no error**. That is exactly what happened on the
    P node once MegaMoE became default-on -- fluent but nonsense tokens, while
    the log only showed `MegaMoE skips a 128-expert layer` for the draft.

    Prefill mode is refused for a different reason: its chunked-prefill call is
    far larger than `num_max_tokens_per_rank`, so `forward` would raise on the
    first request.
    """
    from sglang_kunlun.compat import server_arg

    backend = str(server_arg("moe_a2a_backend", None) or "none")
    if backend != "deepep":
        return False, (
            f"moe_a2a_backend={backend!r}（用户请求的是 {requested_backend()!r}）。"
            "MegaMoE 的 forward 钩子只挂在 DeepEPMoE 的 forward_impl 上，"
            "所以 `--moe-a2a-backend megamoe` 会在 arg 解析阶段被改写成 deepep；"
            "解析结果不是 deepep 说明改写没生效，转了权重就没人用、会静默算错"
        )
    mode = str(server_arg("disaggregation_mode", None) or "null")
    if mode == "prefill" and not prefill_enabled():
        return False, (
            "disaggregation_mode='prefill'，一次 chunked prefill 的 token 数通常远超 "
            f"symmetric buffer 的 {max_tokens_per_rank()}，forward 会直接抛错；"
            "确认 SGLANG_KUNLUN_MEGA_MOE_MAX_TOKENS 足够大后用 "
            "SGLANG_KUNLUN_MEGA_MOE_PREFILL=1 放开"
        )
    return True, ""


def _moe_ep_world() -> Optional[int]:
    """MegaMoE 会用到的 MoE EP group 有多少个 rank（取不到就 None）。"""
    try:
        from sglang.srt.distributed import get_moe_ep_group

        return int(get_moe_ep_group().device_group.size())
    except Exception:
        try:
            from sglang.srt.distributed import get_tp_group

            return int(get_tp_group().device_group.size())
        except Exception:
            return None


# Per-layer conversion detail is debug-only; one summary line is emitted when the
# first symmetric buffer is built. That point is after every expert layer has been
# loaded and it is reached on both the prefill and the decode server, so it does not
# need a capture hook (the prefill server runs with --disable-cuda-graph).
_CONVERTED: dict = {}
_SKIPPED: dict = {}
_SUMMARY_LOGGED = False
_SKIP_WARNED = False


def _note_convert(num_experts: int, local_experts: int, layer_world: int) -> None:
    key = (num_experts, local_experts, layer_world)
    _CONVERTED[key] = _CONVERTED.get(key, 0) + 1


def _note_skip(reason: str, layer_id=None) -> None:
    """Record a skip with its layer id: the summary has to say *which* layer was
    skipped, otherwise acting on it means re-running with debug logging."""
    _SKIPPED.setdefault(reason, []).append(layer_id)


def _fmt_ids(ids) -> str:
    """`[1, 2, 3, 7, None]` -> `"1-3,7,?"`."""
    known = sorted(i for i in ids if isinstance(i, int))
    unknown = len(ids) - len(known)
    parts = []
    for i in known:
        if parts and parts[-1][1] == i - 1:
            parts[-1][1] = i
        else:
            parts.append([i, i])
    out = [str(a) if a == b else "%d-%d" % (a, b) for a, b in parts]
    if unknown:
        out.append("?" if unknown == 1 else "?x%d" % unknown)
    return ",".join(out)


def _log_conversion_summary() -> None:
    """One line per rank describing what MegaMoE took over in this process.

    Deliberately not rank-0-only: a rank that converted fewer layers than its
    peers is the failure worth catching, and one line from rank 0 would hide it.
    Eight lines still replace the 344 per-layer records.
    """
    global _SUMMARY_LOGGED
    if _SUMMARY_LOGGED or not (_CONVERTED or _SKIPPED):
        return
    _SUMMARY_LOGGED = True
    shapes = ", ".join(
        "experts=%d local=%d ep=%d x%d" % (k[0], k[1], k[2], n)
        for k, n in sorted(_CONVERTED.items())
    )
    skipped = ", ".join(
        "%s x%d [layers %s]" % (reason, len(ids), _fmt_ids(ids))
        for reason, ids in sorted(_SKIPPED.items())
    )
    logger.info(
        "MegaMoE: converted %d layers (%s), interleave=%d, skipped %d%s",
        sum(_CONVERTED.values()),
        shapes or "none",
        interleave_granularity(),
        sum(len(v) for v in _SKIPPED.values()),
        " (%s)" % skipped if skipped else "",
    )


def convert_layer_weights(layer) -> bool:
    """Rewrite one MoE layer's expert weights into the MegaMoE layout, in place.

    The layer stores the checkpoint transposed (`is_transposed: True`):
    `w13_weight_packed [E, hidden // 8, 2*ffn] int32` and
    `w2_weight_packed [E, ffn // 8, hidden] int32`. `transpose(1, 2).view(int8)`
    turns those into `[E, 2*ffn, hidden // 2]` / `[E, hidden, ffn // 2]`, which
    is exactly what MegaMoE wants -- the same step `moe_fc_v3` already does.
    The only extra work is interleaving gate/up rows by 256; the `x7` scale
    convention is shared with `moe_fc_v3`.

    Returns:
        True when the layer was converted, False when it stays on DeepEP.
    """
    ok, why = mega_moe_reachable()
    if not ok:
        _note_skip("unreachable", getattr(layer, "layer_id", None))
        logger.warning("MegaMoE keeps the moe_fc_v3 layout (not converting): %s", why)
        return False

    num_experts = int(getattr(layer, "num_experts", 0) or 0)
    if num_experts < min_experts_for_mega():
        _note_skip("below min_experts", getattr(layer, "layer_id", None))
        logger.debug(
            "MegaMoE skips a %d-expert layer (threshold %d); it keeps the DeepEP "
            "path and the moe_fc_v3 weight layout",
            num_experts, min_experts_for_mega(),
        )
        return False

    # 这一层的 EP 并行度（global experts / 本 rank 的 experts）必须和 MegaMoE 要用的
    # MoE EP group 一样宽，否则算子切专家的方式和权重摆放对不上。prefill 服务里
    # target 是 --ep 2，而 DSPARK draft 的 MoE 是 ep 8（日志 `Initialized DeepEP
    # buffer: ep_size=8 ... num_experts=128`），这种层就别转，留在 DeepEP 上。
    group_world = _moe_ep_world()
    local_experts = int(getattr(layer, "w13_weight_packed").shape[0])
    layer_world = max(1, num_experts // max(1, local_experts))
    if group_world is not None and layer_world != group_world:
        global _SKIP_WARNED
        _note_skip("ep group mismatch", getattr(layer, "layer_id", None))
        if not _SKIP_WARNED:
            _SKIP_WARNED = True
            logger.warning(
                "MegaMoE skips this layer (%d experts, %d local => ep=%d): the MoE EP "
                "group has %d ranks. A group mismatch computes silently wrong output, "
                "so the layer keeps DeepEP and the moe_fc_v3 layout. Further skips are "
                "counted in the MegaMoE summary line.",
                num_experts, local_experts, layer_world, group_world,
            )
        return False

    for name, scale_name in (
        ("w13_weight_packed", "w13_weight_scale"),
        ("w2_weight_packed", "w2_weight_scale"),
    ):
        weight = getattr(layer, name)
        packed = weight.data.transpose(1, 2).contiguous().view(torch.int8)
        packed.bitwise_xor_(0x88)

        scale = getattr(layer, scale_name)
        sf = scale.data.transpose(1, 2).contiguous().to(torch.float32)
        sf = sf.mul_(INT4_SCALE_MULT)
        if sf.dim() == 3:
            if sf.shape[2] != 1:
                raise ValueError(
                    "MegaMoE needs per-channel scales; got group scales with "
                    f"{sf.shape[2]} groups for {scale_name}"
                )
            sf = sf.squeeze(2)

        if name == "w13_weight_packed":
            packed = _interleave_gate_up(packed)
            sf = _interleave_gate_up(sf)

        weight.data = packed
        scale.data = sf.contiguous()

    layer._mega_moe_layout = True
    _note_convert(num_experts, local_experts, layer_world)
    logger.debug(
        "MegaMoE converted a layer: experts=%d local=%d ep=%d moe_ep_group=%s",
        num_experts, local_experts, layer_world, group_world,
    )
    return True


def symm_buffer(
    hidden: int,
    intermediate: int,
    num_experts: int,
    topk: int,
    expected_world: Optional[int] = None,
):
    """Symmetric workspace for one MoE shape, built once and cached.

    A captured decode graph records reads of these buffers, so an entry must
    outlive capture and never be reallocated. Keyed by shape because DSPARK's
    draft model has its own expert count and top-k.
    """
    key = (hidden, intermediate, num_experts, topk, max_tokens_per_rank(), expected_world)
    hit = _SYMM_BUFFERS.get(key)
    if hit is not None:
        return hit

    from hydrax.xaccelerator.mega_moe_fusion import get_symm_buffer

    from sglang.srt.distributed import get_moe_ep_group, get_tp_group

    # The op does the MoE all-to-all itself, so it has to run on the group the
    # experts are sharded over. On the decode server ep_size == tp_size and the
    # two groups coincide, but a prefill server runs `--ep 2` inside `--tp 8`,
    # where the TP group would be four times too wide.
    try:
        group = get_moe_ep_group().device_group
    except Exception:  # pragma: no cover - EP group missing means no MoE EP
        group = get_tp_group().device_group

    # 算子按 num_experts / group.size() 切专家，所以 group 的大小必须正好等于这一层
    # 的 EP 并行度。prefill 服务里 target 是 --ep 2、而 DSPARK draft 的 MoE 是 ep 8
    # （日志 `Initialized DeepEP buffer: ep_size=8 ... num_experts=128`），拿错 group
    # 不会报错、只会算错，所以这里宁可抛。
    if expected_world is not None and group.size() != expected_world:
        raise RuntimeError(
            f"MegaMoE symmetric buffer: this layer's weights imply ep={expected_world} "
            f"(num_experts={num_experts}), but the MoE EP group has {group.size()} "
            "ranks. A mismatch computes wrong output, so refuse instead: either give "
            "this layer the same ep_size as the target, or pass in a per-layer group."
        )

    buf = get_symm_buffer(
        group,
        num_experts=num_experts,
        num_max_tokens_per_rank=max_tokens_per_rank(),
        num_topk=topk,
        hidden=hidden,
        intermediate_hidden=intermediate,
        num_shared_experts=0,
        use_fp8_dispatch=False,
    )
    _SYMM_BUFFERS[key] = buf
    # Every expert layer is loaded before the first MoE call, so this is where the
    # conversion summary is complete. Both lines are off the per-step path: the
    # cached-buffer lookup above returns first on every later call.
    _log_conversion_summary()
    # Every rank logs this one: existing runbooks grep it to tell whether MegaMoE
    # is active, and they do not all read rank 0's log.
    logger.info(
        "MegaMoE symmetric buffer #%d: experts=%d topk=%d hidden=%d ffn=%d "
        "max_tokens=%d",
        len(_SYMM_BUFFERS), num_experts, topk, hidden, intermediate,
        max_tokens_per_rank(),
    )
    return buf


def forward(layer, hidden_states: torch.Tensor, topk_output) -> torch.Tensor:
    """One fused MegaMoE call in place of dispatch / GEMMs / combine.

    Args:
        layer: the `DeepEPMoE` whose expert weights were converted by
            `convert_layer_weights`.
        hidden_states: `[num_tokens, hidden]` in the serving dtype.
        topk_output: carries `topk_ids` / `topk_weights` for these rows.

    Returns:
        `[num_tokens, hidden]` in `hidden_states.dtype`.
    """
    from hydrax.xaccelerator.mega_moe_fusion import int8_int4_mega_moe

    if not getattr(layer, "_mega_moe_layout", False):
        raise RuntimeError(
            "MegaMoE forward on a layer whose weights were not converted; "
            "SGLANG_KUNLUN_MEGA_MOE must be set before weight loading"
        )

    num_tokens, hidden = hidden_states.shape
    cap = max_tokens_per_rank()
    if num_tokens > cap:
        raise RuntimeError(
            f"MegaMoE got {num_tokens} rows but the symmetric buffer holds {cap}. "
            "This build keeps only the MegaMoE weight layout, so a prefill-sized "
            "MoE call cannot fall back; enable it on a decode-mode server only, "
            "or raise SGLANG_KUNLUN_MEGA_MOE_MAX_TOKENS."
        )

    flat = hidden_states.reshape(num_tokens, hidden)
    x_q, absmax = dynamic_quantize_int8(flat, keepdim=False)

    topk_ids = topk_output.topk_ids
    topk_weights = topk_output.topk_weights
    local_experts = int(layer.w13_weight_packed.shape[0])
    sb = symm_buffer(
        hidden=hidden,
        intermediate=layer.w2_weight_packed.shape[2] * 2,
        num_experts=layer.num_experts,
        topk=topk_ids.shape[1],
        expected_world=max(1, int(layer.num_experts) // max(1, local_experts)),
    )

    y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=flat.device)
    int8_int4_mega_moe(
        y,
        x=x_q,
        x_sf=absmax,
        topk_idx=topk_ids.to(torch.int64),
        topk_weights=topk_weights.to(torch.float32),
        l1_weights=(layer.w13_weight_packed.data, layer.w13_weight_scale.data),
        l2_weights=(layer.w2_weight_packed.data, layer.w2_weight_scale.data),
        sym_buffer=sb,
    )
    return y.to(hidden_states.dtype)
