"""Hydrax symmetric-memory MegaMoE fused experts on Kunlun XPU."""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch

from sglang_kunlun.hooks.layers.quantization.compressed_tensors.utils import (
    dynamic_quantize_int8,
)

logger = logging.getLogger(__name__)

_FALLBACK_INTERLEAVE_GRANULARITY = 256
INT4_SCALE_MULT = 7.0
_BACKEND_ENV = "SGLANG_KUNLUN_MEGA_MOE_BACKEND"


class _MegaMoeState:
    """Process-local workspace and conversion counters without module globals."""

    symm_buffers: dict = {}
    converted: dict = {}
    skipped: dict = {}
    summary_logged: bool = False
    skip_warned: bool = False


def requested_backend() -> str:
    """Return the user-requested MoE A2A backend before resolution."""
    env = os.environ.get(_BACKEND_ENV, "").strip().lower()
    if env:
        return env
    try:
        from sglang.srt.runtime_context import get_server_args

        server_args = get_server_args()
    except Exception:
        return ""
    raw = getattr(server_args, "_raw_input", None) or {}
    backend = str(raw.get("moe_a2a_backend") or "").strip().lower()
    if backend == "megamoe":
        return "megamoe"
    runner = str(raw.get("moe_runner_backend") or "").strip().lower()
    return "megamoe" if runner == "megamoe" else backend


def mega_moe_enabled() -> bool:
    """Return True when Kunlun MegaMoE is enabled for this process."""
    force = os.environ.get("SGLANG_KUNLUN_MEGA_MOE", "").strip().lower()
    if force in ("0", "false", "no"):
        return False
    if force in ("1", "true", "yes"):
        return True
    return requested_backend() == "megamoe"


def interleave_granularity() -> int:
    """Read gate/up row interleave granularity from hydrax or fallback."""
    env = os.environ.get("SGLANG_KUNLUN_MEGA_MOE_INTERLEAVE_GRAN", "").strip()
    if env:
        return max(1, int(env))
    try:
        from hydrax.xaccelerator.mega_moe import (
            MEGA_MOE_L1_INTERLEAVE_GRANULARITY as gran,
        )

        return max(1, int(gran))
    except Exception as exc:
        logger.warning(
            "MegaMoE cannot read MEGA_MOE_L1_INTERLEAVE_GRANULARITY (%s: %s); "
            "falling back to %d.",
            type(exc).__name__,
            exc,
            _FALLBACK_INTERLEAVE_GRANULARITY,
        )
        return _FALLBACK_INTERLEAVE_GRANULARITY


def min_experts_for_mega() -> int:
    """Return expert count threshold below which layers stay on DeepEP."""
    try:
        return max(1, int(os.environ.get("SGLANG_KUNLUN_MEGA_MOE_MIN_EXPERTS", 256)))
    except ValueError:
        return 256


def prefill_enabled() -> bool:
    """Return True when prefill servers may convert weights to MegaMoE."""
    return os.environ.get("SGLANG_KUNLUN_MEGA_MOE_PREFILL", "0").strip().lower() not in (
        "0",
        "",
        "false",
        "no",
    )


def max_tokens_per_rank() -> int:
    """Return per-rank token capacity for the MegaMoE symmetric workspace."""
    try:
        return max(1, int(os.environ.get("SGLANG_KUNLUN_MEGA_MOE_MAX_TOKENS", 384)))
    except ValueError:
        return 384


def _interleave_gate_up(t: torch.Tensor, gran: Optional[int] = None) -> torch.Tensor:
    """Interleave gate and up rows in [E, 2F, ...] by granularity gran."""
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
    """Check whether DeepEPMoE.forward_impl will execute MegaMoE in this server."""
    from sglang_kunlun.compat import server_arg

    backend = str(server_arg("moe_a2a_backend", None) or "none")
    if backend != "deepep":
        return False, (
            f"moe_a2a_backend={backend!r} (requested={requested_backend()!r}); "
            "MegaMoE requires resolution to 'deepep'"
        )
    mode = str(server_arg("disaggregation_mode", None) or "null")
    if mode == "prefill" and not prefill_enabled():
        return False, (
            f"disaggregation_mode='prefill' without SGLANG_KUNLUN_MEGA_MOE_PREFILL=1 "
            f"(cap={max_tokens_per_rank()})"
        )
    return True, ""


def _moe_ep_world() -> Optional[int]:
    """Return the MoE EP group world size used by MegaMoE."""
    try:
        from sglang.srt.distributed import get_moe_ep_group

        return int(get_moe_ep_group().device_group.size())
    except Exception:
        try:
            from sglang.srt.distributed import get_tp_group

            return int(get_tp_group().device_group.size())
        except Exception:
            return None


def _note_convert(num_experts: int, local_experts: int, layer_world: int) -> None:
    key = (num_experts, local_experts, layer_world)
    _MegaMoeState.converted[key] = _MegaMoeState.converted.get(key, 0) + 1


def _note_skip(reason: str, layer_id=None) -> None:
    _MegaMoeState.skipped.setdefault(reason, []).append(layer_id)


def _fmt_ids(ids) -> str:
    known = sorted(i for i in ids if isinstance(i, int))
    unknown = len(ids) - len(known)
    parts = []
    for i in known:
        if parts and parts[-1][1] == i - 1:
            parts[-1][1] = i
        else:
            parts.append([i, i])
    out = [str(a) if a == b else f"{a}-{b}" for a, b in parts]
    if unknown:
        out.append("?" if unknown == 1 else f"?x{unknown}")
    return ",".join(out)


def _log_conversion_summary() -> None:
    """Log one conversion summary line per rank when the first buffer builds."""
    if _MegaMoeState.summary_logged or not (
        _MegaMoeState.converted or _MegaMoeState.skipped
    ):
        return
    _MegaMoeState.summary_logged = True
    shapes = ", ".join(
        f"experts={k[0]} local={k[1]} ep={k[2]} x{n}"
        for k, n in sorted(_MegaMoeState.converted.items())
    )
    skipped = ", ".join(
        f"{reason} x{len(ids)} [layers {_fmt_ids(ids)}]"
        for reason, ids in sorted(_MegaMoeState.skipped.items())
    )
    logger.warning(
        "MegaMoE: converted %d layers (%s), interleave=%d, skipped %d%s",
        sum(_MegaMoeState.converted.values()),
        shapes or "none",
        interleave_granularity(),
        sum(len(v) for v in _MegaMoeState.skipped.values()),
        f" ({skipped})" if skipped else "",
    )


def convert_layer_weights(layer) -> bool:
    """Rewrite one MoE layer's W4A8 expert weights into MegaMoE layout in place."""
    ok, why = mega_moe_reachable()
    if not ok:
        _note_skip("unreachable", getattr(layer, "layer_id", None))
        logger.warning("MegaMoE keeps moe_fc_v3 layout (not converting): %s", why)
        return False

    num_experts = int(getattr(layer, "num_experts", 0) or 0)
    if num_experts < min_experts_for_mega():
        _note_skip("below min_experts", getattr(layer, "layer_id", None))
        return False

    group_world = _moe_ep_world()
    local_experts = int(getattr(layer, "w13_weight_packed").shape[0])
    layer_world = max(1, num_experts // max(1, local_experts))
    if group_world is not None and layer_world != group_world:
        _note_skip("ep group mismatch", getattr(layer, "layer_id", None))
        if not _MegaMoeState.skip_warned:
            _MegaMoeState.skip_warned = True
            logger.warning(
                "MegaMoE skips layer (%d experts, %d local => ep=%d != group=%d); "
                "layer stays on DeepEP.",
                num_experts,
                local_experts,
                layer_world,
                group_world,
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
                    f"MegaMoE needs per-channel scales; got {sf.shape[2]} groups"
                )
            sf = sf.squeeze(2)

        if name == "w13_weight_packed":
            packed = _interleave_gate_up(packed)
            sf = _interleave_gate_up(sf)

        weight.data = packed
        scale.data = sf.contiguous()

    layer._mega_moe_layout = True
    _note_convert(num_experts, local_experts, layer_world)
    return True


def symm_buffer(
    hidden: int,
    intermediate: int,
    num_experts: int,
    topk: int,
    expected_world: Optional[int] = None,
):
    """Build and cache the hydrax symmetric workspace for one MoE shape."""
    key = (
        hidden,
        intermediate,
        num_experts,
        topk,
        max_tokens_per_rank(),
        expected_world,
    )
    hit = _MegaMoeState.symm_buffers.get(key)
    if hit is not None:
        return hit

    from hydrax.xaccelerator.mega_moe_fusion import get_symm_buffer
    from sglang.srt.distributed import get_moe_ep_group, get_tp_group

    try:
        group = get_moe_ep_group().device_group
    except Exception:
        group = get_tp_group().device_group

    if expected_world is not None and group.size() != expected_world:
        raise RuntimeError(
            f"MegaMoE symmetric buffer: layer implies ep={expected_world} "
            f"(num_experts={num_experts}) != MoE EP group size {group.size()}"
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
    _MegaMoeState.symm_buffers[key] = buf
    _log_conversion_summary()
    logger.warning(
        "MegaMoE symmetric buffer #%d: experts=%d topk=%d hidden=%d ffn=%d max_tokens=%d",
        len(_MegaMoeState.symm_buffers),
        num_experts,
        topk,
        hidden,
        intermediate,
        max_tokens_per_rank(),
    )
    return buf


def allocate_buffers_for_model(model: torch.nn.Module) -> None:
    """Eagerly allocate symmetric workspaces after weight load before capture."""
    if not mega_moe_enabled():
        return
    for module in model.modules():
        if not getattr(module, "_mega_moe_layout", False):
            continue
        local_experts = int(module.w13_weight_packed.shape[0])
        num_experts = int(module.num_experts)
        cfg = module.moe_runner_config
        symm_buffer(
            hidden=cfg.hidden_size,
            intermediate=module.w2_weight_packed.shape[2] * 2,
            num_experts=num_experts,
            topk=cfg.top_k,
            expected_world=max(1, num_experts // max(1, local_experts)),
        )


def _filler_topk_ids(
    num_rows: int, num_topk: int, num_experts: int, device: torch.device
) -> torch.Tensor:
    """Generate load-spread valid expert IDs for masked (-1) padded rows."""
    return (
        torch.arange(num_rows * num_topk, device=device, dtype=torch.int64)
        % num_experts
    ).view(num_rows, num_topk)


def forward(layer, hidden_states: torch.Tensor, topk_output) -> torch.Tensor:
    """Run hydrax int8_int4_mega_moe in place of dispatch/GEMMs/combine."""
    from hydrax.xaccelerator.mega_moe_fusion import int8_int4_mega_moe

    if not getattr(layer, "_mega_moe_layout", False):
        raise RuntimeError(
            "MegaMoE forward on a layer whose weights were not converted"
        )

    orig_num_tokens, hidden = hidden_states.shape
    cap = max_tokens_per_rank()
    if orig_num_tokens > cap:
        raise RuntimeError(
            f"MegaMoE got {orig_num_tokens} rows > symmetric buffer cap {cap}; "
            "raise SGLANG_KUNLUN_MEGA_MOE_MAX_TOKENS"
        )

    topk_ids = topk_output.topk_ids
    topk_weights = topk_output.topk_weights
    num_topk = int(topk_ids.shape[1]) if topk_ids.ndim == 2 else int(layer.top_k)

    if orig_num_tokens == 0:
        flat = hidden_states.new_zeros((1, hidden))
        topk_ids = torch.full(
            (1, num_topk), -1, dtype=torch.int32, device=hidden_states.device
        )
        topk_weights = torch.zeros(
            (1, num_topk), dtype=torch.float32, device=hidden_states.device
        )
        rows = 1
    else:
        flat = hidden_states.reshape(orig_num_tokens, hidden)
        rows = orig_num_tokens

    x_q, absmax = dynamic_quantize_int8(flat, keepdim=False)
    absmax = absmax.clamp_min(1e-6)

    valid = topk_ids >= 0
    filler = _filler_topk_ids(rows, num_topk, int(layer.num_experts), flat.device)
    safe_ids = torch.where(valid, topk_ids.to(torch.int64), filler)
    safe_weights = torch.where(
        valid,
        topk_weights.to(torch.float32),
        torch.zeros_like(topk_weights, dtype=torch.float32),
    )

    local_experts = int(layer.w13_weight_packed.shape[0])
    sb = symm_buffer(
        hidden=hidden,
        intermediate=layer.w2_weight_packed.shape[2] * 2,
        num_experts=layer.num_experts,
        topk=num_topk,
        expected_world=max(1, int(layer.num_experts) // max(1, local_experts)),
    )

    y = torch.empty((rows, hidden), dtype=torch.bfloat16, device=flat.device)
    int8_int4_mega_moe(
        y,
        x=x_q,
        x_sf=absmax,
        topk_idx=safe_ids,
        topk_weights=safe_weights,
        l1_weights=(layer.w13_weight_packed.data, layer.w13_weight_scale.data),
        l2_weights=(layer.w2_weight_packed.data, layer.w2_weight_scale.data),
        sym_buffer=sb,
    )
    return y[:orig_num_tokens].to(hidden_states.dtype)
