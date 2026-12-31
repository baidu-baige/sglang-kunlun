# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun hooks for compressed-tensors WNA16 (weight-only int4) checkpoints.

Two problems are solved for models like Kimi-K3 W4A16-PerChannel on Kunlun XPU:

1. Fused-module names vs compressed-tensors targets/ignore lists.
   sglang fuses several projections (``fused_qkvg_proj``, ``qkv_conv1d``,
   ``gate_up_proj``, ...) whose names never appear in the checkpoint's
   quantization config, so ``find_matched_target`` /
   ``should_ignore_layer`` raise before the layer can resolve to
   ``UnquantizedLinearMethod``.  ``CompressedTensorsConfig.__init__`` is
   wrapped to seed ``packed_modules_mapping`` with the fused->shards map so
   the standard matching machinery resolves fused names through their
   checkpoint (unfused) shard names.

2. The upstream scheme routes MoE experts to Marlin kernels
   (``CompressedTensorsWNA16MoE``), which do not exist on Kunlun.  The three
   REPLACE hooks below keep the upstream packed-int32 weight layout during
   loading (so ``FusedMoE.weight_loader`` works unchanged), then repack to
   the ``kunlun_ops.moe_fc(use_pack_int4=True)`` layout after loading and run
   the forward with the kunlun_ops grouped-GEMM pipeline
   (quant2d -> moe_fc -> SiTU -> quant2d -> moe_fc -> reduce_sum).

kunlun packed-int4 weight layout (verified empirically on P800):
  * storage int8 [E, O, D/2], two signed 4-bit values per byte,
    earlier D index in the LOW nibble (ordered mode);
  * dequant semantics ``w = int4 * (w_perchannel_max / 7)``, so the
    per-channel scale must be multiplied by 7 before being passed as
    ``w_perchannel_max`` (shape [E, O, 1], fp32);
  * ``x`` must be int8 with per-token scales from ``kunlun_ops.quant2d``.
"""

from __future__ import annotations


import os
from typing import TYPE_CHECKING

import torch
from torch.nn.parameter import Parameter

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

if TYPE_CHECKING:  # pragma: no cover
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )


# Fused sglang module name -> checkpoint (unfused) shard names.  Entries are
# only consulted when a layer's name ends with the fused key, so seeding this
# map is inert for checkpoints that never use these fused modules.
KUNLUN_FUSED_MODULE_SHARDS = {
    # Kimi-K3 KDA attention (use_full_rank_gate=True)
    "fused_qkvg_proj": ["q_proj", "k_proj", "v_proj", "g_proj"],
    # Kimi-K3 KDA attention (low-rank gate variant)
    "fused_qkvbfg_a_proj": [
        "q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj",
    ],
    # Kimi-K3 short-conv depthwise conv
    "qkv_conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
    # DeepSeek-style MLA fused projections (Kimi-K3 full-attn layers)
    "fused_qkv_a_proj_with_mqa": ["q_a_proj", "kv_a_proj_with_mqa"],
    # generic fused projections
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
}


@plugin_hook(
    "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors."
    "CompressedTensorsConfig.__init__",
    type=HookType.AROUND,
)
def compressed_tensors_config_init_around(original_fn, self, *args, **kwargs):
    """Merge Kunlun fused-module shard names into packed_modules_mapping.

    Runs the original CompressedTensorsConfig init, then folds
    ``KUNLUN_FUSED_MODULE_SHARDS`` into ``self.packed_modules_mapping`` so
    sglang's fused projections (fused_qkvg_proj, gate_up_proj, ...) map to
    the checkpoint's quantization-config targets during scheme matching.
    """

    original_fn(self, *args, **kwargs)
    merged = dict(KUNLUN_FUSED_MODULE_SHARDS)
    merged.update(self.packed_modules_mapping or {})
    self.packed_modules_mapping = merged
    _alias_nextn_decoder_targets(self)


# The MTP draft model (``DeepseekModelNextN``) builds its decoder layer under
# the prefix ``model.decoder.*``, while the checkpoint names that same layer
# ``model.layers.<num_hidden_layers>.*``.  GLM-5.3's compressed-tensors targets
# are all per-layer regexes (``re:.*model\.layers\.\d+\.self_attn\.q_a_proj$``),
# so every scheme lookup inside the draft raises
# "Unable to find matching target for model.decoder...".  Clone each per-layer
# target into a ``model.decoder`` alias; the fused-name expansion then resolves
# q_a_proj / kv_a_proj_with_mqa / gate_up_proj / experts.* for the draft too.
_NEXTN_LAYER_TARGET_PREFIX = r"model\.layers\.\d+\."
_NEXTN_DECODER_TARGET_PREFIX = r"model\.decoder\."


def _alias_nextn_decoder_targets(quant_config) -> None:
    scheme_map = getattr(quant_config, "target_scheme_map", None)
    if scheme_map:
        aliases = {
            target.replace(
                _NEXTN_LAYER_TARGET_PREFIX, _NEXTN_DECODER_TARGET_PREFIX
            ): scheme
            for target, scheme in scheme_map.items()
            if _NEXTN_LAYER_TARGET_PREFIX in target
        }
        for target, scheme in aliases.items():
            scheme_map.setdefault(target, scheme)

    # The ignore list is per-layer too (``...self_attn.kv_b_proj``,
    # ``...mlp.gate``, ``...q_a_layernorm``, ...).  Without the alias the
    # draft's ``model.decoder.*`` names miss the ignore check, fall through to
    # find_matched_target and raise because ignored modules are not targets.
    ignore = getattr(quant_config, "ignore", None)
    if ignore:
        extra = [
            entry.replace(_NEXTN_LAYER_TARGET_PREFIX, _NEXTN_DECODER_TARGET_PREFIX)
            for entry in ignore
            if _NEXTN_LAYER_TARGET_PREFIX in entry
        ]
        for entry in extra:
            if entry not in ignore:
                ignore.append(entry)


@plugin_hook(
    "sglang.srt.layers.quantization.base_config."
    "QuantizationConfig.update_packed_modules_mapping",
    type=HookType.AROUND,
)
def update_packed_modules_mapping_around(original_fn, self, mapping):
    """Merge the model-supplied mapping instead of replacing the seeded one.

    ``QuantizationConfig.update_packed_modules_mapping`` is a whole-dict
    assignment (``self.packed_modules_mapping = mapping``), and
    ``DeepseekV2ForCausalLM.__init__`` calls it with its own mapping — which for
    GLM-5.3 only contains ``fused_qkv_a_proj_with_mqa``.  That wiped the
    ``gate_up_proj`` entry seeded by
    :func:`compressed_tensors_config_init_around`, and the very first layer
    (``model.layers.0.mlp.gate_up_proj``, a dense MLP) then died in
    ``find_matched_target``.  Merge so model-provided keys still win per key
    while the seeded fused names survive.
    """
    merged = dict(getattr(self, "packed_modules_mapping", None) or {})
    merged.update(mapping or {})
    self.packed_modules_mapping = merged
    return None


@plugin_hook(
    "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors."
    "CompressedTensorsConfig.get_scheme_dict",
    type=HookType.AROUND,
)
def get_scheme_dict_around(original_fn, self, layer, layer_name=None):
    """Retry expert-name spellings when the upstream probe misses.

    ``get_moe_scheme`` probes a FusedMoE layer with llama-style unfused
    expert names (``experts.0.gate_proj``/``up_proj``/``down_proj``).
    DeepSeek/Moonshot-style compressed-tensors checkpoints target
    ``w1``/``w3``/``w2`` instead, so the probe raises.  Retry with the
    alternate spellings before giving up (no-op for checkpoints whose
    own naming already matches).
    """
    try:
        return original_fn(self, layer, layer_name)
    except ValueError:
        if layer_name and ".experts." in layer_name:
            stem = layer_name.rsplit(".", 1)[0]
            last = layer_name.rsplit(".", 1)[-1]
            for alt in ("w1", "w3", "w2", "gate_proj", "up_proj", "down_proj"):
                if alt == last:
                    continue
                try:
                    return original_fn(self, layer, stem + "." + alt)
                except ValueError:
                    continue
        raise


# ---------------------------------------------------------------------------
# int4 repacking helpers (checkpoint int32 K-major -> kunlun int8 lo-first)
# ---------------------------------------------------------------------------

# --- MoE down-projection: pre-sort the activation before moe_fc -------------
# The packed-int4 moe_fc gathers its activation rows through
# ``sorted_tokens_idx``.  For the down-projection each row is only
# ``inter_dim`` = 384 int8 = 384 bytes wide (vs 7168 for the up-projection,
# whose rows are also reused by 16 (token, topk) pairs), so that gather is
# ~6.9x more expensive than reading the rows sequentially: measured 14.83 ms
# vs 2.16 ms at K=384/N=896/M=129632 rows with identical weights and params,
# only the row order differing.  Permuting the activation once (~50 MB) and
# scattering the output back (~230 MB) makes the GEMM read contiguously; the
# maths is identical (verified: same value multiset, and the row permutation
# is exactly ``sorted_tokens_idx``).
#
#   SGLANG_KUNLUN_MOE_PRESORT=1            enable (default 0 = original path)
#   SGLANG_KUNLUN_MOE_PRESORT_SORTMODE=1   moe_fc sort_mode for the pre-sorted
#                                          input (default 1; 0 is equivalent
#                                          and slightly slower)
_MOE_PRESORT = os.environ.get("SGLANG_KUNLUN_MOE_PRESORT", "0") == "1"
_MOE_PRESORT_SORTMODE = (
    os.environ.get("SGLANG_KUNLUN_MOE_PRESORT_SORTMODE", "1") == "1"
)
_MOE_PRE_SORT_ROUTE = (
    os.environ.get("SGLANG_KUNLUN_MOE_PRE_SORT_ROUTE", "0") == "1"
)
_MOE_PRESORT_WARNED = set()

def _route_with_pre_sorted(
    kunlun_ops,
    topk_ids: torch.Tensor,
    num_tokens: int,
    top_k: int,
    num_experts: int,
    device,
):
    """Build the legacy forward permutation through the fixed pre-sort op."""
    rows = num_tokens * top_k
    block_statistic = torch.empty(
        (12, num_experts), dtype=torch.int32, device=device
    )
    dummy_x = torch.empty((num_tokens, 1), dtype=torch.float16, device=device)
    dummy_expand = torch.empty((rows, 1), dtype=torch.float16, device=device)
    inverse = torch.empty(rows, dtype=torch.int32, device=device)
    expert_m = torch.empty(num_experts, dtype=torch.int32, device=device)
    lod = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
    forward = torch.empty(rows, dtype=torch.int32, device=device)
    identity = _arange_rows(rows, device)

    try:
        kunlun_ops.gen_block_statistic(topk_ids, block_statistic)
        kunlun_ops.moe_pre_sorted(
            dummy_x,
            topk_ids,
            block_statistic,
            dummy_expand,
            inverse,
            expert_m,
            lod,
        )
        forward[inverse] = identity
        return lod, forward
    except Exception as exc:
        if "route" not in _MOE_PRESORT_WARNED:
            _MOE_PRESORT_WARNED.add("route")
            print(
                "[moe_pre_sort_route] failed; falling back to "
                f"moe_sorted_topk_idx: {exc}",
                flush=True,
            )
        return None


_MOE_PRESORT_CHECKED = set()


def _presort_supported(perm: torch.Tensor, rows: int) -> bool:
    """``perm`` must be a permutation of ``[0, rows)`` (moe_sorted_topk_idx contract).

    Only the cheap host-side length check runs every call; the min/max check
    forces a device sync, so it is done once per ``rows`` (the contract cannot
    change between calls -- moe_sorted_topk_idx always returns a permutation).
    """
    if perm.numel() != rows:
        return False
    if rows in _MOE_PRESORT_CHECKED:
        return True
    ok = int(perm.min()) == 0 and int(perm.max()) == rows - 1
    if ok:
        _MOE_PRESORT_CHECKED.add(rows)
    elif "shape" not in _MOE_PRESORT_WARNED:
        _MOE_PRESORT_WARNED.add("shape")
        print(
            "[moe_presort] sorted_tokens_idx is not a permutation of [0, %d); "
            "falling back to the original down-projection path" % rows,
            flush=True,
        )
    return ok


def _arange_rows(rows: int, device) -> torch.Tensor:
    return torch.arange(rows, dtype=torch.int32, device=device)



def _unpack_packed_int32(packed: torch.Tensor, out_ch: int) -> torch.Tensor:
    """[E, K/8, N] int32 (8 nibbles per int32, LSB first) -> [E, K, N] int8
    signed values, where K is the GEMM reduction dim."""
    e, k8, n = packed.shape
    nibbles = []
    for j in range(8):
        v = (packed.to(torch.int32) >> (4 * j)) & 0xF
        nibbles.append(v)
    a = torch.stack(nibbles, dim=2)  # [E, K/8, 8, N] int32 (unsigned)
    # compressed-tensors pack-quantized stores offset binary q = v + 8
    # (nibble 8 == quantized zero); subtract the zero point, not 16.
    a = a - 8
    return a.to(torch.int8).reshape(e, k8 * 8, n)


def _repack_kunlun_int4(a_kmajor: torch.Tensor) -> torch.Tensor:
    """[E, K, N] int8 signed -> [E, N, K/2] int8, low nibble = earlier K."""
    at = a_kmajor.permute(0, 2, 1)  # [E, N, K]
    lo = at[..., 0::2].to(torch.int32) & 0xF
    hi = at[..., 1::2].to(torch.int32) & 0xF
    return (lo | (hi << 4)).to(torch.int8).contiguous()


def _convert_expert_weights(
    layer: torch.nn.Module, packed_name: str, scale_name: str, chunk: int = 64
) -> None:
    """Repack one expert weight pair to the kunlun moe_fc packed-int4 layout.

    Must run after the upstream loader filled the ``int32`` packed tensors;
    replaces them in place (same attribute names) so no stale copies remain.
    """
    packed = getattr(layer, packed_name)  # [E, K/8, N] int32
    num_experts = packed.shape[0]
    out = torch.empty(
        packed.shape[0],
        packed.shape[2],
        (packed.shape[1] * 8) // 2,
        dtype=torch.int8,
        device=packed.device,
    )
    for start in range(0, num_experts, chunk):
        end = min(start + chunk, num_experts)
        a = _unpack_packed_int32(packed[start:end], end - start)
        out[start:end] = _repack_kunlun_int4(a)
    setattr(layer, packed_name, Parameter(out, requires_grad=False))

    # [E, 1, N] (any dtype) -> fp32 [E, N, 1], scaled x7 for the /7 kernel
    scale = getattr(layer, scale_name).to(torch.float32)
    w_max = (scale.squeeze(1) * 7.0).unsqueeze(-1).contiguous()
    setattr(layer, scale_name, Parameter(w_max, requires_grad=False))


# ---------------------------------------------------------------------------
# CompressedTensorsWNA16MoE (Marlin) -> kunlun_ops moe_fc
# ---------------------------------------------------------------------------

@plugin_hook(
    "sglang.srt.layers.quantization.compressed_tensors.schemes."
    "compressed_tensors_wNa16_moe.CompressedTensorsWNA16MoE."
    "process_weights_after_loading",
    type=HookType.REPLACE,
)
def wna16_moe_process_weights_after_loading_kunlun(
    self, layer: torch.nn.Module
) -> None:
    """Skip the Marlin repack; convert to the kunlun packed-int4 layout."""
    if getattr(layer, "is_kunlun_int4_converted", False):
        return
    _convert_expert_weights(layer, "w13_weight_packed", "w13_weight_scale")
    _convert_expert_weights(layer, "w2_weight_packed", "w2_weight_scale")
    layer.is_kunlun_int4_converted = True


@plugin_hook(
    "sglang.srt.layers.quantization.compressed_tensors.schemes."
    "compressed_tensors_wNa16_moe.CompressedTensorsWNA16MoE.create_moe_runner",
    type=HookType.REPLACE,
)
def wna16_moe_create_moe_runner_kunlun(
    self, layer: torch.nn.Module, moe_runner_config: "MoeRunnerConfig"
):
    """Record the runner config; the Marlin MoeRunner is not usable on
    Kunlun, the apply hook below drives the forward directly."""
    self.moe_runner_config = moe_runner_config
    self.runner = None


def _situ_and_mul(x: torch.Tensor, beta: float, linear_beta: float) -> torch.Tensor:
    from sglang_kunlun.kernels.kernel_ops import situ_and_mul

    return situ_and_mul(x, None, beta, linear_beta)


@plugin_hook(
    "sglang.srt.layers.quantization.compressed_tensors.schemes."
    "compressed_tensors_wNa16_moe.CompressedTensorsWNA16MoE.apply_weights",
    type=HookType.REPLACE,
)
def wna16_moe_apply_weights_kunlun(
    self,
    layer: torch.nn.Module,
    dispatch_output: "StandardDispatchOutput",
) -> "CombineInput":
    """W4(packed-int4) MoE forward backed by ``kunlun_ops.moe_fc``.

    Pipeline (mirrors the w8a8 hook in ``w8a8_int8.py``):
      quant2d -> moe_fc(w13 int4) -> SiTU -> quant2d -> moe_fc(w2 int4,
      with topk weights) -> reduce_sum.
    """
    import kunlun_ops  # local-only dep
    from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

    x = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output
    topk_weights = topk_output.topk_weights
    topk_ids = topk_output.topk_ids
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)

    cfg = self.moe_runner_config
    top_k = cfg.top_k
    num_experts = cfg.num_experts
    num_tokens, hidden_size = x.shape
    gateup_n = layer.w13_weight_packed.shape[1]  # 2 * I_tp
    device = x.device

    rows = num_tokens * top_k
    route = None
    if _MOE_PRE_SORT_ROUTE:
        route = _route_with_pre_sorted(
            kunlun_ops,
            topk_ids,
            num_tokens,
            top_k,
            num_experts,
            device,
        )
    if route is not None:
        sorted_tokens_num_lod, sorted_tokens_idx = route
    else:
        sorted_tokens_num_lod = torch.empty(
            num_experts + 1, dtype=torch.int32, device=device
        )
        sorted_tokens_idx = torch.empty(rows, dtype=torch.int32, device=device)
        kunlun_ops.moe_sorted_topk_idx(
            topk_ids,
            topk_ids.shape[0],
            top_k,
            num_experts,
            sorted_tokens_num_lod,
            sorted_tokens_idx,
        )

    # up-projection: quantize activations per-token, int4-packed experts
    x_q = torch.empty(num_tokens, hidden_size, dtype=torch.int8, device=device)
    x_scale = torch.empty(num_tokens, dtype=torch.float32, device=device)
    kunlun_ops.quant2d(x, x_q, x_scale, force_sdnn=False)

    intermediate_cache1 = torch.empty(
        (num_tokens, top_k, gateup_n), dtype=torch.bfloat16, device=device
    )
    kunlun_ops.moe_fc(
        x=x_q,
        weight=layer.w13_weight_packed,
        sorted_tokens_num_lod=sorted_tokens_num_lod,
        sorted_tokens_idx=sorted_tokens_idx,
        moe_topk=top_k,
        y=intermediate_cache1,
        act=None,
        x_perchannel_max=x_scale,
        w_perchannel_max=layer.w13_weight_scale,
        topk_ids=topk_ids,
        use_pack_int4=True,
        sort_mode=False,
    )

    # SiTU activation (Kimi-K3): beta * tanh(g/beta) * sigmoid(g) * lb * tanh(u/lb)
    beta = cfg.gemm1_alpha if cfg.gemm1_alpha is not None else 1.0
    linear_beta = (
        cfg.gemm1_clamp_limit if cfg.gemm1_clamp_limit is not None else beta
    )
    intermediate_cache2 = _situ_and_mul(intermediate_cache1, beta, linear_beta)

    # down-projection: re-quantize the activated intermediate per-token
    inter_dim = gateup_n // 2
    flat_cache2 = intermediate_cache2.reshape(num_tokens * top_k, inter_dim)
    rows = num_tokens * top_k
    perm = None
    if _MOE_PRESORT:
        cand = sorted_tokens_idx.to(torch.int64)
        perm = cand if _presort_supported(cand, rows) else None
    if perm is not None:
        # Feed the GEMM an expert-sorted activation so it reads contiguously:
        # 384-byte rows gathered through a permuted index cost ~6.9x more than
        # sequential rows (measured 14.83 ms vs 2.16 ms at K384/N896/M129632).
        cache2_src = flat_cache2[perm].contiguous()
        cache2_q = torch.empty_like(cache2_src, dtype=torch.int8)
        cache2_scale = torch.empty(rows, dtype=torch.float32, device=device)
        kunlun_ops.quant2d(cache2_src, cache2_q, cache2_scale, force_sdnn=False)
        # quant2d 之后 cache2_src 不再需要：提前交还，后面的 y_sorted 更可能复用同一块
        del cache2_src
        intermediate_cache3 = torch.empty(
            (num_tokens, top_k, hidden_size), dtype=torch.bfloat16, device=device
        )
        # NOTE: the kernel requires a 3-D output (moe_fc_block.cc:389
        # XOPSBLOCK_CHECK_EQ(o->shape().size(), 3)); the rows are in expert-sorted
        # order, not [token, topk] order.
        y_sorted = torch.empty(
            (num_tokens, top_k, hidden_size), dtype=torch.bfloat16, device=device
        )
        kunlun_ops.moe_fc(
            x=cache2_q,
            weight=layer.w2_weight_packed,
            sorted_tokens_num_lod=sorted_tokens_num_lod,
            sorted_tokens_idx=_arange_rows(rows, device),
            moe_topk=1,
            y=y_sorted,
            act=None,
            x_perchannel_max=cache2_scale,
            w_perchannel_max=layer.w2_weight_scale,
            topk_ids=topk_ids,
            use_pack_int4=True,
            sort_mode=_MOE_PRESORT_SORTMODE,
        )
        # y_sorted[i] is the result for flat row perm[i]; scatter back to the
        # token-major layout the following reduce_sum expects.
        intermediate_cache3.view(rows, hidden_size)[perm] = y_sorted.view(rows, hidden_size)
    else:
        cache2_q = torch.empty_like(flat_cache2, dtype=torch.int8)
        cache2_scale = torch.empty(rows, dtype=torch.float32, device=device)
        kunlun_ops.quant2d(flat_cache2, cache2_q, cache2_scale, force_sdnn=False)

        intermediate_cache3 = torch.empty(
            (num_tokens, top_k, hidden_size), dtype=torch.bfloat16, device=device
        )
        # NOTE: the packed-int4 moe_fc kernel rejects ``topk_w`` combined with
        # ``moe_topk=1`` (verified on P800: every K/N fails with an xops tensor
        # check).  Run the down-GEMM unweighted and fold the routing weights in
        # torch afterwards (numerically identical, fp32 accumulate in reduce).
        kunlun_ops.moe_fc(
            x=cache2_q,
            weight=layer.w2_weight_packed,
            sorted_tokens_num_lod=sorted_tokens_num_lod,
            sorted_tokens_idx=sorted_tokens_idx,
            moe_topk=1,
            y=intermediate_cache3,
            act=None,
            x_perchannel_max=cache2_scale,
            w_perchannel_max=layer.w2_weight_scale,
            topk_ids=topk_ids,
            use_pack_int4=True,
            sort_mode=False,
        )

    out = torch.empty(
        (num_tokens, hidden_size), dtype=torch.bfloat16, device=device
    )
    # in-place：省掉一块 out-of-place 临时 [num_tokens, top_k, hidden_size] bf16
    # （16K token 时 3.5 GiB、32K 时 7.0 GiB）。逐元素 bf16 乘、顺序无关，与 out-of-place
    # 版本 bit-exact；intermediate_cache3 是本函数 fresh empty、无 alias，之后只被 reduce_sum 读。
    intermediate_cache3.mul_(topk_weights.unsqueeze(-1).to(torch.bfloat16))
    kunlun_ops.reduce_sum(intermediate_cache3, 1, out)
    rsf = getattr(cfg, "routed_scaling_factor", None)
    if rsf is not None and rsf != 1.0:
        out.mul_(rsf)
    return StandardCombineInput(hidden_states=out)
