# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Shims for the two GLM-5.3 quantisation gaps: ``int8_scaled_mm`` + ``get_moe_scheme``.

Both decide whether the model starts at all, so the semantics are spelled out.

``int8_scaled_mm``  (W8A8 dense Linear, ``compressed_tensors_w8a8_int8.py:177``)
-------------------------------------------------------------------------------
``out[m, n] = sum_k (x_q[m, k] * x_scale[m]) * (w_q[k, n] * weight_scale[n]) + bias[n]``

Three scale conventions have to line up with ``quantization-w8a8-w4a8.md`` §3:

* ``x_scale`` is the **pre-quantisation absmax** produced by ``quant2d``
  (``per_token_quant_int8`` in the plugin), *not* a true scale — the upstream
  Triton kernel stores ``absmax / 127`` there, the plugin's ``quant2d``
  replacement stores ``absmax``.  :func:`activation_scale_divisor` reads the
  installed symbol once and normalises the two conventions, so the absmax form
  is passed through untouched as ``x_pc_max`` while a true scale is first
  multiplied back by 127.
* ``weight_scale`` comes from compressed-tensors and is the *de-quantisation*
  ratio ``w = q * scale``; the kernel wants ``absmax = scale * 127``.  The
  upstream ``process_weights_after_loading`` of this scheme deliberately does
  **not** multiply by 127 (unlike the legacy ``--quantization w8a8_int8`` path),
  so the ``*127`` has to happen here — omitting it is the classic
  "fluent but wrong" failure.
* ``bias`` must be fp32 (``XCHECK`` inside the kernel, not a soft preference).

Pre-flights checked against the published checkpoint: dense weights are
``int8 [N, K]`` and ``weight_scale`` is **bf16** ``[N, 1]``; upstream transposes
the weight to ``[K, N]`` in ``process_weights_after_loading``, which makes
``layer.weight.t()`` a contiguous ``[N, K]`` view — exactly what
``kunlun_ops.matmul(w_trans=True)`` wants, with no copy.

``get_moe_scheme``  (routed experts, ``compressed_tensors.py:192``)
-------------------------------------------------------------------
GLM-5.3 experts are ``format=pack-quantized / int4 / channel / symmetric`` with
**dynamic per-token int8 activations** (``config_group_1``).  The top-level
format is ``mixed-precision``, so ``_is_wint4afp8`` (which requires the global
format to be ``pack-quantized``) does not match and upstream lands in
``_is_dynamic_token_w4a8``, which raises "implemented only for NPU".

:class:`KunlunCompressedTensorsW4A8Int8MoE` fills that branch:

* **route A** weight layout (``quantization-w8a8-w4a8.md`` §5.2): the buffer is
  declared ``[E, O, K/8] int32`` (``is_transposed=False``), which is exactly the
  checkpoint's own packing direction (verified: ``gate_proj.weight_packed`` is
  ``[2048, 768]`` = ``[moe_intermediate, hidden/8]``).  The loader therefore
  needs no transpose — and it would not perform one anyway, because the
  auto-transpose whitelist in ``FusedMoE.weight_loader`` matches on the exact
  upstream class name.  ``process_weights_after_loading`` then does the whole
  conversion with a byte view plus ``xor 0x88`` (offset-binary -> two's
  complement, both nibbles at once) and ``scale * 7``.
* **forward** reuses the plugin's validated packed-int4 pipeline
  (``quant2d -> moe_fc(use_pack_int4=True) -> swiglu -> quant2d -> moe_fc ->
  reduce_sum``), with ``routed_scaling_factor`` applied exactly once and a
  pure-torch dequant oracle behind ``SGLANG_KUNLUN_GLM53_MOE_IMPL=torch``.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch

from sglang_kunlun.shims import _common

logger = logging.getLogger(__name__)

INT8_SCALE_MULT = 127.0
INT4_SIGNED_SCALE_MULT = 7.0

KERNEL_INT8_MM = "int8_scaled_mm"
KERNEL_MOE_SCHEME = "get_moe_scheme"

INT8_MM_MODULE_PATHS = (
    "sgl_kernel",
    "sgl_kernel.gemm",
    "sgl_kernel.quantization",
)
SCHEME_MODULE_PATHS = (
    "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors",
)
#: dotted on purpose: ``get_moe_scheme`` is a *method*, so the patch has to land
#: on the class body rather than on a module attribute
SCHEME_SYMBOL = "CompressedTensorsConfig.get_moe_scheme"

MOE_IMPL_SWITCH = "SGLANG_KUNLUN_GLM53_MOE_IMPL"

# ---------------------------------------------------------------------------
# int8_scaled_mm
# ---------------------------------------------------------------------------
#: Cache for :func:`activation_scale_divisor`; cleared by :func:`install`.
_ACTIVATION_SCALE_DIVISOR: Optional[float] = None


def _as_1d_scale(scale: torch.Tensor) -> torch.Tensor:
    """Flatten a per-channel scale ``[N]`` / ``[N, 1]`` / ``[1, N]`` to fp32 ``[N]``."""
    return scale.to(torch.float32).reshape(-1).contiguous()


def activation_scale_divisor() -> float:
    """Return 127.0 when ``x_scale`` is a ``quant2d`` **absmax**, else 1.0.

    The upstream Triton ``_per_token_quant_int8`` stores ``scale_x = absmax/127``
    (a true dequantisation scale), while the plugin's replacement delegates to
    ``kunlun_ops.quant2d``, which stores the raw ``absmax`` (see
    ``quantization-w8a8-w4a8.md`` §3).  The two conventions differ by exactly
    127x, so the torch oracle has to divide by 127 for the absmax form.

    This is decided once from the *installed symbol*, never from tensor data, so
    it costs no device synchronisation and cannot flip between call sites.
    """
    global _ACTIVATION_SCALE_DIVISOR
    if _ACTIVATION_SCALE_DIVISOR is not None:
        return _ACTIVATION_SCALE_DIVISOR
    override = os.environ.get("SGLANG_KUNLUN_GLM53_XSCALE_DIVISOR")
    if override:
        # explicit override: 127 for a quant2d absmax, 1 for a true scale
        result = float(override)
    else:
        module = _common.resolve_module(
            (
                "sglang.kernels.ops.quantization.int8_kernel",
                "sglang.srt.layers.quantization.int8_kernel",
            ),
            "_per_token_quant_int8",
        )
        fn = getattr(module, "_per_token_quant_int8", None) if module is not None else None
        if fn is None:
            result = INT8_SCALE_MULT
        else:
            impl = getattr(fn, "impl", fn)
            if str(getattr(impl, "__module__", "")).startswith("sglang_kunlun"):
                result = INT8_SCALE_MULT
            else:
                result = 1.0
    # The decision is constant for a given wiring state, so cache it: a
    # per-layer caller never re-resolves the module (the int8_kernel path is
    # absent on the XPU image, so without the cache every call pays a failed
    # import — defect_code_evidence: _common.py(339) resolve_module 20304×3µs).
    # install() clears it so a re-wiring picks up the new symbol state.
    _ACTIVATION_SCALE_DIVISOR = result
    return result


#: Byte budget for the derived-constant cache below.  One entry is a pair of
#: ``[N]`` fp32 vectors (tens of KB per dense layer), so every W8A8 layer of
#: this model fits in a couple of MB.  The 2.7 GB blow-up recorded for cached
#: *weight copies* (§1.19) is a different object class -- 40 x 67 MB weights --
#: and cannot happen here; the budget makes that difference explicit.
CONST_CACHE_BUDGET_BYTES = 16 << 20

#: key -> (source tensor, derived value, nbytes).  Every entry keeps its source
#: tensor alive, so ``id(src)`` cannot be recycled onto another tensor while the
#: entry lives and ``entry[0] is src`` is the only staleness check needed.  A
#: bare ``data_ptr()`` key would go stale the first time the allocator reuses a
#: freed block; a shape-only key would alias every layer with the same N.
_CONST_CACHE: dict = {}
_CONST_CACHE_BYTES = 0


def _cached_const(tag: str, src: torch.Tensor, build):
    """Return ``build(src)``, built once per frozen source tensor.

    ``weight_scale`` and ``bias`` are frozen by
    ``process_weights_after_loading``, but :func:`int8_scaled_mm` re-derived
    their fp32 / ``*127`` forms on every call -- a fresh ``[N]`` allocation plus
    an ``[N]`` scalar kernel, ~1021 times per prefill step.  Callers visit the
    layers round-robin, so a single-slot cache would miss on essentially every
    call; the dict is sized by bytes instead of by one entry.  Crossing the byte
    budget clears it, whose worst case is "recompute per call" -- exactly the
    behaviour being removed -- and never unbounded growth.
    """
    global _CONST_CACHE_BYTES
    key = (tag, id(src), src.numel(), src.dtype)
    entry = _CONST_CACHE.get(key)
    if entry is not None and entry[0] is src:
        return entry[1]
    if entry is not None:  # ``id`` reused by a different tensor: drop the stale value
        _CONST_CACHE_BYTES -= entry[2]
    value = build(src)
    nbytes = sum(t.numel() * t.element_size() for t in value)
    _CONST_CACHE[key] = (src, value, nbytes)
    _CONST_CACHE_BYTES += nbytes
    if _CONST_CACHE_BYTES > CONST_CACHE_BUDGET_BYTES:
        _CONST_CACHE.clear()
        _CONST_CACHE[key] = (src, value, nbytes)
        _CONST_CACHE_BYTES = nbytes
    return value


def _build_w_scale(weight_scale: torch.Tensor):
    """``(w_scale fp32 1-D, w_scale * 127)`` -- the kernel's operand pair."""
    w_scale = _as_1d_scale(weight_scale)
    return w_scale, (w_scale * INT8_SCALE_MULT).contiguous()


def _build_bias_fp32(bias: torch.Tensor):
    """``(bias fp32,)``; the kernel's ``XCHECK`` requires fp32 bias."""
    return (bias.to(torch.float32),)


#: last ``(override, 127 / divisor)`` pair seen; the divisor is a property of the
#: installed symbol, never of the tensors, so one lookup serves every call
_SCALE_FACTOR_MEMO = None


def _scale_factor() -> float:
    """``INT8_SCALE_MULT / activation_scale_divisor()``, memoised per override.

    :func:`activation_scale_divisor` imports and inspects the installed symbol
    on every call, and this value sits on a path taken ~1021 times per prefill
    step.  The environment override is part of the memo key, so changing it
    between calls behaves exactly as before.
    """
    global _SCALE_FACTOR_MEMO
    override = os.environ.get("SGLANG_KUNLUN_GLM53_XSCALE_DIVISOR", "")
    memo = _SCALE_FACTOR_MEMO
    if memo is not None and memo[0] == override:
        return memo[1]
    factor = INT8_SCALE_MULT / activation_scale_divisor()
    _SCALE_FACTOR_MEMO = (override, factor)
    return factor


def int8_scaled_mm_torch(
    x_q: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: Optional[torch.dtype] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """fp32-accumulate reference of the per-token x per-channel int8 GEMM."""
    out_dtype = out_dtype or x_q.dtype
    divisor = activation_scale_divisor()
    x = x_q.to(torch.float32) * (
        x_scale.to(torch.float32).reshape(-1, 1) / divisor
    )
    w = weight.to(torch.float32) * weight_scale.to(torch.float32).reshape(1, -1)
    out = x @ w
    if bias is not None:
        out = out + bias.to(torch.float32)
    return out.to(out_dtype)


def int8_scaled_mm(
    x_q: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: Optional[torch.dtype] = None,
    bias: Optional[torch.Tensor] = None,
    **_ignored,
) -> torch.Tensor:
    """Kunlun ``int8_scaled_mm``: native ``kunlun_ops.matmul`` with a torch oracle."""
    _common.note(KERNEL_INT8_MM)
    out_dtype = out_dtype or x_q.dtype
    if x_q.shape[0] == 0:
        return torch.empty(
            (0, weight.shape[1]), dtype=out_dtype, device=x_q.device
        )

    x_scale = _as_1d_scale(x_scale)
    # ``weight_scale`` / ``bias`` never change after
    # ``process_weights_after_loading``, but their fp32 forms and the ``*127``
    # rescale were rebuilt on every call: one fresh [N] allocation and one [N]
    # scalar kernel each, for ~1021 dense-GEMM calls per prefill step.  Derive
    # them once per frozen tensor instead.
    w_scale, w_pc_max = _cached_const("w_scale", weight_scale, _build_w_scale)
    bias_fp32 = (
        _cached_const("bias", bias, _build_bias_fp32)[0] if bias is not None else None
    )
    # The kernel wants the pre-quantisation absmax; normalise whatever
    # convention the caller's activation quantiser produced into that.  With the
    # plugin's ``quant2d`` (absmax) convention the divisor is 127, so the factor
    # is exactly 1.0 and the multiply is an identity: skip it instead of
    # allocating a second [M] tensor and launching an [M] scalar kernel per GEMM.
    # ``_as_1d_scale`` already guarantees a 1-D fp32 contiguous layout.
    _factor = _scale_factor()
    if _factor == 1.0:
        x_pc_max = x_scale.contiguous()
    else:
        x_pc_max = (x_scale * _factor).contiguous()

    # NOTE (skm-008): the delivered ``xspeedgate_ops.int8_scaled_mm`` is NOT wired
    # here, and this is a recorded `out_of_scope` disposition rather than an
    # oversight: its GEMM contract is a *contiguous* B operand
    # (``b_stride = {n, 1}``, i.e. weight laid out [K, N] row-major), while this
    # deployment's compressed-tensors W8A8 keeps ``layer.weight`` as a ``[K, N]``
    # **view** over the checkpoint's contiguous ``[N, K]`` block
    # (``compressed_tensors_w8a8_int8.py``: ``layer.weight = Parameter(weight.t())``),
    # so ``weight.t()`` is the contiguous one.  Feeding the delivered op would
    # therefore need either a full transpose-copy of every W8A8 weight on every
    # call (26 MB at 5120^2, per layer, inside the captured decode graph) or a
    # second permanent copy of all of them (GBs against --mem-fraction-static
    # 0.62).  The rung below is the zero-copy native GEMM for this layout
    # (``w_trans=True``), so the numeric work stays on the XPU either way.
    #
    # Native rung: one XPU GEMM instead of an fp32 matmul over the full [M, N]
    # dequantised weight, in the same int8 domain the rest of the plugin uses.
    # On any failure fall through to the torch oracle.
    try:
        if not _common.on_device(x_q):
            raise RuntimeError("native int8 GEMM needs an XPU tensor")
        import kunlun_ops

        # Upstream keeps the weight as a [K, N] view of the checkpoint's [N, K]
        # block, so one more transpose yields a contiguous [N, K] tensor with no
        # copy (w_trans=True is the kernel's out-major contract).
        w_out_major = weight.t()
        if not w_out_major.is_contiguous():
            w_out_major = w_out_major.contiguous()
        out = torch.empty(
            (x_q.shape[0], w_out_major.shape[0]),
            dtype=out_dtype,
            device=x_q.device,
        )
        ret = kunlun_ops.matmul(
            x_q,
            w_out_major,
            out,
            False,
            True,
            1.0,
            0.0,
            bias_fp32,
            None,
            None,
            x_pc_max,
            w_pc_max,
        )
        if isinstance(ret, int) and ret != 0:
            raise RuntimeError(f"kunlun_ops.matmul returned {ret}")
        return out
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "sglang-kunlun glm53 shims: native int8_scaled_mm failed (%s: %s); "
            "using the torch reference",
            type(exc).__name__,
            exc,
        )
        return int8_scaled_mm_torch(
            x_q, weight, x_scale, w_scale, out_dtype=out_dtype, bias=bias
        )


# ---------------------------------------------------------------------------
# W4A8 routed-MoE scheme
# ---------------------------------------------------------------------------
def _nibbles_to_signed(packed_int8: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split a packed int4 byte tensor into its low / high **signed** nibbles.

    All arithmetic runs in int32: this backend implements neither ``torch.where``
    nor the comparisons on int16 (``[NOT IMPLEMENTED]: error code=4`` from
    ``CUDANativeFunctions.cpp``), which is exactly the "partial integer kernels
    missing" shape of ``debug-loop.md`` §7.2.  int32 covers the nibble range, so
    the narrowing happens once at the end.
    """
    u = packed_int8.view(torch.uint8).to(torch.int32)
    lo = u & 0x0F
    hi = (u >> 4) & 0x0F
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    return lo.to(torch.int16), hi.to(torch.int16)


def unpack_int4_weight(
    packed: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Dequantise a Kunlun packed-int4 expert weight ``[E, O, K/2]`` int8 -> fp32.

    ``w = nibble * (w_pc_max / 7)`` with ``w_pc_max`` already ``scale * 7``, i.e.
    the dequantised weight is ``nibble * scale`` (the checkpoint's convention).
    """
    lo, hi = _nibbles_to_signed(packed)
    # low nibble == the smaller K index -> interleave [lo, hi] along the last dim
    e, o, k2 = lo.shape
    w = torch.empty((e, o, k2 * 2), dtype=torch.float32, device=packed.device)
    w[:, :, 0::2] = lo.to(torch.float32)
    w[:, :, 1::2] = hi.to(torch.float32)
    return w * (scale.to(torch.float32).reshape(e, o, 1) / INT4_SIGNED_SCALE_MULT)


def _to_local_experts(
    layer: torch.nn.Module,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    num_local: int,
):
    """Map global expert ids onto this rank's local expert ids.

    ``FusedMoE`` keeps only ``num_local`` experts per rank (EP shard of the
    weight tensor), but the router emits **global** ids and the standard
    dispatcher leaves them global in this stack
    (``layer.dispatcher.local_expert_mapping is None``), so the plugin has to
    apply the framework's own mapping
    (``FusedMoE._map_global_expert_id_to_local_expert_id``) itself.  Feeding
    global ids to ``moe_fc`` indexes past the 32-expert buffer *and* leaves the
    rows of the 257-entry ``lod`` beyond the shard unwritten — measured as a
    saturating bf16 garbage GEMM output (absmax 3.4e38 / inf / NaN).

    Ids owned by another rank become ``-1``.  ``moe_sorted_topk_idx`` treats a
    negative id as a real index (illegal access, see
    ``troubleshooting.md`` #8), so ``-1`` is clamped to 0 for **memory safety**
    and the matching *routing weight* is zeroed for **numerical masking**: each
    rank contributes only its own experts and ``FusedMoE`` all-reduces the
    partial sums.  When every slot is local the mask is all-ones, so the
    multiply is exact and the ids are unchanged.
    """
    if num_local >= num_experts:
        return topk_ids, topk_weights
    if (
        getattr(getattr(layer, "dispatcher", None), "local_expert_mapping", None)
        is not None
    ):
        # the framework already remapped (and may have produced -1 itself), so
        # only the masking half of this function is still needed
        mapped = topk_ids
    else:
        table = getattr(layer, "_kunlun_local_expert_ids", None)
        if table is None:
            n_routed = int(getattr(layer, "_num_local_routed", num_local))
            n_global_routed = int(getattr(layer, "_num_global_routed", num_experts))
            storage_rank = int(
                getattr(layer, "_expert_storage_rank", getattr(layer, "moe_ep_rank", 0))
            )
            table = torch.full((num_experts,), -1, dtype=torch.int32)
            start = storage_rank * n_routed
            table[start : start + n_routed] = torch.arange(n_routed, dtype=torch.int32)
            n_shared = min(num_local - n_routed, num_experts - n_global_routed)
            if n_shared > 0:
                table[n_global_routed : n_global_routed + n_shared] = torch.arange(
                    n_routed, n_routed + n_shared, dtype=torch.int32
                )
            layer._kunlun_local_expert_ids = table
            logger.info(
                "sglang-kunlun glm53 shims: EP-local expert map for layer %s: "
                "rank %d owns global [%d, %d) -> local [0, %d), shared slots %d",
                getattr(layer, "layer_id", "?"),
                storage_rank,
                start,
                start + n_routed,
                n_routed,
                n_shared,
            )
        mapped = table.to(topk_ids.device)[topk_ids.to(torch.int64)]

    valid = mapped >= 0
    safe = torch.where(valid, mapped, torch.zeros_like(mapped))
    weights = topk_weights * valid.to(topk_weights.dtype)
    return safe, weights


def _build_scheme_class():
    """Create :class:`KunlunCompressedTensorsW4A8Int8MoE` (deferred import)."""
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_moe import (
        CompressedTensorsWNA16MoE,
    )

    class KunlunCompressedTensorsW4A8Int8MoE(CompressedTensorsWNA16MoE):
        """Packed-INT4 weights x dynamic per-token INT8 activations for P800.

        Declared as a **fallback**: the W4A8 contract is honoured through
        ``kunlun_ops.moe_fc(use_pack_int4=True)`` (native grouped GEMM) but the
        activation quantisation and the ``routed_scaling_factor`` epilogue are
        plain torch, and the weight conversion is a bit-twiddling view rather
        than a packed-int4 loader.  It is replaced by the skm-003 operator once
        that lands.
        """

        #: informational: the W4A8 pipeline quantises activations (W4A16 does not)
        quantize_activations = True

        def __init__(self, quant_config, weight_quant, input_quant=None):
            prev_format = quant_config.quant_format
            try:
                # ``CompressedTensorsWNA16MoE.__init__`` asserts the pack-quantized
                # format; a mixed-precision checkpoint carries the format per
                # config-group, so present this group's format while building.
                quant_config.quant_format = "pack-quantized"
                super().__init__(quant_config, weight_quant)
            finally:
                quant_config.quant_format = prev_format
            self.input_quant = input_quant

        # -- weights -----------------------------------------------------
        def create_weights(
            self,
            layer: torch.nn.Module,
            num_experts: int,
            hidden_size: int,
            intermediate_size_per_partition: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs,
        ):
            from sglang.srt.utils import set_weight_attrs

            # Route A: out-major, exactly the checkpoint's own packing, so the
            # loader performs no transpose (and cannot corrupt the nibble order).
            extra_weight_attrs.update(
                {"is_transposed": False, "quant_method": self.strategy}
            )
            packed = self.packed_factor  # 8 nibbles per int32
            inter = 2 * intermediate_size_per_partition

            w13 = torch.nn.Parameter(
                torch.empty(
                    num_experts, inter, hidden_size // packed, dtype=torch.int32
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_packed", w13)
            set_weight_attrs(w13, extra_weight_attrs)

            w2 = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition // packed,
                    dtype=torch.int32,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight_packed", w2)
            set_weight_attrs(w2, extra_weight_attrs)

            # Per-channel scales in the [E, O, 1] layout the kernel wants.  With
            # is_transposed=False the loader shards w13 along dim 0 (the fused
            # intermediate dim) and copies the w2 scale whole, which is exactly
            # the checkpoint's per-output-channel convention.
            w13_scale = torch.nn.Parameter(
                torch.empty(num_experts, inter, 1, dtype=torch.float32),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_scale", w13_scale)
            set_weight_attrs(w13_scale, extra_weight_attrs)

            w2_scale = torch.nn.Parameter(
                torch.empty(num_experts, hidden_size, 1, dtype=torch.float32),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight_scale", w2_scale)
            set_weight_attrs(w2_scale, extra_weight_attrs)

            # compressed-tensors' ``weight_shape`` companions: the loader maps
            # them unconditionally, so they must exist.
            w2_shape = torch.nn.Parameter(
                torch.empty(num_experts, 2), requires_grad=False
            )
            layer.register_parameter("w2_weight_shape", w2_shape)
            set_weight_attrs(w2_shape, extra_weight_attrs)
            w13_shape = torch.nn.Parameter(
                torch.empty(num_experts, 2), requires_grad=False
            )
            layer.register_parameter("w13_weight_shape", w13_shape)
            set_weight_attrs(w13_shape, extra_weight_attrs)

            # g_idx / g_idx_sort_indices are not in the checkpoint and actorder is
            # null, but keep the *allocation* identical to the upstream scheme:
            # Removing the buffers (not just their registration) silently
            # corrupts W4A8 output.
            for name, dim in (
                ("w13_weight_g_idx", hidden_size),
                ("w2_weight_g_idx", intermediate_size_per_partition),
                ("w13_weight_g_idx_sort_indices", hidden_size),
                ("w2_weight_g_idx_sort_indices", intermediate_size_per_partition),
            ):
                buf = torch.nn.Parameter(
                    torch.empty(num_experts, dim, dtype=torch.int32),
                    requires_grad=False,
                )
                layer.register_parameter(name, buf)
                set_weight_attrs(buf, extra_weight_attrs)

            layer.a13_scale = None
            layer.a2_scale = None
            layer.marlin_state = None
            layer._original_shapes = {
                "w13_weight_packed": tuple(w13.shape),
                "w2_weight_packed": tuple(w2.shape),
                "w13_weight_scale": tuple(w13_scale.shape),
                "w2_weight_scale": tuple(w2_scale.shape),
            }
            self.num_experts = num_experts
            self.hidden_size = hidden_size
            self.intermediate_size_per_partition = intermediate_size_per_partition

        # -- post-load conversion ----------------------------------------
        @staticmethod
        def _to_kunlun(layer, packed_name: str, scale_name: str) -> None:
            packed = getattr(layer, packed_name)
            data = packed.data if isinstance(packed, torch.nn.Parameter) else packed
            # [E, O, K/8] int32 -> [E, O, K/2] int8, byte j of a word holding the
            # (2j, 2j+1) nibbles == K[.., 2j], K[.., 2j+1] -> low nibble first.
            as_bytes = data.contiguous().view(torch.int8)
            # offset-binary -> two's complement: (v + 8) mod 16 == v xor 8, so one
            # xor of 0x88 rebases both nibbles of every byte.
            as_bytes.view(torch.uint8).bitwise_xor_(0x88)
            setattr(
                layer,
                packed_name,
                torch.nn.Parameter(as_bytes, requires_grad=False),
            )

            scale = getattr(layer, scale_name)
            scale_data = (
                scale.data if isinstance(scale, torch.nn.Parameter) else scale
            )
            w_max = (
                scale_data.to(torch.float32).reshape(scale_data.shape[0], -1)
                * INT4_SIGNED_SCALE_MULT
            ).unsqueeze(-1).contiguous()
            setattr(
                layer,
                scale_name,
                torch.nn.Parameter(w_max, requires_grad=False),
            )

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            if getattr(layer, "is_kunlun_int4_converted", False):
                return
            self._to_kunlun(layer, "w13_weight_packed", "w13_weight_scale")
            self._to_kunlun(layer, "w2_weight_packed", "w2_weight_scale")
            layer.is_kunlun_int4_converted = True
            logger.info(
                "sglang-kunlun glm53 shims: converted experts to the kunlun "
                "packed-int4 layout (w13 %s, w2 %s)",
                tuple(layer.w13_weight_packed.shape),
                tuple(layer.w2_weight_packed.shape),
            )

        # -- forward -----------------------------------------------------
        def apply_weights(self, layer: torch.nn.Module, dispatch_output):
            impl = os.environ.get(MOE_IMPL_SWITCH, "native").strip().lower()
            if impl == "torch":
                return self._apply_torch(layer, dispatch_output)
            return self._apply_native(layer, dispatch_output)

        def _apply_torch(self, layer: torch.nn.Module, dispatch_output):
            """Dequantise + per-expert matmul oracle (correct, but very slow)."""
            from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

            _common.note(KERNEL_MOE_SCHEME + ":torch")
            x = dispatch_output.hidden_states
            topk = dispatch_output.topk_output
            # same EP-local remap as the native path: the oracle indexes the
            # local weight shard, so global ids would run off its expert axis
            ids_local, topk_weights = _to_local_experts(
                layer,
                topk.topk_ids.to(torch.int32),
                topk.topk_weights.to(torch.float32),
                self.moe_runner_config.num_experts,
                layer.w13_weight_packed.shape[0],
            )
            topk_ids = ids_local.to(torch.int64)

            w13 = unpack_int4_weight(
                layer.w13_weight_packed, layer.w13_weight_scale
            )  # [E, 2I, K]
            w2 = unpack_int4_weight(layer.w2_weight_packed, layer.w2_weight_scale)

            num_tokens = x.shape[0]
            inter = w13.shape[1] // 2
            out = torch.zeros(
                (num_tokens, x.shape[1]), dtype=torch.float32, device=x.device
            )
            xf = x.to(torch.float32)
            for slot in range(topk_ids.shape[1]):
                ids = topk_ids[:, slot]
                wgt = topk_weights[:, slot]
                for expert in torch.unique(ids).tolist():
                    rows = ids == expert
                    if not bool(rows.any()):
                        continue
                    gate_up = xf[rows] @ w13[expert].t()
                    act = torch.nn.functional.silu(gate_up[:, :inter]) * gate_up[
                        :, inter:
                    ]
                    out[rows] += (act @ w2[expert].t()) * wgt[rows].unsqueeze(1)
            scaling = getattr(self.moe_runner_config, "routed_scaling_factor", None)
            if scaling is not None and scaling != 1.0:
                out = out * float(scaling)
            return StandardCombineInput(hidden_states=out.to(x.dtype))

        def _apply_native(self, layer: torch.nn.Module, dispatch_output):
            """quant2d -> moe_fc(int4) -> swiglu -> quant2d -> moe_fc -> reduce_sum."""
            if not _common.on_device(dispatch_output.hidden_states):
                raise RuntimeError("native packed-int4 MoE needs an XPU tensor")
            import kunlun_ops
            from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

            _common.note(KERNEL_MOE_SCHEME + ":native")
            x = dispatch_output.hidden_states
            topk = dispatch_output.topk_output
            topk_ids = topk.topk_ids
            if topk_ids.dtype != torch.int32:
                topk_ids = topk_ids.to(torch.int32)
            topk_weights = topk.topk_weights

            cfg = self.moe_runner_config
            top_k = cfg.top_k
            num_experts = cfg.num_experts
            num_tokens, hidden_size = x.shape
            device = x.device
            gateup_n = layer.w13_weight_packed.shape[1]
            inter_dim = gateup_n // 2
            rows = num_tokens * top_k
            # expert axis actually stored on this rank (EP shard of the weights)
            num_local = layer.w13_weight_packed.shape[0]

            # The router emits *global* expert ids while the packed-int4 buffers
            # only hold this rank's shard, so the kernel needs local ids (and a
            # lod over the local experts); slots owned by another rank are
            # neutralised by zeroing their routing weight, because FusedMoE
            # all-reduces every rank's partial sum.
            topk_ids, topk_weights = _to_local_experts(
                layer, topk_ids, topk_weights, num_experts, num_local
            )

            lod = torch.zeros(num_local + 1, dtype=torch.int32, device=device)
            sorted_idx = torch.empty(rows, dtype=torch.int32, device=device)
            kunlun_ops.moe_sorted_topk_idx(
                topk_ids,
                topk_ids.shape[0],
                top_k,
                num_local,
                lod,
                sorted_idx,
            )
            x_q = torch.empty(num_tokens, hidden_size, dtype=torch.int8, device=device)
            x_scale = torch.empty(num_tokens, dtype=torch.float32, device=device)
            kunlun_ops.quant2d(x, x_q, x_scale, force_sdnn=False)

            # zeros, not empty: any row the GEMM legitimately skips (all-zero
            # activation, expert with no token) must contribute nothing rather
            # than bf16 garbage (troubleshooting.md #7).
            gate_up = torch.zeros(
                (num_tokens, top_k, gateup_n), dtype=torch.bfloat16, device=device
            )
            kunlun_ops.moe_fc(
                x=x_q,
                weight=layer.w13_weight_packed,
                sorted_tokens_num_lod=lod,
                sorted_tokens_idx=sorted_idx,
                moe_topk=top_k,
                y=gate_up,
                act=None,
                x_perchannel_max=x_scale,
                w_perchannel_max=layer.w13_weight_scale,
                topk_ids=topk_ids,
                use_pack_int4=True,
                sort_mode=False,
            )

            # SwiGLU on the fused [M*topk, 2I] rows: the kernel cannot fuse
            # SWISH_GLU into a bf16 output (quantization §4.3), so run it alone.
            act_in = gate_up.view(rows, gateup_n)
            act_out = torch.empty(
                (rows, inter_dim), dtype=torch.bfloat16, device=device
            )
            try:
                kunlun_ops.swiglu(x=act_in, y=act_out)
            except Exception as exc:  # noqa: BLE001 - rank-3 rejections are known
                logger.warning(
                    "sglang-kunlun glm53 shims: kunlun_ops.swiglu failed (%s); "
                    "using the torch SwiGLU",
                    exc,
                )
                act_out.copy_(
                    (
                        torch.nn.functional.silu(
                            act_in[:, :inter_dim].to(torch.float32)
                        )
                        * act_in[:, inter_dim:].to(torch.float32)
                    ).to(torch.bfloat16)
                )

            hidden_q = torch.empty(rows, inter_dim, dtype=torch.int8, device=device)
            hidden_scale = torch.empty(rows, dtype=torch.float32, device=device)
            kunlun_ops.quant2d(act_out, hidden_q, hidden_scale, force_sdnn=False)

            down = torch.empty(
                (num_tokens, top_k, hidden_size), dtype=torch.bfloat16, device=device
            )
            # The packed-int4 moe_fc rejects topk_w together with moe_topk=1, so
            # run the down GEMM unweighted and fold the routing weights in
            # torch (identical maths, fp32 accumulation happens in reduce_sum).
            kunlun_ops.moe_fc(
                x=hidden_q,
                weight=layer.w2_weight_packed,
                sorted_tokens_num_lod=lod,
                sorted_tokens_idx=sorted_idx,
                moe_topk=1,
                y=down,
                act=None,
                x_perchannel_max=hidden_scale,
                w_perchannel_max=layer.w2_weight_scale,
                topk_ids=topk_ids,
                use_pack_int4=True,
                sort_mode=False,
            )

            weighted = down.mul(topk_weights.unsqueeze(-1).to(torch.bfloat16))
            out = torch.empty(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
            kunlun_ops.reduce_sum(weighted, 1, out)
            scaling = getattr(cfg, "routed_scaling_factor", None)
            if scaling is not None and scaling != 1.0:
                out.mul_(float(scaling))
            # --- dtype boundary: the packed-int4 GEMM stack is bf16-only ------
            # ``moe_fc``/``reduce_sum`` force a bf16 expert output while the rest
            # of the model runs in ``--dtype`` (float16 under the fp16 pose). A
            # bf16 tensor meeting the decoder layer's fp16 residual would promote
            # the whole stream to fp32, so hand the result back in the model dtype
            # exactly here. bf16 -> fp16 is exact for every value normal in fp16
            # (11 mantissa bits vs 8), so the numbers do not change.
            target_dtype = getattr(cfg, "params_dtype", None)
            src_dtype = getattr(x, "dtype", None)
            if src_dtype in (torch.float16, torch.bfloat16):
                target_dtype = src_dtype
            if target_dtype is not None and out.dtype != target_dtype:
                out = out.to(target_dtype)
            return StandardCombineInput(hidden_states=out)

    KunlunCompressedTensorsW4A8Int8MoE.__name__ = "KunlunCompressedTensorsW4A8Int8MoE"
    KunlunCompressedTensorsW4A8Int8MoE.__qualname__ = (
        "KunlunCompressedTensorsW4A8Int8MoE"
    )
    return KunlunCompressedTensorsW4A8Int8MoE


_SCHEME_CLASS = None


def scheme_class():
    """Return (and cache) the Kunlun W4A8 MoE scheme class."""
    global _SCHEME_CLASS
    if _SCHEME_CLASS is None:
        _SCHEME_CLASS = _build_scheme_class()
    return _SCHEME_CLASS


def _resolve_expert_quant(config, layer, layer_name):
    """Return ``(weight_quant, input_quant)`` for a MoE layer, or ``(None, None)``."""
    try:
        config._add_fused_moe_to_target_scheme_map()
        names = [
            str(layer_name) + proj
            for proj in (".0.gate_proj", ".0.up_proj", ".0.down_proj")
        ]
        dicts = [config.get_scheme_dict(layer, name) for name in names]
        scheme_dict = dicts[0] if dicts else None
        if scheme_dict is None:
            return None, None
        if not all(d == scheme_dict for d in dicts):
            return None, None
        return scheme_dict.get("weights"), scheme_dict.get("input_activations")
    except Exception as exc:  # noqa: BLE001 - let upstream own the real error
        logger.debug(
            "sglang-kunlun glm53 shims: expert scheme probe failed for %s: %s",
            layer_name,
            exc,
        )
        return None, None


def make_get_moe_scheme(original):
    """Wrap ``CompressedTensorsConfig.get_moe_scheme`` with a W4A8 fallback."""

    def get_moe_scheme(self, layer, layer_name=None):
        if not _common.enabled(KERNEL_MOE_SCHEME):
            return original(self, layer, layer_name)
        weight_quant, input_quant = _resolve_expert_quant(self, layer, layer_name)
        if weight_quant is not None and input_quant is not None:
            try:
                is_w4a8 = self._is_dynamic_token_w4a8(weight_quant, input_quant)
            except Exception:  # noqa: BLE001
                is_w4a8 = False
            if is_w4a8:
                _common.note(KERNEL_MOE_SCHEME)
                logger.info(
                    "sglang-kunlun glm53 shims: %s -> KunlunCompressedTensorsW4A8Int8MoE",
                    layer_name,
                )
                return scheme_class()(self, weight_quant, input_quant)
        return original(self, layer, layer_name)

    get_moe_scheme.__name__ = "get_moe_scheme"
    return get_moe_scheme


def install() -> bool:
    """Install both quantisation shims (idempotent, independently switchable)."""
    global _ACTIVATION_SCALE_DIVISOR
    # A re-wiring may change which implementation the upstream symbol holds, so
    # drop the cached scale divisor and let the next call recompute it.
    _ACTIVATION_SCALE_DIVISOR = None
    installed = False
    if _common.enabled(KERNEL_INT8_MM):
        installed |= _common.patch_symbol_for(
            KERNEL_INT8_MM,
            INT8_MM_MODULE_PATHS,
            KERNEL_INT8_MM,
            lambda _original: int8_scaled_mm,
        )
    else:
        logger.info(
            "sglang-kunlun glm53 shims: %s disabled by %s",
            KERNEL_INT8_MM,
            _common.switch_name(KERNEL_INT8_MM),
        )

    if _common.enabled(KERNEL_MOE_SCHEME):
        installed |= _common.patch_symbol_for(
            KERNEL_MOE_SCHEME,
            SCHEME_MODULE_PATHS,
            SCHEME_SYMBOL,
            make_get_moe_scheme,
        )
    else:
        logger.info(
            "sglang-kunlun glm53 shims: %s disabled by %s",
            KERNEL_MOE_SCHEME,
            _common.switch_name(KERNEL_MOE_SCHEME),
        )
    return installed
