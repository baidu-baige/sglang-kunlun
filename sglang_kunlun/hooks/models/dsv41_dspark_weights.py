"""W8A8-INT8 weight handling and wo_a absorb GEMM for the DSpark draft (MTP).

`DeepseekV4ForCausalLMDSpark.load_weights` runs the same FP8-only
`_dequant_fp8_wo_a_streaming` transform as the main model, but the draft builds
`wq_a`/`wkv` unquantized on checkpoints that do not target them, and upstream
also builds `wo_a` unquantized (`DSparkAttention` passes `wo_a_fp8=False,
wo_a_keeps_quant_config=False`; `keep_wo_a_quant_config_kunlun` now flips the
latter so `wo_a` keeps the int8 scheme). A W8A8-INT8 checkpoint leaves the
unquantized projections' `weight_scale` tensors unmatched --

    DSpark V4 draft: unexpected weight 'mtp.0.attn.wq_a.weight_scale'
                      -> 'stages.0.self_attn.wq_a.weight_scale'

-- and the int8 weights would be used with no scale at all, the same defect class
as `wo_a` in the main model.

The pair is decided from the **scale** name only. Using the weight name is wrong:
`stages.N.self_attn.wq_a.weight` exists as a parameter (a bf16 one), so a
weight-based test calls the pair "matched", passes the weight through, and the
scale is then flushed as an orphan -- which is exactly the 72-warning symptom.

The draft loader is fed the whole checkpoint stream, so only `mtp.*` names are
considered here; the main model's own loader handles its tensors.

``wo_a`` keeps its quant config (see ``keep_wo_a_quant_config_kunlun``), so the
checkpoint scheme creates the int8 ``wo_a.weight`` **and** its ``weight_scale``
parameter. ``_needs_dequant`` then sees the scale parameter and passes the pair
through untouched. The forward is chosen purely by ``wo_a.weight.dtype``: int8
runs ``kunlun_ops.I8_mla_bmm``, bf16/fp16 takes the einsum. With
``SGLANG_KUNLUN_DSV41_WO_A_BF16=1`` the model builds wo_a as bf16, so the
dequant-at-load path below applies instead.
"""

from __future__ import annotations

import contextvars
import re
from typing import Callable, Iterable, Optional, Tuple

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

_INT8_ATTN = re.compile(r"\.attn\.(wq_a|wkv|wo_a)\.(weight|weight_scale)$")


def _needs_dequant(prefix: str, params_dict: dict, remap: Callable) -> bool:
    """Whether this `(weight, weight_scale)` pair has no quantized scale param.

    Decided from the companion `weight_scale` name, which we can compute before
    the tensor arrives; the weight param existing by itself says nothing (it is
    the bf16 placeholder the pair must fill in).
    """
    scale_name = prefix + ".weight_scale"
    return (remap(scale_name) or scale_name) not in params_dict


def dequantize_unmatched_int8_attn(
    weights: Iterable[Tuple[str, torch.Tensor]],
    params_dict: dict,
    remap: Callable[[str], Optional[str]],
    stats: Optional[dict] = None,
):
    """bf16-dequantize int8 `(weight, weight_scale)` pairs of the draft's
    unquantized attention projections; pass every other tensor through unchanged
    and in arrival order."""
    pending: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in weights:
        if stats is not None:
            stats["seen"] = stats.get("seen", 0) + 1
        m = _INT8_ATTN.search(name)
        if m is None or not name.startswith("mtp."):
            yield name, tensor
            continue
        prefix, kind = name.rsplit(".", 1)
        if not _needs_dequant(prefix, params_dict, remap):
            # The draft really has a quantized scale parameter: leave the pair to
            # the quantization scheme's loader.
            if stats is not None:
                stats["matched"] = stats.get("matched", 0) + 1
            yield name, tensor
            continue
        bucket = pending.setdefault(prefix, {})
        bucket[kind] = tensor
        if "weight" in bucket and "weight_scale" in bucket:
            pending.pop(prefix, None)
            weight = bucket["weight"]
            scale = bucket["weight_scale"]
            if stats is not None:
                stats["dequant"] = stats.get("dequant", 0) + 1
            yield prefix + ".weight", (
                weight.to(torch.float32) * scale.to(torch.float32)
            ).to(torch.bfloat16)
    # A weight whose scale never arrived passes through (the scale is dropped with
    # it only if the checkpoint genuinely has none).
    for prefix, bucket in pending.items():
        for kind, tensor in bucket.items():
            yield prefix + "." + kind, tensor


@plugin_hook(
    "sglang.srt.models.deepseek_v4_dspark.DeepseekV4ForCausalLMDSpark.load_weights",
    type=HookType.AROUND,
)
def load_weights_around_kunlun(original_fn, self, weights):
    """load_weights_around_kunlun"""
    import os

    from sglang_kunlun.hooks.speculative.dspark_precision import (
        _strip_correction_blocks,
    )

    params_dict = dict(self.named_parameters())

    # Parameters registered on the draft include the bf16 placeholders for the
    # pairs below, so the scale's absence -- not the weight's presence -- is the
    # signal that a dequant is required.
    def remap(name: str) -> Optional[str]:
        mapped = self._remap_dspark_weight_name(name)
        if mapped is not None:
            return mapped
        # `_remap_dspark_weight_name` may not recognise the `weight_scale` suffix;
        # apply the same mtp.<i>.attn. -> stages.<i>.self_attn. mapping by hand so
        # the lookup still targets the right parameter.
        return re.sub(
            r"^mtp\.(\d+)\.attn\.", r"stages.\1.self_attn.", name
        )

    stats: Optional[dict] = (
        {} if os.environ.get("DSV4_KUNLUN_DIAG_DSPARK_W") == "1" else None
    )
    weights = _strip_correction_blocks(self, weights)
    result = original_fn(self, dequantize_unmatched_int8_attn(weights, params_dict, remap, stats))
    if stats is not None:
        print(
            "[diag-dspark-w] "
            f"seen={stats.get('seen', 0)} attn_pairs_dequant={stats.get('dequant', 0)} "
            f"attn_matched_passthrough={stats.get('matched', 0)}",
            flush=True,
        )
    return result


# ---------------------------------------------------------------------------
# W8A8 wo_a forward for the DSpark draft
#
# ``DSparkAttention.forward`` reduces ``o @ wo_a`` through the module-level
# ``_apply_wo_a_bf16_matmul`` helper (the plain einsum is the NPU branch). An
# int8 weight must take neither -- the helper only receives the weight while the
# absmax lives on ``self.wo_a.weight_scale`` -- so publish the absmax in a
# ContextVar around the forward and intercept the helper with an AROUND hook.
# ---------------------------------------------------------------------------
_DSPARK_WO_A_ABSMAX = contextvars.ContextVar(
    "kunlun_dspark_wo_a_absmax", default=None
)


@plugin_hook(
    "sglang.srt.models.deepseek_v4_dspark.DSparkAttention.forward",
    type=HookType.AROUND,
)
def dspark_wo_a_int8_forward_kunlun(original_fn, self, *args, **kwargs):
    """Publish wo_a's per-channel absmax around the draft forward.

    ``wo_a.weight.dtype`` alone decides the branch: bf16/fp16 takes the
    untouched original path, int8 runs the absorb GEMM through the AROUND'd
    helper below. On 1.0 the forward always routes non-NPU through
    ``_apply_wo_a_bf16_matmul`` (``fast_path`` comes from ``self.is_dsv41``),
    so there is no fast-kernel switch to force here.
    """
    if self.wo_a.weight.dtype != torch.int8:
        return original_fn(self, *args, **kwargs)
    absmax = self.wo_a.weight_scale.data.view(
        self.n_local_groups, self.o_lora_rank, 1
    )
    token = _DSPARK_WO_A_ABSMAX.set(absmax)
    try:
        return original_fn(self, *args, **kwargs)
    finally:
        _DSPARK_WO_A_ABSMAX.reset(token)


@plugin_hook(
    "sglang.srt.models.deepseek_v4_dspark._apply_wo_a_bf16_matmul",
    type=HookType.AROUND,
)
def dspark_wo_a_matmul_int8_kunlun(
    original_fn, o: torch.Tensor, wo_a: torch.Tensor, *args, **kwargs
) -> torch.Tensor:
    """Run the draft's absorb GEMM in int8 when the weight stayed int8."""
    if wo_a.dtype != torch.int8:
        # AROUND, not REPLACE: the registry's REPLACE rewrites *every* module
        # that bound this function, including the defining module, so
        # re-importing it here called back into this hook and recursed.
        # ``original_fn`` is the pre-patch implementation.
        return original_fn(o, wo_a, *args, **kwargs)
    absmax = _DSPARK_WO_A_ABSMAX.get()
    if absmax is None:
        raise RuntimeError(
            "int8 DSpark wo_a reached the absorb GEMM without a stashed "
            "weight_scale; the DSparkAttention.forward AROUND hook did not run."
        )
    from sglang_kunlun.kernels.kernel_ops import dsv4_mqa_wo_a_int8_kunlun

    return dsv4_mqa_wo_a_int8_kunlun(o, wo_a, absmax)
