# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Torch fallback for the NextN/MTP draft's fused eh-norm on Kunlun.

``DeepseekModelNextN.forward`` takes the fused fast path whenever
``deepseek_nextn._is_cuda`` is true:

    eh_input = fused_eh_norm(hidden_states, previous_hidden_states,
                             enorm.weight, hnorm.weight, eps)

Kunlun advertises ``device_type = "cuda"`` (out-of-tree platform with a real
``torch.cuda``), so as soon as MTP is enabled the draft reaches
``sglang.kernels.ops.layernorm.fused_eh_norm``, which JIT-builds CUDA source
through tvm_ffi/nvcc.  That build fails on this image (the host compiler has
no C++20 ``<concepts>`` -- same failure mode as the Kimi-K3 tiny_gemm shims),
and it happens while the draft decode CUDA graph is being captured, i.e. at
startup.

Replace the op with the exact torch body of the module's non-CUDA branch:
RMSNorm(embeds) concat RMSNorm(previous_hidden) on the last dim.  Both norms
use SGLang's ``RMSNorm.forward_native`` arithmetic (fp32 variance, fp32
multiply by the weight, cast back to the input dtype).

The patch is applied on two levels:
  * ``install()`` rebinds the op module, for a nextn module imported later;
  * a hook on ``DeepseekV3ForCausalLMNextN.__init__`` rebinds the global in
    ``sglang.srt.models.deepseek_nextn``, which imported the op by value, so
    an already-imported model module is covered too.
"""

from __future__ import annotations

import importlib
import logging
import sys

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

_OP_MODULE = "sglang.kernels.ops.layernorm.fused_eh_norm"
_NEXTN_MODULE = "sglang.srt.models.deepseek_nextn"


def _rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """``RMSNorm.forward_native`` (cast_x_before_out_mul=False)."""
    orig_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return (x * weight.to(torch.float32)).to(orig_dtype)


def fused_eh_norm_torch(
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Return ``enorm(inputs_embeds) || hnorm(previous_hidden)`` in torch."""
    return torch.cat(
        (
            _rms_norm(inputs_embeds, enorm_weight, eps),
            _rms_norm(previous_hidden, hnorm_weight, eps),
        ),
        dim=-1,
    )


def _rebind(module) -> bool:
    """Point ``module.fused_eh_norm`` at the torch body; report whether it existed."""
    if module is None or not hasattr(module, "fused_eh_norm"):
        return False
    module.fused_eh_norm = fused_eh_norm_torch
    return True


def _patch_loaded_nextn() -> None:
    """Rebind the op in the nextn model module when it is already imported."""
    _rebind(sys.modules.get(_NEXTN_MODULE))


@plugin_hook(
    f"{_NEXTN_MODULE}.DeepseekV3ForCausalLMNextN.__init__",
    type=HookType.AROUND,
)
def patch_nextn_eh_norm(original_fn, self, *args, **kwargs):
    """Rebind the fused eh-norm op before the NextN draft is built.

    The model module imported the op by value, so patching the op module alone
    would miss an already-imported copy.
    """
    _patch_loaded_nextn()
    return original_fn(self, *args, **kwargs)


def install() -> None:
    """Rebind the op module so a later ``from ... import fused_eh_norm`` is
    already the torch version."""
    try:
        _rebind(importlib.import_module(_OP_MODULE))
        _patch_loaded_nextn()
    except Exception as exc:
        logger.warning(
            "sglang-kunlun: nextn fused_eh_norm shim install skipped: %s", exc
        )
    else:
        logger.info(
            "sglang-kunlun: nextn fused_eh_norm -> torch shim "
            "(enorm||hnorm, no CUDA JIT)"
        )
