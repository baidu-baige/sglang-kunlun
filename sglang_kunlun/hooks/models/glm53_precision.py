# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Restore GLM DSA attention parameters to the requested serving precision."""

import logging
import os

import torch
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.server_args import get_global_server_args

logger = logging.getLogger(__name__)


def _to_fp16(tensor):
    """Copy ``tensor`` into a new float16 tensor that keeps its strides."""
    result = torch.empty_strided(
        tensor.shape, tensor.stride(), dtype=torch.float16, device=tensor.device
    )
    result.copy_(tensor)
    return result


def _restore_attention(attention):
    """Cast one attention module's floating weights to float16.

    Returns ``(converted, checked, mismatches)``: tensors rewritten, floating
    tensors inspected, and tensors that are still not float16.
    """
    converted = 0
    checked = 0
    mismatches = 0
    for name in ("w_kc", "w_vc"):
        tensor = getattr(attention, name, None)
        if tensor is None:
            mismatches += 1
            continue
        if tensor.dtype in (torch.bfloat16, torch.float32):
            tensor = _to_fp16(tensor)
            setattr(attention, name, tensor)
            converted += 1
        if tensor.dtype in (torch.bfloat16, torch.float32, torch.float16):
            checked += 1
            mismatches += int(tensor.dtype != torch.float16)

    for linear in attention.modules():
        if not isinstance(
            getattr(linear, "quant_method", None), UnquantizedLinearMethod
        ):
            continue
        linear.params_dtype = torch.float16
        for parameter in linear.parameters(recurse=False):
            if parameter.dtype in (torch.bfloat16, torch.float32):
                parameter.data = _to_fp16(parameter.data)
                converted += 1
            if parameter.is_floating_point():
                checked += 1
                mismatches += int(parameter.dtype != torch.float16)
    return converted, checked, mismatches


@plugin_hook(
    "sglang.srt.models.deepseek_common.deepseek_weight_loader."
    "DeepseekV2WeightLoaderMixin.post_load_weights",
    type=HookType.AFTER,
)
def restore_absorbed_mla_weight_dtype_kunlun(result, self, *args, **kwargs):
    """After weight load, restore GLM DSA attention weights to ``--dtype float16``.

    ``w_kc`` / ``w_vc`` and unquantized linear parameters are loaded as
    bfloat16. When the server dtype is float16, copy them in place so the
    absorbed-MLA bmm and the following projection run in the requested
    precision. Other model classes and other dtypes are left unchanged.
    """
    if type(self).__name__ not in (
        "GlmMoeDsaForCausalLM", "GlmMoeDsaForCausalLMNextN"
    ):
        return result
    if get_global_server_args().dtype not in ("float16", "fp16", "half"):
        return result
    model = self.model
    groups = [("main", getattr(model, "layers", ()))]
    decoder = getattr(model, "decoder", None)
    if decoder is not None:
        groups.append(("MTP", [decoder]))
    rank = (
        torch.distributed.get_rank()
        if torch.distributed.is_initialized()
        else "unknown"
    )
    with torch.no_grad():
        for role, layers in groups:
            if not layers:
                continue
            totals = [0, 0, 0]
            attentions = 0
            for layer in layers:
                attention = getattr(layer, "self_attn", None)
                if attention is None:
                    totals[2] += 1
                    continue
                attentions += 1
                counts = _restore_attention(attention)
                totals = [a + b for a, b in zip(totals, counts)]
            logger.info(
                "GLM_PRECISION rank=%s pid=%s role=%s attention=%s "
                "target=float16 converted=%s checked=%s mismatches=%s",
                rank, os.getpid(), role, attentions, *totals,
            )
    return result
