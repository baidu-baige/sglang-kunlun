# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kimi-K3 kernel compatibility hooks for Kunlun.

Two tvm_ffi JIT-compiled CUDA helpers used on the K3 path cannot build on
this image (the nvcc host compiler rejects the C++20 ``<concepts>`` header),
failing at request time:

* ``kimi_k3_tiny_gemm`` — small-M GEMV dispatch (gemm/tiny_gemm.cuh);
* ``add3`` — fused bf16 three-way residual add (elementwise/add3.cu).

Both are pure performance optimizations whose generic fallbacks are
numerically identical (``F.linear`` and the unfused add pair), so on Kunlun
they are replaced wholesale.
"""

from __future__ import annotations

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook


@plugin_hook(
    "sglang.kernels.ops.kimi_k3.kimi_k3_tiny_gemm",
    type=HookType.REPLACE,
)
def kimi_k3_tiny_gemm_torch(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """out = x @ w.T via torch linear, replacing the tvm_ffi tiny_gemm CUDA
    kernel that cannot build on this image (nvcc rejects C++20 <concepts>).

    x: [B, in] bf16 activations; w: [out, in] bf16 weight; returns [B, out].
    """

    return torch.nn.functional.linear(x, w)


@plugin_hook(
    "sglang.kernels.ops.elementwise.add3.add3",
    type=HookType.REPLACE,
)
def add3_torch(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    prefetch_bc: bool = False,
) -> torch.Tensor:
    """out = bf16(bf16(a + b) + c) — the same double rounding as upstream."""
    if out is None:
        out = torch.empty_like(a)
    torch.add(a, b, out=out)
    out.add_(c)
    return out


@plugin_hook(
    "sglang.kernels.ops.kimi_k3.mla_output_gate.kimi_k3_mla_output_gate",
    type=HookType.REPLACE,
)
def mla_output_gate_torch(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """out = bf16(x * bf16(sigmoid(gate))) — identical to the unfused pair."""
    return x * torch.sigmoid(gate)


@plugin_hook(
    "sglang.kernels.ops.attention.kda_fused_decode.covered",
    type=HookType.REPLACE,
)
def kda_fused_decode_covered_false(*args, **kwargs) -> bool:
    """Never engage the tvm_ffi JIT fused KDA decode kernel (it cannot build
    on Kunlun). The backend then falls back to the unfused decode chain
    (causal_conv1d_update + fused_sigmoid_gating_delta_rule_update), both of
    which have Kunlun implementations, and the model applies the output-norm
    gate itself (attempt-and-verify stash left unconsumed)."""
    return False
