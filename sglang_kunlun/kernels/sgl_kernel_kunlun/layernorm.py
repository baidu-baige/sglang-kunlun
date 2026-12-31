# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun-backed implementations of layernorm ``sgl_kernel`` APIs."""

from __future__ import annotations

import torch


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Apply RMSNorm and return a new output tensor."""

    import kunlun_ops

    out = torch.empty_like(x)
    kunlun_ops.rmsnorm(
        x,
        weight,
        out,
        eps,
        False,
        True,
        None,
        None,
        None,
    )
    return out


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    """Apply fused residual add + RMSNorm in-place following sgl_kernel API."""

    # 算子接入 r2(20261119, wheel 4e83327):add_rmsnorm_inplace 原地语义
    # (residual ← x+residual;x ← norm(residual)*weight),省 out 缓冲+copy_;
    # 前提:2-D 连续同 dtype;eps 须显式传(算子默认 1e-5 不同)。否则走 kunlun_ops。
    try:
        if (x.dim() == 2 and residual.dim() == 2
                and x.is_contiguous() and residual.is_contiguous()
                and x.dtype == residual.dtype):
            torch.ops.xspeedgate_ops.add_rmsnorm_inplace(x, residual, weight, eps)
            return
    except Exception:
        pass

    import kunlun_ops

    out = torch.empty_like(x)
    kunlun_ops.add_rmsnorm(
        x,
        residual,
        weight,
        out,
        eps,
        False,
        True,
        None,
        None,
        residual,
        None,
    )
    x.copy_(out)
