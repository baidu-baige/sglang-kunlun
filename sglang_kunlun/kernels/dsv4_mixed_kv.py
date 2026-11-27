"""Shared DSV4.1 mixed INT8 KV-cache layout (448 int8 + 128 fp16 + 28 fp32 = 604 B)."""

from __future__ import annotations

import torch

NOPE_DIM = 448
ROPE_DIM = 64
GROUP_SIZE = 64
SCALE_BYTES = NOPE_DIM // GROUP_SIZE * 4
ROPE_DTYPE = torch.float16


def mixed_int8_bytes_per_token(
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    group_size: int = GROUP_SIZE,
) -> int:
    """Return the byte-packed mixed INT8 footprint for one token."""
    if qk_nope_head_dim % group_size:
        raise ValueError(
            f"qk_nope_head_dim={qk_nope_head_dim} not divisible by {group_size}"
        )
    return (
        qk_nope_head_dim
        + qk_rope_head_dim * 2
        + qk_nope_head_dim // group_size * 4
    )


STRIDE = mixed_int8_bytes_per_token(NOPE_DIM, ROPE_DIM)
ROPE_END = STRIDE - SCALE_BYTES
ROPE_BYTES = ROPE_END - NOPE_DIM


def is_mixed_int8_stride(bytes_per_token: int) -> bool:
    """Return True when bytes_per_token matches the 604 B mixed INT8 stride."""
    return bytes_per_token == STRIDE


def unpack_mixed_int8(cache: torch.Tensor) -> torch.Tensor:
    """Dequantize a packed mixed int8 cache [N, 604] back to dense bf16 [N, 512]."""
    if cache.ndim != 2 or cache.shape[-1] != STRIDE:
        raise ValueError(f"expected [N, {STRIDE}] int8 cache, got {tuple(cache.shape)}")
    nope_q = cache[:, :NOPE_DIM].float().reshape(-1, NOPE_DIM // GROUP_SIZE, GROUP_SIZE)
    rope = cache[:, NOPE_DIM:ROPE_END].contiguous().view(ROPE_DTYPE)
    scale = cache[:, ROPE_END:STRIDE].contiguous().view(torch.float32).reshape(
        -1, NOPE_DIM // GROUP_SIZE
    )
    nope = (nope_q * scale.unsqueeze(-1)).reshape(-1, NOPE_DIM)
    return torch.cat([nope, rope.float()], dim=-1).to(torch.bfloat16)
