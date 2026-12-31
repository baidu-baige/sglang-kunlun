# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""INT8 latent KV rows for the DSA/NSA pool on Kunlun.

The pool stores one token as a 656-byte row (the same layout the FP8 path
uses):

    [ int8 nope(512) | fp32 per-tile scales(4 x 4B) | bf16 rope(64 x 2B) ]

``nope`` is quantised per 128-wide tile (4 tiles over ``kv_lora_rank=512``),
``rope`` is kept in bf16 so it can be read back without a scale.  A plain
``.to(torch.int8)`` of the fp16/bf16 latent would truncate every value to
[-128, 127] and silently destroy the cache (that is the int8 accuracy
regression this module fixes); these helpers are the only writers/readers of
the mixed row.

There is no int8 mixed-row attention kernel on this image (the wheel's
``mla_decode_compact_indices`` int8 contract reads the codes as values with no
scale), so every reader de-quantises the rows it needs to the query dtype and
runs the regular bf16/fp16 path.  ``gather_dequant`` is the span-limited entry
point: never materialise the whole pool, only the slots the caller references.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

#: tile width the scale layout is defined for (matches DSATokenToKVPool.quant_block_size)
QUANT_BLOCK_SIZE = 128


def row_dim(kv_lora_rank: int, qk_rope_head_dim: int,
            rope_itemsize: int = 2) -> int:
    """Byte/element width of one int8 mixed row (656 for GLM-5.3)."""
    return (kv_lora_rank
            + kv_lora_rank // QUANT_BLOCK_SIZE * 4
            + qk_rope_head_dim * rope_itemsize)


def dims_from_row(row: int, kv_lora_rank: int = 512,
                  group_size: int = QUANT_BLOCK_SIZE) -> Tuple[int, int]:
    """Recover ``(kv_lora_rank, qk_rope_head_dim)`` from a mixed-row width."""
    tiles = max(1, kv_lora_rank // group_size)
    rope = (int(row) - kv_lora_rank - tiles * 4) // 2
    return int(kv_lora_rank), rope


def quantize_and_store(concat: torch.Tensor, loc: torch.Tensor,
                       buffer: torch.Tensor, kv_lora_rank: int,
                       qk_rope_head_dim: int) -> None:
    """Quantise ``concat`` ([n, nope+rope]) and scatter it into ``buffer``.

    ``buffer`` is the layer's pool view; only the last dim being the mixed row
    matters.  The rope half is cast to bf16 first: the fused kunlun op stores
    it as raw input bytes while the reader always interprets those bytes as
    bf16, so a float16-served model must be narrowed before the op sees it
    (fp16 bytes read back as bf16 are garbage).
    """
    import kunlun_ops as kl

    n = concat.shape[0]
    src = concat.reshape(n, -1).to(torch.bfloat16).contiguous()
    flat = buffer.reshape(-1, row_dim(kv_lora_rank, qk_rope_head_dim))
    kl.quantize_mla_kv_cache_split(
        src,
        loc.to(torch.int32).contiguous(),
        flat,
        int(kv_lora_rank),
        int(qk_rope_head_dim),
        QUANT_BLOCK_SIZE,
    )


def dequantize_row(kv_cache: torch.Tensor, kv_lora_rank: int,
                   qk_rope_head_dim: int,
                   dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Expand packed int8 rows into ``[..., nope+rope]`` of ``dtype``.

    ``kv_cache`` may be any prefix-shaped view whose last dim is the mixed row;
    the result has the same prefix shape with the last dim replaced by
    ``kv_lora_rank + qk_rope_head_dim``.  ``dtype`` defaults to bf16 (the rope
    half's storage dtype); pass the query dtype to keep the attention kernel on
    its same-dtype fast path.

    Dispatch to the fused XPU op for supported mixed rows, with the original
    torch implementation retained for other inputs and older wheels.
    """
    if kv_cache.dtype != torch.int8:
        return kv_cache
    row = int(kv_cache.shape[-1])
    expected = row_dim(kv_lora_rank, qk_rope_head_dim)
    if row != expected:
        raise ValueError(
            f"int8 latent row is {row} wide, expected {expected} "
            f"({kv_lora_rank} nope + scales + {qk_rope_head_dim} rope)")
    out_dtype = dtype or torch.bfloat16
    if (
        (kv_lora_rank, qk_rope_head_dim, QUANT_BLOCK_SIZE) == (512, 64, 128)
        and kv_cache.is_cuda
        and kv_cache.is_contiguous()
        and out_dtype in (torch.bfloat16, torch.float16)
    ):
        dequantize = getattr(torch.ops.xspeedgate_ops, "dequantize_mla_kv_rows", None)
        if dequantize is not None:
            return dequantize(kv_cache, out_dtype)
    tiles = kv_lora_rank // QUANT_BLOCK_SIZE
    prefix = kv_cache.shape[:-1]

    flat = kv_cache.reshape(-1, row)
    nope = flat[:, :kv_lora_rank]
    scales = flat[:, kv_lora_rank:kv_lora_rank + tiles * 4].view(torch.float32)
    rope = flat[:, kv_lora_rank + tiles * 4:].view(torch.bfloat16)

    nope_f = nope.to(torch.float32).reshape(-1, tiles, QUANT_BLOCK_SIZE)
    nope_f = nope_f * scales.unsqueeze(-1)
    nope_out = nope_f.reshape(-1, kv_lora_rank).to(out_dtype)
    rope_out = rope.to(out_dtype)
    out = torch.cat((nope_out, rope_out), dim=-1)
    return out.reshape(*prefix, kv_lora_rank + qk_rope_head_dim)


def dequant_sparse_rows(packed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Expand already-gathered GLM-5.3 signed INT8 mixed rows to the Q dtype."""
    import kunlun_ops

    rank, rope = 512, 64
    if (
        packed.dtype != torch.int8
        or packed.ndim != 2
        or packed.shape[1] != row_dim(rank, rope)
    ):
        raise ValueError("expected [slots, 656] mixed INT8 MLA rows")
    if not packed.shape[0]:
        return packed.new_empty((0, rank + rope), dtype=dtype)
    scale_end = rank + 4 * (rank // QUANT_BLOCK_SIZE)
    codes = packed[:, :rank].contiguous().view(-1, QUANT_BLOCK_SIZE)
    scales = packed[:, rank:scale_end].contiguous().view(torch.float32).reshape(-1)
    nope = packed.new_empty(codes.shape, dtype=dtype)
    kunlun_ops.dequant2d_per_token(codes, scales, nope, is_absmax=False)
    k_rope = packed[:, scale_end:].contiguous().view(torch.bfloat16).to(dtype)
    return torch.cat((nope.view(-1, rank), k_rope.view(-1, rope)), dim=-1)


def gather_dequant(kv_cache: torch.Tensor, slots: torch.Tensor,
                   kv_lora_rank: int, qk_rope_head_dim: int,
                   dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """De-quantise only the rows named by ``slots`` ([N], invalid ``-1`` -> 0).

    Returns ``[N, kv_lora_rank + qk_rope_head_dim]``.  ``-1`` entries are read
    as row 0 so the gather stays in bounds; callers that need holes must keep
    them in the index table they hand to attention (a rebased table with ``-1``
    still means "skip").
    """
    flat = kv_cache.reshape(-1, int(kv_cache.shape[-1]))
    idx = slots.reshape(-1).to(torch.int64)
    # -1 holes read row 0; out-of-range padding (CP-padded index rows can carry
    # garbage ids) is clamped so the gather cannot fault.  Callers that need
    # those entries skipped must keep them invalid in the table they hand to
    # attention -- rebasing here does not change validity semantics.
    safe = idx.clamp(min=0, max=flat.shape[0] - 1)
    return dequantize_row(flat.index_select(0, safe), kv_lora_rank,
                          qk_rope_head_dim, dtype)


def split_row(kv_cache: torch.Tensor, kv_lora_rank: int,
              qk_rope_head_dim: int,
              dtype: Optional[torch.dtype] = None
              ) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(nope, rope)`` halves of an int8 mixed row, both ``dtype``."""
    full = dequantize_row(kv_cache, kv_lora_rank, qk_rope_head_dim, dtype)
    return full[..., :kv_lora_rank], full[..., kv_lora_rank:]
