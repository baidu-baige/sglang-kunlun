"""Shared DSV4.1 mixed INT8 KV-cache layout.

Per-token byte layout (DeepSeek-V4.1-Flash: ``qk_nope_head_dim=448``,
``qk_rope_head_dim=64``, group size 64)::

    nope   qk_nope_head_dim                    int8    448 B
    rope   qk_rope_head_dim * 2                fp16    128 B
    scale  qk_nope_head_dim // group_size * 4  fp32     28 B
                                               total   604 B

The rope half is stored in ``ROPE_DTYPE`` (fp16) so that the packed cell lines
up with the ``--kv-cache-dtype fp16`` half cache, which keeps its 64 rope
dimensions as fp16 too. The dtype is not free: the reader instantiates
``TROPE`` from the *query* dtype (``<T, TKV, TO, T, TEW, TID>`` in
``hybrid_attention_with_mixed_cache.cpp``), so attention must be fed
``ROPE_DTYPE`` -- not the cache's int8 dtype, and not bf16. A mismatch
reinterprets these 128 bytes and silently scrambles the rope dimensions.

This is the layout ``kunlun_ops.quantize_mla_kv_cache_split_v2`` writes and
``kunlun_ops.hybrid_attention_with_mixed_cache`` reads; the latter's own
docstring spells it out as "448(int8) + 64(rope) + 7(fp32 scale) = 604".

It is neither the fp8 layout upstream's ``DeepSeekV4SingleKVPool`` assumes
(448 fp8 nope + 128 bf16 rope + 7 B ue8m0 scale + 1 B pad = 584 B/token, i.e.
``KVLayout.V4``) nor ``kv_lora_rank + qk_rope_head_dim``. The write kernels and
the attention backend's ``reshape(-1, 604)`` both depend on this exact width,
so every site derives it from here instead of hard-coding its own number.

The write kernels take the nope/rope dims as explicit arguments and cannot
recover them from the tensors, so they are pinned here next to the stride they
imply.
"""

from __future__ import annotations

import torch

# DeepSeek-V4.1-Flash int8 mixed tiling.
NOPE_DIM = 448
ROPE_DIM = 64
GROUP_SIZE = 64
SCALE_BYTES = NOPE_DIM // GROUP_SIZE * 4  # one fp32 scale per 64 nope elements

# Storage dtype of the rope half, and therefore the dtype attention must be fed
# in (the reader uses the query dtype as ``TROPE``). Both write sides and the
# backend's q cast go through this constant; see the module docstring.
ROPE_DTYPE = torch.float16


def mixed_int8_bytes_per_token(
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    group_size: int = GROUP_SIZE,
) -> int:
    """Return the byte-packed mixed INT8 footprint for one token."""
    if qk_nope_head_dim % group_size:
        raise ValueError(
            f"qk_nope_head_dim={qk_nope_head_dim} is not divisible by "
            f"group_size={group_size}"
        )
    return (
        qk_nope_head_dim
        + qk_rope_head_dim * 2
        + qk_nope_head_dim // group_size * 4
    )


# Byte width of one cached token, and the offset where its trailing fp32 scales
# begin (the layout is [nope][rope][scale]).
STRIDE = mixed_int8_bytes_per_token(NOPE_DIM, ROPE_DIM)
ROPE_END = STRIDE - SCALE_BYTES
ROPE_BYTES = ROPE_END - NOPE_DIM


def is_mixed_int8_stride(bytes_per_token: int) -> bool:
    """Whether ``bytes_per_token`` is this module's packed int8 cell width.

    The pool buffer is byte-viewed before it reaches the write kernels, so the
    dtype cannot identify the layout; the stride is what distinguishes the
    604 B int8 cell from the 1024 B fp16/bf16 half cache and the 584 B fp8 one.
    """
    return bytes_per_token == STRIDE


def unpack_mixed_int8(cache: torch.Tensor) -> torch.Tensor:
    """Dequantize a packed mixed int8 cache back to dense bf16 ``[N, 512]``.

    Inverse of what ``quantize_mla_kv_cache_split_v2`` produces (nope is stored
    as per-group symmetric int8 with an fp32 step, rope is kept in
    ``ROPE_DTYPE``). Used to run the dense torch reference over an int8 cache,
    which is how a packed write can be validated independently of the
    mixed-cache attention kernel.
    """
    if cache.ndim != 2 or cache.shape[-1] != STRIDE:
        raise ValueError(f"expected [N, {STRIDE}] int8 cache, got {tuple(cache.shape)}")
    nope_q = cache[:, :NOPE_DIM].float().reshape(-1, NOPE_DIM // GROUP_SIZE, GROUP_SIZE)
    rope = cache[:, NOPE_DIM:ROPE_END].contiguous().view(ROPE_DTYPE)
    scale = cache[:, ROPE_END:STRIDE].contiguous().view(torch.float32).reshape(
        -1, NOPE_DIM // GROUP_SIZE
    )
    nope = (nope_q * scale.unsqueeze(-1)).reshape(-1, NOPE_DIM)
    return torch.cat([nope, rope.float()], dim=-1).to(torch.bfloat16)
