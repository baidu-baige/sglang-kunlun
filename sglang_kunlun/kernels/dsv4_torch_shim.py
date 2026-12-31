# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Pure-PyTorch replacements for DSV4 tvm_ffi JIT kernels on Kunlun XPU.

All kernels here are registered via register_jit_op() in kernel_ops.py so they
patch the upstream sglang.jit_kernel.dsv4.* symbols at import time.
"""
from __future__ import annotations

import contextvars
import functools
import math
from typing import Literal, Optional, Tuple, Union

import kunlun_ops
import os
import torch
import torch.nn.functional as F
import xspeedgate_ops  # noqa: F401  (registers torch.ops.xspeedgate_ops.*)

from sglang_kunlun.hooks.layers.attention.nsa.triton_kernel import (
    act_quant_kunlun,
)



# ---------------------------------------------------------------------------
# fused_q_norm_rope
# Upstream: sglang.jit_kernel.dsv4.elementwise.fused_q_norm_rope
# CUDA: FusedQNormRopeKernel — rmsnorm-self (no weight) + RoPE on last rope_dim
# ---------------------------------------------------------------------------

def _fused_q_norm_rope_torch(
    q_input: torch.Tensor,   # [B, num_q_heads, head_dim]
    q_output: torch.Tensor,  # [B, num_q_heads, head_dim]  (written in-place)
    eps: float,
    freqs_cis: torch.Tensor, # [max_pos, rope_dim//2] complex64
    positions: torch.Tensor, # [B] int32/int64
) -> None:
    """rmsnorm-self (no weight) + RoPE on last rope_dim dims."""
    # Kunlun fused RMSNorm(self) + GPT-J RoPE (dpsk_v4_norm_rope_gptj, mode=2).
    # norm_weight=ones => weightless RMSNorm; handle = per-row int64 positions
    # (position repeated across the H heads of each token). Torch fallback below.
    try:
        import kunlun_ops
        _B, _H, _D = q_input.shape
        _kv = q_input.reshape(_B * _H, _D).contiguous()
        _w = torch.ones(_D, dtype=_kv.dtype, device=_kv.device)
        _handle = positions.reshape(-1).to(torch.int64).repeat_interleave(_H).contiguous()
        kunlun_ops.dpsk_v4_norm_rope_gptj(_kv, _w, _handle, freqs_cis, 2, 0, float(eps))
        q_output.copy_(_kv.reshape(_B, _H, _D).to(q_output.dtype))
        return
    except Exception:
        pass
    q = q_input.float()  # [B, H, D]
    # rmsnorm-self: no weight
    rms = q.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    q = q * rms

    head_dim = q.shape[-1]
    rope_dim = freqs_cis.shape[-1] * 2  # complex -> real pairs

    freqs = freqs_cis[positions.long()]   # [B, rope_dim//2] complex64
    # Split q into nope and rope parts
    q_nope = q[..., :head_dim - rope_dim]   # [B, H, nope_dim]
    q_rope = q[..., head_dim - rope_dim:]   # [B, H, rope_dim]

    # Apply RoPE: complex multiply
    B, H, _ = q_rope.shape
    q_rope_c = q_rope.view(B, H, -1, 2)  # [B, H, rope_dim/2, 2]
    # freqs: [B, rope_dim//2] complex  -> [B, 1, rope_dim//2] complex
    f = freqs.unsqueeze(1)  # [B, 1, rope_dim//2]
    # view as float pairs
    f_r = f.real.unsqueeze(-1)  # [B, 1, rope_dim//2, 1]
    f_i = f.imag.unsqueeze(-1)
    xr = q_rope_c[..., :1]  # [B, H, rope_dim/2, 1]
    xi = q_rope_c[..., 1:]
    q_rope_rot = torch.cat([xr * f_r - xi * f_i, xr * f_i + xi * f_r], dim=-1)  # [B, H, rope_dim/2, 2]
    q_rope_rot = q_rope_rot.view(B, H, rope_dim)

    q_out = torch.cat([q_nope, q_rope_rot], dim=-1)
    q_output.copy_(q_out.to(q_input.dtype))


# ---------------------------------------------------------------------------
# fused_k_norm_rope_flashmla
# Upstream: sglang.jit_kernel.dsv4.elementwise.fused_k_norm_rope_flashmla
# CUDA: FusedKNormRopeFlashMLAKernel
# Layout: 576 bytes/token = 448 FP8 nope + 128 BF16 rope, + scale in page tail
# ---------------------------------------------------------------------------

def _cast_to_ue8m0(x: torch.Tensor) -> torch.Tensor:
    """Per-element biased exponent encoding: byte = floor(log2(|x|)) + 127."""
    abs_x = x.abs().clamp(min=1e-45)
    exp = torch.floor(torch.log2(abs_x)) + 127.0
    exp = exp.clamp(0, 254)
    # Round up if any mantissa bits are set (conservative rounding)
    return exp.byte()



def _e4m3_to_uint8(x: torch.Tensor) -> torch.Tensor:
    """Quantize to FP8-E4M3 and return the raw uint8 byte representation.

    Kunlun XPU has no device-side float32->float8_e4m3fn conversion kernel, so
    the cast is done on CPU and only the resulting bytes are moved back.
    """
    x_bytes = (
        x.detach().float().clamp(-448.0, 448.0).cpu().to(torch.float8_e4m3fn).view(torch.uint8)
    )
    return x_bytes.to(x.device)


def _to_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Quantize to a float8_e4m3fn tensor (bitcast from CPU-produced bytes)."""
    return _e4m3_to_uint8(x).view(torch.float8_e4m3fn)


def _fused_k_norm_rope_flashmla_torch(
    kv: torch.Tensor,        # [B, head_dim=512] or [B, q_lora_rank+head_dim] (non-contiguous)
    kv_weight: torch.Tensor, # [head_dim]
    eps: float,
    freqs_cis: torch.Tensor, # [max_pos, rope_dim//2] complex64
    positions: torch.Tensor, # [B] int32/int64
    out_loc: torch.Tensor,   # [B] int32 — cache slot index
    kvcache: torch.Tensor,   # [npages, page_bytes] uint8
    page_size: int,
) -> None:
    """rmsnorm WITH kv_weight + RoPE + write to FlashMLA paged cache.

    Page layout per token (576 bytes):
      bytes   0..447  : 448 bytes = 224 FP8-E4M3 pairs (nope part, warps 0-6)
      bytes 448..575  : 128 bytes =  64 BF16 pairs (rope part, warp 7)
    Scale layout in page tail:
      page_ptr + page_size*576 + in_page*8: 7 valid UE8M0 bytes (one per nope warp)
    """
    if kv.shape[0] == 0:
        return

    head_dim = 512
    rope_dim = 64
    nope_dim = head_dim - rope_dim  # 448

    # Ensure we have [B, head_dim] by taking the last head_dim columns
    if kv.shape[-1] != head_dim:
        kv_input = kv[..., -head_dim:].contiguous()
    else:
        kv_input = kv.contiguous()

    B = kv_input.shape[0]
    kv_f = kv_input.float()  # [B, 512]
    w_f = kv_weight.float()  # [512]

    # rmsnorm WITH weight
    rms = kv_f.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    kv_normed = kv_f * rms * w_f.unsqueeze(0)  # [B, 512]

    # Split nope / rope
    kv_nope = kv_normed[:, :nope_dim]   # [B, 448]
    kv_rope = kv_normed[:, nope_dim:]   # [B, 64]

    # Apply RoPE on rope part
    freqs = freqs_cis[positions.long()]  # [B, 32] complex64
    kv_rope_c = kv_rope.view(B, -1, 2)  # [B, 32, 2]
    f_r = freqs.real  # [B, 32]
    f_i = freqs.imag
    xr = kv_rope_c[:, :, 0]
    xi = kv_rope_c[:, :, 1]
    kv_rope_rot = torch.stack([xr * f_r - xi * f_i, xr * f_i + xi * f_r], dim=-1)  # [B, 32, 2]
    kv_rope_rot = kv_rope_rot.view(B, rope_dim)  # [B, 64]

    # === bf16 KV store (align-to-reference): write 512 bf16 via the native,
    # cuda-graph-capturable set_k_and_s_v4 (no fp8 quant / no python-loop byte
    # write). Active when the cache buffer is bf16/fp16 (--kv-cache-dtype bfloat16).
    if kvcache.dtype in (torch.bfloat16, torch.float16):
        kv_out = torch.cat([kv_nope, kv_rope_rot], dim=-1).to(kvcache.dtype).contiguous()  # [B,512]
        _np = kvcache.shape[0]
        _mx = _np * page_size - 1
        _loc = out_loc.to(torch.int64).clamp(min=0, max=_mx)
        torch.ops.xspeedgate_ops.set_k_and_s_v4(kvcache, _loc, kv_out, page_size)
        return

    # FP8-E4M3 quantization for nope part: 7 warp groups of 64 elements
    # Each warp group: 64 elements -> 1 UE8M0 scale byte + 64 FP8 bytes
    nope_warp_groups = nope_dim // 64  # = 7
    kv_nope_reshaped = kv_nope.view(B, nope_warp_groups, 64)  # [B, 7, 64]

    # per-warp abs max
    abs_max = kv_nope_reshaped.abs().amax(dim=-1)  # [B, 7]
    abs_max = abs_max.clamp(min=1e-4)
    scale_raw = abs_max / 448.0  # FP8_E4M3_MAX = 448

    # UE8M0 encoding: byte = floor(log2(scale)) + 127
    log2_scale = torch.log2(scale_raw)
    scale_ue8m0 = (torch.floor(log2_scale) + 127.0).clamp(0, 254).to(torch.uint8)  # [B, 7]
    # inverse scale (quant multiplier). Dequant reconstructs value = fp8 * 2^(s-127),
    # so quantization must divide by that same rounded scale: inv = 2^(127 - s).
    inv_scale = (2.0 ** (127.0 - scale_ue8m0.float()))  # [B, 7]

    # quantize: divide by scale_raw, clamp, cast to float8_e4m3fn
    kv_nope_scaled = (kv_nope_reshaped * inv_scale.unsqueeze(-1)).clamp(-448, 448)  # [B, 7, 64]
    kv_nope_fp8 = _to_e4m3(kv_nope_scaled)  # [B, 7, 64]

    # Now write to kvcache
    page_bits = int(math.log2(page_size))
    page_mask = page_size - 1

    out_loc_i32 = out_loc.to(torch.int32)
    pages = (out_loc_i32 >> page_bits).long()    # [B]
    offsets = (out_loc_i32 & page_mask).long()   # [B]

    # page layout: kvcache[page, 576*page_size + 8*in_page:...] for scales
    # Each token occupies 576 bytes starting at offset*576 within the page.
    kvcache_u8 = kvcache.view(torch.uint8)  # [npages, page_bytes]
    page_bytes = kvcache.shape[1]

    for b in range(B):
        p = int(pages[b].item())
        off = int(offsets[b].item())
        # token data pointer = page * page_bytes + off * 576
        token_start = p * page_bytes + off * 576

        # Write nope part (FP8): bytes 0..447
        nope_fp8_flat = kv_nope_fp8[b].view(torch.uint8).flatten()  # 448 bytes
        kvcache_u8.view(-1)[token_start:token_start + nope_dim].copy_(nope_fp8_flat)

        # Write rope part (BF16): bytes 448..575
        rope_bf16 = kv_rope_rot[b].to(torch.bfloat16)  # [64] = 128 bytes
        rope_bytes = rope_bf16.view(torch.uint8)  # 128 bytes
        kvcache_u8.view(-1)[token_start + nope_dim:token_start + 576].copy_(rope_bytes)

        # Write UE8M0 scales at: page_ptr + page_size*576 + off*8
        scale_start = p * page_bytes + page_size * 576 + off * 8
        scales_b = scale_ue8m0[b]  # [7] uint8
        kvcache_u8.view(-1)[scale_start:scale_start + nope_warp_groups].copy_(scales_b)


def _fused_k_norm_rope_flashmla_kunlun(
    kv: torch.Tensor,        # [B, head_dim=512] or [B, q_lora_rank+head_dim]
    kv_weight: torch.Tensor, # [head_dim]
    eps: float,
    freqs_cis: torch.Tensor, # [max_pos, rope_dim//2] complex64
    positions: torch.Tensor, # [B] int32/int64
    out_loc: torch.Tensor,   # [B] int32
    kvcache: torch.Tensor,   # [npages, page_bytes]
    page_size: int,
) -> None:
    """Kunlun-native fused K norm + RoPE + paged cache store.

    Step 1: ``sgl_kernel_kunlun.rmsnorm`` (with weight) → kv_normed [B, 512]
    Step 2: ``_apply_rope_xspeedgate`` on rope part [B, 64]
    Step 3: store to paged cache (bf16: ``set_k_and_s_v4``; FP8: torch quant+write)
    """
    if kv.shape[0] == 0:
        return

    head_dim = 512
    rope_dim = 64
    nope_dim = head_dim - rope_dim  # 448

    if kv.shape[-1] != head_dim:
        kv_input = kv[..., -head_dim:].contiguous()
    else:
        kv_input = kv.contiguous()

    B = kv_input.shape[0]

    # --- Step 1: RMSNorm with weight (reuse sgl_kernel_kunlun.rmsnorm) ---
    from sglang_kunlun.kernels.sgl_kernel_kunlun import rmsnorm as _kunlun_rmsnorm

    kv_normed = _kunlun_rmsnorm(kv_input, kv_weight, eps)


    # --- Step 2: RoPE on rope part (reuse _apply_rope_xspeedgate) ---
    kv_nope = kv_normed[:, :nope_dim]   # [B, 448]
    kv_rope = kv_normed[:, nope_dim:]   # [B, 64]

    # flashinfer_rotary_embedding requires 3D query [B, H, rope_dim];
    # unsqueeze to [B, 1, 64] then squeeze back.  Pass key=None; use q_out.
    kv_rope_rot, _ = _apply_rope_xspeedgate(
        kv_rope.unsqueeze(1), None, freqs_cis, positions, inverse=False,
    )
    kv_rope_rot = kv_rope_rot.squeeze(1)  # [B, 64]


    # --- Step 3: store to paged cache ---
    if kvcache.dtype in (torch.bfloat16, torch.float16):
        kv_out = torch.cat([kv_nope, kv_rope_rot], dim=-1).to(kvcache.dtype).contiguous()
        _np = kvcache.shape[0]
        _mx = _np * page_size - 1
        _loc = out_loc.to(torch.int64).clamp(min=0, max=_mx)
        torch.ops.xspeedgate_ops.set_k_and_s_v4(kvcache, _loc, kv_out, page_size)
        return

    raise NotImplementedError(
        f"_fused_k_norm_rope_flashmla_kunlun only supports bf16/fp16 kvcache, "
        f"got {kvcache.dtype}"
    )


# ---------------------------------------------------------------------------
# fused_rope_inplace
# Upstream: sglang.jit_kernel.dsv4.elementwise.fused_rope_inplace
# Applied after attention on the rope-part of output (inverse=True)
# ---------------------------------------------------------------------------

def _fused_rope_inplace_torch(
    q: torch.Tensor,           # [..., rope_dim]
    k: Optional[torch.Tensor], # [..., rope_dim] or None
    freqs_cis: torch.Tensor,   # [max_pos, rope_dim//2] complex64
    positions: torch.Tensor,   # [B] int32/int64
    inverse: bool = False,
) -> None:
    """Apply (or invert) RoPE in-place.

    CUDA-graph-capture safe: avoid the float32<->bf16 round-trip cast and the
    ``cat``/``view_as`` reshape that lower to strided ``copy_`` / ``as_strided``
    ops the XPU graph capturer rejects (copy_kernel.cpp:407 / as_strided assert).
    Compute in x's native dtype with ``stack`` + ``reshape`` (contiguous) and a
    single in-place ``copy_``.
    """
    def _apply(x, freqs, inv):
        B = x.shape[0]
        rope_dim = x.shape[-1]
        x_c = x.view(B, -1, rope_dim // 2, 2)  # [B, H, D/2, 2]
        xr = x_c[..., 0]  # [B, H, D/2]
        xi = x_c[..., 1]
        f_r = freqs.real.to(x.dtype).unsqueeze(1)  # [B, 1, D/2]
        f_i = freqs.imag.to(x.dtype).unsqueeze(1)
        if inv:
            f_i = -f_i
        o_r = xr * f_r - xi * f_i
        o_i = xr * f_i + xi * f_r
        # reshape back to x's ORIGINAL (possibly multi-head 3D) shape, not
        # (B, rope_dim): x may be [B, H, rope_dim] so a fixed (B, rope_dim)
        # drops the head dim.
        out = torch.stack([o_r, o_i], dim=-1).reshape(x.shape)
        x.copy_(out)

    freqs = freqs_cis[positions.long()]  # [B, rope_dim//2] complex64
    _apply(q, freqs, inverse)
    if k is not None:
        _apply(k, freqs, inverse)


_FREQS_REAL_CACHE: dict = {}


def _get_cos_sin_cache(freqs_cis: torch.Tensor) -> torch.Tensor:
    """Convert complex ``freqs_cis`` into a real cache in ``[cos | sin]``
    concatenated format, with caching keyed by data_ptr/shape/dtype/device."""
    key = (
        freqs_cis.data_ptr(),
        tuple(freqs_cis.shape),
        freqs_cis.dtype,
        freqs_cis.device,
    )
    cached = _FREQS_REAL_CACHE.get(key)
    if cached is not None:
        return cached
    real_part = torch.real(freqs_cis)
    imag_part = torch.imag(freqs_cis)
    freqs_real = torch.cat([real_part, imag_part], dim=-1).contiguous()
    _FREQS_REAL_CACHE[key] = freqs_real
    return freqs_real


def _apply_rope_xspeedgate(
    q: torch.Tensor,           # [B, rope_dim] or [B, H, rope_dim]
    k: Optional[torch.Tensor],
    freqs_cis: torch.Tensor,   # [max_pos, rope_dim//2] complex64
    positions: torch.Tensor,   # [B] int32/int64
    inverse: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply GPT-J RoPE via ``xspeedgate_ops.flashinfer_rotary_embedding``.

    Returns ``(q_out, k_out)`` as new tensors (non-in-place).
    Shared by ``_fused_rope_inplace_kunlun`` and ``_fused_k_norm_rope_flashmla_kunlun``.
    """
    freqs_real = _get_cos_sin_cache(freqs_cis)
    rotary_dim = q.shape[-1]
    q_input = q.contiguous() if not q.is_contiguous() else q
    k_input = k.contiguous() if (k is not None and not k.is_contiguous()) else k
    # The Kunlun rotary kernel misbehaves (reads out-of-range positions) when a
    # single launch carries many tokens, which happens on the NSA prefill
    # context-parallel path for long prompts. RoPE is per-token independent, so
    # chunking the launch is numerically identical.
    chunk = int(os.environ.get("KL_ROPE_CHUNK", "256"))
    n_tok = q_input.shape[0]
    if chunk <= 0 or n_tok <= chunk:
        return torch.ops.xspeedgate_ops.flashinfer_rotary_embedding(
            positions=positions,
            rotary_dim=rotary_dim,
            head_size=rotary_dim,
            cos_sin_cache=freqs_real,
            is_neox_style=False,
            query=q_input,
            key=k_input,
            offsets=None,
            inverse=inverse,
        )
    q_parts, k_parts = [], []
    for beg in range(0, n_tok, chunk):
        end = min(beg + chunk, n_tok)
        q_p, k_p = torch.ops.xspeedgate_ops.flashinfer_rotary_embedding(
            positions=positions[beg:end].contiguous(),
            rotary_dim=rotary_dim,
            head_size=rotary_dim,
            cos_sin_cache=freqs_real,
            is_neox_style=False,
            query=q_input[beg:end].contiguous(),
            key=k_input[beg:end].contiguous() if k_input is not None else None,
            offsets=None,
            inverse=inverse,
        )
        q_parts.append(q_p)
        if k_p is not None:
            k_parts.append(k_p)
    q_out = torch.cat(q_parts, dim=0)
    k_out = torch.cat(k_parts, dim=0) if k_parts else None
    return q_out, k_out


def _fused_rope_inplace_kunlun(
    q: torch.Tensor,           # [B, rope_dim] or [B, H, rope_dim]
    k: Optional[torch.Tensor],
    freqs_cis: torch.Tensor,   # [max_pos, rope_dim//2] complex64
    positions: torch.Tensor,   # [B] int32/int64
    inverse: bool = False,
) -> None:
    """Kunlun-native fused GPT-J RoPE via ``xspeedgate_ops.flashinfer_rotary_embedding``.

    Converts complex ``freqs_cis`` into a
    real ``[cos | sin]`` cache (cached), forces contiguous inputs, then copies
    the returned tensors back into ``q``/``k`` to preserve in-place semantics.
    """

    q_out, k_out = _apply_rope_xspeedgate(q, k, freqs_cis, positions, inverse)
    q.copy_(q_out)
    if k is not None:
        k.copy_(k_out)


# ---------------------------------------------------------------------------
# fused_norm_rope_inplace
# Upstream: sglang.jit_kernel.dsv4.compress_old.fused_norm_rope_inplace
# Used in _compute_kv_bf16 (DSA CP path)
# ---------------------------------------------------------------------------

def _fused_norm_rope_inplace_torch(
    kv: torch.Tensor,           # [B, head_dim] bfloat16
    weight: torch.Tensor,       # [head_dim]
    eps: float,
    freq_cis: torch.Tensor,     # [max_pos, rope_dim//2] complex64
    positions: torch.Tensor,    # [B] int32/int64
) -> None:
    """In-place rmsnorm WITH weight + RoPE."""
    head_dim = kv.shape[-1]
    rope_dim = freq_cis.shape[-1] * 2
    nope_dim = head_dim - rope_dim

    orig_dtype = kv.dtype
    kv_f = kv.float()
    w_f = weight.float()

    rms = kv_f.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    kv_f = kv_f * rms * w_f.unsqueeze(0)

    freqs = freq_cis[positions.long()]  # [B, rope_dim//2] complex
    kv_nope = kv_f[:, :nope_dim]
    kv_rope = kv_f[:, nope_dim:].view(kv_f.shape[0], -1, 2)  # [B, rope_dim/2, 2]
    f_r = freqs.real
    f_i = freqs.imag
    xr = kv_rope[:, :, 0]
    xi = kv_rope[:, :, 1]
    kv_rope_rot = torch.stack([xr * f_r - xi * f_i, xr * f_i + xi * f_r], dim=-1).view(kv_f.shape[0], rope_dim)
    kv.copy_(torch.cat([kv_nope, kv_rope_rot], dim=-1).to(orig_dtype))


def _fused_norm_rope_inplace_kunlun(
    kv: torch.Tensor,           # [B, head_dim] bf16/fp16/fp32
    weight: torch.Tensor,       # [head_dim]
    eps: float,
    freq_cis: torch.Tensor,     # [max_pos, rope_dim//2] complex64
    positions: torch.Tensor,    # [B] int32/int64
) -> None:
    """Kunlun-native fused RMSNorm + GPT-J RoPE via ``dpsk_v4_norm_rope_gptj``.

    Routes to ``kunlun_ops.dpsk_v4_norm_rope_gptj`` in DefaultForward mode
    (mode=2), which fuses RMSNorm + RoPE on the trailing ``rope_dim`` slice.
    """

    kunlun_ops.dpsk_v4_norm_rope_gptj(
        kv,
        weight,
        positions.contiguous(),
        freq_cis,
        2,        # mode = DefaultForward
        0,        # compress_ratio (unused in DefaultForward)
        eps,
    )



# ---------------------------------------------------------------------------
# fused_q_indexer_rope_hadamard_quant
# Upstream: sglang.jit_kernel.dsv4.elementwise.fused_q_indexer_rope_hadamard_quant
# CUDA: FusedQIndexerRopeHadamardQuantKernel
# NO rmsnorm; apply RoPE on last 64 dims, 128-pt Hadamard, FP8 quant
# ---------------------------------------------------------------------------

def _hadamard_128(x: torch.Tensor) -> torch.Tensor:
    """128-point normalized Hadamard transform.

    Fast Walsh-Hadamard in-place via butterfly stages.
    x: [..., 128]
    Returns same shape, normalized by 1/sqrt(128).
    """
    n = x.shape[-1]
    assert n == 128
    h = x.clone()
    step = 1
    while step < n:
        for i in range(0, n, step * 2):
            # a/b MUST be snapshotted (.clone()): they are views into h, and the
            # first assignment overwrites h[i:i+step] (== a's storage) before the
            # second line reads a. Without clone the second line computes
            # (a+b)-b == a instead of a-b — a silent in-place aliasing bug that
            # scrambles the Hadamard output (verified: indexer q_hada cos vs the
            # reference 0.39 -> 0.99997, norm no longer collapses; fixes the
            # ratio=4 DSA indexer numerical divergence).
            a = h[..., i:i + step].clone()
            b = h[..., i + step:i + 2 * step].clone()
            h[..., i:i + step] = a + b
            h[..., i + step:i + 2 * step] = a - b
        step *= 2
    return h / math.sqrt(n)


def _fused_q_indexer_rope_hadamard_quant_torch(
    q_input: torch.Tensor,    # [B, num_heads, 128]
    weight: torch.Tensor,     # [B, num_heads]
    weight_scale: float,
    freqs_cis: torch.Tensor,  # [max_pos, 32] complex64 (rope_dim=64)
    positions: torch.Tensor,  # [B] int32/int64
) -> Tuple[torch.Tensor, torch.Tensor]:
    """RoPE on last 64 dims, 128-pt Hadamard, INT8 quant (pure-torch reference).

    Returns:
      q_int8: [B, num_heads, 128] int8
      weights_out: [B, num_heads, 1] float32  (= weight * weight_scale * q_scale)
    """
    head_dim = 128
    rope_dim = 64
    nope_dim = head_dim - rope_dim  # 64

    B, H, D = q_input.shape
    assert D == head_dim

    q_f = q_input.float()   # [B, H, 128]
    w_f = weight.float()    # [B, H]

    freqs = freqs_cis[positions.long()]  # [B, 32] complex
    # Apply RoPE on last rope_dim=64 elements only
    q_nope = q_f[:, :, :nope_dim]   # [B, H, 64]
    q_rope = q_f[:, :, nope_dim:]   # [B, H, 64]
    q_rope_c = q_rope.view(B, H, 32, 2)  # [B, H, 32, 2]
    f_r = freqs.unsqueeze(1).real   # [B, 1, 32]
    f_i = freqs.unsqueeze(1).imag
    xr = q_rope_c[:, :, :, 0]
    xi = q_rope_c[:, :, :, 1]
    q_rope_rot = torch.stack([xr * f_r - xi * f_i, xr * f_i + xi * f_r], dim=-1).view(B, H, rope_dim)

    q_after_rope = torch.cat([q_nope, q_rope_rot], dim=-1)  # [B, H, 128]

    # 128-point Hadamard (per head independently, but vectorized over B and H)
    q_hada = _hadamard_128(q_after_rope)  # [B, H, 128]

    # INT8 quant via the shared kunlun act_quant hook.
    q_hada_2d = q_hada.reshape(B * H, 128).contiguous()
    q_int8_2d, q_max_2d = act_quant_kunlun(q_hada_2d, block_size=128)
    q_int8 = q_int8_2d.reshape(B, H, 128)
    q_scale = q_max_2d.reshape(B, H, 1) / 127.0

    # weights_out = weight * weight_scale * q_scale  (q_scale shape: [B, H, 1])
    weights_out = (w_f * weight_scale).unsqueeze(-1) * q_scale  # [B, H, 1]

    return q_int8, weights_out


def _fused_q_indexer_rope_hadamard_quant_kunlun(
    q_input: torch.Tensor,    # [B, num_heads, 128]
    weight: torch.Tensor,     # [B, num_heads]
    weight_scale: float,
    freqs_cis: torch.Tensor,  # [max_pos, 32] complex64 (rope_dim=64)
    positions: torch.Tensor,  # [B] int32/int64
) -> Tuple[torch.Tensor, torch.Tensor]:
    """RoPE on last 64 dims, 128-pt Hadamard, INT8 quant (Kunlun-native).

    Step 1: RoPE via ``_apply_rope_xspeedgate``
    Step 2: 128-pt Hadamard via ``xspeedgate_ops.hadamard_transform``
    Step 3: INT8 quant via ``act_quant_kunlun`` → ``kunlun_ops.quant2d``

    All steps run in bf16 (q_input's native dtype); float32 is only used for
    the final weight fusion arithmetic.

    Returns:
      q_int8: [B, num_heads, 128] int8
      weights_out: [B, num_heads, 1] float32  (= weight * weight_scale * q_scale)
    """
    head_dim = 128
    rope_dim = 64
    nope_dim = head_dim - rope_dim  # 64

    B, H, D = q_input.shape
    assert D == head_dim

    q = q_input.contiguous()  # [B, H, 128] bf16
    w_f = weight.float()     # [B, H] float32

    # --- Step 1: RoPE on last 64 dims via _apply_rope_xspeedgate ---
    q_nope = q[:, :, :nope_dim]   # [B, H, 64] bf16
    q_rope = q[:, :, nope_dim:]   # [B, H, 64] bf16

    q_rope_rot, _ = _apply_rope_xspeedgate(
        q_rope, None, freqs_cis, positions, inverse=False,
    )


    q_after_rope = torch.cat([q_nope, q_rope_rot], dim=-1)  # [B, H, 128] bf16

    # --- Step 2: 128-pt Hadamard via xspeedgate_ops.hadamard_transform ---
    q_hada = torch.ops.xspeedgate_ops.hadamard_transform(
        q_after_rope.contiguous(), head_dim ** -0.5,  # scale = 1/sqrt(128)
    )


    # --- Step 3: INT8 quant via act_quant_kunlun (kunlun_ops.quant2d) ---
    q_hada_2d = q_hada.reshape(B * H, head_dim).contiguous()
    q_int8_2d, q_max_2d = act_quant_kunlun(q_hada_2d, block_size=head_dim)
    q_int8 = q_int8_2d.reshape(B, H, head_dim)
    q_scale = q_max_2d.reshape(B, H, 1) # / 127.0

    # weights_out = weight * weight_scale * q_scale  (float32)
    # weights_out = (w_f * weight_scale).unsqueeze(-1) * q_scale  # [B, H, 1]
    weights_out = fused_scale_kunlun(
            weight, weight_scale, q_scale
        )

    return q_int8, weights_out


def fused_scale_kunlun(
    weight: torch.Tensor,
    out_scale: float,
    q_scale: torch.Tensor,
) -> torch.Tensor:
    """fused_scale_kunlun
    """
    if len(weight.shape) > 2:
        weight = weight.squeeze(-1)
    if len(q_scale.shape) > 2:
        q_scale = q_scale.squeeze(-1)
    out = torch.ops.xspeedgate_ops.fused_scale(
        weight=weight,
        out_scale=out_scale,
        q_scale=q_scale
    )
    return out


# ---------------------------------------------------------------------------
# Compress plan generation (Python-side, no tvm_ffi)
# Upstream: CompressorDecodePlan.generate / CompressorPrefillPlan.generate
# These are static methods on NamedTuple classes; we need to replace them.
# ---------------------------------------------------------------------------

def _make_decode_plan_torch(
    compress_ratio: int,
    req_pool_indices: torch.Tensor,   # [bs] int64
    req_to_token: torch.Tensor,       # [num_reqs, max_seq] int32
    full_to_swa: torch.Tensor,        # [num_full_slots] int64
    seq_lens: torch.Tensor,           # [bs] int64
    swa_page_size: int,
    ring_size: int,
) -> torch.Tensor:
    """Vectorized, CUDA-graph-capturable reimplementation of plan_compress_decode.

    # [CG-VECTORIZED decode plan]
    Returns plan_d: [bs, 16] uint8 (DecodePlan: uint32 seq_len, int32 write_loc,
    int32 read_page_0, int32 read_page_1). Device-only ops (no .item()/python loop)
    so the plan is recorded in the cuda graph and recomputed from the live seq_lens
    buffer at replay; index clamping makes the capture-time fill sentinel harmless.
    Numerically identical to the original per-row loop for real inputs.
    """
    bs = int(seq_lens.shape[0])
    device = seq_lens.device
    cr = int(compress_ratio)
    sps = int(swa_page_size)
    rs = int(ring_size)
    max_col = int(req_to_token.shape[1])
    n_swa = int(full_to_swa.shape[0])

    plan_d = torch.zeros(bs, 16, dtype=torch.uint8, device=device)
    pi = plan_d.view(torch.int32)  # [bs, 4]

    seq = seq_lens.to(torch.int64)
    write_pos = (seq // cr) * cr                      # [bs]
    valid = write_pos > 0                             # [bs] bool
    idx = (write_pos - 1).clamp_(0, max_col - 1)      # [bs]
    rid = req_pool_indices.to(torch.int64)
    token_loc_abs = req_to_token[rid, idx].to(torch.int64).clamp_(0, n_swa - 1)
    swa_loc = full_to_swa[token_loc_abs].to(torch.int64)
    state_loc = ((swa_loc // sps) * rs + (swa_loc % rs)) // cr   # [bs]

    seq32 = seq.to(torch.int32)
    state32 = state_loc.to(torch.int32)
    neg = torch.full((bs,), -1, dtype=torch.int32, device=device)
    pi[:, 0] = seq32
    pi[:, 1] = torch.where(valid, state32, neg)
    pi[:, 2] = torch.where(valid, state32, neg)
    pi[:, 3] = torch.zeros(bs, dtype=torch.int32, device=device)
    return plan_d


def _make_prefill_plan_torch(
    compress_ratio: int,
    req_pool_indices: torch.Tensor,   # [bs] int64
    seq_lens: torch.Tensor,           # [bs] int64
    extend_lens: torch.Tensor,        # [bs] int64
    req_to_token: torch.Tensor,       # [num_reqs, max_seq] int32
    full_to_swa: torch.Tensor,        # [num_full_slots] int64
    swa_page_size: int,
    ring_size: int,
    num_q_tokens: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-Python reimplementation of plan_compress_prefill.

    Returns (plan_c, plan_w) where:
      plan_c: [num_c, 16] uint8  (CompressPlan layout)
      plan_w: [num_w, 8] uint8   (WritePlan layout)

    CompressPlan (16 bytes):
      uint32  seq_len
      uint16  ragged_id
      uint16  buffer_len  (not used here, set 0)
      int32   read_page_0
      int32   read_page_1  (not used, set 0 or -1)

    WritePlan (8 bytes):
      uint32  ragged_id  (packed: batch_id<<16 | ragged_id, but we set just ragged_id)
      int32   write_loc
    """
    device = seq_lens.device
    cr = compress_ratio
    bs = int(seq_lens.shape[0])

    compress_entries = []  # list of (seq_len, ragged_id, state_loc)
    write_entries = []     # list of (ragged_id, state_loc)

    ragged_offset = 0  # running offset across all tokens in all requests
    for b in range(bs):
        seq_len = int(seq_lens[b].item())
        extend_len = int(extend_lens[b].item())
        prefix_len = seq_len - extend_len
        rid = int(req_pool_indices[b].item())
        # See _make_prefill_plan_c4_torch: the state pool is a paged ring, so only
        # the tail tokens that later steps still read are written (no overlap for
        # this layout, hence first_w_pos == last compress position).
        first_w_pos = (seq_len // cr) * cr

        for j in range(extend_len):
            tok_pos = prefix_len + j  # position within the full sequence
            ragged_id = ragged_offset + j

            # Compress entry: only at boundary positions
            pos_in_seq = tok_pos + 1  # 1-indexed position after this token
            if pos_in_seq % cr == 0 and pos_in_seq > 0:
                # This token is at the last position of a compress group
                token_loc_abs = int(req_to_token[rid, tok_pos].item())
                swa_loc = int(full_to_swa[token_loc_abs].item())
                swa_page = swa_loc // swa_page_size
                state_loc = (swa_page * ring_size + (swa_loc % ring_size)) // cr
                compress_entries.append((pos_in_seq, ragged_id, state_loc))
                if tok_pos >= first_w_pos:
                    write_entries.append((ragged_id, state_loc))

        ragged_offset += extend_len

    num_c = len(compress_entries)
    num_w = len(write_entries)
    plan_c = torch.zeros(max(num_c, 1), 16, dtype=torch.uint8, device=device)
    plan_w = torch.zeros(max(num_w, 1), 8, dtype=torch.uint8, device=device)

    if num_c > 0:
        pc_i32 = plan_c.view(torch.int32)  # [num_c, 4]
        for i, (sl, rid, sloc) in enumerate(compress_entries):
            pc_i32[i, 0] = sl     # seq_len
            pc_i32[i, 1] = rid    # ragged_id (low 16) + buffer_len (high 16) = 0
            pc_i32[i, 2] = sloc   # read_page_0
            pc_i32[i, 3] = 0

    if num_w > 0:
        pw_i32 = plan_w.view(torch.int32)  # [num_w, 2]
        for i, (rid, sloc) in enumerate(write_entries):
            pw_i32[i, 0] = rid    # ragged_id
            pw_i32[i, 1] = sloc   # write_loc

    # Trim to actual sizes
    plan_c = plan_c[:num_c]
    plan_w = plan_w[:num_w]
    return plan_c, plan_w


# ---------------------------------------------------------------------------
# compress_forward: pure PyTorch softmax-pool
# Upstream: sglang.jit_kernel.dsv4.compress.compress_forward
# ---------------------------------------------------------------------------

def _compress_forward_c128_torch(
    kv_score_buffer: torch.Tensor,   # [num_pages, 128, head_dim*2]
    kv_score_input: torch.Tensor,    # [num_q/bs, head_dim*2]
    ape: torch.Tensor,               # [128, head_dim]
    plan,                            # CompressorDecodePlan / CompressorPrefillPlan
    head_dim: int,
) -> torch.Tensor:
    """Plugin-owned, CUDA-graph-capturable c128 compress_forward.

    # [CG-CAPTURE-SAFE c128 compress write]
    Self-contained replacement for upstream
    ``compressor_v2._compress_forward_c128_fallback`` so NO sglang code is modified —
    the graph-safe fix lives entirely in the plugin. Logic is identical to upstream
    (write kv_score_input into the state pool, then softmax-pool compress), except the
    DECODE state-write uses a STATIC-shape scatter (clamp + gather + torch.where +
    scatter) instead of boolean-mask ``buf[wl[valid]] = ksi[valid]`` + ``.any()``,
    which call ``nonzero()`` / ``.item()`` (data-dependent, illegal in graph capture ->
    spurious multi-TiB OOM). Numerically identical for real decode (write_locs in range).
    """
    num_total_slots = kv_score_buffer.shape[0] * kv_score_buffer.shape[1]
    num_pages = kv_score_buffer.shape[0]
    last_dim = kv_score_buffer.shape[-1]

    # Step 1: WRITE kv_score_input to state buffer
    if num_total_slots > 0:
        buf_flat = kv_score_buffer.view(-1, last_dim)
        if plan.is_decode:
            plan_raw = plan[1].view(torch.int32)  # [bs, 4]
            write_locs = plan_raw[:, 1].long()
            P = int(write_locs.shape[0])
            safe_wl = write_locs.clamp(0, num_total_slots - 1)
            cur = buf_flat[safe_wl]
            buf_flat[safe_wl] = torch.where(
                (write_locs >= 0).unsqueeze(1), kv_score_input[:P], cur
            )
        else:
            # Prefill runs eagerly (prefill cuda graph disabled) -> boolean mask is fine.
            plan_w = plan[2]  # [num_w, 8] uint8 = WritePlan
            if plan_w.shape[0] > 0:
                plan_w_raw = plan_w.view(torch.int32)  # [num_w, 2]
                ragged_ids = plan_w_raw[:, 0].long() & 0xFFFF
                write_locs = plan_w_raw[:, 1].long()
                valid_write = (write_locs >= 0) & (write_locs < num_total_slots)
                ragged_ids_safe = ragged_ids.clamp(min=0, max=kv_score_input.shape[0] - 1)
                if valid_write.any():
                    buf_flat[write_locs[valid_write]] = kv_score_input[
                        ragged_ids_safe[valid_write]
                    ]

    # Step 2: COMPRESS (read from buffer page and softmax-pool) -- unchanged, graph-safe.
    plan_c = plan[1]
    num_tokens = plan_c.shape[0]
    if num_pages == 0 or num_tokens == 0:
        return kv_score_input.new_zeros(num_tokens, head_dim)

    plan_c_raw = plan_c.view(torch.int32)  # [N, 4]
    read_page_0 = plan_c_raw[:, 2].long()
    valid_read = (read_page_0 >= 0) & (read_page_0 < num_pages)
    read_page_0_safe = torch.where(valid_read, read_page_0, torch.zeros_like(read_page_0))

    group_missing = None
    if not plan.is_decode:
        # The state pool is a paged ring, so a long prefill overwrites the slots
        # that earlier compress groups still need before step 2 reads them: the
        # compressed KV then depends on the ring offset and the output varies from
        # run to run. Every member of a compress group is a row of this call's
        # kv_score_input, so gather the group by ragged id instead of via the ring.
        cr128 = kv_score_buffer.shape[1]
        num_q_rows = kv_score_input.shape[0]
        _dev = kv_score_input.device
        rid_c = (plan_c_raw[:, 1].to(torch.int64) & 0xFFFF).to(_dev)
        g_idx = torch.arange(cr128, device=_dev)
        rows = rid_c.unsqueeze(1) - (cr128 - 1) + g_idx.unsqueeze(0)
        group_missing = (rows < 0) | (rows >= num_q_rows)
        gathered = kv_score_input.float()[
            rows.clamp(0, max(num_q_rows - 1, 0)).reshape(-1)
        ].view(-1, cr128, kv_score_input.shape[-1])
    else:
        gathered = kv_score_buffer[read_page_0_safe].float()
    kv = gathered[:, :, :head_dim].float()
    score = gathered[:, :, head_dim:].float() + ape.float().unsqueeze(0)
    if group_missing is not None:
        score = score.masked_fill(
            group_missing.unsqueeze(-1), torch.finfo(score.dtype).min
        )
    weights = score.softmax(dim=1)
    out = (weights * kv).sum(dim=1)

    if plan.is_decode:
        seq_lens = plan_c_raw[:, 0].to(torch.int32)
        is_boundary = (seq_lens % 128 == 0).unsqueeze(-1)  # [N, 1]
        out = torch.where(is_boundary, out, torch.zeros_like(out))

    return out.to(kv_score_input.dtype)


def _compress_forward_torch(
    kv_score_buffer: torch.Tensor,   # [num_pages, cr, head_dim*2] or [num_pages, cr, head_dim*4] for c4
    kv_score_input: torch.Tensor,    # [bs/num_q_tokens, head_dim*2] or head_dim*4
    ape: torch.Tensor,               # [cr, head_dim] bias for score
    plan: object,                    # CompressorDecodePlan or CompressorPrefillPlan
    *,
    head_dim: int,
    compress_ratio: int,
    out: Optional[torch.Tensor] = None,
    is_online: bool = False,
) -> torch.Tensor:
    """Softmax-pool compress_forward with plan-guided write+read from buffer."""
    # c128 path uses the plugin-owned, CUDA-graph-capturable implementation
    # (_compress_forward_c128_torch) so no sglang code is modified.

    # For c4: we have kv_score_buffer [num_indices, 8, head_dim*4] (overlap)
    # For c128: kv_score_buffer [num_indices, 128, head_dim*2]

    if is_online:
        # Online path not supported for kunlun (rare), fall back to zeros
        num_tokens = plan[1].shape[0]
        if out is None:
            out = kv_score_input.new_zeros(num_tokens, head_dim)
        return out

    if int(compress_ratio) == 4:
        return _compress_forward_c4_torch(
            kv_score_buffer,
            kv_score_input,
            ape,
            plan,
            head_dim=head_dim,
        )

    return _compress_forward_c128_torch(
        kv_score_buffer=kv_score_buffer,
        kv_score_input=kv_score_input,
        ape=ape,
        plan=plan,
        head_dim=head_dim,
    )


# ---------------------------------------------------------------------------
# compress_norm_rope_store: norm + rope + write to compress kvcache
# Upstream: sglang.jit_kernel.dsv4.compress.compress_norm_rope_store
# Used by compressor_v2._forward_compress_all_in_one Step 2
# ---------------------------------------------------------------------------


def _store_compress_kv_int8(kvcache, out_locs, kv_out, page_size=None):
    """Write compressed K into the paged compress cache.

    ``xspeedgate_ops.set_mla_kv_buffer`` does not exist in every image and the
    previous fallback silently dropped the write, so the indexer/compress caches
    stayed all-zero: the indexer then produced zero scores and the 512-topk kept
    the *oldest* 512 compressed states, which silently truncated the context of
    any prompt longer than ``topk * compress_ratio`` tokens. Do the scatter in
    torch instead. Two layouts are supported, both discovered from the buffer:

    * mixed int8: per page ``block * head_dim`` int8 keys then ``block`` float32
      per-token scales (what the c4a logits ops read back), written with
      ``kunlun_ops.set_k_and_s_triton`` when available,
    * plain bf16/fp16: per page ``block * head_dim`` elements, no scales.
    """
    if kv_out.numel() == 0 or kvcache.numel() == 0:
        return
    head_dim = kv_out.shape[-1]
    num_pages = kvcache.shape[0]
    page_elems = kvcache.numel() // num_pages
    loc = out_locs.to(torch.int64)

    if kvcache.dtype in (torch.bfloat16, torch.float16, torch.float32):
        block = page_elems // head_dim
        if block <= 0 or page_elems != block * head_dim:
            raise AssertionError(
                f"unexpected compress kv layout: page_elems={page_elems} head_dim={head_dim}"
            )
        flat = kvcache.reshape(-1)
        loc = loc.clamp(min=0, max=num_pages * block - 1)
        idx = (loc * head_dim).unsqueeze(1) + torch.arange(
            head_dim, device=flat.device, dtype=torch.int64
        ).unsqueeze(0)
        flat[idx.reshape(-1)] = kv_out.reshape(-1).to(flat.dtype)
        return

    # byte-addressed page buffer
    page_bytes = page_elems * kvcache.element_size()
    block = page_bytes // (head_dim + 4)
    if block <= 0 or page_bytes != block * (head_dim + 4):
        block_alt = page_bytes // head_dim
        if block_alt > 0 and page_bytes == block_alt * head_dim:
            block, with_scale = block_alt, False
        else:
            raise AssertionError(
                f"unexpected compress kv page stride: page_bytes={page_bytes} head_dim={head_dim}"
            )
    else:
        with_scale = True

    x = kv_out.detach().float()
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q8 = torch.round(x / scale).clamp(-127.0, 127.0).to(torch.int8)
    loc = loc.clamp(min=0, max=num_pages * block - 1)

    if with_scale:
        # ``kunlun_ops.set_k_and_s_triton`` writes exactly this layout (per page
        # ``page_size x k_dim`` int8 keys followed by ``page_size`` fp32 scales).
        native_store = getattr(kunlun_ops, "set_k_and_s_triton", None)
        if native_store is not None:
            native_store(
                kvcache,
                loc.to(torch.int32),
                q8,
                scale.reshape(-1).contiguous(),
                block,
            )
            return

    flat_i8 = kvcache.reshape(-1).view(torch.int8)
    page = loc // block
    off = loc % block
    k_idx = (page * page_bytes + off * head_dim).unsqueeze(1) + torch.arange(
        head_dim, device=flat_i8.device, dtype=torch.int64
    ).unsqueeze(0)
    flat_i8[k_idx.reshape(-1)] = q8.reshape(-1)

    if with_scale:
        flat_f32 = kvcache.reshape(-1).view(torch.float32)
        s_idx = page * (page_bytes // 4) + (block * head_dim) // 4 + off
        flat_f32[s_idx] = scale.reshape(-1)


def _compress_norm_rope_store_torch(
    kv: torch.Tensor,              # [num_tokens, head_dim]
    plan: object,                  # CompressorDecodePlan or CompressorPrefillPlan
    *,
    norm_weight: torch.Tensor,
    norm_eps: float,
    freq_cis: torch.Tensor,        # [max_pos, rope_dim//2] complex64
    out_loc: torch.Tensor,         # [num_c4/c128_out_tokens] int64
    kvcache: torch.Tensor,         # paged kv cache (uint8 view)
    page_size: int,
    use_fp4: bool = False,
    bf16_store: bool = False,
) -> None:
    """Apply rmsnorm + RoPE then scatter to paged cache.

    For the compress path, we use the HIP-style fallback since that's tested
    pure-torch code. This calls into the existing quant_to_nope_fp8_rope_bf16_pack_triton
    or the non-fused set_extra_key_buffer path.
    """
    if kv.shape[0] == 0:
        return

    head_dim = kv.shape[-1]
    rope_dim = min(64, head_dim)  # standard for DSV4
    nope_dim = head_dim - rope_dim

    orig_dtype = kv.dtype
    kv_f = kv.float()
    w_f = norm_weight.float()

    # rmsnorm with weight
    rms = kv_f.pow(2).mean(dim=-1, keepdim=True).add(norm_eps).rsqrt()
    kv_f = kv_f * rms * w_f.unsqueeze(0)

    # Extract positions from plan
    plan_tensor = plan[1]  # plan_d or plan_c
    seq_lens_raw = plan_tensor[:, :4].contiguous().view(torch.int32).squeeze(-1)
    positions = (seq_lens_raw.to(torch.int32) - int(plan.compress_ratio)).clamp(min=0)
    positions_safe = positions.long()

    freqs = freq_cis[positions_safe]  # [N, rope_dim//2] complex

    kv_nope = kv_f[:, :nope_dim]
    kv_rope = kv_f[:, nope_dim:].view(kv_f.shape[0], -1, 2)
    f_r = freqs.real
    f_i = freqs.imag
    xr = kv_rope[:, :, 0]
    xi = kv_rope[:, :, 1]
    kv_rope_rot = torch.stack([xr * f_r - xi * f_i, xr * f_i + xi * f_r], dim=-1).view(kv_f.shape[0], rope_dim)
    kv_out = torch.cat([kv_nope, kv_rope_rot], dim=-1).to(orig_dtype)  # [N, head_dim]

    # Now store via the existing set_extra_key_buffer which calls the HIP Triton path
    # We need to get out_loc indices for plan entries
    if plan.is_decode:
        out_locs = out_loc
    else:
        # Prefill: extract ragged_ids from plan_c and remap out_loc
        plan_c_raw = plan[1].view(torch.int32)  # [num_c, 4]
        ragged_ids = plan_c_raw[:, 1].long() & 0xFFFF
        out_locs = out_loc[ragged_ids.clamp(min=0, max=out_loc.shape[0] - 1)]

    if kv_out.shape[0] == 0:
        return

    # Use the HIP-style quant+pack path if available, otherwise raw copy
    try:
        from sglang.srt.layers.attention.dsv4.quant_k_cache import (
            quant_to_nope_fp8_rope_bf16_pack_triton,
        )
        pack = quant_to_nope_fp8_rope_bf16_pack_triton(kv_out.bfloat16())
    except Exception:
        # Fallback: just use bfloat16 representation
        pack = kv_out.bfloat16()

    _store_compress_kv_int8(kvcache, out_locs, kv_out, page_size=page_size)


def _compress_norm_rope_store_kunlun(
    kv: torch.Tensor,              # [num_tokens, head_dim]
    plan: object,                  # CompressorDecodePlan or CompressorPrefillPlan
    *,
    norm_weight: torch.Tensor,
    norm_eps: float,
    freq_cis: torch.Tensor,        # [max_pos, rope_dim//2] complex64
    out_loc: torch.Tensor,         # [num_c4/c128_out_tokens] int64
    kvcache: torch.Tensor,         # paged kv cache (uint8 view)
    page_size: int,
    use_fp4: bool = False,
    bf16_store: bool = False,
) -> None:
    """Kunlun-native fused rmsnorm + RoPE + store to compress kvcache.

    Step 1: ``sgl_kernel_kunlun.rmsnorm`` (with weight)
    Step 2: ``_apply_rope_xspeedgate`` on rope part
    Step 3: store via ``xspeedgate_ops.set_mla_kv_buffer`` (same as torch version)
    """
    if kv.shape[0] == 0:
        return

    head_dim = kv.shape[-1]
    rope_dim = 64
    nope_dim = head_dim - rope_dim

    # --- Step 1: RMSNorm with weight (reuse sgl_kernel_kunlun.rmsnorm) ---
    from sglang_kunlun.kernels.sgl_kernel_kunlun import rmsnorm as _kunlun_rmsnorm

    # rmsnorm requires bf16; keep a reference to original dtype for store
    kv_bf16 = kv.to(torch.bfloat16) if kv.dtype != torch.bfloat16 else kv
    weight_bf16 = norm_weight.to(torch.bfloat16) if norm_weight.dtype != torch.bfloat16 else norm_weight
    kv_normed = _kunlun_rmsnorm(kv_bf16, weight_bf16, norm_eps)

    # --- Step 2: RoPE on rope part (reuse _apply_rope_xspeedgate) ---
    # Extract positions from plan (same logic as torch version)
    plan_tensor = plan[1]
    seq_lens_raw = plan_tensor[:, :4].contiguous().view(torch.int32).squeeze(-1)
    positions = (seq_lens_raw.to(torch.int32) - int(plan.compress_ratio)).clamp(min=0)
    positions = positions.to(kv.device)

    kv_nope = kv_normed[:, :nope_dim]   # [N, nope_dim]
    kv_rope = kv_normed[:, nope_dim:]   # [N, 64]

    # flashinfer_rotary_embedding requires 3D; unsqueeze [N, 64] → [N, 1, 64]
    kv_rope_rot, _ = _apply_rope_xspeedgate(
        kv_rope.unsqueeze(1), None, freq_cis, positions, inverse=False,
    )
    kv_rope_rot = kv_rope_rot.squeeze(1)  # [N, 64]

    kv_out = torch.cat([kv_nope, kv_rope_rot], dim=-1)  # [N, head_dim]

    # --- Step 3: Store to paged cache (same as torch version) ---
    if plan.is_decode:
        out_locs = out_loc
    else:
        plan_c_raw = plan[1].contiguous().view(torch.int32)
        ragged_ids = plan_c_raw[:, 1].long() & 0xFFFF
        out_locs = out_loc[ragged_ids.clamp(min=0, max=out_loc.shape[0] - 1)]

    if kv_out.shape[0] == 0:
        return

    try:
        from sglang.srt.layers.attention.dsv4.quant_k_cache import (
            quant_to_nope_fp8_rope_bf16_pack_triton,
        )
        pack = quant_to_nope_fp8_rope_bf16_pack_triton(kv_out.bfloat16())
    except Exception:
        pack = kv_out.bfloat16()

    _store_compress_kv_int8(kvcache, out_locs, kv_out, page_size=page_size)


def _decode_plan_generate_torch(
    compress_ratio,
    req_pool_indices,
    req_to_token,
    full_to_state,
    seq_lens,
    swa_page_size,
    ring_size,
):
    from sglang.jit_kernel.dsv4.compress import CompressorDecodePlan

    _mk_dec = (
        _make_decode_plan_c4_torch
        if int(compress_ratio) == 4
        else _make_decode_plan_torch
    )
    plan_d = _mk_dec(
        int(compress_ratio),
        req_pool_indices,
        req_to_token,
        full_to_state,
        seq_lens,
        int(swa_page_size),
        int(ring_size),
    )
    return CompressorDecodePlan(int(compress_ratio), plan_d)


def _prefill_plan_generate_torch(
    compress_ratio,
    req_pool_indices,
    seq_lens,
    extend_lens,
    req_to_token,
    full_to_state,
    swa_page_size,
    ring_size,
    num_q_tokens,
    use_cuda_graph=False,
):
    from sglang.jit_kernel.dsv4.compress import CompressorPrefillPlan

    _mk_pre = (
        _make_prefill_plan_c4_torch
        if int(compress_ratio) == 4
        else _make_prefill_plan_torch
    )
    plan_c, plan_w = _mk_pre(
        int(compress_ratio),
        req_pool_indices,
        seq_lens,
        extend_lens,
        req_to_token,
        full_to_state,
        int(swa_page_size),
        int(ring_size),
        int(num_q_tokens),
    )
    return CompressorPrefillPlan(int(compress_ratio), plan_c, plan_w, None)


def patch_compress_plan_classes():
    import logging
    from sglang.jit_kernel.dsv4.compress import (
        CompressorDecodePlan,
        CompressorPrefillPlan,
    )

    CompressorDecodePlan.generate = staticmethod(_decode_plan_generate_torch)
    CompressorPrefillPlan.generate = staticmethod(_prefill_plan_generate_torch)
    logging.getLogger(__name__).info(
        "sglang-kunlun: patched CompressorDecodePlan/PrefillPlan.generate -> pure torch"
    )


# ---------------------------------------------------------------------------
# hc_split_sinkhorn  (mhc.py tilelang kernel replacement)
# Upstream: sglang.srt.layers.mhc.hc_split_sinkhorn -> hc_split_sinkhorn_kernel
# Produces per-token (pre, post, comb) gate tensors; comb is Sinkhorn-normalized.
# ---------------------------------------------------------------------------

def _hc_split_sinkhorn_torch(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
):
    b, s, _ = mixes.size()
    hc = int(hc_mult)
    # Kunlun fused MHC split-Sinkhorn: same pre/post/comb definition and
    # Sinkhorn iteration count as the torch reference below, but the 20-iteration
    # row/col normalization loop runs in a single fused kernel. Falls back to the
    # torch implementation if the fused op is unavailable.
    try:
        import kunlun_ops
        _m = mixes.reshape(-1, (2 + hc) * hc).contiguous()
        _nr = _m.shape[0]
        _pre = torch.empty((_nr, hc), dtype=torch.float32, device=mixes.device)
        _post = torch.empty((_nr, hc), dtype=torch.float32, device=mixes.device)
        _comb = torch.empty((_nr, hc * hc), dtype=torch.float32, device=mixes.device)
        kunlun_ops.mhc_split_sinkhorn(
            _m, hc_scale.float().contiguous(), hc_base.float().contiguous(),
            _pre, _post, _comb, hc, int(sinkhorn_iters), float(eps))
        return (_pre.reshape(b, s, hc), _post.reshape(b, s, hc),
                _comb.reshape(b, s, hc, hc))
    except Exception:
        pass
    m = mixes.reshape(-1, (2 + hc) * hc).float()
    scale = hc_scale.float()
    base = hc_base.float()
    n = m.shape[0]

    pre = torch.sigmoid(m[:, :hc] * scale[0] + base[:hc]) + eps
    post = 2.0 * torch.sigmoid(m[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = (m[:, 2 * hc:] * scale[2] + base[2 * hc:]).reshape(n, hc, hc)

    # row softmax over k (dim=2)
    row_max = comb.amax(dim=2, keepdim=True)
    comb = torch.exp(comb - row_max)
    row_sum = comb.sum(dim=2, keepdim=True)
    comb = comb / row_sum + eps

    # initial column normalization over j (dim=1)
    col_sum = comb.sum(dim=1, keepdim=True)
    comb = comb / (col_sum + eps)

    for _ in range(int(sinkhorn_iters) - 1):
        row_sum = comb.sum(dim=2, keepdim=True)
        comb = comb / (row_sum + eps)
        col_sum = comb.sum(dim=1, keepdim=True)
        comb = comb / (col_sum + eps)

    pre = pre.reshape(b, s, hc)
    post = post.reshape(b, s, hc)
    comb = comb.reshape(b, s, hc, hc)
    return pre, post, comb


def patch_mhc_kernels():
    import logging

    import sglang.srt.layers.mhc as _mhc_mod

    _mhc_mod.hc_split_sinkhorn = _hc_split_sinkhorn_torch
    logging.getLogger(__name__).info(
        "sglang-kunlun: patched sglang.srt.layers.mhc.hc_split_sinkhorn -> pure torch"
    )


# ---------------------------------------------------------------------------
# silu_and_mul_clamp  (moe.py tvm_ffi CUDA JIT replacement)
# Upstream: sglang.jit_kernel.dsv4.moe.silu_and_mul_clamp
# out = silu(clamp(g, max=lim)) * clamp(u, -lim, lim), where g,u = gate_up split
# ---------------------------------------------------------------------------


def _silu_and_mul_clamp_kunlun(
    input: torch.Tensor,
    output: torch.Tensor,
    swiglu_limit: float,
) -> None:
    # Native xspeedgate fused op: silu(clamp(g, max=lim)) * clamp(u, -lim, lim)
    # Schema: silu_and_mul_with_swiglu_limit(Tensor gate_up, float limit) -> Tensor
    result = torch.ops.xspeedgate_ops.silu_and_mul_with_swiglu_limit(
        input, float(swiglu_limit)
    )
    output.copy_(result)


def _silu_and_mul_clamp_torch(
    input: torch.Tensor,
    output: torch.Tensor,
    swiglu_limit: float,
) -> None:
    import torch.nn.functional as F

    g, u = input.chunk(2, dim=-1)
    lim = float(swiglu_limit)
    g = g.clamp(max=lim)
    u = u.clamp(min=-lim, max=lim)
    output.copy_((F.silu(g.float()) * u.float()).to(output.dtype))


def patch_moe_kernels():
    import logging
    import sys

    import sglang.jit_kernel.dsv4 as _dsv4_pkg
    import sglang.jit_kernel.dsv4.moe as _moe_mod

    original = getattr(_moe_mod, "silu_and_mul_clamp", None)

    # 1) the defining module
    _moe_mod.silu_and_mul_clamp = _silu_and_mul_clamp_kunlun
    # 2) the package __init__ re-export (deepseek_v2 imports FROM here, and it is
    #    imported lazily AFTER install(), so this binding must be replaced now so
    #    the later `from ... import silu_and_mul_clamp` picks up the kunlun version)
    if hasattr(_dsv4_pkg, "silu_and_mul_clamp"):
        _dsv4_pkg.silu_and_mul_clamp = _silu_and_mul_clamp_kunlun
    # 3) any already-imported alias that still points at the original object
    if original is not None:
        for module_name, module in list(sys.modules.items()):
            if module is None or not module_name.startswith("sglang."):
                continue
            ns = getattr(module, "__dict__", None)
            if not ns:
                continue
            for sym, val in list(ns.items()):
                if val is original:
                    setattr(module, sym, _silu_and_mul_clamp_kunlun)

    logging.getLogger(__name__).info(
        "sglang-kunlun: patched dsv4.moe.silu_and_mul_clamp"
        " (+ pkg re-export) -> xspeedgate_ops.silu_and_mul_with_swiglu_limit"
    )


# ---------------------------------------------------------------------------
# linear_bf16_fp32  (gemm.py torch.mm out_dtype= replacement)
# Upstream: sglang.jit_kernel.dsv4.gemm.linear_bf16_fp32
# Kunlun XPU has no aten::mm.dtype (out_dtype=) overload; do a plain fp32 matmul.
# ---------------------------------------------------------------------------

def _linear_bf16_fp32_torch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Use the small BF16 kernel when applicable; otherwise accumulate in FP32."""
    if x.dtype == torch.bfloat16:
        try:
            return torch.ops.xspeedgate_ops._linear_bf16_fp32_torch(x, y)
        except Exception:
            pass  # Keep the existing fallback for unsupported layouts/backends.
    return torch.matmul(x.float(), y.float().t())


def patch_dsv4_bf16_kv():
    """Use a bf16-512 layout for the DSV4 KV pool
    (1024 bytes/token) instead of fp8-584, so the decode store can use the native,
    cuda-graph-capturable torch.ops.xspeedgate_ops.set_k_and_s_v4. Stage 1: pool
    layout only. Only activates when store_dtype is bf16/fp16 (i.e. launched with
    --kv-cache-dtype bfloat16); fp8 path is untouched."""
    import logging
    import torch as _t
    from sglang.srt.mem_cache import deepseek_v4_memory_pool as _mp

    Pool = _mp.DeepSeekV4SingleKVPool
    if getattr(Pool, "_bf16_patched", False):
        return
    _orig_gbt = Pool.get_bytes_per_token
    _orig_cb = Pool.create_buffer

    def _is_bf16(self):
        return getattr(self, "store_dtype", None) in (_t.bfloat16, _t.float16)

    def get_bytes_per_token(self):
        if _is_bf16(self):
            # 512 bf16 elements per token (nope 448 + rope 64), no fp8/scale
            return 512
        return _orig_gbt(self)

    def create_buffer(self, *, num_pages):
        if _is_bf16(self):
            self.kv_cache_total_dim = 512
            self.bytes_per_page_padded = self.page_size * 512  # elements/page
            logging.getLogger(__name__).info(
                "sglang-kunlun: DSV4 bf16 KV pool create_buffer page_size=%d "
                "elems_per_page=%d store_dtype=%s num_pages=%d",
                self.page_size, self.page_size * 512, self.store_dtype, num_pages,
            )
            return _t.zeros(num_pages, self.page_size * 512,
                            dtype=self.store_dtype, device=self.device)
        return _orig_cb(self, num_pages=num_pages)

    Pool.get_bytes_per_token = get_bytes_per_token
    Pool.create_buffer = create_buffer
    Pool._bf16_patched = True
    logging.getLogger(__name__).info(
        "sglang-kunlun: patched DeepSeekV4SingleKVPool -> bf16-512 KV layout (stage1 pool)"
    )


def _c4a_cp_extend_logits_torch(q_fp8, kvcache_fp8, weight, seq_lens, page_table,
                                max_seq_len, block_size=64):
    """Indexer logits for the NSA prefill context-parallel extend path.

    The kunlun ragged kernel is driven by a per-request q-lod, but under prefill
    context parallelism a rank owns a strided subset of the sequence's queries, so
    the request's extend length does not describe the local query rows; the paged
    kernel in turn returns all-zero scores for them. Zero scores make the
    downstream 512-topk keep the *oldest* 512 compressed states, which silently
    truncates the context of any prompt longer than ``topk * compress_ratio``
    tokens and degenerates the output. Compute the scores directly instead:

        score[q, k] = sum_h weight[q, h] * relu(q[q, h] . k[k]) * k_scale[k]

    which is the same formula as the reference paged fallback, evaluated for the
    local rows only. Chunked over queries to bound the temporary [chunk, H, K].
    """
    B, _sq, H, D = q_fp8.shape
    device = q_fp8.device
    scale_offset = block_size * D
    total_dim = block_size * (D + 4)

    lens = seq_lens.to(torch.int32)
    max_len = int(lens.max().item())
    if max_len <= 0:
        return torch.zeros((B, max_seq_len), dtype=torch.float32, device=device)

    num_pages = (max_len + block_size - 1) // block_size
    num_pages = min(num_pages, page_table.shape[1])
    row = int(lens.argmax().item())
    pages = page_table[row, :num_pages].to(torch.int64).clamp(min=0)

    kv_flat = kvcache_fp8.reshape(-1, total_dim)
    gathered = kv_flat[pages]
    k_int8 = (
        gathered[:, :scale_offset].reshape(-1, D)
        if gathered.dtype == torch.int8
        else gathered[:, :scale_offset].contiguous().view(torch.int8).reshape(-1, D)
    )
    k_scale = (
        gathered[:, scale_offset:].contiguous().view(torch.float32).reshape(-1)
    )
    # Only the first ``max_len`` compressed states of the page range are written
    # by this request; the rest of the last page is whatever the pool happens to
    # hold (uninitialised garbage right after start-up). Never read past the
    # valid length, and accumulate the dot products in fp32: int8 keys and
    # queries reach |q.k| ~ 127*127*D, far above the fp16 range, so an fp16
    # matmul saturates to +inf and the weighted sum below turns it into NaN,
    # which then poisons the whole attention output.
    K = min(k_int8.shape[0], num_pages * block_size, max_len)
    k_f = k_int8[:K].to(torch.float32)
    k_scale = k_scale[:K].to(torch.float32)

    q_int8 = q_fp8[:, 0]
    q_f = (
        q_int8 if q_int8.dtype == torch.int8 else q_int8.view(torch.int8)
    ).to(torch.float32)

    w = weight.to(torch.float32)
    logits = torch.zeros((B, K), dtype=torch.float32, device=device)
    chunk = int(os.environ.get("KL_INDEXER_CHUNK", "128"))
    for beg in range(0, B, chunk):
        end = min(beg + chunk, B)
        dots = torch.relu(torch.matmul(q_f[beg:end], k_f.t()))  # [c, H, K]
        logits[beg:end] = torch.einsum("chk,ch->ck", dots, w[beg:end])
    logits *= k_scale.unsqueeze(0)

    positions = torch.arange(K, device=device).unsqueeze(0)
    logits = logits.masked_fill(positions >= lens.unsqueeze(1), 0.0)

    if K < max_seq_len:
        logits = F.pad(logits, (0, max_seq_len - K), value=0.0)
    else:
        logits = logits[:, :max_seq_len]
    return logits


def _c4a_paged_mqa_logits_kunlun(q_fp8, kvcache_fp8, weight, seq_lens,
                                 page_table, deep_gemm_metadata, max_seq_len,
                                 clean_logits=False):
    """Indexer paged-mqa-logits routed to Kunlun native ops.

    Dispatch by ForwardMode (injected via _C4A_INDEXER_CONTEXT):
    * decode / target_verify → ``kunlun_ops.c4a_paged_mqa_logits_with_mixed_cache``
      (paged KV, no host-side gather, CUDA-Graph safe)
    * extend / prefill       → gather KV contiguous + ``kunlun_ops.c4a_mqa_logits``
    * any error              → pure-torch fallback via _orig_fp8_paged_mqa_logits_torch
    """
    _COMPRESS_RATIO = 4
    _BLOCK_SIZE = 64

    # Normalise seq_lens to 1-D.
    _seq_lens = seq_lens.squeeze(-1) if seq_lens.dim() == 2 else seq_lens

    B, _sq, H, D = q_fp8.shape
    assert D == 128 and kvcache_fp8.shape[1] == _BLOCK_SIZE and _sq == 1

    c4a_ctx = _C4A_INDEXER_CONTEXT.get()
    is_extend = (c4a_ctx is not None) and c4a_ctx.get("is_extend", False)
    is_decode = c4a_ctx is None or c4a_ctx.get("is_decode", True)

    total_dim = _BLOCK_SIZE * (D + 4)

    # NSA prefill context parallelism hands this rank a strided subset of the
    # sequence's queries, so the request's extend length is not the number of local
    # query rows and the ragged (q-lod based) logits kernel cannot describe it: it
    # would address rows outside the logits buffer, leaving most queries with
    # all-zero scores so topk keeps only the oldest ``topk`` compressed states.
    # Compute the scores for the local rows directly instead
    # (see _c4a_cp_extend_logits_torch).
    _cp_local = False
    if not is_decode:
        _esl = c4a_ctx.get("extend_seq_lens_cpu") if c4a_ctx else None
        if _esl is not None and len(_esl) > 0:
            _cp_local = int(sum(int(v) for v in _esl)) != B

    if _cp_local:
        return _c4a_cp_extend_logits_torch(
            q_fp8, kvcache_fp8, weight, _seq_lens, page_table, max_seq_len,
            block_size=_BLOCK_SIZE,
        )

    if is_decode:
        # ── Decode / Target-Verify: paged op with mixed cache layout ──
        # kunlun_ops 0.1.203+ provides ``c4a_paged_mqa_logits_with_mixed_cache``
        # which accepts the mixed KV page buffer directly (K + scale
        # interleaved per page); no host-side gather needed.
        kv_cache_flat = kvcache_fp8.reshape(-1, total_dim)  # [total_pages, block*(D+4)]

        c4_seq_lens = _seq_lens.to(torch.int32).clamp(0, max_seq_len)
        context_lens_xpu = c4_seq_lens * _COMPRESS_RATIO
        context_lens_cpu = context_lens_xpu.to("cpu", non_blocking=False)
        qlod_cpu = torch.arange(B + 1, dtype=torch.int32)
        qlod_xpu = qlod_cpu.to(q_fp8.device, non_blocking=False)
        block_table_i32 = (
            page_table.to(torch.int32) if page_table.dtype != torch.int32 else page_table
        )
        q_call = q_fp8.view(dtype=torch.int8) if q_fp8.dtype != torch.int8 else q_fp8

        logits = torch.empty(
            (B, 1, max_seq_len), dtype=torch.float32, device=q_fp8.device,
        )

        kunlun_ops.c4a_paged_mqa_logits_with_mixed_cache(
            q=q_call,                               # [B, 1, num_heads, head_dim] int8
            weight=weight.unsqueeze(1),             # [B, 1, num_heads] float32
            k_cache=kv_cache_flat,                  # mixed page buffer
            logits=logits,                          # [B, 1, max_seq_len]
            max_context_len=max_seq_len * _COMPRESS_RATIO,
            qlod_cpu=qlod_cpu,
            qlod_xpu=qlod_xpu,
            context_lens_cpu=context_lens_cpu,
            context_lens_xpu=context_lens_xpu,
            block_table=block_table_i32,
            compress_ratio=_COMPRESS_RATIO,
            clean_logits=True,
        )
        return logits.squeeze(1)

    # ── Extend / Prefill: gather KV contiguous, then c4a_mqa_logits ─
    extend_seq_lens_cpu = (
        c4a_ctx.get("extend_seq_lens_cpu") if c4a_ctx else None
    )
    if extend_seq_lens_cpu is not None and len(extend_seq_lens_cpu) > 0:
        extend_lens = torch.as_tensor(extend_seq_lens_cpu, dtype=torch.int32)
        cum = torch.zeros(len(extend_seq_lens_cpu) + 1, dtype=torch.int64)
        cum[1:] = torch.cumsum(extend_lens.long(), dim=0)
        last_idx = (cum[1:] - 1).clamp(0, _seq_lens.shape[0] - 1)
        per_req_k_lens = _seq_lens[last_idx].to(torch.int32).cpu()
        num_requests = len(extend_seq_lens_cpu)
        qlod_cpu = torch.zeros(num_requests + 1, dtype=torch.int32)
        qlod_cpu[1:] = torch.cumsum(extend_lens, dim=0)
        max_seq_q = int(extend_lens.max().item())
        if int(qlod_cpu[-1].item()) != B:
            # NSA prefill context parallelism gives this rank only a strided
            # subset of the sequence's queries, so the request's extend length is
            # not the number of local query rows. Feeding the full length as the
            # q-lod makes the logits kernel address rows that do not exist: it
            # writes inf into part of the buffer and leaves the tail untouched, so
            # every query past ~topk compressed states keeps all-zero scores and
            # topk degenerates to "the oldest 512 states". Describe the local rows
            # instead and let the per-query mask in the topk transform apply
            # causality (which it does anyway), so drop the kernel-side mask.
            per_req_k_lens = _seq_lens.to(torch.int32).cpu().max().reshape(1)
            num_requests = 1
            qlod_cpu = torch.tensor([0, B], dtype=torch.int32)
            max_seq_q = B
            is_causal_logits = False
        else:
            is_causal_logits = True
    else:
        per_req_k_lens = _seq_lens.to(torch.int32).cpu()
        num_requests = B
        qlod_cpu = torch.arange(num_requests + 1, dtype=torch.int32)
        max_seq_q = 1
        is_causal_logits = True

    kv_cache_flat = kvcache_fp8.reshape(-1, total_dim)
    SCALE_OFFSET = _BLOCK_SIZE * D
    k_data_flat = kv_cache_flat[:, :SCALE_OFFSET].view(-1, _BLOCK_SIZE, D)
    scale_flat = (kv_cache_flat[:, SCALE_OFFSET:].contiguous()
                    .view(dtype=torch.float32).reshape(-1, _BLOCK_SIZE))

    total_k = int(per_req_k_lens.sum().item())
    if total_k == 0:
        return torch.zeros((B, max_seq_len), dtype=torch.float32, device=q_fp8.device)

    k_contiguous = torch.empty((total_k, D), dtype=torch.int8, device=q_fp8.device)
    k_scale_contiguous = torch.empty(total_k, dtype=torch.float32, device=q_fp8.device)
    max_seq_k_compressed = 0
    offset = 0
    pt_rows = (qlod_cpu[1:] - 1).clamp(0, page_table.shape[0] - 1).tolist()
    for i in range(num_requests):
        seq_len_i = int(per_req_k_lens[i].item())
        if seq_len_i == 0:
            continue
        max_seq_k_compressed = max(max_seq_k_compressed, seq_len_i)
        num_blocks = (seq_len_i + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        pt_row = min(int(pt_rows[i]), page_table.shape[0] - 1)
        pages = page_table[pt_row, :num_blocks].long()
        k_pages = k_data_flat[pages].reshape(-1, D)[:seq_len_i]
        k_contiguous[offset:offset + seq_len_i] = k_pages.to(torch.int8)
        k_scale_contiguous[offset:offset + seq_len_i] = (
            scale_flat[pages].reshape(-1)[:seq_len_i]
        )
        offset += seq_len_i

    pre_k_lens = per_req_k_lens * _COMPRESS_RATIO
    klod_cpu = torch.zeros(num_requests + 1, dtype=torch.int32)
    klod_cpu[1:] = torch.cumsum(pre_k_lens, dim=0)
    klod_xpu = klod_cpu.to(q_fp8.device, non_blocking=False)
    qlod_xpu = qlod_cpu.to(q_fp8.device, non_blocking=False)
    com_k_start_cpu = torch.zeros(num_requests, dtype=torch.int32)
    com_k_start_xpu = com_k_start_cpu.to(q_fp8.device, non_blocking=False)

    logits = torch.zeros((B, max_seq_k_compressed),
                        dtype=torch.float32, device=q_fp8.device)
    # c4a_mqa_logits requires q dtype int8; upstream quant is already
    # int8 on Kunlun, defensive view for safety.
    q_2d = q_fp8[:, 0]  # [B, H, D]
    if q_2d.dtype != torch.int8:
        q_2d = q_2d.view(dtype=torch.int8)

    kunlun_ops.c4a_mqa_logits(
        q=q_2d,
        weight=weight,
        k=k_contiguous,
        k_scale=k_scale_contiguous,
        logits=logits,
        max_seq_q=max_seq_q,
        max_seq_k=max_seq_k_compressed * _COMPRESS_RATIO,
        qlod_cpu=qlod_cpu,
        qlod_xpu=qlod_xpu,
        klod_cpu=klod_cpu,
        klod_xpu=klod_xpu,
        com_k_start_cpu=com_k_start_cpu,
        com_k_start_xpu=com_k_start_xpu,
        is_causal=is_causal_logits,
        compress_ratio=_COMPRESS_RATIO,
        clean_logits=True,
    )
    if max_seq_k_compressed < max_seq_len:
        logits = F.pad(logits, (0, max_seq_len - max_seq_k_compressed), value=0.0)
    else:
        logits = logits[:, :max_seq_len]
    return logits


def patch_indexer_fused_kernels():
    """Route the indexer paged-mqa-logits torch shim to the kunlun fused op."""
    import logging
    from sglang.srt.layers.attention.dsv4 import indexer as _idx
    if getattr(_idx, "_fused_indexer_patched", False):
        return
    _idx._orig_fp8_paged_mqa_logits_torch = _idx.fp8_paged_mqa_logits_torch
    _idx.fp8_paged_mqa_logits_torch = _c4a_paged_mqa_logits_kunlun
    _idx._fused_indexer_patched = True
    logging.getLogger(__name__).info(
        "sglang-kunlun: patched indexer fp8_paged_mqa_logits_torch -> "
        "kunlun fused")


def patch_mooncake_coalesce_register():
    """Coalesce mooncake KV/state buffer registrations for XPU PD-disaggregation.

    DSV4 on XPU registers hundreds of small per-layer/per-rank KV + compress-state
    buffers with mooncake. On XPU the GPUDirect-RDMA (peermem/BAR) window has a
    limited number/size of MRs, so registering each buffer separately fails with
    'Failed to register memory ... Cannot allocate memory [12]' and a few
    'Transfer Engine does not support overlapped memory region'. The torch caching
    allocator packs these buffers into a few large contiguous device segments, so
    we merge (ptr,len) pairs that overlap or lie within SGLANG_KUNLUN_KV_REG_GAP
    bytes of each other into a single registration covering the whole span.

    Merge gap tunable via SGLANG_KUNLUN_KV_REG_GAP (default 2MiB, the mooncake
    page granularity)."""
    import logging
    import os

    try:
        from sglang.srt.distributed.device_communicators import (
            mooncake_transfer_engine as _mte,
        )
    except Exception as exc:  # pragma: no cover - only when disaggregation absent
        logging.getLogger(__name__).info(
            "sglang-kunlun[coalesce]: mooncake engine not importable (%s); skip", exc)
        return

    cls = _mte.MooncakeTransferEngine
    if getattr(cls, "_kunlun_coalesce_patched", False):
        return

    gap = int(os.environ.get("SGLANG_KUNLUN_KV_REG_GAP", str(2 * 1024 * 1024)))
    _orig_batch_register = cls.batch_register

    def _coalesce(ptrs, lengths):
        """Merge overlapping / near (ptr, len) pairs into fewer regions.

        Args:
            ptrs: list of buffer start addresses.
            lengths: list of buffer byte lengths (paired with ``ptrs``).

        Returns:
            Sorted list of ``[start, end)`` merged regions.
        """
        items = [(int(p), int(l)) for p, l in zip(ptrs, lengths) if int(l) > 0]
        items.sort(key=lambda x: x[0])
        merged = []
        for p, l in items:
            end = p + l
            # gap < 0 => NO merging at all (register each buffer individually,
            # so no region can straddle two distinct XPU allocation segments).
            if gap >= 0 and merged and p <= merged[-1][1] + gap:
                if end > merged[-1][1]:
                    merged[-1][1] = end
            elif gap < 0 and merged and p < merged[-1][1] and end <= merged[-1][1]:
                # KUNLUN_GAPNEG_NOMERGE: gap<0 => register each buffer individually;
                # only DROP pure containment (fully inside prev) to avoid duplicate MRs;
                # never merge distinct/partial buffers (no MR straddles two allocations).
                pass
            elif gap >= 0 and merged and p < merged[-1][1]:
                if end > merged[-1][1]:
                    merged[-1][1] = end
            else:
                merged.append([p, end])
        return merged

    def _subtract_registered(regions, already):
        """Return the sub-ranges of ``regions`` not already covered by ``already``.

        Args:
            regions: candidate ``[start, end)`` regions to register.
            already: previously registered ``[start, end)`` regions.

        Returns:
            List of ``[start, end)`` sub-ranges that still need registration.
        """
        out = []
        for s, e in regions:
            cur = s
            for rs, re in already:
                if re <= cur or rs >= e:
                    continue
                if rs > cur:
                    out.append([cur, min(rs, e)])
                cur = max(cur, re)
                if cur >= e:
                    break
            if cur < e:
                out.append([cur, e])
        return out

    def _merge_into(already, regions):
        """Union two region lists into a minimal sorted non-overlapping set.

        Args:
            already: existing ``[start, end)`` regions.
            regions: new ``[start, end)`` regions to fold in.

        Returns:
            Merged sorted list of ``[start, end)`` regions.
        """
        m = []
        for s, e in sorted(already + regions):
            if m and s <= m[-1][1]:
                m[-1][1] = max(m[-1][1], e)
            else:
                m.append([s, e])
        return m

    # Kunlun ibv_reg_mr requires a 2MB-aligned MR start AND length (matching the
    # per-buffer rounding in mooncake_register._reg_one). Rounding the merged
    # regions out to only 4KB left host-side aux regions with lengths such as
    # 2MB+4KB, which registration rejects on whichever rank the allocator gave an
    # unlucky address, breaking KV transfer for every request on that rank.
    _ALIGN = int(os.environ.get("SGLANG_KUNLUN_KV_REG_ALIGN", str(2 * 1024 * 1024)))

    def _align_regions(regions):
        """Round each region out to the ``_ALIGN`` (2MiB) boundary and re-merge.

        Args:
            regions: list of ``[start, end)`` regions.

        Returns:
            List of alignment-expanded, overlap-merged ``[start, end)`` regions.
        """
        a = _ALIGN
        if a <= 1:
            return regions
        if gap < 0:
            # KUNLUN_GAPNEG_NOMERGE: do not expand/merge; register raw per-buffer regions
            return regions
        aligned = []
        for s, e in regions:
            ns = s - (s % a)
            ne = e if e % a == 0 else e + (a - e % a)
            aligned.append([ns, ne])
        # merge overlaps produced by alignment
        m = []
        for s, e in sorted(aligned):
            if m and s <= m[-1][1]:
                m[-1][1] = max(m[-1][1], e)
            else:
                m.append([s, e])
        return m

    def batch_register(self, ptrs, lengths):
        """Register KV buffers with mooncake after coalescing/dedup/1MiB align.

        Args:
            ptrs: buffer start addresses to register.
            lengths: buffer byte lengths (paired with ``ptrs``).

        Returns:
            Return code from the underlying engine (0 on success / skip).
        """
        fresh = []
        regions = []
        try:
            regions = _coalesce(list(ptrs), list(lengths))
            regions = _align_regions(regions)
            already = getattr(self, "_kunlun_reg_ranges", [])
            fresh = _subtract_registered(regions, already)
            self._kunlun_reg_ranges = _merge_into(already, regions)
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "sglang-kunlun[coalesce]: coalesce failed (%s); registering raw", exc)
            return _orig_batch_register(self, ptrs, lengths)
        if not fresh:
            logging.getLogger(__name__).info(
                "sglang-kunlun[coalesce]: %d region(s) already registered; skip",
                len(ptrs))
            return 0
        cp = [s for s, _ in fresh]
        cl = [e - s for s, e in fresh]
        logging.getLogger(__name__).info(
            "sglang-kunlun[coalesce]: KV reg %d -> %d fresh region(s) (gap=%d)",
            len(ptrs), len(cp), gap)
        if os.environ.get("SGLANG_KUNLUN_KV_REG_DIAG") == "1":
            for _s, _l in zip(cp, cl):
                try:
                    _ret = self.engine.register_memory(_s, _l)
                except Exception as _e:
                    _ret = "EXC:%s" % _e
                logging.getLogger(__name__).warning(
                    "sglang-kunlun[regdiag]: register ptr=0x%x len=%d ret=%s",
                    _s, _l, _ret)
            return 0
        return _orig_batch_register(self, cp, cl)

    cls.batch_register = batch_register
    cls._kunlun_coalesce_patched = True
    try:
        _patch_1mb_aligned_buffers()
    except Exception as _e:
        logging.getLogger(__name__).warning("sglang-kunlun[1mb]: patch err %s", _e)
    if os.environ.get("SGLANG_KUNLUN_KV_REG_DIAG") == "1":
        try:
            from sglang.srt.mem_cache import deepseek_v4_memory_pool as _dp
            _P = _dp.DeepSeekV4TokenToKVPool
            if not getattr(_P, "_kunlun_bufinfo_diag", False):
                _oc = _P.get_contiguous_buf_infos
                _os_ = _P.get_state_buf_infos
                def _log_infos(tag, lens):
                    from collections import Counter
                    c = Counter(lens)
                    logging.getLogger(__name__).warning(
                        "sglang-kunlun[bufinfo:%s]: n=%d sizes=%s",
                        tag, len(lens), dict(c))
                def _gc(self):
                    r = _oc(self); _log_infos("contiguous", r[1]); return r
                def _gs(self):
                    r = _os_(self); _log_infos("state", r[1]); return r
                _P.get_contiguous_buf_infos = _gc
                _P.get_state_buf_infos = _gs
                _P._kunlun_bufinfo_diag = True
        except Exception as _e:
            logging.getLogger(__name__).info(
                "sglang-kunlun[bufinfo]: hook skip (%s)", _e)
    logging.getLogger(__name__).info(
        "sglang-kunlun: patched MooncakeTransferEngine.batch_register -> coalesced "
        "(gap=%d)", gap)


def patch_gemm_kernels():
    import logging
    import sys

    import sglang.jit_kernel.dsv4 as _dsv4_pkg
    import sglang.jit_kernel.dsv4.gemm as _gemm_mod

    original = getattr(_gemm_mod, "linear_bf16_fp32", None)
    _gemm_mod.linear_bf16_fp32 = _linear_bf16_fp32_torch
    if hasattr(_dsv4_pkg, "linear_bf16_fp32"):
        _dsv4_pkg.linear_bf16_fp32 = _linear_bf16_fp32_torch
    if original is not None:
        for module_name, module in list(sys.modules.items()):
            if module is None or not module_name.startswith("sglang."):
                continue
            ns = getattr(module, "__dict__", None)
            if not ns:
                continue
            for sym, val in list(ns.items()):
                if val is original:
                    setattr(module, sym, _linear_bf16_fp32_torch)
    logging.getLogger(__name__).info(
        "sglang-kunlun: patched dsv4.gemm.linear_bf16_fp32 -> pure fp32 matmul"
    )


# ---------------------------------------------------------------------------
# hash_topk  (moe.py tvm_ffi CUDA JIT replacement; sqrtsoftplus scoring)
# Upstream: sglang.jit_kernel.dsv4.moe.hash_topk
# ---------------------------------------------------------------------------

def _hash_topk_torch(
    router_logits: torch.Tensor,
    input_ids: torch.Tensor,
    tid2eid: torch.Tensor,
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: float = 1.0,
    scoring_func: str = "sqrtsoftplus",
):
    assert scoring_func == "sqrtsoftplus"
    num_tokens = router_logits.size(0)
    num_routed_experts = router_logits.size(1)
    topk_routed = tid2eid.size(1)
    topk_fused = topk_routed + int(num_fused_shared_experts)
    dev = router_logits.device

    topk_weights = torch.empty((num_tokens, topk_fused), dtype=torch.float32, device=dev)
    topk_ids = torch.empty((num_tokens, topk_fused), dtype=torch.int32, device=dev)
    if num_tokens == 0:
        return topk_weights, topk_ids

    # Kunlun fused hash MoE routing (moe_hash_topk_fused): same softplus+sqrt +
    # renormalize + fused shared-expert semantics. input_tokens must be int32.
    # Torch fallback below.
    try:
        import kunlun_ops
        kunlun_ops.moe_hash_topk_fused(
            router_logits, topk_weights, topk_ids, int(topk_routed), True,
            input_ids[:num_tokens].to(torch.int32).contiguous(), tid2eid, None,
            float(routed_scaling_factor), 0, int(num_fused_shared_experts))
        return topk_weights, topk_ids
    except Exception:
        pass

    token_id = input_ids[:num_tokens].to(torch.int64)          # (T,)
    expert_id = tid2eid[token_id].to(torch.int64)              # (T, topk_routed)
    logit = torch.gather(router_logits.float(), 1, expert_id)  # (T, topk_routed)

    softplus = logit.clamp(min=0.0) + torch.log1p(torch.exp(-logit.abs()))
    weight = torch.sqrt(softplus)
    routed_sum = weight.sum(dim=1, keepdim=True)
    routed_weight = weight / routed_sum

    topk_ids[:, :topk_routed] = expert_id.to(torch.int32)
    topk_weights[:, :topk_routed] = routed_weight

    if int(num_fused_shared_experts) > 0:
        shared_w = 1.0 / float(routed_scaling_factor)
        for j in range(int(num_fused_shared_experts)):
            topk_ids[:, topk_routed + j] = num_routed_experts + j
            topk_weights[:, topk_routed + j] = shared_w

    return topk_weights, topk_ids


def patch_hashtopk_kernels():
    import logging
    import sys

    import sglang.jit_kernel.dsv4 as _dsv4_pkg
    import sglang.jit_kernel.dsv4.moe as _moe_mod

    original = getattr(_moe_mod, "hash_topk", None)
    _moe_mod.hash_topk = _hash_topk_torch
    if hasattr(_dsv4_pkg, "hash_topk"):
        _dsv4_pkg.hash_topk = _hash_topk_torch
    if original is not None:
        for module_name, module in list(sys.modules.items()):
            if module is None or not module_name.startswith("sglang."):
                continue
            ns = getattr(module, "__dict__", None)
            if not ns:
                continue
            for sym, val in list(ns.items()):
                if val is original:
                    setattr(module, sym, _hash_topk_torch)
    logging.getLogger(__name__).info(
        "sglang-kunlun: patched dsv4.moe.hash_topk -> pure torch"
    )


# ---------------------------------------------------------------------------
# c4 OVERLAP indexer compressor (compress_ratio=4) - pure torch
# ---------------------------------------------------------------------------

def _prefill_plan_generate_v1_kunlun(
    compress_ratio,
    num_q_tokens,
    seq_lens,
    extend_lens,
    device,
    use_cuda_graph=False,
):
    from sglang.jit_kernel.dsv4.compress_old import CompressorPrefillPlan

    assert seq_lens.device == extend_lens.device
    if seq_lens.dtype != torch.int64:
        seq_lens = seq_lens.to(torch.int64)
    if extend_lens.dtype != torch.int64:
        extend_lens = extend_lens.to(torch.int64)
    plan_tensor = torch.empty(
        (2, num_q_tokens, 16),
        dtype=torch.uint8,
        device=seq_lens.device,
        pin_memory=seq_lens.is_cpu,
    )
    is_overlap = compress_ratio == 4
    plan_lens = torch.ops.xspeedgate_ops.plan_compress_prefill(
        extend_lens,
        seq_lens,
        plan_tensor[0],
        plan_tensor[1],
        compress_ratio,
        is_overlap,
        use_cuda_graph,
    )
    plan_device = plan_tensor.to(device, non_blocking=True)
    L0 = int(plan_lens[0])
    L1 = int(plan_lens[1])
    return CompressorPrefillPlan(
        compress_ratio,
        plan_device[0, :L0],
        plan_device[1, :L1],
    )


def patch_compress_old_prefill_plan():
    """Patch v1 legacy CompressorPrefillPlan.generate -> native Kunlun kernel."""
    import logging
    from sglang.jit_kernel.dsv4.compress_old import CompressorPrefillPlan

    CompressorPrefillPlan.generate = staticmethod(_prefill_plan_generate_v1_kunlun)
    logging.getLogger(__name__).info(
        "sglang-kunlun: patched compress_old.CompressorPrefillPlan.generate -> "
        "xspeedgate_ops.plan_compress_prefill"
    )


# ---------------------------------------------------------------------------
# v1 legacy compress_forward (compress_old.py). Upstream calls
# ``_jit_compress_module(...)`` -- another CUDA JIT kernel that fails to
# compile on Kunlun. Route
# directly to the native xspeedgate_ops.compress_forward_fast kernel
# (confirmed present on Kunlun), using the legacy calling convention
# (indices=req_pool_indices, seq_lens/compress_plan, write_plan, extra_data).
# ---------------------------------------------------------------------------

def _compress_forward_v1_kunlun(
    kv_score_buffer,
    kv_score_input,
    ape,
    indices,
    plan=None,
    extra_data=None,
    *,
    head_dim,
    compress_ratio,
    out=None,
    seq_lens=None,
    extend_lens=None,
):
    from sglang.jit_kernel.dsv4.compress_old import (
        CompressorDecodePlan,
        CompressorPrefillPlan,
        compress_plan as _compress_plan_v1,
    )

    assert head_dim % 128 == 0
    num_q_tokens = kv_score_input.shape[0]
    if out is None:
        # Prevent cross-rank divergence during CP c4 compression.
        # compress_forward_fast does NOT fully overwrite its output buffer;
        # an uninitialized `new_empty` out leaves per-allocation HBM garbage
        # in untouched positions, which differs run-to-run and across ranks,
        # corrupting the compressed KV written to the pool. Zero-init `out`
        # so untouched positions are deterministically 0 instead of garbage.
        out = kv_score_input.new_zeros((num_q_tokens, head_dim))
    if plan is None:
        assert seq_lens is not None
        plan = _compress_plan_v1(
            compress_ratio,
            num_q_tokens,
            seq_lens,
            extend_lens,
            kv_score_input.device,
        )
    assert plan.compress_ratio == compress_ratio, "Mismatched compress ratio in plan!"
    if isinstance(plan, CompressorDecodePlan):
        torch.ops.xspeedgate_ops.compress_forward_fast(
            kv_score_buffer, kv_score_input, out, ape, indices,
            plan.seq_lens, None, extra_data,
        )
    else:
        torch.ops.xspeedgate_ops.compress_forward_fast(
            kv_score_buffer, kv_score_input, out, ape, indices,
            plan.compress_plan, plan.write_plan, extra_data,
        )
    return out


def patch_compress_old_forward():
    """Patch v1 legacy compress_forward -> native Kunlun kernel."""
    import logging

    import sglang.jit_kernel.dsv4.compress_old as _compress_old_mod

    _compress_old_mod.compress_forward = _compress_forward_v1_kunlun
    try:
        import sglang.srt.layers.attention.dsv4.compressor as _compressor_mod

        _compressor_mod.compress_forward = _compress_forward_v1_kunlun
    except Exception as exc:  # noqa: BLE001 - v1 compressor.py may not be importable
        logging.getLogger(__name__).info(
            "sglang-kunlun: v1 compressor.py import skipped (%s)", exc
        )
    logging.getLogger(__name__).info(
        "sglang-kunlun: patched compress_old.compress_forward -> "
        "xspeedgate_ops.compress_forward_fast"
    )


# ---------------------------------------------------------------------------
# v1 legacy compress_fused_norm_rope_inplace (compress_old.py). Upstream
# calls ``_jit_norm_rope_module(...)`` -- another CUDA JIT kernel that fails
# to compile on Kunlun. Route directly to the native
# kunlun_ops.dpsk_v4_norm_rope_gptj fused op (confirmed present on Kunlun).
# ---------------------------------------------------------------------------

def _compress_fused_norm_rope_inplace_v1_kunlun(
    kv,
    weight,
    eps,
    freq_cis,
    plan,
):
    from sglang.jit_kernel.dsv4.compress_old import CompressorPrefillPlan

    if isinstance(plan, CompressorPrefillPlan):
        handle = plan.compress_plan.view(torch.int32)  # uint8 bytes -> int32
        mode = 0
        if plan.compress_plan.numel() == 0:
            return kv
    else:
        handle = plan.seq_lens  # already int32
        mode = 1
    kunlun_ops.dpsk_v4_norm_rope_gptj(
        kv,
        weight,
        handle,  # compress_plan or seq_lens
        freq_cis,  # complex64, kunlun_ops converts internally
        mode,  # 0=prefill, 1=decode
        plan.compress_ratio,
        eps,
    )


def patch_compress_old_norm_rope():
    """Patch v1 legacy compress_fused_norm_rope_inplace -> native Kunlun op."""
    import logging

    import sglang.jit_kernel.dsv4.compress_old as _compress_old_mod

    _compress_old_mod.compress_fused_norm_rope_inplace = (
        _compress_fused_norm_rope_inplace_v1_kunlun
    )
    try:
        import sglang.srt.layers.attention.dsv4.compressor as _compressor_mod

        _compressor_mod.compress_fused_norm_rope_inplace = (
            _compress_fused_norm_rope_inplace_v1_kunlun
        )
    except Exception as exc:  # noqa: BLE001 - v1 compressor.py may not be importable
        logging.getLogger(__name__).info(
            "sglang-kunlun: v1 compressor.py import skipped (%s)", exc
        )
    logging.getLogger(__name__).info(
        "sglang-kunlun: patched compress_old.compress_fused_norm_rope_inplace -> "
        "kunlun_ops.dpsk_v4_norm_rope_gptj"
    )


# ---------------------------------------------------------------------------
# create_paged_compress_data (v1 legacy compressor.py write_loc/extra_data
# builder). Upstream: sglang.jit_kernel.dsv4.attn.triton_create_paged_compress_data
# (Triton kernel, unsupported on Kunlun). Route directly to the native
# xspeedgate_ops.create_paged_compress_data kernel instead of a pure-torch
# fallback, since the op is confirmed present on Kunlun.
# ---------------------------------------------------------------------------

def _create_paged_compress_data_kunlun(
    *,
    compress_ratio: int,
    is_overlap: bool,
    swa_page_size: int,
    ring_size: int,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    full_to_swa_index_mapping: torch.Tensor,
    block: int = 128,
):
    """Kunlun-native replacement for ``triton_create_paged_compress_data``.

    Routes to ``xspeedgate_ops.create_paged_compress_data``, avoiding the
    unsupported Triton kernel entirely. ``block`` is accepted for signature
    compatibility with the upstream Triton helper but unused: the native op
    does its own internal launch planning.
    """
    # xspeedgate_ops.create_paged_compress_data requires int64 for the
    # mapping tensor even though the memory pool may store it as int32.
    actual_mapping = full_to_swa_index_mapping.to(torch.int64)
    return torch.ops.xspeedgate_ops.create_paged_compress_data(
        req_pool_indices=req_pool_indices.to(torch.int64),
        seq_lens=seq_lens.to(torch.int32),
        extend_seq_lens=extend_seq_lens.to(torch.int32),
        req_to_token=req_to_token,
        full_to_swa_index_mapping=actual_mapping,
        swa_page_size=swa_page_size,
        ring_size=ring_size,
        compress_ratio=compress_ratio,
        is_overlap=is_overlap,
    )


# ---------------------------------------------------------------------------
# c4 OVERLAP indexer compressor (compress_ratio=4) - pure torch
# ---------------------------------------------------------------------------

def _make_decode_plan_c4_torch(
    compress_ratio,
    req_pool_indices,
    req_to_token,
    full_to_swa,
    seq_lens,
    swa_page_size,
    ring_size,
):
    """Vectorized, CUDA-graph-capturable c4 DecodePlan builder.

    # [CG-VECTORIZED decode plan]
    [bs,16] uint8 int32 = {seq_len, write_loc, read_page_0, read_page_1}. Device-only
    ops with index clamping; numerically identical to the original per-row loop for
    real inputs, but graph-capturable (recomputes from live seq_lens at replay).
    """
    bs = int(seq_lens.shape[0])
    device = seq_lens.device
    cr = int(compress_ratio)
    sps = int(swa_page_size)
    rs = int(ring_size)
    max_col = int(req_to_token.shape[1])
    n_swa = int(full_to_swa.shape[0])

    plan_d = torch.zeros(bs, 16, dtype=torch.uint8, device=device)
    pi = plan_d.view(torch.int32)

    seq = seq_lens.to(torch.int64)
    valid = seq > 0
    pos1 = (seq - 1).clamp_(0, max_col - 1)
    pos0 = (seq - 1 - cr).clamp_(0, max_col - 1)
    rid = req_pool_indices.to(torch.int64)
    raw1 = req_to_token[rid, pos1].to(torch.int64).clamp_(0, n_swa - 1)
    raw0 = req_to_token[rid, pos0].to(torch.int64).clamp_(0, n_swa - 1)
    swa1 = full_to_swa[raw1].to(torch.int64)
    swa0 = full_to_swa[raw0].to(torch.int64)

    def cl(x):
        return (x // sps) * rs + (x % rs)

    wl = cl(swa1)                       # [bs]
    seq32 = seq.to(torch.int32)
    neg = torch.full((bs,), -1, dtype=torch.int32, device=device)
    zero = torch.zeros(bs, dtype=torch.int32, device=device)
    pi[:, 0] = torch.where(valid, seq32, zero)
    pi[:, 1] = torch.where(valid, wl.to(torch.int32), neg)
    pi[:, 2] = torch.where(valid, (cl(swa0) // cr).to(torch.int32), neg)
    pi[:, 3] = torch.where(valid, (wl // cr).to(torch.int32), neg)
    return plan_d


def _make_prefill_plan_c4_torch(
    compress_ratio,
    req_pool_indices,
    seq_lens,
    extend_lens,
    req_to_token,
    full_to_swa,
    swa_page_size,
    ring_size,
    num_q_tokens,
):
    """c4 CompressPlan/[num_c,16] + WritePlan/[num_w,8].
    Writes EVERY extend token to the state pool so overlap pages are populated.
    """
    device = seq_lens.device
    cr = int(compress_ratio)
    sps = int(swa_page_size)
    rs = int(ring_size)
    bs = int(seq_lens.shape[0])

    def cl(x):
        return (x // sps) * rs + (x % rs)

    comp = []  # (seq_len, ragged_id, read_page_0, read_page_1)
    wr = []    # (ragged_id, write_loc)
    ragged_off = 0
    for b in range(bs):
        seq_len = int(seq_lens[b].item())
        ext = int(extend_lens[b].item())
        pl = seq_len - ext
        rid = int(req_pool_indices[b].item())
        # The state pool is a paged ring: only ``ring_size`` slots exist per SWA
        # page, so writing every extend token (as this used to do) makes the
        # tokens of one page overwrite each other and leaves the pool holding
        # whichever token happened to land last. The native plan only writes the
        # tokens that later steps still need: the tail of the sequence and, for
        # the overlap (c4) layout, the last ``cr`` tokens of every SWA page.
        last_c_pos = (seq_len // cr) * cr
        first_w_pos = last_c_pos - cr
        for j in range(ext):
            pos = pl + j
            ragged_id = ragged_off + j
            do_write = pos >= first_w_pos or (pos % sps) >= (sps - cr)
            if do_write:
                raw = int(req_to_token[rid, pos].item())
                swa = int(full_to_swa[raw].item())
                wr.append((ragged_id, cl(swa)))
            if (pos + 1) % cr == 0:
                pos1 = pos
                pos0 = max(pos1 - cr, 0)
                r1 = int(req_to_token[rid, pos1].item())
                r0 = int(req_to_token[rid, pos0].item())
                s1 = int(full_to_swa[r1].item())
                s0 = int(full_to_swa[r0].item())
                comp.append((pos + 1, ragged_id, cl(s0) // cr, cl(s1) // cr))
        ragged_off += ext

    # Long prompts make several extend tokens map onto the same state-pool slot
    # (the pool is a paged ring) and a scatter with duplicate indices has
    # undefined behaviour. Keep the sequential last-token-wins semantics of the
    # native kernel by dropping the earlier writers here on the host: the device
    # path then needs no index-validating dedup, which is illegal during CUDA
    # graph capture (the recorded indices are not materialised yet).
    if wr:
        wr = list({wl: (rid, wl) for rid, wl in wr}.values())

    num_c = len(comp)
    num_w = len(wr)
    plan_c = torch.zeros(max(num_c, 1), 16, dtype=torch.uint8, device=device)
    plan_w = torch.zeros(max(num_w, 1), 8, dtype=torch.uint8, device=device)
    pc = plan_c.view(torch.int32)
    pw = plan_w.view(torch.int32)
    for i, (sl, rid, rp0, rp1) in enumerate(comp):
        pc[i, 0] = sl
        pc[i, 1] = rid
        pc[i, 2] = rp0
        pc[i, 3] = rp1
    for i, (rid, wl) in enumerate(wr):
        pw[i, 0] = rid
        pw[i, 1] = wl
    return plan_c[:num_c], plan_w[:num_w]


def _compress_forward_c4_torch(
    kv_score_buffer,   # (num_pages, 4, 4*head_dim)
    kv_score_input,    # (num_q, 4*head_dim)
    ape,               # (8, head_dim) after view(-1, head_dim)
    plan,
    *,
    head_dim,
):
    hd = int(head_dim)
    num_pages = kv_score_buffer.shape[0]
    last_dim = kv_score_buffer.shape[-1]
    buf_flat = kv_score_buffer.reshape(-1, last_dim)
    total_slots = buf_flat.shape[0]

    # Step 1: write kv_score_input into the state pool
    if total_slots > 0:
        if plan.is_decode:
            # [CG-CAPTURE-SAFE compress write]
            # Static-shape scatter (no boolean mask / nonzero / .item()) so this is
            # CUDA-graph-capturable. Boolean indexing (kv_score_input[valid]) calls
            # nonzero() -> data-dependent dynamic shape, illegal during graph capture
            # (caused a spurious multi-TiB OOM). In decode each request writes its
            # current KV-score row into its own in-range state slot (wl >= 0); clamp
            # for safety and scatter unconditionally, using torch.where so any wl < 0
            # row is a no-op (writes back the current value).
            praw = plan[1].view(torch.int32)
            wl = praw[:, 1].long().to(buf_flat.device)
            P = int(wl.shape[0])
            safe_wl = wl.clamp(0, total_slots - 1)
            cur = buf_flat[safe_wl]
            buf_flat[safe_wl] = torch.where(
                (wl >= 0).unsqueeze(1), kv_score_input[:P], cur
            )
        else:
            pw = plan[2]
            if pw.shape[0] > 0:
                # [CG-CAPTURE-SAFE extend compress write]
                # Static-shape scatter (no boolean-mask / nonzero / .any()) so the
                # MTP draft-extend CUDA-graph capture is legal. Boolean indexing
                # (buf_flat[wl[valid]] = kv_score_input[ridc[valid]]) calls nonzero()
                # -> data-dependent dynamic shape, illegal during graph capture and
                # the source of the spurious multi-hundred-GiB OOM under PD+MTP.
                # Invalid rows (wl<0 or out-of-range) are routed to an appended
                # scratch slot that is discarded, so they never corrupt real state
                # slots; valid rows keep their distinct write positions. Numerically
                # identical to the original masked scatter on the eager path.
                pwr = pw.view(torch.int32)
                rid = (pwr[:, 0].long() & 0xFFFF).to(buf_flat.device)
                wl = pwr[:, 1].long().to(buf_flat.device)
                valid = (wl >= 0) & (wl < total_slots)
                ridc = rid.clamp(min=0, max=kv_score_input.shape[0] - 1)
                tgt = torch.where(
                    valid, wl.clamp(0, total_slots - 1),
                    torch.full_like(wl, total_slots),
                )
                # Duplicate write slots are already resolved on the host by
                # _make_prefill_plan_c4_torch (last token wins), so no
                # index-validating dedup is needed here - such an op would abort
                # the MTP target-verify graph capture, where the indices computed
                # above are recorded but not yet materialised.
                padded = torch.cat(
                    [buf_flat, buf_flat.new_zeros(1, last_dim)], dim=0
                )
                padded[tgt] = kv_score_input[ridc]
                buf_flat.copy_(padded[:total_slots])

    # Step 2: compress
    pc = plan[1]
    N = pc.shape[0]
    if num_pages == 0 or N == 0:
        return kv_score_input.new_zeros(N, hd)

    dev = kv_score_buffer.device
    praw = pc.view(torch.int32)
    seq_len = praw[:, 0].to(torch.int64).to(dev)
    P = seq_len - 1
    rp0 = praw[:, 2].long().to(dev)
    rp1 = praw[:, 3].long().to(dev)
    v0 = (rp0 >= 0) & (rp0 < num_pages)
    v1 = (rp1 >= 0) & (rp1 < num_pages)
    rp0s = torch.where(v0, rp0, torch.zeros_like(rp0))
    rp1s = torch.where(v1, rp1, torch.zeros_like(rp1))

    # The state pool is a ring: within one 256-token page only ``ring_size``
    # slots exist, so during a long prefill the bulk write in step 1 overwrites
    # the slots that earlier compress groups need, and step 2 would read the
    # wrong tokens (garbage compressed KV, output varying with the ring offset).
    # Every token of a compress group is present in ``kv_score_input`` of this
    # very call, so read the group members directly by ragged id on the extend
    # path; the ring write above is only needed for later decode steps.
    row_missing = None
    if not plan.is_decode:
        num_q_rows = kv_score_input.shape[0]
        rid_c = (praw[:, 1].to(torch.int64) & 0xFFFF).to(dev)
        g_idx = torch.arange(4, device=dev)
        rows_ov = rid_c.unsqueeze(1) - 7 + g_idx.unsqueeze(0)
        rows_fr = rid_c.unsqueeze(1) - 3 + g_idx.unsqueeze(0)
        row_missing = (rows_ov < 0) | (rows_ov >= num_q_rows)
        x_in = kv_score_input.float()
        ov = x_in[rows_ov.clamp(0, max(num_q_rows - 1, 0)).reshape(-1)].view(
            -1, 4, 4 * hd
        )
        fr = x_in[rows_fr.clamp(0, max(num_q_rows - 1, 0)).reshape(-1)].view(
            -1, 4, 4 * hd
        )
        kv_ov = ov[:, :, 0:hd]
        sc_ov = ov[:, :, 2 * hd:3 * hd]
        kv_fr = fr[:, :, hd:2 * hd]
        sc_fr = fr[:, :, 3 * hd:4 * hd]
    else:
        prev = kv_score_buffer[rp0s]  # (N, 4, 4hd) overlap tokens P-7..P-4
        cur = kv_score_buffer[rp1s]   # (N, 4, 4hd) fresh tokens P-3..P

        kv_ov = prev[:, :, 0:hd].float()
        sc_ov = prev[:, :, 2 * hd:3 * hd].float()
        kv_fr = cur[:, :, hd:2 * hd].float()
        sc_fr = cur[:, :, 3 * hd:4 * hd].float()

    kv = torch.cat([kv_ov, kv_fr], dim=1)          # (N, 8, hd)
    ape2 = ape.reshape(-1, hd).float()             # (8, hd)
    sc = torch.cat([sc_ov, sc_fr], dim=1) + ape2.unsqueeze(0)

    k_idx = torch.arange(8, device=kv.device)
    pos_k = P.unsqueeze(1) - 7 + k_idx.unsqueeze(0)          # (N, 8) absolute positions
    invalid = pos_k < 0
    if row_missing is not None:
        ov_page_invalid = torch.cat(
            [row_missing, torch.zeros_like(row_missing)], dim=1
        )
    else:
        ov_page_invalid = (~v0).unsqueeze(1) & (k_idx.unsqueeze(0) < 4)
    invalid = invalid | ov_page_invalid
    sc = sc.masked_fill(invalid.unsqueeze(-1), torch.finfo(sc.dtype).min)

    weights = torch.softmax(sc, dim=1)
    out = (weights * kv).sum(dim=1)                # (N, hd)

    if plan.is_decode:
        is_bnd = (seq_len % 4 == 0).unsqueeze(-1)
        out = torch.where(is_bnd, out, torch.zeros_like(out))

    return out.to(kv_score_input.dtype)


def _fused_hc_head_torch(x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps):
    import torch.nn.functional as F

    shape, dtype = x.size(), x.dtype
    if shape[0] == 0:
        return torch.empty((0, shape[-1]), dtype=dtype, device=x.device)

    x_flat = x.flatten(1).float()
    rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + norm_eps)
    mixes = F.linear(x_flat, hc_fn.float()) * rsqrt
    pre = torch.sigmoid(mixes * hc_scale.float() + hc_base.float()) + hc_eps
    y = torch.sum(pre.unsqueeze(-1) * x_flat.view(shape), dim=1)
    return y.to(dtype)


def _fused_hc_head_kunlun(x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps):
    """Kunlun-native fused HC Head via ``kunlun_ops.fused_dpsk_v4_hc_head_nofc``.

    Step 1: GEMM (linear) — done separately (nofc = no FC in the kunlun op)
    Step 2: ``fused_dpsk_v4_hc_head_nofc`` fuses rmsnorm rsqrt + sigmoid gating + weighted sum
    """
    shape, dtype = x.size(), x.dtype
    if shape[0] == 0:
        return torch.empty((0, shape[-1]), dtype=dtype, device=x.device)

    hc_mult = shape[1]
    hidden_size = shape[2]

    # Step 1: GEMM (linear) — produce fp32 gemm_out [B, hc_mult]
    x_flat = x.flatten(1).float()
    gemm_out = F.linear(x_flat, hc_fn.float())  # [B, hc_mult] fp32

    # Step 2: fused rmsnorm + sigmoid + weighted_sum via kunlun native op
    hs_flat = x.contiguous()  # [B, hc_mult, hidden_size]
    out = torch.empty((shape[0], hidden_size), dtype=hs_flat.dtype, device=x.device)

    # Ensure hc_scale/hc_base are on the right device
    scale = hc_scale.to(x.device)
    base = hc_base.to(x.device)


    kunlun_ops.fused_dpsk_v4_hc_head_nofc(
        hs_flat,       # [B, hc_mult, hidden_size] bf16
        gemm_out,      # [B, hc_mult] fp32
        scale,         # [1] fp32
        base,          # [1] fp32
        out,           # [B, hidden_size] bf16
        hidden_size,   # int
        norm_eps,      # float
        hc_eps,        # float
        hc_mult,       # int
    )
    return out.to(dtype)


def patch_hchead_kernels():
    import logging, sys
    import sglang.srt.layers.mhc_head as _hh
    original = getattr(_hh, "fused_hc_head", None)
    _hh.fused_hc_head = _fused_hc_head_kunlun
    if original is not None:
        for mn, m in list(sys.modules.items()):
            if m is None or not mn.startswith("sglang."):
                continue
            ns = getattr(m, "__dict__", None)
            if not ns:
                continue
            for sym, val in list(ns.items()):
                if val is original:
                    setattr(m, sym, _fused_hc_head_kunlun)
    logging.getLogger(__name__).info(
        "sglang-kunlun: patched mhc_head.fused_hc_head"
        " -> kunlun fused_dpsk_v4_hc_head_nofc"
    )


# ---------------------------------------------------------------------------
# DSV4 c4 indexer MQA logits (upstream fp8_paged_mqa_logits_torch) - Kunlun-safe
# Monkeypatched into sglang.srt.layers.attention.dsv4.indexer at install().
# Fixes: (1) accept 2-D seq_lens (batch,1); (2) fp8->f32 via LUT (no device cast).
# ---------------------------------------------------------------------------

_KUNLUN_INDEXER_E4M3_LUT = {}


def _kunlun_indexer_e4m3_decode(x):
    """Decode float8_e4m3fn (or its uint8 byte view) to float32 via a CPU-built
    256-entry LUT indexed on-device (Kunlun XPU has no device-side fp8->f32 cast)."""
    if x.dtype != torch.uint8:
        x = x.view(torch.uint8)
    dev = x.device
    key = str(dev)
    lut = _KUNLUN_INDEXER_E4M3_LUT.get(key)
    if lut is None:
        lut = (
            torch.arange(256, dtype=torch.uint8)
            .view(torch.float8_e4m3fn)
            .to(torch.float32)
            .to(dev)
        )
        _KUNLUN_INDEXER_E4M3_LUT[key] = lut
    return lut[x.long()]


def _fp8_paged_mqa_logits_torch_kunlun(
    q_fp8,
    kvcache_fp8,
    weight,
    seq_lens,
    page_table,
    deep_gemm_metadata,
    max_seq_len,
    clean_logits=True,
):
    """Pure-torch Kunlun-safe replacement for indexer.fp8_paged_mqa_logits_torch.

    This is the base torch fallback (LUT-based fp8 dequant + torch.bmm).
    The kunlun native op dispatch (decode/extend) lives in
    ``_c4a_paged_mqa_logits_kunlun``, which is installed on top of this one
    by ``patch_indexer_fused_kernels()``.
    """
    import torch.nn.functional as F
    import sglang.srt.layers.attention.dsv4.indexer as _idx

    _arange_cache = _idx._arange_cache

    if seq_lens.dim() == 2 and seq_lens.shape[-1] == 1:
        seq_lens = seq_lens.squeeze(-1)
    batch_size, _, num_heads, head_dim = q_fp8.shape
    block_size = kvcache_fp8.shape[1]

    assert head_dim == 128
    assert block_size == 64
    assert q_fp8.shape == (batch_size, 1, num_heads, head_dim)
    assert kvcache_fp8.shape[1:] == (block_size, 1, head_dim + 4)
    assert weight.shape == (batch_size, num_heads)
    assert seq_lens.shape == (batch_size,)
    assert page_table.shape[0] == batch_size
    assert not clean_logits

    max_num_pages = page_table.shape[1]
    SCALE_OFFSET = block_size * head_dim
    total_dim = block_size * (head_dim + 4)

    kvcache_flat = kvcache_fp8.view(-1, total_dim)
    pages_clamped = page_table.clamp(min=0)
    kvcache_gathered = kvcache_flat[pages_clamped]

    kv_values_raw = kvcache_gathered[..., :SCALE_OFFSET].contiguous()
    kv_values = _kunlun_indexer_e4m3_decode(kv_values_raw)
    kv_values = kv_values.reshape(batch_size, max_num_pages * block_size, head_dim)

    kv_scales_raw = kvcache_gathered[..., SCALE_OFFSET:].contiguous()
    kv_scales = kv_scales_raw.view(dtype=torch.float32)
    kv_scales = kv_scales.reshape(batch_size, max_num_pages * block_size)

    q_float = _kunlun_indexer_e4m3_decode(q_fp8[:, 0])
    scores = torch.bmm(kv_values, q_float.transpose(1, 2))
    scores = F.relu(scores)
    scores = scores * weight.unsqueeze(1)
    scores = scores.sum(dim=2)
    scores = scores * kv_scales

    padded_seq_len = max_num_pages * block_size
    arange_key = f"arange_{padded_seq_len}_{scores.device}"
    if arange_key not in _arange_cache:
        _arange_cache[arange_key] = torch.arange(padded_seq_len, device=scores.device)
    positions = _arange_cache[arange_key].unsqueeze(0)
    valid_mask = positions < seq_lens.unsqueeze(1)
    scores = scores.masked_fill(~valid_mask, 0.0)

    if padded_seq_len < max_seq_len:
        scores = F.pad(scores, (0, max_seq_len - padded_seq_len), value=0.0)
    else:
        scores = scores[:, :max_seq_len]
    return scores


def patch_indexer_kernels():
    """Monkeypatch indexer.fp8_paged_mqa_logits_torch with the Kunlun-safe version."""
    import logging
    import sglang.srt.layers.attention.dsv4.indexer as _idx

    _idx.fp8_paged_mqa_logits_torch = _fp8_paged_mqa_logits_torch_kunlun
    logging.getLogger(__name__).info(
        "sglang-kunlun: patched dsv4.indexer.fp8_paged_mqa_logits_torch -> Kunlun torch"
    )


# ---------------------------------------------------------------------------
# ContextVar to propagate ForwardMode into fp8_paged_mqa_logits_torch_kunlun.
# The function is called from forward_c4_indexer which has forward_batch, but
# the patched function's signature does not include it.  We inject it via a
# ContextVar (same pattern as flash_mla_shim._FORWARD_CONTEXT).
# ---------------------------------------------------------------------------

_C4A_INDEXER_CONTEXT: contextvars.ContextVar = contextvars.ContextVar(
    "kunlun_c4a_indexer_forward", default=None
)


def _install_c4a_indexer_forward_context() -> None:
    """Monkey-patch C4IndexerBackendMixin.forward_c4_indexer to inject a
    Kunlun context dict containing the ForwardMode before each logits call.

    The context is consumed by _fp8_paged_mqa_logits_torch_kunlun to decide
    whether to use the paged decode op or the non-paged extend op.
    """
    from sglang.srt.layers.attention.dsv4.indexer import C4IndexerBackendMixin

    if getattr(C4IndexerBackendMixin, "_kunlun_c4a_indexer_patched", False):
        return

    original_forward = C4IndexerBackendMixin.forward_c4_indexer

    @functools.wraps(original_forward)
    def forward_with_context(self, x, q_lora, c4_indexer, forward_batch, *args, **kwargs):
        logical_mode = getattr(
            forward_batch, "actual_forward_mode", forward_batch.forward_mode
        )
        is_extend_flag = logical_mode.is_extend_without_speculative()
        context = {
            "is_extend": is_extend_flag,
            # decode / target_verify / draft_extend / idle all use the paged op
            "is_decode": not is_extend_flag,
            # extend_seq_lens_cpu needed to build qlod for extend path
            "extend_seq_lens_cpu": getattr(forward_batch, "extend_seq_lens_cpu", None),
        }
        token = _C4A_INDEXER_CONTEXT.set(context)
        try:
            return original_forward(self, x, q_lora, c4_indexer, forward_batch, *args, **kwargs)
        finally:
            _C4A_INDEXER_CONTEXT.reset(token)

    C4IndexerBackendMixin.forward_c4_indexer = forward_with_context
    C4IndexerBackendMixin._kunlun_c4a_indexer_patched = True


_ALIGN_1MB_KEEP = []

def _realign_1mb(t):
    """Return a 1MiB-aligned copy-target view (zeros) with same shape/dtype/device.
    XPU mooncake/peermem requires registered buffers to be 1MiB-aligned; small
    DSV4 compress-state / indexer buffers are otherwise sub-aligned and fail
    ibv_reg_mr with -202."""
    import torch
    try:
        if t is None or not t.is_cuda:
            return t
        align = 1 << 20
        if not t.is_contiguous():
            return t
        shape = t.shape
        dtype = t.dtype
        dev = t.device
        itb = t.element_size()
        numel = t.numel()
        pad = 2 * align // itb  # room for start-align offset + reg-time 1MiB len round-up
        flat = torch.zeros(numel + pad, dtype=dtype, device=dev)
        offb = (-flat.data_ptr()) % align
        if offb % itb != 0:
            return t
        off = offb // itb
        v = flat.narrow(0, off, numel).view(shape)
        if v.numel() != numel or tuple(v.shape) != tuple(shape):
            return t
        # Record the logical [off, numel) slice on the storage owner so code that
        # walks tensor._base down to `flat` (e.g. flash_mla_shim) can recover the
        # real KV region instead of seeing the padded flat.
        try:
            flat._kunlun_logical = (int(off), int(numel))
        except Exception:
            pass
        _ALIGN_1MB_KEEP.append(flat)
        return v
    except Exception:
        return t


def _patch_1mb_aligned_buffers():
    """Force DSV4 KV / indexer / compress-state buffers to be 1MiB-aligned at
    allocation so Mooncake RDMA registration succeeds on XPU with
    1 MiB-aligned per-layer KV buffers."""
    import logging
    log = logging.getLogger(__name__)
    try:
        from sglang.srt.mem_cache import deepseek_v4_memory_pool as _mp
    except Exception as exc:
        log.info("sglang-kunlun[1mb]: mem pool import skip (%s)", exc)
        return

    # 1) main KV pool create_buffer
    _KV = _mp.DeepSeekV4SingleKVPool
    if not getattr(_KV, "_kunlun_1mb_patched", False):
        _oc = _KV.create_buffer
        def _cb(self, *, num_pages):
            return _realign_1mb(_oc(self, num_pages=num_pages))
        _KV.create_buffer = _cb
        _KV._kunlun_1mb_patched = True

    # 2) indexer pool buffers (realign after __init__)
    _IX = getattr(_mp, "DeepSeekV4IndexerPool", None)
    if _IX is not None and not getattr(_IX, "_kunlun_1mb_patched", False):
        _oi = _IX.__init__
        def _ii(self, *a, **k):
            _oi(self, *a, **k)
            b = getattr(self, "index_k_with_scale_buffer", None)
            if isinstance(b, list):
                self.index_k_with_scale_buffer = [_realign_1mb(x) for x in b]
        _IX.__init__ = _ii
        _IX._kunlun_1mb_patched = True

    # 3) compress-state pool kv_score buffer
    try:
        from sglang.srt.mem_cache import deepseek_v4_compress_state as _cs
        _CS = _cs.CompressStatePool
        _KVS = _cs.KVAndScore
        if not getattr(_CS, "_kunlun_1mb_patched", False):
            _oa = _CS._alloc_kv_score_buffer
            def _na(self, **kw):
                _oa(self, **kw)
                ks = self.kv_score_buffer.kv_score
                self.kv_score_buffer = _KVS(_realign_1mb(ks))
            _CS._alloc_kv_score_buffer = _na
            _CS._kunlun_1mb_patched = True
    except Exception as exc:
        log.info("sglang-kunlun[1mb]: compress-state patch skip (%s)", exc)

    log.info("sglang-kunlun: patched DSV4 KV/indexer/compress-state -> 1MiB-aligned "
             "alloc")


def patch_dsv4_swa_quant_pack():
    """Replace CP-path SWA-KV fp8 pack triton kernel with a torch impl.

    Mirrors ``nsa/quant_k_cache_v4.quant_to_nope_fp8_rope_bf16_pack_triton``:
    when the KV cache dtype is bf16/fp16, skip fp8 quantization entirely and
    just cast the input to the cache dtype (no separate rope split, no scale).
    The stock triton kernel has no XPU backend
    ("0 compatible backends for target cuda").

    Returns:
        None.
    """
    import logging
    import torch
    log = logging.getLogger(__name__)
    try:
        from sglang.srt.layers.attention.dsv4 import quant_k_cache as _qk
        import sglang.srt.layers.attention.dsv4.index_buf_accessor as _iba
    except Exception as exc:
        log.info("sglang-kunlun[swa_pack]: import skip (%s)", exc)
        return

    import dataclasses

    @dataclasses.dataclass
    class _NopeFp8RopeBf16PackKunlun:
        k_nope_fp8: torch.Tensor
        k_rope_bf16: torch.Tensor
        scale_k_nope_ue8m0: torch.Tensor
        kv_cache_dtype: torch.dtype = None

        def __post_init__(self):
            if self.kv_cache_dtype is None:
                self.kv_cache_dtype = self.k_nope_fp8.dtype
            if self.kv_cache_dtype in (torch.bfloat16, torch.float16):
                assert self.k_nope_fp8.shape[-1] == 448 + 64
                assert self.k_rope_bf16 is None
                assert self.scale_k_nope_ue8m0 is None
                assert self.k_nope_fp8.dtype is self.kv_cache_dtype
            else:
                assert self.k_nope_fp8.shape[-1] == 448
                assert self.k_rope_bf16.shape[-1] == 64
                assert self.scale_k_nope_ue8m0.shape[-1] == 7

        def slice_pack(self, _slice):
            """Return a new pack containing only the rows selected by ``_slice``."""
            is_half_cache = self.kv_cache_dtype in (torch.bfloat16, torch.float16)
            return _NopeFp8RopeBf16PackKunlun(
                k_nope_fp8=self.k_nope_fp8[_slice],
                k_rope_bf16=self.k_rope_bf16[_slice] if not is_half_cache else None,
                scale_k_nope_ue8m0=self.scale_k_nope_ue8m0[_slice] if not is_half_cache else None,
                kv_cache_dtype=self.kv_cache_dtype,
            )

    def _pack_torch(k_bf16):
        _n, hidden = k_bf16.shape
        assert hidden == 512
        kv_cache_dtype = k_bf16.dtype
        if kv_cache_dtype in (torch.bfloat16, torch.float16):
            return _NopeFp8RopeBf16PackKunlun(
                k_nope_fp8=k_bf16.to(kv_cache_dtype),
                k_rope_bf16=None,
                scale_k_nope_ue8m0=None,
            )
        raise NotImplementedError("Only support bf16/fp16 by now.")

    _qk.quant_to_nope_fp8_rope_bf16_pack_triton = _pack_torch
    try:
        from sglang.srt.layers.attention import deepseek_v4_backend as _bk

        _bk.quant_to_nope_fp8_rope_bf16_pack_triton = _pack_torch
    except Exception as exc:
        log.info("sglang-kunlun[swa_pack]: deepseek_v4_backend patch skip (%s)", exc)
    try:
        from sglang.srt.layers.attention import deepseek_v4_backend_hip_radix as _bk_hip

        _bk_hip.quant_to_nope_fp8_rope_bf16_pack_triton = _pack_torch
    except Exception as exc:
        log.info("sglang-kunlun[swa_pack]: deepseek_v4_backend_hip_radix patch skip (%s)", exc)
    try:
        from sglang.srt.layers.attention.dsv4 import compressor as _compressor_mod

        _compressor_mod.quant_to_nope_fp8_rope_bf16_pack_triton = _pack_torch
    except Exception as exc:
        log.info("sglang-kunlun[swa_pack]: compressor.py patch skip (%s)", exc)
    try:
        from sglang.srt.layers.attention.dsv4 import compressor_v2 as _compressor_v2_mod

        _compressor_v2_mod.quant_to_nope_fp8_rope_bf16_pack_triton = _pack_torch
    except Exception as exc:
        log.info("sglang-kunlun[swa_pack]: compressor_v2.py patch skip (%s)", exc)
    log.info("sglang-kunlun: patched quant_to_nope_fp8_rope_bf16_pack_triton "
             "-> torch (bf16/fp16 direct pass-through)")

    # ------------------------------------------------------------------
    # NopeFp8RopeBf16Pack / SetKAndS: the upstream dataclass has no
    # kv_cache_dtype field and its __post_init__/consumers hard-assume real
    # k_rope_bf16/scale_k_nope_ue8m0 tensors (no None support). Since
    # _pack_torch above now returns None for both under bf16/fp16, patch the
    # dataclass (add kv_cache_dtype + conditional asserts, mirrors
    # index_buf_accessor_v4.NopeFp8RopeBf16Pack) and the
    # triton/torch consumer (direct set_k_and_s_v4 write, no rope/scale
    # split) to match.
    # ------------------------------------------------------------------

    def _set_k_and_s_kunlun(buf, loc, nope_fp8_rope_bf16_pack, page_size):
        k_val = nope_fp8_rope_bf16_pack.k_nope_fp8
        assert k_val.dtype in (torch.bfloat16, torch.float16), \
            f"in this kernel, kv dtype is bf16/fp16, got {k_val.dtype}"
        # TEMP FIX: upstream _pack_torch doesn't receive the real
        # kv_cache_dtype (quant_to_nope_fp8_rope_bf16_pack_triton
        # gets it from token_to_kv_pool.store_dtype; the case1 shim infers it
        # from the input tensor's own dtype, which is wrong when the input is
        # bf16 but the cache is fp16). Force-cast here to match buf's dtype
        # until the root cause (kv_cache_dtype plumbing in _pack_torch) is
        # fixed.
        if k_val.dtype != buf.dtype:
            k_val = k_val.to(buf.dtype)
        num_pages = buf.shape[0]
        max_valid_loc = num_pages * page_size - 1
        loc_safe = loc.clamp(min=0, max=max_valid_loc) if loc.numel() > 0 else loc

        torch.ops.xspeedgate_ops.set_k_and_s_v4(buf, loc_safe, k_val, page_size)

    _iba.NopeFp8RopeBf16Pack = _NopeFp8RopeBf16PackKunlun
    _iba._set_k_and_s_triton = _set_k_and_s_kunlun
    log.info("sglang-kunlun: patched NopeFp8RopeBf16Pack/_set_k_and_s_triton -> "
             "kunlun bf16/fp16 direct pass-through")


def patch_dsv4_fused_store_cache():
    """Route SWA fused store to the bf16 kunlun fused op set_k_and_s_v4.

    With SGLANG_OPT_USE_FUSED_STORE_CACHE, store_cache calls
    set_swa_key_buffer_radix_fused -> SingleKVPool.set_key_buffer_fused ->
    jit_kernel.dsv4.fused_store_cache (tvm/tilelang JIT, no XPU backend). Under
    bf16 KV we replace it with the graph-safe kunlun fused store
    torch.ops.xspeedgate_ops.set_k_and_s_v4 (same op used on the non-CP path),
    which avoids the fp8 pack entirely.

    Returns:
        None.
    """
    import logging
    import torch
    log = logging.getLogger(__name__)
    try:
        from sglang.jit_kernel import dsv4 as _jk
        from sglang.srt.mem_cache import deepseek_v4_memory_pool as _mp
    except Exception as exc:
        log.info("sglang-kunlun[fused_store]: import skip (%s)", exc)
        return
    _orig = getattr(_jk, "fused_store_cache", None)

    def _fused_store(input, cache, indices, page_size, type="flashmla"):
        if cache.dtype in (torch.bfloat16, torch.float16):
            kv_out = input.to(cache.dtype).contiguous()
            npages = cache.shape[0]
            loc = indices.to(torch.int64).clamp_(0, npages * page_size - 1)
            torch.ops.xspeedgate_ops.set_k_and_s_v4(cache, loc, kv_out, page_size)
            return
        return _orig(input=input, cache=cache, indices=indices,
                     page_size=page_size, type=type)

    _jk.fused_store_cache = _fused_store
    if hasattr(_mp, "fused_store_cache"):
        _mp.fused_store_cache = _fused_store
    log.info("sglang-kunlun: patched fused_store_cache -> set_k_and_s_v4 "
             "(bf16 SWA fused store)")


def patch_dsv4_mtp_verify_buffers():
    """Provide a no-op ``update_verify_buffers_to_fill_after_draft`` for the DSV4
    compressed attention backend under EAGLE-v2 MTP.

    ``base_attn_backend`` raises ``NotImplementedError`` for this method; the DSV4
    backend does not override it, so EAGLE-v2 ``verify()`` crashes. DSV4 also does
    not override ``get_verify_fill_after_draft_buffers`` (base returns
    ``[None, None]``), i.e. there are no draft-dependent verify buffers to patch,
    and DSV4 rebuilds its compressed-attention metadata from live seq_lens/positions
    on every forward (incl. the verify forward). So a no-op is correct here, matching
    the Triton backend's own ``pass`` implementation.
    """
    import logging
    log = logging.getLogger(__name__)
    try:
        from sglang.srt.layers.attention import deepseek_v4_backend as _bk
    except Exception as exc:
        log.info("sglang-kunlun[mtp_verify]: import skip (%s)", exc)
        return

    def _noop_update(self, spec_info, cuda_graph_bs=None):
        return None

    patched = []
    for cls_name in ("DeepseekV4AttnBackend", "DeepseekV4MultiStepBackend"):
        cls = getattr(_bk, cls_name, None)
        if cls is None:
            continue
        if getattr(cls, "_kunlun_mtp_verify_patched", False):
            continue
        cls.update_verify_buffers_to_fill_after_draft = _noop_update
        cls._kunlun_mtp_verify_patched = True
        patched.append(cls_name)
    log.info("sglang-kunlun: patched %s.update_verify_buffers_to_fill_after_draft "
             "-> no-op (EAGLE-v2 MTP verify)", patched)

def patch_dsv4_mask_topk_torch():
    """Replace the DSV4 MoE ``mask_topk_ids`` CUDA JIT with a pure-torch, graph-safe
    equivalent.

    ``_mask_topk_ids_padded_region`` takes the ``_is_cuda`` branch on Kunlun (which
    masquerades as CUDA) and calls ``jit_kernel.dsv4.moe.mask_topk_ids`` -> tvm_ffi
    ``load_inline`` -> compiles ``#include <concepts>`` which fails on gcc-9
    ("fatal error: concepts: No such file or directory"). Triggered whenever
    ``num_token_non_padded`` is set (e.g. deepep dispatch padding on the PD prefill
    CP path). The op just masks rows >= num_token_non_padded to -1; we do it in
    torch (static-shape ``where`` + in-place ``copy_``, graph-capturable)."""
    import logging
    import torch
    log = logging.getLogger(__name__)

    def _mask_topk_ids_torch(topk_ids, num_token_non_padded):
        # native 优先 (wheel 21d7e64+): mask_topk_ids_padded_region 原地写
        # [num_tokens, topk] int32; num_token_non_padded 为标量 int32 tensor。
        try:
            if isinstance(num_token_non_padded, torch.Tensor):
                if num_token_non_padded.numel() != 1:
                    raise ValueError("num_token_non_padded must be scalar")
                torch.ops.xspeedgate_ops.mask_topk_ids_padded_region(
                    topk_ids, num_token_non_padded)
            else:
                torch.ops.xspeedgate_ops.mask_topk_ids_padded_region(
                    topk_ids, torch.as_tensor(int(num_token_non_padded),
                                              dtype=torch.int32,
                                              device=topk_ids.device))
            return
        except Exception:
            pass
        try:
            torch.ops.xspeedgate_ops._mask_topk_ids_torch(topk_ids, num_token_non_padded)
            return
        except Exception:
            pass
        idx = torch.arange(topk_ids.shape[0], device=topk_ids.device).unsqueeze(-1)
        new = torch.where(idx < num_token_non_padded, topk_ids,
                          torch.full_like(topk_ids, -1))
        topk_ids.copy_(new)

    patched = []
    # patch the symbol bound in topk (call site) + the source module
    try:
        from sglang.srt.layers.moe import topk as _topk
        if getattr(_topk, "mask_topk_ids", None) is not None:
            _topk.mask_topk_ids = _mask_topk_ids_torch
            patched.append("topk.mask_topk_ids")
    except Exception as exc:
        log.info("sglang-kunlun[mask_topk]: topk import skip (%s)", exc)
    try:
        from sglang.jit_kernel.dsv4 import moe as _jm
        _jm.mask_topk_ids = _mask_topk_ids_torch
        patched.append("jit_kernel.dsv4.moe.mask_topk_ids")
    except Exception as exc:
        log.info("sglang-kunlun[mask_topk]: jit moe import skip (%s)", exc)
    log.info("sglang-kunlun: patched %s -> torch (avoid <concepts> JIT)", patched)


def patch_dsv4_c128_page_indices_init():
    """Mask the uninitialised tail of ``c128_page_indices`` to -1.

    ``dsv4/metadata_kernel.py`` allocates the page-index table with
    ``torch.empty(bs, c128_max_seq_len)`` and its Triton kernel only fills the
    ``seq_len // 128`` entries a row actually has. On the NSA prefill
    context-parallel path some rows are never written at all (padded queries), so
    they keep whatever the allocator handed out - typically old float ``-inf``
    bits, i.e. ``-8388608`` read as int32. Those bogus page ids reach the Kunlun
    compressed-attention op, which then reads unrelated cache slots, so a long
    prompt produces degenerate text depending on the KV placement of the request.
    Mask every entry past a row's valid length to -1 (the "no page" marker).
    """
    import logging
    import torch
    log = logging.getLogger(__name__)

    try:
        from sglang.srt.layers.attention import deepseek_v4_backend as _b
    except Exception as exc:  # pragma: no cover - import guard
        log.info("sglang-kunlun[c128_meta]: import skip (%s)", exc)
        return

    orig = getattr(_b, "_init_compression_metadata_triton", None)
    if orig is None or getattr(orig, "_kunlun_c128_masked", False):
        return

    def _wrapped(*args, **kwargs):
        out = orig(*args, **kwargs)
        page_indices = out[8]
        seq_lens_raw = out[6]
        if page_indices is not None and page_indices.numel():
            cols = torch.arange(page_indices.shape[1], device=page_indices.device)
            valid = cols.unsqueeze(0) < seq_lens_raw.to(torch.int64).unsqueeze(1)
            page_indices.copy_(
                torch.where(valid, page_indices, torch.full_like(page_indices, -1))
            )
        return out

    _wrapped._kunlun_c128_masked = True
    _b._init_compression_metadata_triton = _wrapped
    log.info("sglang-kunlun: masked c128_page_indices tail to -1")


def patch_deepseekv4_toolcall_detector() -> None:
    """Robustly parse what the P800 w8a8_int8 checkpoint actually emits for tool
    calls (loose parsing), because the "image-aligned" grammar-force approach does
    NOT work for this checkpoint (verified):
      * tool_choice=auto: sglang's structural tag only constrains AFTER the model
        emits the ``<｜DSML｜tool_calls>`` trigger, but this checkpoint never emits
        that trigger voluntarily (it outputs bare JSON), so auto stays unconstrained
        and yields no tool_calls under the stock wrapper-only parser;
      * tool_choice=required emits a bare ``<｜DSML｜invoke ...>`` (invoke-only
        structural tag, no wrapper), which the stock wrapper-only parser also drops.
    So we override the non-stream parse to accept (1) wrapper-less invoke blocks and
    (2) a bare / preamble-embedded JSON object whose function name matches an
    available tool. Streaming already scans invoke blocks directly. sglang untouched.
    """
    import json as _json
    import logging as _logging
    import os as _os
    import re as _re

    log = _logging.getLogger(__name__)
    if _os.environ.get("SGLANG_KUNLUN_ENABLE_LOOSE_TOOLCALL") != "1":
        log.info(
            "sglang-kunlun[toolcall]: loose-parse OFF (stock parser); "
            "set SGLANG_KUNLUN_ENABLE_LOOSE_TOOLCALL=1 to enable"
        )
        return
    try:
        from sglang.srt.function_call.deepseekv4_detector import DeepSeekV4Detector
        from sglang.srt.function_call.core_types import StreamingParseResult
    except Exception as exc:  # noqa: BLE001
        log.warning("sglang-kunlun[toolcall]: import skip (%s)", exc)
        return

    _orig_detect = DeepSeekV4Detector.detect_and_parse
    _orig_has = DeepSeekV4Detector.has_tool_call

    def _kunlun_detect_and_parse(self, text, tools):
        # (1) DSML invoke blocks, wrapper optional
        try:
            invoke_iter = list(_re.finditer(self.invoke_regex, text, _re.DOTALL))
        except Exception:  # noqa: BLE001
            invoke_iter = []
        if invoke_iter:
            head = text[: invoke_iter[0].start()].replace(self.bot_token, "")
            normal_text = head.rstrip().removesuffix("\n\n")
            calls = []
            for m in invoke_iter:
                try:
                    name, body, _complete = self._unpack_invoke_match(m)
                    args = self._parse_parameters_from_xml(body)
                    match_result = {"name": name, "parameters": _json.loads(args)}
                    calls.extend(self.parse_base_json(match_result, tools))
                except Exception as e:  # noqa: BLE001
                    log.warning("sglang-kunlun[toolcall]: invoke parse skip (%s)", e)
            if calls:
                return StreamingParseResult(normal_text=normal_text, calls=calls)

        # (2) bare / preamble-embedded JSON: {"function"|"name": <tool>,
        # "arguments"|"parameters": {...}}. Extract the FIRST balanced {...} span
        # (depth-matched) so a leading preamble or a stray trailing brace is tolerated.
        lb = text.find("{")
        if lb != -1:
            depth = 0
            end = -1
            for i in range(lb, len(text)):
                c = text[i]
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        end = i
                        break
            if end != -1:
                cand = text[lb : end + 1]
                try:
                    obj = _json.loads(cand)
                except Exception:  # noqa: BLE001
                    obj = None
                if isinstance(obj, dict):
                    name = obj.get("name") or obj.get("function")
                    args = obj.get("arguments")
                    if args is None:
                        args = obj.get("parameters")
                    tool_names = {t.function.name for t in tools} if tools else set()
                    if name in tool_names:
                        match_result = {"name": name, "parameters": args or {}}
                        calls = self.parse_base_json(match_result, tools)
                        if calls:
                            normal_text = text[:lb].rstrip().removesuffix("\n\n")
                            return StreamingParseResult(
                                normal_text=normal_text, calls=calls
                            )

        # (3) stock behaviour (full wrapper form, or genuinely no tool call)
        return _orig_detect(self, text, tools)

    def _kunlun_has_tool_call(self, text):
        if _orig_has(self, text):
            return True
        return (
            "{" in text
            and ('"function"' in text or '"name"' in text)
            and ('"arguments"' in text or '"parameters"' in text)
        )

    DeepSeekV4Detector.detect_and_parse = _kunlun_detect_and_parse
    DeepSeekV4Detector.has_tool_call = _kunlun_has_tool_call
    log.info(
        "sglang-kunlun[toolcall]: patched DeepSeekV4Detector "
        "(wrapper-less invoke + bare/embedded-JSON tool calls)"
    )


def patch_deepseekv4_reasoning_lazy_close() -> None:
    """Make the DeepSeek-V4 *reasoning* parser tolerate this checkpoint's habit of
    emitting a reasoning preamble that ends with a bare ``</think>`` but has NO
    opening ``<think>`` (notably on tool-result follow-up turns).

    Stock ``_DeepSeekV3Detector`` only enters reasoning mode when it sees
    ``<think>`` (force_reasoning=False), so a stray ``</think>`` leaks into
    ``content``. We add a "lazy close" rule to the one-shot path: if the text
    has ``</think>`` but no ``<think>`` and we're not already in reasoning, split
    on ``</think>`` (prefix -> reasoning_content, suffix -> clean content). When
    no ``</think>`` is present the text is left as normal content unchanged, so
    ordinary answers are unaffected. sglang source untouched (monkeypatch).
    """
    import logging as _logging

    log = _logging.getLogger(__name__)
    try:
        from sglang.srt.parser.reasoning_parser import (
            ReasoningParser,
            StreamingParseResult,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("sglang-kunlun[reasoning]: import skip (%s)", exc)
        return

    cls = ReasoningParser.DetectorMap.get("deepseek-v4")
    if cls is None:
        log.warning("sglang-kunlun[reasoning]: no deepseek-v4 detector to patch")
        return

    _orig_detect = cls.detect_and_parse

    def _lazy_detect_and_parse(self, text):
        if (
            not getattr(self, "_in_reasoning", False)
            and self.think_start_token not in text
            and self.think_end_token in text
        ):
            reasoning_text, _sep, normal_text = text.partition(self.think_end_token)
            return StreamingParseResult(
                normal_text=normal_text, reasoning_text=reasoning_text
            )
        return _orig_detect(self, text)

    cls.detect_and_parse = _lazy_detect_and_parse
    log.info(
        "sglang-kunlun[reasoning]: patched deepseek-v4 reasoning detector "
        "(lazy </think> close, no leading <think> required)"
    )
