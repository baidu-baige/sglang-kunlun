# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun adapter for ``sgl_kernel.flash_mla``.

DeepSeek-V4 compressed attention (``DeepseekV4AttnBackend``) calls three
symbols from ``sgl_kernel.flash_mla``:

  * ``get_mla_metadata()``          -> a ``FlashMLASchedMeta`` sentinel
  * ``flash_mla_with_kvcache(...)`` -> sparse SWA(+c4/c128) MLA attention
                                       (used on both decode AND short-prompt
                                       extend paths)
  * ``flash_mla_sparse_fwd(...)``   -> sparse prefill attention over a
                                       pre-gathered bf16 workspace

``flash_mla_sparse_fwd`` has one implementation: the direct xspeedgate sparse
adapter. ``shims/glm53_attn.py`` imports that same function object for wiring;
there is no per-call dispatcher, backend selector, circuit breaker or fallback.

On Kunlun the CUDA ``sgl_kernel`` build is unavailable. Decode calls are routed
to ``kunlun_ops.hybrid_attention``, whose SWA + compressed-cache semantics match
DSV4's sparse invocation. Sparse prefill calls xspeedgate directly with valid-prefix indices. The
pure-torch reference below remains for decode compatibility. The reference mirrors
``python/sglang/test/kits/attention_unittest/attention_methods/dsv4_attention.py``
(``_pure_torch_dsv4_combined_reference``), which is validated against the HF
DeepSeek-V4 reference and the real flash_mla kernel:

  per query:
    keys = [ dequant(SWA keys) ; dequant(compressed c4/c128 keys) ]   (bf16, 512-d)
    scores = (q @ keys.T) * scale                                     (per head)
    scores_with_sink = concat([scores, attn_sink_per_head])
    probs = softmax(scores_with_sink)[:, :-1]
    out   = probs @ keys                                              (512-d)

The FP8 dequant reuses the local ``dequantize_k_cache_paged`` (v4 layout).
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import sys
from typing import Optional, Tuple

import cocopod  # noqa: F401  (registers xspeedgate sparse/compressed ops)
import kunlun_ops
import torch
import xspeedgate_ops

from sglang.srt.layers.attention.dsv4.dequant_k_cache import (
    DIM_NOPE,
    DIM_ROPE,
    dequantize_k_cache_paged,
)

_HEAD_DIM = DIM_NOPE + DIM_ROPE  # 512
_FORWARD_CONTEXT = contextvars.ContextVar("kunlun_flash_mla_forward", default=None)
_SPARSE_FWD_FAST_META: contextvars.ContextVar[tuple[torch.Tensor, int] | None] = contextvars.ContextVar(
    "kunlun_sparse_fwd_fast_meta", default=None
)


@contextlib.contextmanager
def sparse_fwd_fast_meta(topk_length: torch.Tensor, valid_q_tokens: int):
    """Provide precomputed packed-prefix metadata for ``flash_mla_sparse_fwd``."""
    token = _SPARSE_FWD_FAST_META.set((topk_length, valid_q_tokens))
    try:
        yield
    finally:
        _SPARSE_FWD_FAST_META.reset(token)


@dataclasses.dataclass
class FlashMLASchedMeta:
    """Sentinel scheduler-metadata object.

    The pure-torch path does no tile scheduling, so this carries no state.
    Mirrors the real ``sgl_kernel.flash_mla.FlashMLASchedMeta`` surface used by
    the backend (which only ever stores it and passes it back in).
    """

    have_initialized: bool = False
    config: Optional[object] = None
    tile_scheduler_metadata: Optional[torch.Tensor] = None
    num_splits: Optional[torch.Tensor] = None


def get_mla_metadata(*args, **kwargs) -> Tuple["FlashMLASchedMeta", None]:
    """Return a sentinel; matches ``flash_mla.get_mla_metadata()[0]`` usage."""
    return FlashMLASchedMeta(), None



# --- Pure-torch v4 paged FP8 KV dequant (Kunlun: no Triton, no device fp8) ---
from sglang.srt.layers.attention.dsv4.dequant_k_cache import (
    NOPE_ROPE_BYTES as _NOPE_ROPE_BYTES,
    NUM_SCALE_TILES as _NUM_SCALE_TILES,
    PADDED_SCALE_PER_TOKEN as _PADDED_SCALE_PER_TOKEN,
    TILE_SIZE as _TILE_SIZE,
    fp8_dtype as _fp8_dtype,
)

_E4M3_LUT = None


def _e4m3_lut(device):
    global _E4M3_LUT
    if _E4M3_LUT is None or _E4M3_LUT.device != device:
        lut_cpu = (
            torch.arange(256, dtype=torch.uint8)
            .view(_fp8_dtype)
            .to(torch.float32)
        )
        _E4M3_LUT = lut_cpu.to(device)
    return _E4M3_LUT


def _dequant_paged_torch(
    buf_u8_flat: torch.Tensor,
    flat_idx: torch.Tensor,
    page_size: int,
    bytes_per_page: int,
) -> torch.Tensor:
    """Decode N tokens from the v4 paged layout to (N, 512) bf16, pure torch.

    buf_u8_flat: 1-D uint8 view of the whole cache.
    flat_idx:    (N,) int token locations.
    """
    device = buf_u8_flat.device
    loc = flat_idx.to(torch.int64)
    N = loc.shape[0]
    page_idx = loc // page_size
    in_page = loc % page_size
    page_byte_base = page_idx * bytes_per_page
    token_data_base = page_byte_base + in_page * _NOPE_ROPE_BYTES
    s_offset_bytes = page_size * _NOPE_ROPE_BYTES
    token_scale_base = (
        page_byte_base + s_offset_bytes + in_page * _PADDED_SCALE_PER_TOKEN
    )

    DIM_NOPE = _NUM_SCALE_TILES * _TILE_SIZE  # 448
    # nope fp8 bytes -> float via LUT
    nope_byte = (
        token_data_base[:, None] + torch.arange(DIM_NOPE, device=device)[None, :]
    )
    nope_u8 = buf_u8_flat[nope_byte.reshape(-1)].to(torch.int64)
    nope_f = _e4m3_lut(device)[nope_u8].reshape(N, DIM_NOPE)

    # ue8m0 scales -> 2^(s-127), zeroing subnormals
    scale_byte = (
        token_scale_base[:, None]
        + torch.arange(_NUM_SCALE_TILES, device=device)[None, :]
    )
    scale_u8 = buf_u8_flat[scale_byte.reshape(-1)].reshape(N, _NUM_SCALE_TILES)
    scale_pow2 = torch.exp2((scale_u8.to(torch.float32) - 127.0))
    scale_pow2 = torch.where(
        scale_pow2 < (2.0 ** -126), torch.zeros_like(scale_pow2), scale_pow2
    )
    scale_full = scale_pow2.repeat_interleave(_TILE_SIZE, dim=1)
    nope = (nope_f * scale_full).to(torch.bfloat16)

    # rope bf16: reinterpret the same bytes as bf16 and gather
    buf_bf16 = buf_u8_flat.view(torch.bfloat16)
    DIM_ROPE = (_NOPE_ROPE_BYTES - DIM_NOPE) // 2  # 64
    rope_bf16_base = (token_data_base + DIM_NOPE) // 2
    rope_idx = (
        rope_bf16_base[:, None] + torch.arange(DIM_ROPE, device=device)[None, :]
    )
    rope = buf_bf16[rope_idx.reshape(-1)].reshape(N, DIM_ROPE)

    out = torch.empty((N, DIM_NOPE + DIM_ROPE), dtype=torch.bfloat16, device=device)
    out[:, :DIM_NOPE] = nope
    out[:, DIM_NOPE:] = rope
    return out


def _dequant_sparse_keys(
    k_cache_4d: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dequantize v4 FP8-packed keys at per-query token locations.

    Args:
        k_cache_4d: (num_pages, page_size, 1, total_dim) uint8/bf16 storage view
            of an FP8-packed v4 KV cache (nope+rope+scales). ``page_size`` is the
            per-page token count and ``total_dim`` the per-token byte stride.
        indices: (n_q, K) int32 token locations into the cache. -1 == invalid.
        lengths: (n_q,) int32 number of valid entries per query.

    Returns:
        keys: (n_q, K, 512) bf16 dequantized keys (invalid slots zeroed).
        valid_mask: (n_q, K) bool, True where the slot is a real key.
    """
    num_pages, page_size, _, total_dim = k_cache_4d.shape
    # k_cache_4d is a strided slice-view of the pool's contiguous
    # (num_pages, bytes_per_page_padded) uint8 buffer. Materializing it with
    # .contiguous() triggers an unsupported strided-uint8 copy on Kunlun XPU,
    # so read from the contiguous base buffer using its real page stride.
    base = k_cache_4d
    while base._base is not None:
        base = base._base
    # If the pool buffer was 1MiB-realigned (sglang-kunlun PD), `base` is the
    # padded flat storage; recover the real KV region [off, numel).
    _lg = getattr(base, "_kunlun_logical", None)
    if _lg is not None and len(_lg) == 2:
        base = base.narrow(0, _lg[0], _lg[1])
    assert base.is_contiguous(), "expected contiguous base kv buffer"
    # bf16 KV (align-to-reference): direct 512-bf16 gather, no fp8 dequant.
    if base.dtype in (torch.bfloat16, torch.float16):
        _nq, _K = indices.shape
        _idx = indices.to(torch.int64)
        _ar = torch.arange(_K, device=indices.device).unsqueeze(0)
        _valid = (_ar < lengths.to(torch.int64).unsqueeze(1)) & (_idx >= 0)
        _flat = base.reshape(-1, _HEAD_DIM)
        _safe = torch.where(_idx >= 0, _idx, torch.zeros_like(_idx))
        _safe = _safe.clamp(0, _flat.shape[0] - 1)  # KUNLUN_IDX_CLAMP idle/dummy safety
        _keys = _flat[_safe.reshape(-1)].view(_nq, _K, _HEAD_DIM).to(torch.bfloat16)
        # Slots that the current rank never wrote (KV pages that belong to other
        # CP ranks, or the page-aligned tail of the last page) hold whatever the
        # allocator left there, which right after start-up is uninitialised
        # memory that reads back as NaN. The mask below only zeroes the slots we
        # know are invalid, so scrub the rest instead of letting a NaN key wipe
        # out the whole softmax row.
        _keys = torch.nan_to_num(_keys) * _valid.unsqueeze(-1)
        return _keys, _valid
    # The pool stores bytes as uint8, but a get_key_buffer().view(dtype) may hand
    # us an fp8/bf16-typed view. Reinterpret the flat storage as raw bytes; for
    # 1-byte dtypes this is a no-op bitcast, for wider ones it expands the count.
    base_u8 = base.reshape(-1).view(torch.uint8)
    assert base_u8.numel() % num_pages == 0, "base buffer not page-aligned"
    bytes_per_page = base_u8.numel() // num_pages
    buf_u8_flat = base_u8

    n_q, K = indices.shape
    idx_i64 = indices.to(torch.int64)

    ar = torch.arange(K, device=indices.device).unsqueeze(0)
    valid_mask = (ar < lengths.to(torch.int64).unsqueeze(1)) & (idx_i64 >= 0)

    safe_idx = torch.where(idx_i64 >= 0, idx_i64, torch.zeros_like(idx_i64))
    safe_idx = safe_idx.clamp(0, max(num_pages * page_size - 1, 0))  # KUNLUN_IDX_CLAMP
    flat_idx = safe_idx.reshape(-1).to(torch.int32)

    deq = _dequant_paged_torch(buf_u8_flat, flat_idx, page_size, bytes_per_page)
    keys = deq.view(n_q, K, _HEAD_DIM)
    return keys, valid_mask


def _sparse_mla_attention(
    q: torch.Tensor,
    keys: torch.Tensor,
    valid_mask: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    softmax_scale: float,
    head_dim_v: int,
) -> torch.Tensor:
    """MLA softmax attention with per-head attention-sink virtual key.

    Args:
        q: (n_q, h_q, d) query (d == 512).
        keys: (n_q, K, d) bf16 keys (== values in absorbed MLA).
        valid_mask: (n_q, K) bool.
        attn_sink: (h_q,) per-head sink score, or None.
        softmax_scale: QK^T scale.
        head_dim_v: output dim (== d here, 512).

    Returns:
        out: (n_q, h_q, head_dim_v) in q.dtype.
    """
    n_q, h_q, d = q.shape
    # KUNLUN_ATTN_IDLE_GUARD: DP-attention idle/dummy forward can hand us n_q==0 or K==0
    # (empty keys). The degenerate softmax/reduce over a size-0 dim illegal-accesses
    # on Kunlun XPU. The idle output is unused, so return zeros of the right shape.
    if n_q == 0 or keys.shape[1] == 0:
        return q.new_zeros((n_q, h_q, head_dim_v))

    # Chunk over queries: the fp32 key/score working set of one long-context
    # prefill (n_q x topk x 576) does not fit beside the 364 GB checkpoint. Each
    # query's softmax is independent, so slicing q (and its gathered keys) is
    # exact and bounds peak memory to ~CHUNK_KF_BYTES.
    out = q.new_empty((n_q, h_q, head_dim_v))
    k_per_q = max(int(keys.shape[1]), 1)
    chunk = max(1, min(n_q, int(2_000_000_000 // max(k_per_q * d * 4, 1))))
    for start in range(0, n_q, chunk):
        stop = min(start + chunk, n_q)
        out[start:stop] = _sparse_mla_attention_chunk(
            q[start:stop], keys[start:stop], valid_mask[start:stop],
            attn_sink, softmax_scale, head_dim_v,
        )
    return out


def _sparse_mla_attention_chunk(
    q: torch.Tensor,
    keys: torch.Tensor,
    valid_mask: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    softmax_scale: float,
    head_dim_v: int,
) -> torch.Tensor:
    """One bounded q-chunk of :func:`_sparse_mla_attention` (see its docstring)."""
    n_q, h_q, d = q.shape
    qf = q.float()
    kf = keys.float()  # (n_q, K, d)

    # scores: (n_q, h_q, K)
    scores = torch.einsum("qhd,qkd->qhk", qf, kf) * softmax_scale
    neg_inf = torch.finfo(scores.dtype).min
    scores = scores.masked_fill(~valid_mask.unsqueeze(1), neg_inf)

    if attn_sink is not None:
        sink = attn_sink.float().view(1, h_q, 1).expand(n_q, h_q, 1)
        scores_ws = torch.cat([scores, sink], dim=-1)  # (n_q, h_q, K+1)
        probs_ws = torch.softmax(scores_ws, dim=-1)
        probs = probs_ws[..., :-1]  # drop virtual-key prob
    else:
        probs = torch.softmax(scores, dim=-1)

    # For a query with zero valid keys softmax over all -inf yields nan; zero it.
    any_valid = valid_mask.any(dim=-1)  # (n_q,)
    probs = torch.where(
        any_valid.view(n_q, 1, 1), probs, torch.zeros_like(probs)
    )

    out = torch.einsum("qhk,qkd->qhd", probs, kf)  # (n_q, h_q, d)
    out = out[..., :head_dim_v]
    return out.to(q.dtype)


def _flatten_cache(cache: torch.Tensor) -> torch.Tensor:
    return cache.reshape(-1, cache.shape[-1]).contiguous()


def _flash_mla_with_kvcache_kunlun(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    head_dim_v: int,
    indices: torch.Tensor,
    attn_sink: torch.Tensor,
    extra_k_cache: Optional[torch.Tensor],
    extra_indices_in_kvcache: Optional[torch.Tensor],
    softmax_scale: float,
) -> Tuple[torch.Tensor, None]:
    context = _FORWARD_CONTEXT.get()
    if context is None:
        raise RuntimeError(
            "Kunlun FlashMLA context was not set by DeepseekV4AttnBackend.forward"
        )

    q_dtype = q.dtype
    win_cache = _flatten_cache(k_cache)
    q_3d = q.squeeze(1)
    if q_3d.dtype != win_cache.dtype:
        q_3d = q_3d.to(win_cache.dtype)
    q_3d = q_3d.contiguous()
    win_indices = indices.squeeze(1).contiguous()
    win_size = min(context["swa_window_size"], win_indices.shape[1])
    win_indices = win_indices[:, :win_size].contiguous()

    if extra_k_cache is None or extra_indices_in_kvcache is None:
        com_cache = win_cache.new_empty((0, win_cache.shape[1]))
        com_indices = indices.new_empty((indices.shape[0], 0))
        compress_ratio = 1
        com_topk = 0
    else:
        com_cache = _flatten_cache(extra_k_cache)
        com_indices = extra_indices_in_kvcache.squeeze(1).contiguous()
        compress_ratio = context["compress_ratio"]
        # Under CUDA graph, use a fixed capture-safe upper bound instead of
        # reading buffer contents — this ``forward()`` body is only ever
        # invoked by Python once, at capture time; replay only re-executes
        # the recorded GPU kernels, so any Python scalar computed here from
        # ``kvseqlen_cpu.max()`` would be frozen at the capture-time seq_lens
        # forever. Mirrors the decode path in ``deepseek_v4_backend_radix.py``
        # (``is_decode`` branch: ``max_seq_kv = self.MAX_SEQ_LEN_FOR_CAPTURE``).
        if context.get("is_cuda_graph_mode", False):
            max_seq_len = context["max_seq_len_for_capture"]
        else:
            max_seq_len = int(context["kvseqlen_cpu"].max().item())
        com_topk = max(max_seq_len // compress_ratio, 1)
        com_topk = min(com_topk, com_indices.shape[1])
        com_indices = com_indices[:, :com_topk].contiguous()

    # NSA prefill context parallelism leaves garbage (e.g. -8388608) in the index
    # rows that belong to padded / out-of-window tokens. The Kunlun attention op
    # only understands -1 as "no key", so anything else out of range makes it read
    # unrelated cache slots and the result then depends on what those slots happen
    # to hold (the output varies with the KV placement of the request). Normalise
    # every out-of-range entry to -1; in-range entries are untouched.
    num_win_slots = win_cache.shape[0]
    win_indices = torch.where(
        (win_indices >= 0) & (win_indices < num_win_slots),
        win_indices,
        torch.full_like(win_indices, -1),
    ).contiguous()
    if com_indices.numel() and com_cache.shape[0] > 0:
        num_com_slots = com_cache.shape[0]
        com_indices = torch.where(
            (com_indices >= 0) & (com_indices < num_com_slots),
            com_indices,
            torch.full_like(com_indices, -1),
        ).contiguous()

    out = torch.empty(
        (q_3d.shape[0], q_3d.shape[1], head_dim_v),
        dtype=q_3d.dtype,
        device=q.device,
    )
    max_logits = torch.empty(q_3d.shape[:2], dtype=torch.float32, device=q.device)
    lse = torch.empty_like(max_logits)
    if q_3d.shape[1] == 64:
        torch.ops.xspeedgate_ops.compressed_attention(
            q_3d,
            win_cache,
            win_indices,
            com_cache,
            com_indices,
            out,
            max_logits,
            lse,
            context["qlod_cpu"].contiguous(),
            context["qlod_xpu"].contiguous(),
            context["kvseqlen_cpu"].contiguous(),
            context["kvseqlen_xpu"].contiguous(),
            softmax_scale,
            context["is_causal"],
            win_size,
            compress_ratio,
            com_topk,
            attn_sink.contiguous(),
        )
    else:
        kunlun_ops.hybrid_attention(
            q=q_3d,
            win_kv_cache=win_cache,
            win_indices=win_indices,
            com_kv_cache=com_cache,
            com_indices=com_indices,
            o=out,
            max_logits=max_logits,
            lse=lse,
            qlod_cpu=context["qlod_cpu"],
            qlod_xpu=context["qlod_xpu"],
            kvseqlen_cpu=context["kvseqlen_cpu"],
            kvseqlen_xpu=context["kvseqlen_xpu"],
            sm_scale=softmax_scale,
            is_causal=context["is_causal"],
            max_window_size=win_size,
            compress_ratio=compress_ratio,
            com_topk=com_topk,
            attn_sink=attn_sink.contiguous(),
        )
    result = out if out.dtype == q_dtype else out.to(q_dtype)
    return result.unsqueeze(1), None


def flash_mla_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    head_dim_v: int,
    block_table: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    tile_scheduler_metadata=None,
    num_splits: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    descale_q: Optional[torch.Tensor] = None,
    descale_k: Optional[torch.Tensor] = None,
    is_fp8_kvcache: bool = False,
    indices: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    **_ignore,
) -> Tuple[torch.Tensor, None]:
    """Kunlun sparse SWA(+compressed) MLA attention.

    Decode uses ``kunlun_ops.hybrid_attention`` when backend context is present;
    the pure-torch implementation remains as a compatibility fallback.

    DSV4 decode / short-extend call site (see ``deepseek_v4_backend.forward``):
      q: (b, 1, h_q, 512)
      k_cache: (num_pages, swa_window, 1, total_dim)  FP8-packed SWA cache
      indices: (b, 1, W) swa-space token locs; topk_length: (b,)
      extra_k_cache / extra_indices_in_kvcache / extra_topk_length: c4/c128
      attn_sink: (h_q,)
    """
    assert indices is not None, "kunlun flash_mla shim only supports the sparse path"
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    if _FORWARD_CONTEXT.get() is not None:
        assert topk_length is not None and attn_sink is not None
        return _flash_mla_with_kvcache_kunlun(
            q=q,
            k_cache=k_cache,
            head_dim_v=head_dim_v,
            indices=indices,
            attn_sink=attn_sink,
            extra_k_cache=extra_k_cache,
            extra_indices_in_kvcache=extra_indices_in_kvcache,
            softmax_scale=softmax_scale,
        )

    # q: (b, 1, h_q, d) -> (n_q, h_q, d)
    assert q.shape[1] == 1, f"expected s_q==1, got {q.shape}"
    n_q = q.shape[0]
    h_q = q.shape[2]
    d = q.shape[3]
    q_flat = q.reshape(n_q, h_q, d)

    # indices: (n_q, 1, W) -> (n_q, W)
    swa_idx = indices.reshape(n_q, -1)
    swa_keys, swa_valid = _dequant_sparse_keys(k_cache, swa_idx, topk_length)

    if extra_k_cache is not None and extra_indices_in_kvcache is not None:
        extra_idx = extra_indices_in_kvcache.reshape(n_q, -1)
        extra_keys, extra_valid = _dequant_sparse_keys(
            extra_k_cache, extra_idx, extra_topk_length
        )
        keys = torch.cat([swa_keys, extra_keys], dim=1)
        valid = torch.cat([swa_valid, extra_valid], dim=1)
    else:
        keys = swa_keys
        valid = swa_valid

    out = _sparse_mla_attention(
        q_flat, keys, valid, attn_sink, softmax_scale, head_dim_v
    )
    # -> (b, 1, h_q, head_dim_v) to match kernel output; backend does o[0].squeeze(1)
    out = out.reshape(n_q, 1, h_q, head_dim_v)
    return out, None


def flash_mla_sparse_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    **_ignored,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GLM53 sparse prefill via xspeedgate; only the output tensor is meaningful."""
    s_q = q.shape[0]
    packed = _SPARSE_FWD_FAST_META.get() if topk_length is None else None
    real_q = packed[1] if packed is not None else s_q
    if not real_q or not indices.numel() or not kv.numel():
        dummy = q.new_zeros(q.shape[:2], dtype=torch.float32)
        return q.new_zeros((*q.shape[:2], d_v)), dummy, dummy

    idx = indices.reshape(s_q, -1)
    if (
        topk_length is None
        and (q.dtype, kv.dtype, idx.dtype) == (torch.float16, torch.int8, torch.int32)
        and (q.shape[-1], d_v, kv.shape[-1]) == (576, 512, 656)
        and 0 < q.shape[1] <= 96
        and idx.shape[1] <= 2176
    ):
        # Use only the indexer's trusted lengths. The kernel handles invalid indices.
        out, max_logits, lse = xspeedgate_ops.ops.sparse_attn_fwd(
            q.contiguous(),
            kv.reshape(-1, kv.shape[-1]).contiguous(),
            idx.contiguous(),
            sm_scale,
            d_v,
            packed[0].contiguous() if packed is not None else None,
            None if attn_sink is None else attn_sink.float().contiguous(),
            False,
        )
        if real_q < s_q:
            out[real_q:].zero_()
        return out, max_logits, lse

    if packed is not None:
        if kv.dtype == torch.int8:
            from sglang_kunlun.hooks.mem_cache.int8_kv import dequant_sparse_rows

            # The RAGGED gather already arranged the rows in index order.
            kv = dequant_sparse_rows(kv.reshape(-1, kv.shape[-1]), q.dtype)
        # Trusted producer: entries past lengths[i] are ignored, and only
        # trailing CP/DP pad rows may be empty. No device-to-host decision.
        idx_rows = idx.to(torch.int32)
        lengths = kernel_lengths = packed[0]
    else:
        if kv.dtype == torch.int8:
            from sglang_kunlun.hooks.mem_cache.int8_kv import dequant_sparse_rows

            if (q.shape[-1], d_v) != (576, 512):
                raise ValueError("INT8 sparse MLA requires GLM-5.3 query/value dimensions")
            flat = kv.reshape(-1, kv.shape[-1])
            idx = idx.to(torch.int64)
            # Validate physical slots before rebasing; the inverse table is
            # already in bounds and cannot be used to recover the original holes.
            valid = (idx >= 0) & (idx < flat.shape[0])
            slots, inverse = torch.unique(idx.masked_fill(~valid, 0), return_inverse=True)
            kv = dequant_sparse_rows(flat.index_select(0, slots), q.dtype)
            idx = inverse.reshape_as(idx)
        else:
            valid = (idx >= 0) & (idx < kv.shape[0])

        idx_rows = idx.to(torch.int32)
        positions = torch.arange(idx_rows.shape[1], dtype=torch.int32, device=q.device)
        if topk_length is not None:
            valid &= positions < topk_length.unsqueeze(1)
        lengths = valid.sum(-1, dtype=torch.int32)
        prefix = positions < lengths.unsqueeze(1)
        if not torch.equal(valid, prefix):
            order = torch.argsort((~valid).int(), dim=-1, stable=True)
            idx_rows = idx_rows.gather(1, order)
        idx_rows = torch.where(prefix, idx_rows, 0)
        kernel_lengths = lengths.clamp_min(1)

    kv_flat = kv.reshape(kv.shape[0], -1).contiguous()
    q_in = q.to(kv_flat.dtype).contiguous()
    attn_sink = None if attn_sink is None else attn_sink.float().contiguous()
    out, max_logits, lse = xspeedgate_ops.ops.sparse_attn_fwd(
        q_in,
        kv_flat,
        idx_rows.contiguous(),
        float(sm_scale),
        int(d_v),
        kernel_lengths.contiguous(),
        attn_sink,
        False,
    )
    if packed is None:
        out.masked_fill_((lengths == 0).reshape(s_q, 1, 1), 0)
    elif real_q < s_q:
        out[real_q:].zero_()
    return out.to(q.dtype), max_logits, lse


def _install_dsv4_forward_context() -> None:
    """Monkey-patch DeepseekV4AttnBackend.forward to inject Kunlun context.

    Builds qlod/kvseqlen from ``core_attn_metadata.seq_lens_casual`` every call
    so that the values are always fresh (seq_lens grow each decode step).
    The context is set via ContextVar so ``flash_mla_with_kvcache`` can read it
    without changing the upstream function signature.
    """
    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend

    if getattr(DeepseekV4AttnBackend, "_kunlun_flash_mla_context_patched", False):
        return
    original_forward = DeepseekV4AttnBackend.forward

    @functools.wraps(original_forward)
    def forward_with_context(
        self, q, k, v, layer, forward_batch, compress_ratio, *args, **kwargs
    ):
        logical_mode = getattr(
            forward_batch, "actual_forward_mode", forward_batch.forward_mode
        )
        is_extend = logical_mode.is_extend_without_speculative()
        if is_extend:
            from sglang.srt.layers.attention.dsa.utils import (
                is_dsa_prefill_cp_round_robin_split,
            )
            is_cp_extend = is_dsa_prefill_cp_round_robin_split()
        else:
            is_cp_extend = False

        # NOTE: only DECODE / TARGET_VERIFY / EXTEND need Kunlun-native attention.
        # IDLE is deliberately excluded — ``init_forward_metadata`` returns early
        # for idle batches without setting ``self.forward_metadata`` (which
        # remains None), and the upstream ``DeepseekV4AttnBackend.forward``
        # short-circuits idle before touching ``forward_metadata``.  Including
        # ``is_decode_or_idle`` here would touch a None metadata and crash.
        if logical_mode.is_decode() or logical_mode.is_target_verify() or is_extend:
            core_meta = self.forward_metadata.core_attn_metadata
            seq_lens = core_meta.seq_lens_casual[: q.shape[0]]
            n = seq_lens.shape[0]
            is_cuda_graph_mode = (
                logical_mode.is_decode() or logical_mode.is_target_verify()
            )
            qlod_cpu = torch.arange(n + 1, dtype=torch.int32)
            kvseqlen_xpu = seq_lens.to(dtype=torch.int32, device=q.device)
            kvseqlen_cpu = kvseqlen_xpu.to("cpu", non_blocking=False)
            context = {
                "swa_window_size": self.token_to_kv_pool.swa_window_size,
                "compress_ratio": compress_ratio,
                "is_causal": not is_cp_extend,
                "qlod_cpu": qlod_cpu,
                "qlod_xpu": qlod_cpu.to(q.device, non_blocking=False),
                "kvseqlen_cpu": kvseqlen_cpu,
                "kvseqlen_xpu": kvseqlen_xpu,
                # com_topk must be derived from a CUDA-graph-capture-safe
                # upper bound (not from reading buffer contents) under CUDA
                # graph, because this whole ``forward()`` body — and any
                # Python scalar arithmetic inside it — is only ever invoked
                # once by Python at capture time; replay only re-executes
                # the recorded GPU kernels. Reading ``kvseqlen_cpu.max()``
                # here would freeze com_topk at the capture-time seq_lens
                # forever, exactly like the ``self.MAX_SEQ_LEN_FOR_CAPTURE``
                # comment in ``deepseek_v4_backend_radix.py``
                # (is_decode branch) explains.
                "max_seq_len_for_capture": self.MAX_SEQ_LEN_FOR_CAPTURE,
                "is_cuda_graph_mode": is_cuda_graph_mode,
            }
            token = _FORWARD_CONTEXT.set(context)
            try:
                return original_forward(
                    self, q, k, v, layer, forward_batch, compress_ratio, *args, **kwargs
                )
            finally:
                _FORWARD_CONTEXT.reset(token)
        return original_forward(
            self, q, k, v, layer, forward_batch, compress_ratio, *args, **kwargs
        )

    DeepseekV4AttnBackend.forward = forward_with_context
    DeepseekV4AttnBackend._kunlun_flash_mla_context_patched = True


def install() -> None:
    """Bind the MLA adapters; the GLM installer aliases the same sparse function."""
    mod = sys.modules.get("sgl_kernel.flash_mla")
    if mod is None:
        import sgl_kernel  # noqa: F401  (installs stub package)

        mod = sys.modules.get("sgl_kernel.flash_mla")
    if mod is None:
        return
    mod.FlashMLASchedMeta = FlashMLASchedMeta
    mod.get_mla_metadata = get_mla_metadata
    mod.flash_mla_with_kvcache = flash_mla_with_kvcache
    mod.flash_mla_sparse_fwd = flash_mla_sparse_fwd
    # Also expose on the root package for ``import sgl_kernel.flash_mla as fm``.
    root = sys.modules.get("sgl_kernel")
    if root is not None:
        root.flash_mla = mod
    _install_dsv4_forward_context()
