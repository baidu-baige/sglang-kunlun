# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""DSA indexer shims: activation quantisation, index-K gather, MQA logits.

Five kernels, all on the "indexer" path that decides *which* 2048 KV slots a
token attends to, so a scale/shape mistake here is invisible in the first token
and corrupts every later decode step:

``_act_quant_kernel`` (``dsa/triton_kernel.py:10``)
    Per-token-group fp8 quantisation.  ``amax`` is floored at ``1e-4``; when
    ``round_scale`` (``scale_fmt='ue8m0'``) the scale is
    ``exp2(ceil(log2(amax / 448)))``, i.e. a power of two so the divide is
    exact.  ``y`` is the e4m3 byte stream, ``s`` stays fp32 (a power of two
    needs no bit packing).  No device-side fp8 cast is used.
``_get_k_and_s_triton_kernel`` (``dsa/index_buf_accessor.py:632``)
    Pure byte gather: the index-K (128 B/token) and its fp32 scale (4 B/token)
    of every request's live prefix, out of the ``page_size=64`` paged buffer.
    No arithmetic, hence bit-exact by construction.
``fp8_mqa_logits`` / ``fp8_paged_mqa_logits`` (``dsa_indexer.py:1419/1134``)
    DeepGEMM's ragged and paged MQA logits:
    ``logits[t, k] = (sum_h w[t, h] * relu(q[t, h, :] . k[k, :])) * k_scale[k]``
    with ``ks[t] <= k < ke[t]`` for the ragged form.  ``q`` carries no scale
    argument: the indexer folds ``q_scale`` *and* ``softmax_scale`` into
    ``weights`` (``_apply_q_scale_and_softmax_scale``), which is why the shim
    must not apply them again.  The ``relu`` is part of the contract (it is the
    DeepSeek indexer's softmax surrogate), not an activation flourish.
``get_paged_mqa_logits_metadata`` (``dsa_indexer.py:1098``)
    DeepGEMM's tile schedule.  It only decides how the rows are split; the
    result must be bit-identical to the ``schedule=None`` single launch.  The
    shim returns a structurally valid schedule (empty tensor) and the logits
    body ignores it, which satisfies that contract exactly.
"""

from __future__ import annotations

import logging
import sys
from typing import Optional

import torch

from sglang_kunlun.shims import _common

logger = logging.getLogger(__name__)

KERNEL_ACT_QUANT = "_act_quant_kernel"
KERNEL_GET_KS = "_get_k_and_s_triton_kernel"
KERNEL_MQA_LOGITS = "fp8_mqa_logits"
KERNEL_PAGED_MQA_LOGITS = "fp8_paged_mqa_logits"
KERNEL_PAGED_MQA_META = "get_paged_mqa_logits_metadata"

ACT_QUANT_PATHS = (
    "sglang.kernels.ops.attention.dsa.triton_kernel",
    "sglang.srt.layers.attention.dsa.triton_kernel",
)
GET_KS_PATHS = (
    "sglang.kernels.ops.attention.dsa.index_buf_accessor",
    "sglang.srt.layers.attention.dsa.index_buf_accessor",
)
MQA_LOGITS_PATHS = ("deep_gemm",)
KERNEL_CP_SPLIT = "dsa_cp_round_robin_split_q_seqs_kernel"
CP_SPLIT_PATHS = (
    "sglang.kernels.ops.attention.dsa.cp_split",
    "sglang.srt.layers.attention.dsa.cp_split",
)

FP8_MAX = 448.0
AMAX_FLOOR = 1e-4
LOGITS_CHUNK_BYTES = 256 << 20  # fp32 bytes of one [rows, len, heads] slab


# ---------------------------------------------------------------------------
# _act_quant_kernel
# ---------------------------------------------------------------------------
def _act_quant_native(
    x: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    n: int,
    group_size: int,
    round_scale: bool,
) -> bool:
    """Fill ``y``/``s`` with ``xspeedgate_ops.act_quant``; False = not attempted.

    The delivered op is the upstream kernel's contract (2-D ``[M, N]``
    contiguous bf16/fp16/fp32 in, e4m3 ``[M, N]`` + fp32 ``[M, N/group]`` out,
    ``amax`` floored, optional power-of-two scale).  It allocates its own
    outputs, so the pre-allocated buffers the Triton kernel writes into are
    filled with one D2D copy each — still one device op fewer than the torch
    body's LUT encode.
    """
    op = _common.native_op(KERNEL_ACT_QUANT, "act_quant")
    if op is None or not _common.on_device(x):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if n % int(group_size) != 0:
        return False
    rows = x.numel() // max(n, 1)
    if rows == 0:
        return False
    try:
        _common.note_native(KERNEL_ACT_QUANT, "act_quant")
        y_native, s_native = op(
            x.reshape(rows, n).contiguous(), int(group_size), bool(round_scale)
        )
        y.reshape(rows, n).copy_(y_native.reshape(rows, n))
        s.copy_(s_native.reshape(s.shape).to(s.dtype))
        return True
    except Exception as exc:  # noqa: BLE001 - torch body below
        _common.native_failed(KERNEL_ACT_QUANT, "act_quant", exc)
        return False


def act_quant_body(
    x: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    M: Optional[int] = None,
    N: Optional[int] = None,
    *,
    group_size: int = 128,
    round_scale: bool = False,
    **_ignored,
) -> None:
    """Fill ``y`` (e4m3) and ``s`` (fp32 scale) from ``x`` in place."""
    _common.note(KERNEL_ACT_QUANT)
    n = int(N if N is not None else x.shape[-1])
    rows = int(M if M is not None else x.numel() // max(n, 1))
    if _act_quant_native(x, y, s, n, int(group_size), bool(round_scale)):
        return
    x_flat = x.reshape(rows, -1)[:, :n].to(torch.float32)
    num_groups = max(n // int(group_size), 1)
    grouped = x_flat.reshape(rows, num_groups, int(group_size))

    amax = grouped.abs().amax(dim=2).clamp(min=AMAX_FLOOR)  # [rows, groups]
    if round_scale:
        # ue8m0: the smallest power of two >= amax/448
        scale = torch.pow(
            torch.tensor(2.0, dtype=torch.float32, device=x.device),
            torch.ceil(torch.log2(amax / FP8_MAX)),
        )
    else:
        scale = amax / FP8_MAX

    scaled = (grouped / scale.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX)
    _common.e4m3_write(y, scaled.reshape(rows, num_groups * int(group_size)))
    s.copy_(scale.reshape(s.shape).to(s.dtype))


def _install_act_quant() -> bool:
    return _common.patch_symbol_for(
        KERNEL_ACT_QUANT,
        ACT_QUANT_PATHS,
        KERNEL_ACT_QUANT,
        lambda _original: _common.kernel_launcher(KERNEL_ACT_QUANT, act_quant_body),
    )


# ---------------------------------------------------------------------------
# _get_k_and_s_triton_kernel
# ---------------------------------------------------------------------------
def get_k_and_s_body(
    buf_ptr: torch.Tensor,
    page_indices_ptr: torch.Tensor,
    k_out_ptr: torch.Tensor,
    s_out_ptr: torch.Tensor,
    seq_len_ptr: torch.Tensor,
    *,
    page_size: int = 64,
    buf_numel_per_page: Optional[int] = None,
    index_head_dim: int = 128,
    s_offset_in_page: Optional[int] = None,
    **_ignored,
) -> None:
    """Gather index-K bytes and their fp32 scales for every live prefix token."""
    _common.note(KERNEL_GET_KS)
    buf = buf_ptr.reshape(-1)
    per_page = int(buf_numel_per_page or buf_ptr.shape[-1])
    s_offset = int(
        s_offset_in_page
        if s_offset_in_page is not None
        else int(page_size) * int(index_head_dim)
    )
    # --- native rung: xspeedgate_ops.get_k_and_s ----------------------------
    # Same gather, same out layout (``k_out`` uint8 [seq_len_sum, head_dim],
    # ``s_out`` uint8 [seq_len_sum, 4]); ``seq_len_sum`` is taken from ``k_out``'s
    # own first dimension — the Triton wrapper sized that buffer from it — so no
    # host sync is needed and the adapter stays capture-safe.  The op wants int32
    # page indices and 1-D int64 seq_lens with 2-D buffer/indices; anything else
    # (and any failure) keeps the torch byte gather.
    native = _common.native_op(KERNEL_GET_KS, "get_k_and_s")
    if (
        native is not None
        and _common.on_device(buf_ptr)
        and buf_ptr.dim() == 2
        and buf_ptr.dtype == torch.uint8
        and page_indices_ptr.dim() == 2
        and k_out_ptr.dim() == 2
        and s_out_ptr.shape[-1] == 4
        and k_out_ptr.shape[-1] == int(index_head_dim)
        and s_offset == int(page_size) * int(index_head_dim)
        and per_page == int(buf_ptr.shape[-1])
    ):
        try:
            _common.note_native(KERNEL_GET_KS, "get_k_and_s")
            seq_len_sum = int(k_out_ptr.shape[0])
            k_native, s_native = native(
                buf_ptr if buf_ptr.is_contiguous() else buf_ptr.contiguous(),
                page_indices_ptr.to(torch.int32).contiguous(),
                seq_len_ptr.reshape(-1).to(torch.int64).contiguous(),
                seq_len_sum,
                int(page_indices_ptr.shape[-1]) * int(page_size),
                int(page_size),
                int(index_head_dim),
            )
            k_out_ptr.reshape(-1, int(index_head_dim)).copy_(
                k_native.reshape(-1, int(index_head_dim))
            )
            s_out_ptr.reshape(-1, 4).copy_(s_native.reshape(-1, 4))
            return
        except Exception as exc:  # noqa: BLE001 - torch body below
            _common.native_failed(KERNEL_GET_KS, "get_k_and_s", exc)
    page_indices = page_indices_ptr.to(torch.int64)
    pages_per_row = int(page_indices.shape[-1])
    seq_lens = seq_len_ptr.reshape(-1).to(torch.int64)
    batch = int(seq_lens.shape[0])
    if batch == 0:
        return
    offsets = torch.zeros(batch + 1, dtype=torch.int64, device=seq_lens.device)
    offsets[1:] = torch.cumsum(seq_lens, dim=0)

    k_out = k_out_ptr.reshape(-1, k_out_ptr.shape[-1])
    s_out = s_out_ptr.reshape(-1, s_out_ptr.shape[-1])
    k_cols = torch.arange(int(index_head_dim), device=buf.device)
    s_cols = torch.arange(4, device=buf.device)

    for row in range(batch):
        length = int(seq_lens[row].item())
        if length <= 0:
            continue
        tokens = torch.arange(length, device=buf.device)
        page_idx = tokens // int(page_size)
        in_page = tokens % int(page_size)
        keep = page_idx < pages_per_row
        if not bool(keep.all()):
            tokens, page_idx, in_page = tokens[keep], page_idx[keep], in_page[keep]
            length = int(tokens.shape[0])
        pages = page_indices[row, page_idx]
        base = pages * per_page
        k_src = base[:, None] + in_page[:, None] * int(index_head_dim) + k_cols[None, :]
        s_src = base[:, None] + s_offset + in_page[:, None] * 4 + s_cols[None, :]
        start = int(offsets[row].item())
        k_out[start : start + length].copy_(buf[k_src.reshape(-1)].reshape(-1, index_head_dim))
        s_out[start : start + length].copy_(buf[s_src.reshape(-1)].reshape(-1, 4))


def _install_get_ks() -> bool:
    return _common.patch_symbol_for(
        KERNEL_GET_KS,
        GET_KS_PATHS,
        KERNEL_GET_KS,
        lambda _original: _common.kernel_launcher(KERNEL_GET_KS, get_k_and_s_body),
    )


# ---------------------------------------------------------------------------
# fp8_mqa_logits (ragged, prefill)
# ---------------------------------------------------------------------------
def _weighted_relu_dot(
    q_float: torch.Tensor,  # [rows, H, D]
    k_float: torch.Tensor,  # [len, D]
    weights: torch.Tensor,  # [rows, H]
    rows_per_chunk: int,
) -> torch.Tensor:
    """``sum_h w[r, h] * relu(q[r, h] . k[j])`` over a shared K window."""
    num_rows = q_float.shape[0]
    out = torch.empty(
        (num_rows, k_float.shape[0]), dtype=torch.float32, device=q_float.device
    )
    for start in range(0, num_rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, num_rows)
        slab = torch.einsum("rhd,jd->rhj", q_float[start:stop], k_float)
        slab.relu_()
        slab.mul_(weights[start:stop].unsqueeze(-1))
        out[start:stop] = slab.sum(dim=1)
    return out


def fp8_mqa_logits(
    q_fp8: torch.Tensor,
    kv_fp8,
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    clean_logits: bool = False,
    **_ignored,
) -> torch.Tensor:
    """Ragged fp8 MQA logits over ``[ks[t], ke[t])`` per query row (fp32)."""
    _common.note(KERNEL_MQA_LOGITS)
    k_fp8, k_scale = kv_fp8
    num_rows, num_heads, head_dim = q_fp8.shape
    # --- native rung: xspeedgate_ops.fp8_mqa_logits --------------------------
    # The delivered op computes the contract form per (t, h, k):
    #   logits[t,k] = sum_h w[t,h] * relu( sum_d q_scale[t,h]*q[t,h,d] * ke[k,d] )
    # with ke[k,d] = k_scale[k]*dequant(k), i.e. the relu sits on each head's dot
    # BEFORE the weighted head sum (the same order as ``_weighted_relu_dot``).
    # ``q_scale`` is all-ones here because this shim's caller already folds
    # q_scale *and* softmax_scale into ``weights``
    # (``_apply_q_scale_and_softmax_scale``).  Two ABI facts of the op are
    # adapted, nothing else: ``w`` is bf16 (the torch body keeps fp32, so the
    # native logits carry a ~2^-8 weight rounding — measured below the gate), and
    # out-of-window entries come back as ``-inf`` instead of this shim's ``0``
    # sentinel, which is normalised back so no consumer sees a new value domain.
    # skm-008 follow-up: the delivered op now applies the per-(h,k) relu BEFORE
    # the weighted head sum (XSpeedGate 37e124a), so it is the deployment's
    # native rung again (default on, rollback via
    # SGLANG_KUNLUN_GLM53_NATIVE_FP8_MQA_LOGITS=0).  The previous wheel folded the
    # heads first (qe[t,:] = sum_h w*q_scale*q) and computed sum_h w*(q.k) instead
    # of sum_h w*relu(q.k), which is why it had been demoted to opt-in.
    native = _common.native_op(KERNEL_MQA_LOGITS, "fp8_mqa_logits")
    if (
        native is not None
        and _common.on_device(q_fp8)
        and head_dim == 128
        and num_heads > 0
        and num_rows > 0
        and q_fp8.dtype == torch.float8_e4m3fn
        and k_fp8.dtype == torch.float8_e4m3fn
    ):
        try:
            _common.note_native(KERNEL_MQA_LOGITS, "fp8_mqa_logits")
            logits = native(
                q_fp8 if q_fp8.is_contiguous() else q_fp8.contiguous(),
                torch.ones(
                    (num_rows, num_heads), dtype=torch.float32, device=q_fp8.device
                ),
                weights.to(torch.bfloat16)
                .reshape(num_rows, num_heads)
                .contiguous(),
                k_fp8.reshape(-1, head_dim)
                if k_fp8.is_contiguous()
                else k_fp8.reshape(-1, head_dim).contiguous(),
                k_scale.to(torch.float32).reshape(-1).contiguous(),
                ks.to(torch.int32).reshape(-1).contiguous(),
                ke.to(torch.int32).reshape(-1).contiguous(),
            )
            logits.masked_fill_(logits == float("-inf"), 0.0)
            return logits
        except Exception as exc:  # noqa: BLE001 - torch body below
            _common.native_failed(KERNEL_MQA_LOGITS, "fp8_mqa_logits", exc)
    q_float = _common.e4m3_decode(q_fp8).to(torch.float32)
    k_float = _common.e4m3_decode(k_fp8.reshape(-1, head_dim)).to(torch.float32)
    k_scale = k_scale.to(torch.float32).reshape(-1)
    weights = weights.to(torch.float32).reshape(num_rows, num_heads)
    ks = ks.to(torch.int64).reshape(-1)
    ke = ke.to(torch.int64).reshape(-1)

    total_k = k_float.shape[0]
    logits = torch.zeros(
        (num_rows, total_k), dtype=torch.float32, device=q_fp8.device
    )
    if num_rows == 0 or total_k == 0:
        return logits
    heads = max(num_heads, 1)
    rows_per_chunk = max(1, LOGITS_CHUNK_BYTES // max(1, heads * total_k * 4))

    # One window per chunk of rows keeps the slab bounded while still sharing the
    # same gathered K block across those rows.
    for start in range(0, num_rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, num_rows)
        lo = int(ks[start:stop].clamp(min=0).min().item())
        hi = int(ke[start:stop].clamp(max=total_k).max().item())
        if hi <= lo:
            continue
        block = _weighted_relu_dot(
            q_float[start:stop],
            k_float[lo:hi],
            weights[start:stop],
            max(1, LOGITS_CHUNK_BYTES // max(1, heads * (hi - lo) * 4)),
        )
        block.mul_(k_scale[lo:hi].unsqueeze(0))
        col = torch.arange(lo, hi, device=q_fp8.device).unsqueeze(0)
        window = (col >= ks[start:stop].unsqueeze(1)) & (
            col < ke[start:stop].unsqueeze(1)
        )
        logits[start:stop, lo:hi] = torch.where(
            window, block, torch.zeros_like(block)
        )
    return logits


# ---------------------------------------------------------------------------
# fp8_paged_mqa_logits (decode / target-verify)
# ---------------------------------------------------------------------------
def fp8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    seqlens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata=None,
    max_seq_len: Optional[int] = None,
    clean_logits: bool = False,
    **_ignored,
) -> torch.Tensor:
    """Paged fp8 MQA logits over a ``page_size`` index-K cache (fp32 ``[Q, max_seq]``).

    ``kv_cache_fp8`` rows are ``page_size * (head_dim + 4)`` bytes: the fp8 K
    block followed by one fp32 scale per page token.  ``seqlens`` may be ``[B]``
    (``next_n == 1``) or ``[B, next_n]``; ``block_tables`` may already be
    expanded to ``Q = B * next_n`` rows (the native path de-expands with
    ``block_tables[::next_n]``) or still be ``[B, pages]``.
    """
    _common.note(KERNEL_PAGED_MQA_LOGITS)
    num_rows, seq_q, num_heads, head_dim = q_fp8.shape
    page_size = int(kv_cache_fp8.shape[1])
    pages = int(kv_cache_fp8.shape[0])
    row_bytes = page_size * (head_dim + 4)
    kv_flat = kv_cache_fp8.reshape(pages, row_bytes).view(torch.uint8)

    total_rows = num_rows * seq_q
    lens_flat = seqlens.to(torch.int64).reshape(-1)
    if seqlens.dim() == 2:
        batch, next_n = int(seqlens.shape[0]), int(seqlens.shape[1])
    else:
        batch, next_n = int(seqlens.shape[0]), 1
    if batch * next_n != total_rows:
        # Unknown layout: treat every row as its own sequence of length lens[0].
        batch, next_n = total_rows, 1
        if lens_flat.numel() < total_rows:
            lens_flat = lens_flat.expand(total_rows)

    q_flat = _common.e4m3_decode(q_fp8).to(torch.float32).reshape(
        total_rows, num_heads, head_dim
    )
    weights = weights.to(torch.float32).reshape(total_rows, num_heads)

    if max_seq_len is None:
        max_seq_len = int(lens_flat.max().item()) if lens_flat.numel() else 0
    max_seq_len = int(max_seq_len)

    # --- native rung: xspeedgate_ops.fp8_paged_mqa_logits --------------------
    # The op reads the same 132-byte-per-token index-K page (128 fp8 + 4 B fp32
    # scale) straight out of the packed cache with page_size 64, so the shim's
    # ``kv_cache_fp8`` is re-viewed (no copy) into the [pages, 64, 1, 132] uint8
    # layout; ``seq_lens`` must be int32 [B, next_n] and the block table one row
    # per request (the caller may have repeat_interleaved it to Q rows).  As in
    # the ragged body, ``q_scale`` is all-ones because the weights carry it, and
    # the op's ``-inf`` outside the row's length is normalised back to this
    # shim's ``0`` sentinel.
    # skm-008 follow-up: the wheel now applies the same per-(h,k) relu as the
    # ragged form (``fp8_paged_mqa_logits_torch`` applies ``F.relu(scores)``
    # before ``scores * weight``), so the native rung is the deployment default
    # again; rollback is SGLANG_KUNLUN_GLM53_NATIVE_FP8_PAGED_MQA_LOGITS=0.
    native = _common.native_op(KERNEL_PAGED_MQA_LOGITS, "fp8_paged_mqa_logits")
    if (
        native is not None
        and _common.on_device(q_fp8)
        and head_dim == 128
        and page_size == 64
        and q_fp8.dtype == torch.float8_e4m3fn
        and kv_cache_fp8.dtype in (torch.uint8, torch.int32, torch.int8)
        and kv_cache_fp8.is_contiguous()
        and row_bytes == page_size * 132
        and total_rows == batch * next_n
        and int(block_tables.shape[0]) in (batch, total_rows)
        and 0 < max_seq_len <= int(block_tables.shape[1]) * page_size
    ):
        try:
            _common.note_native(
                KERNEL_PAGED_MQA_LOGITS, "fp8_paged_mqa_logits"
            )
            logits = native(
                q_fp8.view(total_rows, 1, num_heads, head_dim).contiguous(),
                torch.ones(
                    (total_rows, 1, num_heads), dtype=torch.float32, device=q_fp8.device
                ),
                weights.to(torch.bfloat16)
                .reshape(total_rows, 1, num_heads)
                .contiguous(),
                kv_flat.view(pages, page_size, 1, 132),
                (
                    block_tables
                    if int(block_tables.shape[0]) == batch
                    else block_tables[::next_n]
                )
                .to(torch.int32)
                .contiguous(),
                seqlens.to(torch.int32)
                .reshape(batch, next_n)
                .contiguous(),
                max_seq_len,
                page_size,
            )
            logits.masked_fill_(logits == float("-inf"), 0.0)
            return logits
        except Exception as exc:  # noqa: BLE001 - torch body below
            _common.native_failed(
                KERNEL_PAGED_MQA_LOGITS, "fp8_paged_mqa_logits", exc
            )

    logits = torch.zeros(
        (total_rows, max_seq_len), dtype=torch.float32, device=q_fp8.device
    )
    if total_rows == 0 or max_seq_len == 0:
        return logits

    tables_expanded = int(block_tables.shape[0]) == total_rows
    rows_per_chunk = max(
        1, LOGITS_CHUNK_BYTES // max(1, num_heads * max_seq_len * 4)
    )
    for start in range(0, total_rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, total_rows)
        rows = torch.arange(start, stop, device=q_fp8.device)
        # request index for the page table, and the row's own context length:
        # a (B, next_n) ``seqlens`` is row-major, so row ``r`` reads ``flat[r]``
        batch_of_row = rows // next_n if next_n > 1 else rows
        lens = lens_flat[
            rows.clamp(max=max(lens_flat.numel() - 1, 0))
        ].clamp(min=0, max=max_seq_len)
        max_len_int = int(lens.max().item()) if lens.numel() else 0
        nb_pages = (max_len_int + page_size - 1) // page_size
        if nb_pages == 0:
            continue
        tables = block_tables[rows] if tables_expanded else block_tables[batch_of_row]
        tables = tables[:, :nb_pages].clamp(min=0, max=pages - 1).to(torch.int64)

        gathered = kv_flat[tables.reshape(-1)].reshape(
            stop - start, nb_pages * page_size, head_dim + 4
        )
        k_float = _common.e4m3_decode(
            gathered[:, :, :head_dim].contiguous()
        ).to(torch.float32)
        k_scales = (
            gathered[:, :, head_dim:]
            .contiguous()
            .view(torch.float32)
            .reshape(stop - start, nb_pages * page_size)
        )

        # The key set differs per row, so the matmul is per row-block, not a
        # shared [len, D] operand.
        slab = torch.einsum("rhd,rjd->rhj", q_flat[start:stop], k_float)
        slab.relu_()
        slab.mul_(weights[start:stop].unsqueeze(-1))
        scores = slab.sum(dim=1) * k_scales

        limit = min(max_seq_len, nb_pages * page_size)
        positions = torch.arange(limit, device=q_fp8.device).unsqueeze(0)
        valid = positions < lens.unsqueeze(1)
        logits[start:stop, :limit] = torch.where(
            valid, scores[:, :limit], torch.zeros_like(scores[:, :limit])
        )
    return logits


# ---------------------------------------------------------------------------
# get_paged_mqa_logits_metadata
# ---------------------------------------------------------------------------
def get_paged_mqa_logits_metadata(seqlens=None, block_kv=64, num_sm=None, *args, **kwargs):
    """DeepGEMM paged-MQA tile schedule for ``seqlens``.

    Native first: the delivered ``xspeedgate_ops.get_paged_mqa_logits_metadata``
    implements the same 256-token split arithmetic and returns the documented
    ``[num_sm + 1, 2]`` int32 table, which is what a DeepGEMM-shaped consumer
    expects.  The op only decides how rows are split across CTAs — every logit is
    identical to a single launch — so the torch stand-in returns a structurally
    valid empty schedule, which both consumers here treat as "single launch".
    """
    _common.note(KERNEL_PAGED_MQA_META)
    device = seqlens.device if isinstance(seqlens, torch.Tensor) else None
    op = _common.native_op(KERNEL_PAGED_MQA_META, "get_paged_mqa_logits_metadata")
    if (
        op is not None
        and isinstance(seqlens, torch.Tensor)
        and _common.on_device(seqlens)
        and int(block_kv) in (64, 128)
        and isinstance(num_sm, int)
        and 1 <= int(num_sm) <= 1024
        and seqlens.dtype in (torch.int32, torch.int64)
    ):
        try:
            _common.note_native(
                KERNEL_PAGED_MQA_META, "get_paged_mqa_logits_metadata"
            )
            return op(seqlens.reshape(-1), int(block_kv), int(num_sm))
        except Exception as exc:  # noqa: BLE001 - torch stand-in below
            _common.native_failed(
                KERNEL_PAGED_MQA_META, "get_paged_mqa_logits_metadata", exc
            )
    return torch.empty(0, dtype=torch.int32, device=device)


# ---------------------------------------------------------------------------
# transform_index_page_table_{prefill,decode}
# ---------------------------------------------------------------------------
# Upstream ships both a Triton kernel and a torch reference
# (``transform_index_page_table_*_ref``) in the same module, but the public
# entry points are hardwired to the ``_fast`` (Triton) wrapper
# (``sglang/kernels/ops/attention/dsa/transform_index.py:11-16``).  The DSA
# backend calls them on every prefill and every decode step to rewrite top-k
# indices through the page table, so on a backend without Triton they must be
# re-pointed at the shipped reference rather than re-implemented.
#
# Semantics of the reference (identical to the kernel):
#   ``result[i, j] = page_table[i, topk_indices[i, j]]`` for non-negative
#   indices, ``-1`` where ``topk_indices < 0`` (the "invalid slot" sentinel);
#   ``page_size`` must be 1.  The reference clamps the index for memory safety
#   and then writes ``-1`` over the sentinel slots — i.e. the two separate steps
#   ``accuracy-debug.md`` §5.2 requires, already done by upstream.
KERNEL_TRANSFORM_INDEX = "transform_index_page_table"
TRANSFORM_INDEX_PATHS = (
    "sglang.kernels.ops.attention.dsa.transform_index",
    "sglang.srt.layers.attention.dsa.transform_index",
)


def _transform_index_module():
    """Return the (alias-shared) transform_index module, or ``None``."""
    module = None
    for path in TRANSFORM_INDEX_PATHS:
        module = sys.modules.get(path)
        if module is not None:
            break
    if module is None:
        try:
            import importlib

            module = importlib.import_module(TRANSFORM_INDEX_PATHS[0])
        except Exception:  # noqa: BLE001
            return None
    if not hasattr(module, "transform_index_page_table_prefill_ref"):
        return None
    return module


def transform_index_prefill_body(
    page_table,
    topk_indices,
    extend_lens_cpu,
    page_size=1,
    output_num_tokens=None,
    page_table_is_expanded=False,
    cu_seqlens_q=None,
    **kwargs,
):
    """Torch equivalent of ``transform_index_page_table_prefill_fast``."""
    _common.note(KERNEL_TRANSFORM_INDEX)
    module = _transform_index_module()
    return module.transform_index_page_table_prefill_ref(
        page_table=page_table,
        topk_indices=topk_indices,
        extend_lens_cpu=extend_lens_cpu,
        page_size=page_size,
        output_num_tokens=output_num_tokens,
        page_table_is_expanded=page_table_is_expanded,
    )


def transform_index_decode_body(
    page_table, topk_indices, result=None, page_size=1, **kwargs
):
    """Torch equivalent of ``transform_index_page_table_decode_fast``.

    MTP (NEXTN, next_n > 1) expands each request into consecutive verify rows
    on the topk side (the target-verify metadata kernel writes one
    ``seqlens_expanded`` per draft offset, rows grouped per request), while
    ``metadata.page_table_1`` still carries one row per request.  The upstream
    reference asserts the two row counts match, so the page table is repeated
    per request here before the gather; a non-divisible mismatch falls through
    to the reference body, which raises its own assertion.
    """
    _common.note(KERNEL_TRANSFORM_INDEX)
    module = _transform_index_module()
    # Native rung: a delivered ``transform_index_page_table_decode`` XPU op is
    # preferred over the torch gather, exactly like the other shims.  The op is
    # expected to mirror the reference signature (page_table, topk_indices,
    # result=None, page_size=1) and write ``result`` in place when given; a
    # wheel without it resolves to None and the torch body below serves.  The
    # MTP page-table expansion applies to whichever rung runs.
    native = _common.native_op(
        KERNEL_TRANSFORM_INDEX, "transform_index_page_table_decode"
    )
    pt_rows = int(page_table.shape[0])
    tk_rows = int(topk_indices.shape[0])
    if native is not None and _common.on_device(topk_indices):
        try:
            _common.note_native(
                KERNEL_TRANSFORM_INDEX, "transform_index_page_table_decode"
            )
            return native(
                page_table, topk_indices, result, int(page_size)
            )
        except Exception as exc:  # noqa: BLE001 - torch body below
            _common.native_failed(
                KERNEL_TRANSFORM_INDEX, "transform_index_page_table_decode", exc
            )
    if page_size == 1 and pt_rows and tk_rows != pt_rows:
        if tk_rows > pt_rows and tk_rows % pt_rows == 0:
            # MTP verify: topk rows are the real expanded rows (bs*next_n), one
            # page-table row per request; repeat each request row.
            page_table = page_table.repeat_interleave(tk_rows // pt_rows, dim=0)
        elif tk_rows > pt_rows:
            # decode: ``_pad_topk_indices`` padded topk rows with -1 to the q
            # row count, so the page table is padded the same way; the padded
            # topk rows gather from the duplicated row and are then rewritten
            # to -1 by the reference body, so the data is untouched.
            page_table = torch.cat(
                [page_table, page_table[-1:].expand(tk_rows - pt_rows, -1)],
                dim=0,
            )
    return module.transform_index_page_table_decode_ref(
        page_table=page_table,
        topk_indices=topk_indices,
        result=result,
        page_size=page_size,
    )


# ---------------------------------------------------------------------------
# sgl_kernel fast top-k selection / transform (DSA indexer)
# ---------------------------------------------------------------------------
# ``dsa_topk_backend.DSATopKBackend.topk_transform`` dispatches to
# ``sgl_kernel.fast_topk_transform_fused`` (PAGED) and
# ``sgl_kernel.fast_topk_transform_ragged_fused`` (RAGGED) whenever
# ``SGLANG_DSA_FUSE_TOPK`` is on (default), and ``topk_func`` uses
# ``sgl_kernel.fast_topk_v2`` when the fused path is bypassed.  All three are
# ``torch.ops.sgl_kernel.*`` CUDA kernels, which do not exist on P800 — the
# plugin stub raises ``NotImplementedError`` (observed on the first warmup
# prefill, from ``Indexer._forward_cuda_k_only``).
#
# Torch equivalents, following the documented contract in
# ``sgl_kernel/top_k.py``:
#   * only the window ``[row_starts[i], row_starts[i] + lengths[i])`` of row
#     ``i`` participates (``row_starts`` is None for the paged decode shape);
#   * ``topk`` largest entries, invalid slots padded with ``-1``;
#   * PAGED: the selected column is mapped through the ``page_size == 1`` page
#     table (``out = page_table[row, col]``);
#   * RAGGED: the offset of the row inside the ragged KV is added.
KERNEL_DSA_TOPK = "fast_topk_transform_fused"
SGL_KERNEL_PATHS = ("sgl_kernel",)


def _topk_window_indices(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts=None,
):
    """Return ``(indices[B, topk] int32, keep_mask[B, topk])`` for the window.

    ``keep_mask`` is False on the ``-1`` padding slots, so the caller can mask
    the transformed value without a second pass over the scores.

    The xspeedgate kernel covers the decode-window pose (window starts at
    column 0, ``lengths`` = per-row prefix length); a non-zero ``row_starts``
    keeps the torch reference (prefill/extend windows offset inside the row).
    Slot order is the kernel's radix-set semantics: the consumer treats the
    selected columns as a set, so the torch ``sorted=True`` order was never a
    contract.
    """
    if score.dim() != 2:
        score = score.reshape(score.shape[0], -1)
    batch, width = score.shape
    device = score.device
    if row_starts is not None and int((row_starts != 0).sum().item()) != 0:
        # prefill/extend windows offset inside the row: torch reference path
        return _topk_window_indices_torch(score, lengths, topk, row_starts)
    # 算子接入 r2(20261119, wheel 4e83327):fused_topk_window_indices(A 方案)。
    # 部署 B(bs/rank)=1:selected 列升序(原 topk 降序)——消费者只当集合+keep_mask,
    # 非契约(11-16 定);topk > width 仍走 torch(保守,防 pad 语义未验);
    # 升序保证 keep_mask 逐位一致。失败回退 torch 参考。
    try:
        # 20261119 修正:发布机线 fused_topk_window_indices 已支持 topk>width
        # (kernel k_cap=max(1,min(topk,width)),超槽尾 -1/False 填充,与 torch 参考
        # min(topk,width) clamp+pad 语义逐位一致——xpu 源注释+实测核对)。
        # 早前"topk>width 回退"守卫过严(主树线旧版硬检查的遗留),已移除;
        # 仅保留异常兜底。
        s32 = score.to(torch.float32).contiguous()
        l32 = lengths.to(torch.int32).contiguous().reshape(-1)
        indices, slot_valid = torch.ops.xspeedgate_ops.fused_topk_window_indices(
            s32, l32, int(topk), None)
        return indices.to(torch.int32), slot_valid.to(torch.bool)
    except Exception:
        return _topk_window_indices_torch(score, lengths, topk, row_starts)


def _topk_window_indices_torch(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts=None,
):
    """Torch reference for the window top-k (kept for the offset pose and as
    the kernel's fallback)."""
    if score.dim() != 2:
        score = score.reshape(score.shape[0], -1)
    batch, width = score.shape
    device = score.device
    lengths = lengths.to(torch.int64).reshape(-1)
    if row_starts is not None:
        starts = row_starts.to(torch.int64).reshape(-1)
    else:
        starts = torch.zeros(batch, dtype=torch.int64, device=device)
    ends = starts + lengths

    cols = torch.arange(width, device=device, dtype=torch.int64).unsqueeze(0)
    valid = (cols >= starts.unsqueeze(1)) & (cols < ends.unsqueeze(1))
    masked = score.masked_fill(~valid, torch.finfo(score.dtype).min)

    k = max(1, min(int(topk), width))
    _, selected = torch.topk(masked, k, dim=-1)
    selected = selected.to(torch.int32)

    ranks = torch.arange(k, device=device, dtype=torch.int64).unsqueeze(0)
    keep = ranks < (ends - starts).clamp(min=0, max=k).unsqueeze(1)

    if k < int(topk):
        pad = int(topk) - k
        selected = torch.cat(
            [selected, torch.full((batch, pad), -1, dtype=torch.int32, device=device)],
            dim=1,
        )
        keep = torch.cat(
            [keep, torch.zeros((batch, pad), dtype=torch.bool, device=device)], dim=1
        )
    return selected, keep


def fast_topk_v2(score, lengths, topk, row_starts=None):
    """Torch replacement for ``sgl_kernel.fast_topk_v2``."""
    _common.note(KERNEL_DSA_TOPK)
    selected, keep = _topk_window_indices(score, lengths, topk, row_starts)
    return torch.where(keep, selected, torch.full_like(selected, -1))


def _rows_to_page_table_row(score, page_table, cu_seqlens_q):
    """Map each score row to its page-table row.

    A prefill batch has several query rows per request but only one page-table
    row per request, so the fused kernel derives the page-table row from
    ``cu_seqlens_q`` rather than using the score row index (observed shape:
    score ``[6, 2048]`` vs page table ``[1, 6]`` for a single 6-token request).
    Returns ``None`` when the two align 1:1.
    """
    rows = score.shape[0]
    table_rows = page_table.shape[0]
    if table_rows == rows:
        return None
    if cu_seqlens_q is not None:
        cu = cu_seqlens_q.reshape(-1).to(torch.int64)
        if cu.numel() == table_rows + 1:
            counts = (cu[1:] - cu[:-1]).clamp(min=0)
            index = torch.repeat_interleave(
                torch.arange(table_rows, device=score.device), counts
            )
            if index.numel() == rows:
                return index
    if table_rows == 1:
        return torch.zeros(rows, dtype=torch.int64, device=score.device)
    raise RuntimeError(
        "fast_topk_transform_fused (torch shim): cannot map "
        f"{rows} score rows onto {table_rows} page-table rows "
        f"(cu_seqlens_q={None if cu_seqlens_q is None else cu_seqlens_q.tolist()})"
    )


def fast_topk_transform_fused(
    score, lengths, page_table_size_1, cu_seqlens_q=None, topk=2048, row_starts=None
):
    """Torch replacement for ``sgl_kernel.fast_topk_transform_fused``."""
    _common.note(KERNEL_DSA_TOPK)
    selected, keep = _topk_window_indices(score, lengths, topk, row_starts)
    page_table = page_table_size_1.to(torch.int32)
    # Memory safety first: ``selected`` indexes score columns, the page table is
    # only as wide as the KV length, and the ``-1`` padding slots are masked out
    # below (accuracy-debug.md §5.2 - clamp the index, then mask the value).
    gather_idx = selected.to(torch.int64).clamp(
        min=0, max=max(page_table.shape[1] - 1, 0)
    )
    row_index = _rows_to_page_table_row(score, page_table, cu_seqlens_q)
    if row_index is not None:
        page_table = page_table.index_select(0, row_index)
    out = torch.gather(page_table, 1, gather_idx)
    return torch.where(keep, out, torch.full_like(out, -1))


def fast_topk_transform_ragged_fused(
    score, lengths, topk_indices_offset, topk=2048, row_starts=None
):
    """Torch replacement for ``sgl_kernel.fast_topk_transform_ragged_fused``."""
    _common.note(KERNEL_DSA_TOPK)
    selected, keep = _topk_window_indices(score, lengths, topk, row_starts)
    offsets = topk_indices_offset.to(torch.int32).reshape(-1, 1)
    out = selected + offsets
    return torch.where(keep, out, torch.full_like(out, -1))


def _install_dsa_topk() -> bool:
    ok = _common.patch_symbol_for(
        KERNEL_DSA_TOPK,
        SGL_KERNEL_PATHS,
        "fast_topk_transform_fused",
        lambda _original: fast_topk_transform_fused,
        create_missing=True,
    )
    for symbol, body in (
        ("fast_topk_transform_ragged_fused", fast_topk_transform_ragged_fused),
        ("fast_topk_v2", fast_topk_v2),
    ):
        ok = (
            _common.patch_symbol_for(
                KERNEL_DSA_TOPK,
                SGL_KERNEL_PATHS,
                symbol,
                lambda _original, _body=body: _body,
                create_missing=True,
            )
            and ok
        )
    return ok


def _install_transform_index() -> bool:
    ok = _common.patch_symbol_for(
        KERNEL_TRANSFORM_INDEX,
        TRANSFORM_INDEX_PATHS,
        "transform_index_page_table_prefill",
        lambda _original: transform_index_prefill_body,
    )
    ok = (
        _common.patch_symbol_for(
            KERNEL_TRANSFORM_INDEX,
            TRANSFORM_INDEX_PATHS,
            "transform_index_page_table_decode",
            lambda _original: transform_index_decode_body,
        )
        and ok
    )
    return ok


def _ensure_deep_gemm():
    """Materialise the ``deep_gemm`` module before patching its attributes.

    The CUDA DeepGEMM build is absent on P800; the plugin's ``deep_geem_hook``
    normally creates the stub while ``register_all`` imports the hook modules.
    Reuse it so this batch also works when installed on its own.
    """
    try:
        from sglang_kunlun.kernels import deep_geem_hook

        return deep_geem_hook._get_or_create_deep_gemm_module()
    except Exception:  # noqa: BLE001 - fall back to a bare namespace
        import types

        module = sys.modules.get("deep_gemm")
        if module is None:
            module = types.ModuleType("deep_gemm")
            sys.modules["deep_gemm"] = module
        return module


class _RoundRobinSplitGrid:
    """Torch body for the Triton ``kernel[(1,)](...)`` CP q-split launch.

    ``InterleaveCP.shard_per_request`` imports this kernel at call time and
    launches it with a one-element grid. On P800 the installed Triton has no
    ``cuda`` backend, so the launch dies before any CP prefill runs; the
    computation itself is a per-request remainder walk over at most the batch
    size, which is exactly what the kernel does. Prefill is eager, so the
    host-side read of the (small) sequence-length vector is safe.
    """

    def __getitem__(self, _grid):
        return self._run

    def _run(self, in_seqs, out_seqs, bs_idx, tokens, cp_size, cp_rank):
        lens = in_seqs[: int(tokens)].detach().to("cpu").tolist()
        extra = 0
        q_lens = []
        idx = []
        for bs, cur_len in enumerate(lens):
            cur_len += extra
            cur_seq = cur_len // cp_size + int(cur_len % cp_size > cp_rank)
            if cur_seq > 0:
                idx.append(bs)
                q_lens.append(cur_seq)
            extra = cur_len - cur_seq * cp_size
        if q_lens:
            out_seqs.copy_(
                torch.tensor(q_lens, dtype=out_seqs.dtype, device=out_seqs.device)
            )
            bs_idx.copy_(
                torch.tensor(idx, dtype=bs_idx.dtype, device=bs_idx.device)
            )


def _install_cp_split() -> bool:
    return _common.patch_symbol_for(
        KERNEL_CP_SPLIT,
        CP_SPLIT_PATHS,
        KERNEL_CP_SPLIT,
        lambda _original: _RoundRobinSplitGrid(),
    )


def install() -> bool:
    """Install the five indexer shims (idempotent, individually switchable)."""
    _ensure_deep_gemm()
    installed = False
    simple = (
        (KERNEL_MQA_LOGITS, "fp8_mqa_logits", fp8_mqa_logits),
        (
            KERNEL_PAGED_MQA_LOGITS,
            "fp8_paged_mqa_logits",
            fp8_paged_mqa_logits,
        ),
        (
            KERNEL_PAGED_MQA_META,
            "get_paged_mqa_logits_metadata",
            get_paged_mqa_logits_metadata,
        ),
    )
    jobs = [
        (KERNEL_ACT_QUANT, _install_act_quant),
        (KERNEL_GET_KS, _install_get_ks),
        (KERNEL_TRANSFORM_INDEX, _install_transform_index),
        (KERNEL_DSA_TOPK, _install_dsa_topk),
        (KERNEL_CP_SPLIT, _install_cp_split),
    ]
    for kernel, symbol, body in simple:
        jobs.append(
            (
                kernel,
                (
                    lambda k=kernel, s=symbol, b=body: _common.patch_symbol_for(
                        k,
                        MQA_LOGITS_PATHS,
                        s,
                        lambda _original: b,
                        # ``deep_gemm`` is a stub on P800: the attribute does not
                        # exist until this batch defines it
                        create_missing=True,
                    )
                ),
            )
        )

    for kernel, installer in jobs:
        if not _common.enabled(kernel):
            logger.info(
                "sglang-kunlun glm53 shims: %s disabled by %s",
                kernel,
                _common.switch_name(kernel),
            )
            continue
        try:
            installed |= bool(installer())
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "sglang-kunlun glm53 shims: %s install failed: %s: %s",
                kernel,
                type(exc).__name__,
                exc,
            )
    return installed
