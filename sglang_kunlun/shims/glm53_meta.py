# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Shims for the three fused DSA metadata kernels (``kernels/ops/attention/dsa_metadata.py``).

These are pure index arithmetic — no matmuls, no scaling — so the torch bodies
below are *bit-exact* replicas, not approximations.  They still matter: they run
once per decode step inside the captured graph, and a wrong page table or a
missing ``cache_seqlens`` clamp is the classic "first token right, every later
token wrong" failure.

``_fused_dsa_decode_metadata_kernel`` (``:15``, P0, every decode step)
    ``cache_seqlens = seq_lens``, ``cu_seqlens_k = [0, cumsum(seq_lens)]``,
    ``dsa_cache_seqlens = min(seq_len, index_topk)`` (+ its prefix sum), the wide
    ``page_size=1`` table (optional: the fused decode graph drops it) and the
    compact ``real_page_table`` written as ``req_to_token // real_page_size`` at
    every ``real_page_size``-th column.

``_fused_dsa_target_verify_metadata_kernel`` (``:211``, P1, speculative decode)
    Same idea with each request expanded into ``next_n`` rows:
    ``cache_seq = min(seq_len + next_n, max_context_len)`` and
    ``seqlens_expanded = cache_seq - next_n + draft_off + 1``.

``_fused_dsa_draft_extend_metadata_kernel`` (``:459``, P1, draft extend)
    ``cache_seqlens = seq_lens`` per request, and ``seqlens_expanded`` for the
    concatenated draft tokens with a ``max(..., 0)`` clamp — a *negative* row
    length would otherwise be read as ``uint32`` by the top-k v2 kernel and
    illegal-address.

Common contract of all three (kept verbatim): a page-table row is written only
over its live prefix, and only up to the last 128-column block that starts
before the request's KV length.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang_kunlun.shims import _common

logger = logging.getLogger(__name__)

KERNEL_DECODE = "_fused_dsa_decode_metadata_kernel"
KERNEL_TARGET_VERIFY = "_fused_dsa_target_verify_metadata_kernel"
KERNEL_DRAFT_EXTEND = "_fused_dsa_draft_extend_metadata_kernel"

MODULE_PATHS = (
    "sglang.kernels.ops.attention.dsa_metadata",
    "sglang.srt.layers.attention.dsa_metadata",
)

BLOCK_N = 128


def _written_width(kv_len: int, max_len: int) -> int:
    """Columns a page-table row actually receives.

    The kernel skips every 128-column block that starts at or past ``kv_len``,
    so the written region is ``[0, ceil(kv_len / 128) * 128)`` clipped to the
    table width — not the whole row.
    """
    if kv_len <= 0:
        return 0
    blocks = (int(kv_len) + BLOCK_N - 1) // BLOCK_N
    return min(blocks * BLOCK_N, int(max_len))


def _decode_skip_reason(
    native, batch, max_len, seq_lens, req_pool_indices, req_to_token,
    cache_seqlens, cu_seqlens_k, dsa_cache_seqlens, dsa_cu_seqlens_k,
) -> str:
    """Why the fused decode-metadata op cannot serve this call ('' = it can).

    Only the small per-step vectors are coerced (int32/int64, a few elements);
    the request table is a per-step [bs, max_len] view and is *not* copied, so a
    non-int32/non-contiguous table keeps the torch body.
    """
    if native is None:
        return ""
    if batch <= 0:
        return "empty batch"
    if max_len is None:
        return "max_len not provided"
    if not seq_lens.is_cuda:
        return "seq_lens not on device"
    if not _int32_contig(req_to_token):
        return f"req_to_token is {req_to_token.dtype}, not contiguous int32 (a per-step copy would be needed)"
    for name, tensor in (
        ("cache_seqlens", cache_seqlens),
        ("cu_seqlens_k", cu_seqlens_k),
        ("dsa_cache_seqlens", dsa_cache_seqlens),
        ("dsa_cu_seqlens_k", dsa_cu_seqlens_k),
    ):
        if not (isinstance(tensor, torch.Tensor) and tensor.dtype == torch.int32):
            return f"{name} is not int32"
    if not isinstance(seq_lens, torch.Tensor) or seq_lens.dtype not in (torch.int32, torch.int64):
        return "seq_lens dtype"
    if not isinstance(req_pool_indices, torch.Tensor) or req_pool_indices.dtype not in (
        torch.int32, torch.int64,
    ):
        return "req_pool_indices dtype"
    return ""


def _int32_contig(tensor: torch.Tensor) -> bool:
    """True when ``tensor`` is already the int32 contiguous form the ops take."""
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.dtype == torch.int32
        and tensor.is_contiguous()
    )


def _int32_or_int64_contig(tensor: torch.Tensor) -> bool:
    """True when ``tensor`` is a contiguous device tensor of int32 or int64.

    Upstream ``ForwardBatch.seq_lens`` (and the cuda-graph replay slot) is
    int64.  All three fused metadata ops ship both ``<int>`` and ``<long>``
    kernel instantiations from xspeedgate_ops ``1.8.0+31b71cf`` on, so int64
    ``seq_lens`` is a valid ABI input; the kernel narrows like the upstream
    ``.to(torch.int32)``.
    """
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.dtype in (torch.int32, torch.int64)
        and tensor.is_contiguous()
    )


def _int64_contig(tensor: torch.Tensor) -> bool:
    """True when ``tensor`` is already the int64 contiguous form the ops take."""
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.dtype == torch.int64
        and tensor.is_contiguous()
    )


def _metadata_native_op(kernel: str, op_name: str, *tensors) -> Optional[object]:
    """Return the delivered metadata op when the policy holds for ``tensors``.

    All three metadata ops write into caller-provided buffers (``Tensor(a!)``)
    and never sync, so they are capture-safe; the guard is only "native enabled,
    op present, first argument on device".
    """
    op = _common.native_op(kernel, op_name)
    if op is None or not tensors or not _common.on_device(tensors[0]):
        return None
    return op


def _write_page_tables(
    rows: torch.Tensor,
    values: torch.Tensor,
    widths: torch.Tensor,
    page_table_1: Optional[torch.Tensor],
    real_page_table: Optional[torch.Tensor],
    real_page_size: int,
    max_len: int,
) -> None:
    """Scatter ``values`` over each row's live prefix into both page tables.

    ``widths`` holds the request's KV length per row; the live region is
    ``ceil(len / 128) * 128`` clipped to the table width, exactly like the
    kernel's ``if col_block * BLOCK_N >= kv_len: return`` early-exit.  Columns
    past it keep whatever the graph left there (consumers bound their reads by
    ``cache_seqlens``).
    """
    num_rows = int(rows.shape[0])
    if num_rows == 0:
        return
    live = ((widths.to(torch.int64) + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    live = live.clamp(min=0, max=int(max_len))
    cols = torch.arange(int(max_len), device=values.device)
    mask = cols.unsqueeze(0) < live.unsqueeze(1)
    if page_table_1 is not None:
        target_cols = torch.arange(int(max_len), device=values.device)
        dst = page_table_1[rows[:, None], target_cols[None, :]]
        page_table_1[rows[:, None], target_cols[None, :]] = torch.where(
            mask, values[:, : int(max_len)], dst
        )
    if real_page_table is not None and int(real_page_size) > 1:
        page_size = int(real_page_size)
        num_compact = min(
            int(real_page_table.shape[1]), (int(max_len) + page_size - 1) // page_size
        )
        compact_cols = torch.arange(num_compact, device=values.device) * page_size
        compact_mask = compact_cols.unsqueeze(0) < live.unsqueeze(1)
        compact_idx = torch.arange(num_compact, device=values.device)
        current = real_page_table[rows[:, None], compact_idx[None, :]]
        new = values[:, compact_cols] // page_size
        real_page_table[rows[:, None], compact_idx[None, :]] = torch.where(
            compact_mask, new, current
        )


def decode_metadata_body(
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    page_table_1: Optional[torch.Tensor],
    dsa_cache_seqlens: torch.Tensor,
    dsa_cu_seqlens_k: torch.Tensor,
    real_page_table: torch.Tensor,
    # --- kernel launch tail: ``kernel[grid](*args)`` passes these POSITIONALLY ---
    # Upstream ``fused_dsa_decode_metadata`` launches the Triton kernel with the
    # strides and the scalars as positional arguments (dsa_metadata.py:174).  This
    # shim replaces the *kernel object*, so the body must accept that exact order;
    # a keyword-only signature raised ``takes 9 positional arguments but 23 were
    # given`` on the first decode-graph replay.  Defaults keep a keyword caller
    # (and the plain-torch path) working.
    seq_lens_stride: Optional[int] = None,
    req_pool_indices_stride: Optional[int] = None,
    req_to_token_stride_0: Optional[int] = None,
    req_to_token_stride_1: Optional[int] = None,
    page_table_stride_0: Optional[int] = None,
    page_table_stride_1: Optional[int] = None,
    real_page_table_stride_0: Optional[int] = None,
    real_page_table_stride_1: Optional[int] = None,
    bs: Optional[int] = None,
    max_len: Optional[int] = None,
    dsa_index_topk: int = 2048,
    real_page_size: int = 1,
    has_real_page_table: Optional[bool] = None,
    has_page_table_1: Optional[bool] = None,
    **_ignored,
) -> None:
    """Decode-step DSA metadata (``fused_dsa_decode_metadata`` kernel body)."""
    _common.note(KERNEL_DECODE)
    batch = int(bs if bs is not None else seq_lens.shape[0])
    # --- native rung: xspeedgate_ops.fused_dsa_decode_metadata --------------
    # Same six outputs in one launch (the capture contract needs that), same
    # optional-table handling, and it clamps the page-table write to each row's
    # live prefix just like the Triton kernel.
    native = _metadata_native_op(
        KERNEL_DECODE, "fused_dsa_decode_metadata", seq_lens
    )
    skip = _decode_skip_reason(
        native, batch, max_len, seq_lens, req_pool_indices, req_to_token,
        cache_seqlens, cu_seqlens_k, dsa_cache_seqlens, dsa_cu_seqlens_k,
    )
    if native is None or skip:
        if native is not None:
            _common.native_skip(KERNEL_DECODE, "fused_dsa_decode_metadata", skip)
    else:
        wide_native = (
            page_table_1
            if (has_page_table_1 is None or bool(has_page_table_1))
            else None
        )
        compact_native = (
            real_page_table
            if int(real_page_size) > 1
            and (has_real_page_table is None or bool(has_real_page_table))
            else None
        )
        try:
            _common.note_native(KERNEL_DECODE, "fused_dsa_decode_metadata")
            native(
                seq_lens.to(torch.int32).contiguous(),
                req_pool_indices.to(torch.int64).contiguous(),
                req_to_token.to(torch.int32).contiguous(),
                cache_seqlens,
                cu_seqlens_k,
                wide_native,
                dsa_cache_seqlens,
                dsa_cu_seqlens_k,
                compact_native,
                int(batch),
                int(max_len),
                int(dsa_index_topk),
                int(real_page_size),
            )
            return
        except Exception as exc:  # noqa: BLE001 - torch body below
            _common.native_failed(KERNEL_DECODE, "fused_dsa_decode_metadata", exc)
    if batch <= 0:
        cu_seqlens_k[:1].zero_()
        dsa_cu_seqlens_k[:1].zero_()
        return
    seq = seq_lens.reshape(-1)[:batch].to(torch.int32)
    cache_seqlens[:batch] = seq
    cu_seqlens_k[:1].zero_()
    cu_seqlens_k[1 : batch + 1] = torch.cumsum(seq.to(torch.int64), dim=0)
    dsa_seq = torch.minimum(seq.to(torch.int64), torch.tensor(int(dsa_index_topk))).to(
        torch.int32
    )
    dsa_cache_seqlens[:batch] = dsa_seq
    dsa_cu_seqlens_k[:1].zero_()
    dsa_cu_seqlens_k[1 : batch + 1] = torch.cumsum(dsa_seq.to(torch.int64), dim=0)

    if max_len is not None:
        width = int(max_len)
    elif page_table_1 is not None:
        width = int(page_table_1.shape[1])
    else:
        # wide table dropped by the fused decode graph: the compact table plus
        # req_to_token are the only width bounds left.
        width = min(
            int(req_to_token.shape[1]),
            int(real_page_table.shape[1]) * max(int(real_page_size), 1),
        )
    req_idx = req_pool_indices.reshape(-1)[:batch].to(torch.int64)
    values = req_to_token[req_idx, :width].to(torch.int32)
    # The wide table is optional (the fused decode graph drops it), in which
    # case the compact table is the only consumer.  Honor the kernel's
    # HAS_* constexprs: when the wide table is dropped the launcher still passes
    # the compact table as a dummy pointer for the stride args, so writing it as
    # if it were the wide table would corrupt real_page_table with page_size=1
    # values.
    wide = page_table_1 if (has_page_table_1 is None or bool(has_page_table_1)) else None
    compact = (
        real_page_table
        if int(real_page_size) > 1
        and (has_real_page_table is None or bool(has_real_page_table))
        else None
    )
    _write_page_tables(
        torch.arange(batch, device=seq.device),
        values,
        seq.to(torch.int64),
        wide,
        compact,
        int(real_page_size),
        width,
    )


def target_verify_metadata_body(
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    page_table_1: Optional[torch.Tensor],
    seqlens_expanded: torch.Tensor,
    dsa_cache_seqlens: torch.Tensor,
    dsa_cu_seqlens_k: torch.Tensor,
    real_page_table: torch.Tensor,
    paged_mqa_ctx_lens_2d: Optional[torch.Tensor] = None,
    # --- kernel launch tail, passed POSITIONALLY (see decode_metadata_body) ---
    seq_lens_stride: Optional[int] = None,
    req_pool_indices_stride: Optional[int] = None,
    req_to_token_stride_0: Optional[int] = None,
    req_to_token_stride_1: Optional[int] = None,
    page_table_stride_0: Optional[int] = None,
    page_table_stride_1: Optional[int] = None,
    real_page_table_stride_0: Optional[int] = None,
    real_page_table_stride_1: Optional[int] = None,
    paged_mqa_ctx_lens_stride_0: Optional[int] = None,
    paged_mqa_ctx_lens_stride_1: Optional[int] = None,
    bs: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    dsa_index_topk: int = 2048,
    real_page_size: int = 64,
    next_n: int = 1,
    max_context_len: Optional[int] = None,
    has_real_page_table: Optional[bool] = None,
    has_paged_mqa_ctx_lens: Optional[bool] = None,
    has_page_table_1: Optional[bool] = None,
    **_ignored,
) -> None:
    """Target-verify DSA metadata (``fused_dsa_target_verify_metadata`` body)."""
    _common.note(KERNEL_TARGET_VERIFY)
    batch = int(bs if bs is not None else seq_lens.shape[0])
    native = _metadata_native_op(
        KERNEL_TARGET_VERIFY, "fused_dsa_target_verify_metadata", seq_lens
    )
    if (
        native is not None
        and batch > 0
        and max_seqlen_k is not None
        and _int32_or_int64_contig(seq_lens)
        and _int64_contig(req_pool_indices)
        and _int32_contig(req_to_token)
        and all(
            _int32_contig(t)
            for t in (
                cache_seqlens,
                cu_seqlens_k,
                seqlens_expanded,
                dsa_cache_seqlens,
                dsa_cu_seqlens_k,
            )
        )
        and (paged_mqa_ctx_lens_2d is None or _int32_contig(paged_mqa_ctx_lens_2d))
    ):
        wide_native = (
            page_table_1
            if (has_page_table_1 is None or bool(has_page_table_1))
            else None
        )
        compact_native = (
            real_page_table
            if int(real_page_size) > 1
            and (has_real_page_table is None or bool(has_real_page_table))
            else None
        )
        try:
            _common.note_native(
                KERNEL_TARGET_VERIFY, "fused_dsa_target_verify_metadata"
            )
            native(
                seq_lens,
                req_pool_indices,
                req_to_token,
                cache_seqlens,
                cu_seqlens_k,
                wide_native,
                seqlens_expanded,
                dsa_cache_seqlens,
                dsa_cu_seqlens_k,
                compact_native,
                paged_mqa_ctx_lens_2d,
                int(batch),
                int(next_n),
                int(max_seqlen_k),
                int(dsa_index_topk),
                int(real_page_size),
                int(max_context_len if max_context_len is not None else 0),
            )
            return
        except Exception as exc:  # noqa: BLE001 - torch body below
            _common.native_failed(
                KERNEL_TARGET_VERIFY, "fused_dsa_target_verify_metadata", exc
            )
    if batch <= 0:
        cu_seqlens_k[:1].zero_()
        dsa_cu_seqlens_k[:1].zero_()
        return
    next_n = max(int(next_n), 1)
    seq = seq_lens.reshape(-1)[:batch].to(torch.int64)
    limit = (
        int(max_context_len)
        if max_context_len is not None
        else int(req_to_token.shape[1])
    )
    cache_seq = torch.minimum(
        seq + next_n, torch.tensor(limit, device=seq.device)
    ).to(torch.int32)
    cache_seqlens[:batch] = cache_seq
    cu_seqlens_k[:1].zero_()
    cu_seqlens_k[1 : batch + 1] = torch.cumsum(cache_seq.to(torch.int64), dim=0)

    expanded = batch * next_n
    req_row = torch.arange(expanded, device=seq.device) // next_n
    draft_off = torch.arange(expanded, device=seq.device) % next_n
    clamped = cache_seq.to(torch.int64)[req_row]
    expanded_seq = (clamped - next_n + draft_off + 1).to(torch.int32)
    seqlens_expanded[:expanded] = expanded_seq
    dsa_seq = torch.minimum(
        expanded_seq.to(torch.int64), torch.tensor(int(dsa_index_topk))
    ).to(torch.int32)
    dsa_cache_seqlens[:expanded] = dsa_seq
    dsa_cu_seqlens_k[:1].zero_()
    dsa_cu_seqlens_k[1 : expanded + 1] = torch.cumsum(dsa_seq.to(torch.int64), dim=0)
    if paged_mqa_ctx_lens_2d is not None:
        paged_mqa_ctx_lens_2d[:batch, :next_n] = clamped.to(torch.int32).reshape(
            batch, next_n
        )

    width = int(
        max_seqlen_k if max_seqlen_k is not None else req_to_token.shape[1]
    )
    req_idx = req_pool_indices.reshape(-1)[:batch].to(torch.int64)[req_row]
    values = req_to_token[req_idx, :width].to(torch.int32)
    compact = (
        real_page_table
        if int(real_page_size) > 1
        and (has_real_page_table is None or bool(has_real_page_table))
        else None
    )
    wide = page_table_1 if (has_page_table_1 is None or bool(has_page_table_1)) else None
    _write_page_tables(
        torch.arange(expanded, device=seq.device),
        values,
        seq.to(torch.int64)[req_row] + next_n,
        wide,
        compact,
        int(real_page_size),
        width,
    )


def draft_extend_metadata_body(
    seq_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    page_table_1: Optional[torch.Tensor],
    seqlens_expanded: torch.Tensor,
    dsa_cache_seqlens: torch.Tensor,
    dsa_cu_seqlens_k: torch.Tensor,
    real_page_table: torch.Tensor,
    # --- kernel launch tail, passed POSITIONALLY (see decode_metadata_body) ---
    seq_lens_stride: Optional[int] = None,
    extend_seq_lens_stride: Optional[int] = None,
    req_pool_indices_stride: Optional[int] = None,
    req_to_token_stride_0: Optional[int] = None,
    req_to_token_stride_1: Optional[int] = None,
    page_table_stride_0: Optional[int] = None,
    page_table_stride_1: Optional[int] = None,
    real_page_table_stride_0: Optional[int] = None,
    real_page_table_stride_1: Optional[int] = None,
    bs: Optional[int] = None,
    total_len: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    dsa_index_topk: int = 2048,
    real_page_size: int = 64,
    has_real_page_table: Optional[bool] = None,
    has_page_table_1: Optional[bool] = None,
    static_extend_len: bool = False,
    **_ignored,
) -> None:
    """Draft-extend DSA metadata (``fused_dsa_draft_extend_metadata`` body)."""
    _common.note(KERNEL_DRAFT_EXTEND)
    batch = int(bs if bs is not None else seq_lens.shape[0])
    native = _metadata_native_op(
        KERNEL_DRAFT_EXTEND, "fused_dsa_draft_extend_metadata", seq_lens
    )
    if (
        native is not None
        and batch > 0
        and total_len is not None
        and max_seqlen_k is not None
        and _int32_or_int64_contig(seq_lens)
        and _int32_contig(extend_seq_lens)
        and _int64_contig(req_pool_indices)
        and _int32_contig(req_to_token)
        and all(
            _int32_contig(t)
            for t in (
                cache_seqlens,
                cu_seqlens_k,
                seqlens_expanded,
                dsa_cache_seqlens,
                dsa_cu_seqlens_k,
            )
        )
    ):
        wide_native = (
            page_table_1
            if (has_page_table_1 is None or bool(has_page_table_1))
            else None
        )
        compact_native = (
            real_page_table
            if int(real_page_size) > 1
            and (has_real_page_table is None or bool(has_real_page_table))
            else None
        )
        try:
            _common.note_native(
                KERNEL_DRAFT_EXTEND, "fused_dsa_draft_extend_metadata"
            )
            native(
                seq_lens,
                extend_seq_lens,
                req_pool_indices,
                req_to_token,
                cache_seqlens,
                cu_seqlens_k,
                wide_native,
                seqlens_expanded,
                dsa_cache_seqlens,
                dsa_cu_seqlens_k,
                compact_native,
                int(batch),
                int(total_len),
                int(max_seqlen_k),
                int(dsa_index_topk),
                int(real_page_size),
            )
            return
        except Exception as exc:  # noqa: BLE001 - torch body below
            _common.native_failed(
                KERNEL_DRAFT_EXTEND, "fused_dsa_draft_extend_metadata", exc
            )
    if batch <= 0:
        cu_seqlens_k[:1].zero_()
        dsa_cu_seqlens_k[:1].zero_()
        return
    seq = seq_lens.reshape(-1)[:batch].to(torch.int32)
    qo_len = extend_seq_lens.reshape(-1)[:batch].to(torch.int64)
    cache_seqlens[:batch] = seq
    cu_seqlens_k[:1].zero_()
    cu_seqlens_k[1 : batch + 1] = torch.cumsum(seq.to(torch.int64), dim=0)

    total = int(total_len) if total_len is not None else int(qo_len.sum().item())
    prefix = torch.zeros(batch + 1, dtype=torch.int64, device=seq.device)
    prefix[1:] = torch.cumsum(qo_len, dim=0)
    # row -> request, and the row's offset inside that request's extend
    row_of_token = torch.repeat_interleave(
        torch.arange(batch, device=seq.device), qo_len
    )
    local_off = torch.arange(total, device=seq.device) - prefix[:-1][row_of_token]
    base_seq = seq.to(torch.int64)[row_of_token]
    qo_of_row = qo_len[row_of_token]
    expanded_seq = torch.clamp(base_seq - qo_of_row + local_off + 1, min=0).to(
        torch.int32
    )
    seqlens_expanded[:total] = expanded_seq
    dsa_seq = torch.minimum(
        expanded_seq.to(torch.int64), torch.tensor(int(dsa_index_topk))
    ).to(torch.int32)
    dsa_cache_seqlens[:total] = dsa_seq
    dsa_cu_seqlens_k[:1].zero_()
    dsa_cu_seqlens_k[1 : total + 1] = torch.cumsum(dsa_seq.to(torch.int64), dim=0)

    width = int(
        max_seqlen_k if max_seqlen_k is not None else req_to_token.shape[1]
    )
    max_qo = int(qo_len.max().item()) if batch else 0
    if max_qo == 0:
        return
    # out_rows = prefix[req] + local offset; build the [requests * max_qo] grid
    # the kernel writes and drop the rows past each request's qo_len.
    grid = prefix[:-1].unsqueeze(1) + torch.arange(max_qo, device=seq.device).unsqueeze(0)
    valid = torch.arange(max_qo, device=seq.device).unsqueeze(0) < qo_len.unsqueeze(1)
    valid &= grid < total
    rows = grid[valid]
    req_of_row = torch.arange(batch, device=seq.device).unsqueeze(1).expand_as(grid)[
        valid
    ]
    req_idx = req_pool_indices.reshape(-1)[:batch].to(torch.int64)[req_of_row]
    values = req_to_token[req_idx, :width].to(torch.int32)
    compact = (
        real_page_table
        if int(real_page_size) > 1
        and (has_real_page_table is None or bool(has_real_page_table))
        else None
    )
    if page_table_1 is not None and (
        has_page_table_1 is None or bool(has_page_table_1)
    ):
        page_table_1[rows, :width] = values
    if compact is not None:
        keep = torch.arange(width, device=seq.device) % int(real_page_size) == 0
        compact_cols = torch.arange(compact.shape[1], device=seq.device) * int(
            real_page_size
        )
        compact_cols = compact_cols[compact_cols < width]
        compact[rows[:, None], (compact_cols // int(real_page_size))[None, :]] = (
            values[:, compact_cols] // int(real_page_size)
        )


def install() -> bool:
    """Install the three metadata shims (idempotent, individually switchable)."""
    installed = False
    for kernel, symbol, body in (
        (KERNEL_DECODE, KERNEL_DECODE, decode_metadata_body),
        (KERNEL_TARGET_VERIFY, KERNEL_TARGET_VERIFY, target_verify_metadata_body),
        (KERNEL_DRAFT_EXTEND, KERNEL_DRAFT_EXTEND, draft_extend_metadata_body),
    ):
        if not _common.enabled(kernel):
            logger.info(
                "sglang-kunlun glm53 shims: %s disabled by %s",
                kernel,
                _common.switch_name(kernel),
            )
            continue
        try:
            installed |= _common.patch_symbol_for(
                kernel,
                MODULE_PATHS,
                symbol,
                lambda _original, k=symbol, b=body: _common.kernel_launcher(k, b),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "sglang-kunlun glm53 shims: %s install failed: %s: %s",
                kernel,
                type(exc).__name__,
                exc,
            )
    return installed
