# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Shims for ``topk_transform_512_v2`` and ``plan_topk_v2`` (DSA top-k v2).

``topk_transform_512_v2`` (``kernels/ops/attention/dsv4/topk.py:86``)
    Per row: take the top-k of ``logits[row, :lengths[row]]`` and map each
    selected position ``p`` through the real page table as
    ``page_table[row, p // page_size] * page_size + p % page_size``.  Rows with
    ``length == 0`` emit all ``-1``.  ``lengths`` must be **non-negative** — the
    kernel reads them as ``uint32``, so a negative ("idle companion") row
    becomes ~4e9 tokens and illegal-addresses.  The shim clamps to 0 for exactly
    that reason.  Ties resolve like ``torch.topk(sorted=False)`` on the masked
    logits, i.e. the larger column index first, which matches the reference
    ``_topk_unfused`` in ``dsa_topk_backend.py``.

    Native first: ``xspeedgate_ops.topk_transform_paged_v2`` implements this ABI
    verbatim (it accepts the same ``(scores, seq_lens, page_tables,
    out_page_indices, page_size, metadata, out_raw_indices)`` tuple and the same
    ``quadratic`` topk dispatch).  The torch body below is the oracle and the
    fallback.

``plan_topk_v2`` (``topk.py:69``)
    ``metadata = [bs + 1, 2] int32``: row 0 is
    ``{cluster_threshold, num_cluster_items}``, rows 1.. are ``{batch_id,
    seq_len}`` for the rows that go to the persistent cluster pool.  It is a
    *schedule*, not data: any plan whose shape matches is accepted, and the
    result must be identical to running without a plan.  XSpeedGate ships
    ``plan_topk_v2`` as well, so the native op is preferred; the torch body
    reproduces the documented threshold arithmetic for the A/B check.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang_kunlun.shims import _common

logger = logging.getLogger(__name__)

KERNEL_TOPK_TRANSFORM = "topk_transform_512_v2"
KERNEL_PLAN = "plan_topk_v2"

TOPK_PATHS = (
    "sglang.kernels.ops.attention.dsv4.topk",
    "sglang.jit_kernel.dsv4.topk",
)

# Mirrors the candidate table in ``XSpeedGate/tests/topk/test_plan_topk_v2.py``
# (and, transitively, ``topk_v2.cuh``): (cluster_threshold, max_batch_size).
_PLAN_CANDIDATES = (
    (32768, 30),
    (40960, 45),
    (49152, 45),
    (65536, 60),
    (98304, 60),
    (131072, 75),
    (196608, 90),
    (262144, 105),
)
_PLAN_MIN_BATCH = _PLAN_CANDIDATES[0][1]
_PLAN_MAX_2PASS_LEN = 32768
_PLAN_MAX_SUPPORTED_LEN = 262144
_PLAN_METADATA_COLS = 2


def topk_transform_torch(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    """Torch oracle for the v2 top-k + page-table transform (writes in place)."""
    num_rows = int(scores.shape[0])
    topk = int(out_page_indices.shape[1])
    out_page_indices.fill_(-1)
    if out_raw_indices is not None:
        out_raw_indices.fill_(-1)
    if num_rows == 0 or topk == 0:
        return

    lengths = seq_lens.to(torch.int64).reshape(-1)[:num_rows].clamp(min=0)
    width = int(scores.shape[1])
    k = min(topk, width)
    if k <= 0:
        return

    cols = torch.arange(width, device=scores.device, dtype=torch.int64).unsqueeze(0)
    mask = cols < lengths.unsqueeze(1)
    masked = scores.to(torch.float32).masked_fill(~mask, float("-inf"))
    values, indices = torch.topk(masked, k, dim=-1, sorted=False)
    indices = indices.to(torch.int32)
    indices = indices.masked_fill(values == float("-inf"), -1)

    if out_raw_indices is not None:
        out_raw_indices[:, :k] = indices

    # real page table: page_table[row, p // page_size] * page_size + p % page_size
    if page_tables is not None and page_tables.numel():
        pages = page_tables.to(torch.int64)
        safe = indices.clone()
        invalid = safe < 0
        safe = torch.where(invalid, torch.zeros_like(safe), safe).to(torch.int64)
        page_idx = torch.div(safe, int(page_size), rounding_mode="floor")
        page_idx = page_idx.clamp(max=max(pages.shape[1] - 1, 0))
        in_page = safe - page_idx * int(page_size)
        gathered = torch.gather(pages[:num_rows], 1, page_idx)
        mapped = gathered * int(page_size) + in_page
        mapped = torch.where(invalid, torch.full_like(mapped, -1), mapped)
        out_page_indices[:, :k] = mapped.to(torch.int32)
    else:
        out_page_indices[:, :k] = indices


def topk_transform_dispatch(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: Optional[torch.Tensor],
    out_page_indices: torch.Tensor,
    page_size: int,
    metadata: Optional[torch.Tensor] = None,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    """Run the native paged-v2 op when its ABI holds, else the torch oracle."""
    topk = int(out_page_indices.shape[1])
    native = _common.native_op(KERNEL_TOPK_TRANSFORM, "topk_transform_paged_v2")
    native_ok = (
        native is not None
        and _common.on_device(scores)
        and topk in (512, 1024, 2048)
        and scores.dtype == torch.float32
    )
    if native_ok:
        try:
            _common.note_native(KERNEL_TOPK_TRANSFORM, "topk_transform_paged_v2")
            native(
                scores,
                seq_lens.to(torch.int32).contiguous(),
                page_tables,
                out_page_indices,
                int(page_size),
                metadata,
                out_raw_indices,
            )
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "sglang-kunlun glm53 shims: native topk_transform_paged_v2 failed "
                "(%s: %s); using the torch oracle",
                type(exc).__name__,
                exc,
            )
    topk_transform_torch(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        out_raw_indices=out_raw_indices,
    )


def plan_topk_torch(
    seq_lens: torch.Tensor, static_threshold: int = 0
) -> torch.Tensor:
    """Torch oracle for ``plan_topk_v2`` (``[bs + 1, 2]`` int32)."""
    lens = seq_lens.detach().to(torch.int32).reshape(-1)
    batch = int(lens.shape[0])
    metadata = torch.empty(
        (batch + 1, _PLAN_METADATA_COLS), dtype=torch.int32, device=seq_lens.device
    )
    if batch == 0:
        metadata.zero_()
        return metadata

    if static_threshold > 0:
        threshold = int(static_threshold)
    elif batch <= _PLAN_MIN_BATCH:
        threshold = _PLAN_MAX_2PASS_LEN
    else:
        counts = [0] * len(_PLAN_CANDIDATES)
        for value in lens.to(torch.int64).clone():
            seq_len = int(value.item())
            seq_len = min(seq_len, _PLAN_MAX_SUPPORTED_LEN)
            hits = sum(seq_len > t for t, _ in _PLAN_CANDIDATES)
            if hits:
                counts[hits - 1] += 1
        accum = 0
        threshold = _PLAN_MAX_SUPPORTED_LEN
        for idx in range(len(_PLAN_CANDIDATES) - 1, -1, -1):
            cand, max_batch = _PLAN_CANDIDATES[idx]
            accum += counts[idx]
            if accum > max_batch:
                break
            threshold = cand
    threshold = max(threshold, _PLAN_MAX_2PASS_LEN)

    work = [
        (row, int(lens[row].item()))
        for row in range(batch)
        if int(lens[row].item()) > threshold
    ]
    metadata[0] = torch.tensor(
        [threshold, len(work)], dtype=torch.int32, device=seq_lens.device
    )
    for slot, (row, seq_len) in enumerate(work[: batch]):
        metadata[1 + slot] = torch.tensor(
            [row, seq_len], dtype=torch.int32, device=seq_lens.device
        )
    return metadata


def plan_topk_dispatch(
    seq_lens: torch.Tensor, static_threshold: int = 0
) -> torch.Tensor:
    """Prefer XSpeedGate's native planner; fall back to the torch oracle."""
    op = _common.native_op(KERNEL_PLAN, "plan_topk_v2")
    if op is None or not _common.on_device(seq_lens):
        return plan_topk_torch(seq_lens, static_threshold)
    try:
        _common.note_native(KERNEL_PLAN, "plan_topk_v2")
        return op(
            seq_lens.to(torch.int32).contiguous(), int(static_threshold)
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "sglang-kunlun glm53 shims: native plan_topk_v2 failed (%s: %s); "
            "using the torch oracle",
            type(exc).__name__,
            exc,
        )
        return plan_topk_torch(seq_lens, static_threshold)


def _topk_transform_body(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: Optional[torch.Tensor],
    out_page_indices: torch.Tensor,
    page_size: int = 64,
    metadata: Optional[torch.Tensor] = None,
    out_raw_indices: Optional[torch.Tensor] = None,
    **_ignored,
) -> None:
    """JIT-helper entry for ``topk_transform_512_v2``."""
    _common.note(KERNEL_TOPK_TRANSFORM)
    topk_transform_dispatch(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        metadata=metadata,
        out_raw_indices=out_raw_indices,
    )


def _plan_body(seq_lens: torch.Tensor, static_threshold: int = 0, **_ignored):
    """JIT-helper entry for ``plan_topk_v2``."""
    _common.note(KERNEL_PLAN)
    return plan_topk_dispatch(seq_lens, static_threshold)


def install() -> bool:
    """Install both top-k shims (idempotent, individually switchable)."""
    installed = False
    for kernel, symbol, body in (
        (KERNEL_TOPK_TRANSFORM, "topk_transform_512_v2", _topk_transform_body),
        (KERNEL_PLAN, "plan_topk_v2", _plan_body),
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
                kernel, TOPK_PATHS, symbol, lambda _original, b=body: b
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "sglang-kunlun glm53 shims: %s install failed: %s: %s",
                kernel,
                type(exc).__name__,
                exc,
            )
    return installed
