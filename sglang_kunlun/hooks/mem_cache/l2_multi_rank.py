# Copyright (c) 2026 Baidu, Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Drive HiCache's L1<->L2 transfers from every rank instead of one.

Sibling of ``mooncake_multi_rail``, which fans the L3 read path out over the
node's RDMA NICs; this fans the L2 transfer path out over a sharing group's
ranks. Both turn one serialized I/O path into N parallel ones.

With ``HICACHE_SHARED_HOST_KV`` every rank in a group maps the same host buffer
and holds bit-identical KV, so the group would otherwise move N copies of one
page set over the host interconnect. Both directions instead move each page
once, assigning every rank a contiguous page range (``_contiguous_page_range``):

  H2D (``HICACHE_H2D_ALLGATHER``) -- splits large transfers into **page waves**
  across **all layers** (including packed MTP draft layers). Because
  ``page_first_direct`` lays host memory out as ``[page, layer, ...]``, each
  rank copies its contiguous page slice straight from host into ``send_buf``
  in **page-first** layout via XSpeedGate's ``transfer_kv_all_layer_direct_pf_h2d``
  on ``host_to_device_stream`` (no internal staging or intermediate scatter),
  while ``hicache_comm_stream`` overlaps ``all_gather_into_tensor`` and a
  single fused ``scatter_kv_pages_direct_pf_lf`` directly from ``recv_buf``
  into L1 (no ``pack_buf`` and no per-layer ``index_copy_``). If the required
  XSpeedGate operators are unavailable, sharded H2D is disabled with a warning
  and traffic falls back cleanly to the standard per-rank H2D path.

  D2H (``HICACHE_D2H_SHARD``) -- each rank writes only its own contiguous page
  slice, straight from its own device pool. No collective and no extra device
  traffic at all.

Environment:
  HICACHE_H2D_ALLGATHER=1
  HICACHE_H2D_ALLGATHER_CROSS_NODE=1 # span cross-node replicated group (default 1)
  HICACHE_D2H_SHARD=1
  HICACHE_SHARD_MIN_PAGES=8          # smaller transfers bypass sharding
  HICACHE_H2D_MAX_STAGING_MB=512     # per-wave gathered recv_buf budget (MiB)
"""

from __future__ import annotations

import contextlib
import logging
import os
from typing import Optional

import torch
from sglang.srt.mem_cache.l2_transfer import (
    TransferCompletion,
    device_module,
    make_timing_event_pair,
)
from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.utils import get_bool_env_var

from . import kunlun_hicache, shared_host_kv

logger = logging.getLogger(__name__)

ENV_ENABLE = "HICACHE_H2D_ALLGATHER"
ENV_D2H = "HICACHE_D2H_SHARD"
ENV_MIN_PAGES = "HICACHE_SHARD_MIN_PAGES"
ENV_MAX_STAGING_MB = "HICACHE_H2D_MAX_STAGING_MB"

_STAGING_ALIGN_BYTES = 2 * 1024 * 1024
_CPU_ALIGN_BYTES = 4096
_POOL_SLICE_ALIGN = 16
_SCATTER_MAX_BASES = 256


def _align_pool_slice(nbytes: int) -> int:
    return (nbytes + _POOL_SLICE_ALIGN - 1) & ~(_POOL_SLICE_ALIGN - 1)


def _scatter_dtype_and_cols(unit_bytes: int) -> tuple[torch.dtype, int]:
    """Select an XDNN-supported element dtype for transpose / index_copy_.

    Kunlun's ``xdnn_pytorch_wrapper/index_copy.cpp`` rejects ``torch.uint8``
    (``(kuint8, kint64)`` -> ``[NOT IMPLEMENTED]: error code= 4``). Viewing
    contiguous byte rows as ``int32`` (4B), ``bfloat16`` (2B), or ``int8`` (1B)
    is metadata-only, bit-exact, supported by XDNN, and widens element moves up
    to 4x.
    """
    if unit_bytes % 4 == 0:
        return torch.int32, unit_bytes // 4
    if unit_bytes % 2 == 0:
        return torch.bfloat16, unit_bytes // 2
    return torch.int8, unit_bytes


def _try_fold_to_pages(
    rows: torch.Tensor, pages: int, rows_per_page: int, pool_rows: int
) -> Optional[torch.Tensor]:
    """Fold token-granular ``rows`` into page-row indices when page-aligned.

    Paged MLA KV allocators always hand out whole aligned pages
    ``[p * page_size .. (p + 1) * page_size - 1]`` inside a pool whose row count
    is a multiple of ``page_size``. Folding reduces scatter row counts by
    ``page_size`` (e.g. 64x) while moving the exact same bytes.
    """
    if (
        rows_per_page <= 1
        or pages <= 0
        or pool_rows % rows_per_page != 0
        or rows.device.type != "cpu"
    ):
        return None
    if int(rows[0].item()) % rows_per_page != 0:
        return None
    reshaped = rows.reshape(pages, rows_per_page)
    starts = reshaped[:, 0]
    if bool((starts % rows_per_page != 0).any()):
        return None
    expected = starts.unsqueeze(1) + torch.arange(
        rows_per_page, dtype=rows.dtype
    ).unsqueeze(0)
    if not bool(torch.equal(reshaped, expected)):
        return None
    return starts // rows_per_page


_warned: set[str] = set()
_reported: set[str] = set()
_active_batches = 0
_prev_completion: Optional[tuple[object, object, int]] = None


def _warn_once(key: str, message: str, *args) -> None:
    if key not in _warned:
        _warned.add(key)
        logger.warning(message, *args)


def _info_once(key: str, message: str, *args) -> None:
    """Report a decline reason once, so a silent fallback stays visible."""
    if key not in _reported:
        _reported.add(key)
        logger.info(message, *args)


def _query_prev_ms() -> Optional[tuple[int, float]]:
    global _prev_completion
    if _prev_completion is None:
        return None
    start_ev, finish_ev, batch_id = _prev_completion
    try:
        if finish_ev.query():
            ms = float(start_ev.elapsed_time(finish_ev))
            _prev_completion = None
            # Kunlun stub events return 0.0 when profiler timing is inactive;
            # omit the field rather than logging a misleading 0.0 ms.
            return (batch_id, ms) if ms > 0.0 else None
    except Exception:
        _prev_completion = None
    return None


def _log_active(
    world: int,
    rank: int,
    sharded_count: int,
    merged_drafts: int,
    passthrough_count: int,
    total_my_rows: int,
    total_padded_rows: int,
    layer_num: int,
    num_steps: int,
    mode: str,
    *,
    dedup_drafts: int = 0,
    recv_bytes: int = 0,
) -> int:
    """Announce that a batch went out over the sharded path (first 8, then /500)."""
    global _active_batches
    _active_batches += 1
    batch_id = _active_batches
    prev = _query_prev_ms()
    if batch_id > 8 and batch_id % 500:
        return batch_id
    prev_str = f" prev_batch#{prev[0]}_gpu_ms={prev[1]:.1f}" if prev is not None else ""
    extra_parts = []
    if dedup_drafts > 0:
        extra_parts.append(f"dedup_draft={dedup_drafts}")
    if recv_bytes > 0:
        extra_parts.append(f"recv_mb={recv_bytes / (1024 * 1024):.1f}")
    extra_str = (" " + " ".join(extra_parts)) if extra_parts else ""
    logger.info(
        "Sharded H2D active: mode=%s world=%d rank=%d sharded=%d "
        "merged_draft=%d passthrough=%d my_rows=%d padded_rows=%d "
        "layers=%d steps=%d%s (batch #%d)%s",
        mode,
        world,
        rank,
        sharded_count,
        merged_drafts,
        passthrough_count,
        total_my_rows,
        total_padded_rows,
        layer_num,
        num_steps,
        extra_str,
        batch_id,
        prev_str,
    )
    return batch_id


def enabled() -> bool:
    """Whether the sharded H2D load (and its all-gather) is on."""
    return get_bool_env_var(ENV_ENABLE, "false")


def d2h_enabled() -> bool:
    """Whether the sharded D2H write is on."""
    return get_bool_env_var(ENV_D2H, "false")


def _require_pf_direct_ops() -> bool:
    """Require XSpeedGate's PF H2D + Fused Scatter ops for direct all-gather.

    When missing, disable HICACHE_H2D_ALLGATHER with a one-time warning so
    transfers fall back to the standard non-allgather H2D path.
    """
    if kunlun_hicache.has_pf_direct_allgather_ops():
        return True
    _warn_once(
        "missing_pf_direct_ops",
        "HICACHE_H2D_ALLGATHER disabled: required XSpeedGate operators "
        "(transfer_kv_all_layer_direct_pf_h2d, "
        "scatter_kv_pages_direct_pf_lf) are not available; falling back "
        "to standard per-rank H2D.",
    )
    return False


def min_pages() -> int:
    """Smallest transfer, in pages, worth sharding; smaller ones bypass sharding."""
    return max(int(os.environ.get(ENV_MIN_PAGES, "8")), 1)


def max_staging_mb() -> int:
    """Per-wave ``recv_buf`` budget (MiB); defaults to 512 MiB."""
    raw = os.environ.get(ENV_MAX_STAGING_MB, "512")
    try:
        return max(int(raw), 16)
    except ValueError:
        _warn_once(
            "bad_max_staging",
            "Ignoring invalid %s=%r; using 512 MiB",
            ENV_MAX_STAGING_MB,
            raw,
        )
        return 512


def _transfer_page_size(host_pool) -> int:
    for attr in ("page_size", "slot_page_size", "swa_page_size"):
        value = getattr(host_pool, attr, None)
        if value is not None:
            return max(int(value), 1)
    return 1


def _contiguous_page_range(pages: int, world: int, rank: int) -> tuple[int, int, int]:
    """Contiguous ``[start, end)`` page slice for ``rank``, plus ``padded_pages``."""
    if pages <= 0 or world <= 0:
        return 0, 0, 0
    base, rem = divmod(pages, world)
    start = rank * base + min(rank, rem)
    end = start + base + (1 if rank < rem else 0)
    padded_pages = base + (1 if rem > 0 else 0)
    return start, end, padded_pages


def _page_owners(pages: int, world: int) -> torch.Tensor:
    """Owner rank for each page under ``_contiguous_page_range``."""
    if pages <= 0 or world <= 0:
        return torch.empty((0,), dtype=torch.int64)
    owners = torch.empty((pages,), dtype=torch.int64)
    for rank in range(world):
        start, end, _ = _contiguous_page_range(pages, world, rank)
        owners[start:end] = rank
    return owners


def _shard_pages(transfer, world: int, rank: int):
    """Zero-copy contiguous slice of ``transfer`` for ``rank``, or ``None``."""
    page_size = _transfer_page_size(transfer.host_pool)
    tokens = transfer.host_indices.numel()
    if tokens % page_size != 0 or tokens // page_size < max(min_pages(), world):
        return None
    pages = tokens // page_size
    start, end, padded_pages = _contiguous_page_range(pages, world, rank)
    t_start, t_end = start * page_size, end * page_size
    sliced = {
        "host_indices": transfer.host_indices[t_start:t_end],
        "device_indices": transfer.device_indices[t_start:t_end],
    }
    return pages, start, end, padded_pages, sliced


def _is_logical_noop_pool(host_pool) -> bool:
    """True for pure logical anchors (e.g. DSV4's ``LogicalHostPool``)."""
    return (
        getattr(host_pool, "layer_num", None) == 0
        and getattr(host_pool, "kv_buffer", None) is None
        and getattr(host_pool, "size_per_token", None) == 0
    )


def _resolve(transfer, io_backend: Optional[str] = None):
    """Return ``(rows, rows_per_page, buffers)`` for a shardable transfer, or ``None``.

    Supports all four replicated HiCache host pool families:
      - ``MLATokenToKVPoolHost`` -> ``device_pool.kv_buffer`` (token rows)
      - ``DSAIndexerPoolHost`` -> ``device_pool.index_k_with_scale_buffer`` (page rows)
      - ``DeepSeekV4PagedHostPool`` -> ``host_pool.device_buffers`` (page rows)
      - ``DeepSeekV4StateHostPool`` -> ``host_pool.device_page_views`` (page rows)
    """
    host_pool, device_pool = transfer.host_pool, transfer.device_pool
    if transfer.is_draft:
        return None
    if getattr(device_pool, "layer_shard_enabled", False) or (
        getattr(host_pool, "dcp_size", 1) > 1
    ):
        return None
    if (
        device_pool is not None
        and hasattr(device_pool, "layer_shard_enabled")
        and hasattr(host_pool, "_is_device_layer_sharded")
        and host_pool._is_device_layer_sharded(device_pool)
    ):
        return None
    if io_backend is not None and (
        io_backend,
        getattr(host_pool, "layout", None),
    ) not in (
        ("direct", "page_first_direct"),
        ("kernel", "layer_first"),
    ):
        return None

    page_size = _transfer_page_size(host_pool)

    # 1. DeepSeek-V4 paged KV / indexer pools.
    if hasattr(host_pool, "device_buffers"):
        buffers = host_pool.device_buffers
        if not buffers or not buffers[0].is_contiguous():
            return None
        if (
            getattr(host_pool, "layout", None) == "layer_first"
            and getattr(host_pool, "data_refs", None)
            and host_pool.data_refs[0].device == buffers[0].device
            and buffers[0].device.type != "cpu"
        ):
            return None
        if transfer.device_indices.numel() % page_size != 0:
            return None
        rows = kunlun_hicache._page_rows(transfer.device_indices, page_size)
        return rows, 1, list(buffers)

    # 2. DeepSeek-V4 compress state / indexer state pools (device_pool is None).
    if hasattr(host_pool, "device_page_views"):
        buffers = host_pool.device_page_views
        if not buffers or not buffers[0].is_contiguous():
            return None
        if transfer.device_indices.numel() % page_size != 0:
            return None
        rows = kunlun_hicache._page_rows(transfer.device_indices, page_size)
        return rows, 1, list(buffers)

    # 3. GLM5 / DSA indexer pool.
    if hasattr(device_pool, "index_k_with_scale_buffer") and hasattr(
        host_pool, "_get_indexer_page_indices"
    ):
        if (
            io_backend == "kernel"
            and getattr(host_pool, "indexer_page_stride_size", 8) % 8 != 0
        ):
            return None
        buffers = device_pool.index_k_with_scale_buffer
        if not buffers or not buffers[0].is_contiguous():
            return None
        if transfer.host_indices.numel() % page_size != 0:
            return None
        _, rows = host_pool._get_indexer_page_indices(
            transfer.host_indices, transfer.device_indices
        )
        return rows, 1, list(buffers)

    # 4. MLA token KV pool.
    buffers = getattr(device_pool, "kv_buffer", None)
    if not buffers or not buffers[0].is_contiguous():
        return None
    rows = transfer.device_indices
    if hasattr(host_pool, "maybe_dcp_kernel_indices"):
        rows = host_pool.maybe_dcp_kernel_indices(rows)
    return rows, page_size, list(buffers)


def _resolve_draft_buffer(draft_transfer, host_layer_id: int) -> Optional[torch.Tensor]:
    """Resolve the destination L1 tensor for a packed MTP ``is_draft=True`` transfer.

    Note: ``DSATokenToKVPool`` inherits ``MLATokenToKVPool`` and carries BOTH
    ``kv_buffer`` AND ``index_k_with_scale_buffer`` on the same ``device_pool``
    instance, so distinguishing DSA indexer from MLA KV MUST check ``host_pool``
    (``_get_indexer_page_indices``), matching ``_resolve()``.
    """
    host_pool, device_pool = draft_transfer.host_pool, draft_transfer.device_pool
    if hasattr(host_pool, "device_buffers"):
        if 0 <= host_layer_id < len(host_pool.device_buffers):
            return host_pool.device_buffers[host_layer_id]
        return None
    if hasattr(device_pool, "index_k_with_scale_buffer") and hasattr(
        host_pool, "_get_indexer_page_indices"
    ):
        bufs = device_pool.index_k_with_scale_buffer
        return bufs[0] if bufs else None
    bufs = getattr(device_pool, "kv_buffer", None)
    return bufs[0] if bufs else None


def _detect_contiguous_range(rows: torch.Tensor) -> Optional[tuple[int, int]]:
    """Return ``(d0, d0 + N)`` when CPU ``rows`` is a contiguous ascending run."""
    n = rows.numel()
    if n <= 0 or rows.device.type != "cpu":
        return None
    d0 = int(rows[0].item())
    if int(rows[-1].item()) != d0 + n - 1:
        return None
    if n == 1 or bool(torch.equal(rows, torch.arange(d0, d0 + n, dtype=rows.dtype))):
        return d0, d0 + n
    return None


class _ShardPlan:
    """Bookkeeping for one (pool, page-subrange) shard inside a pipeline step."""

    __slots__ = (
        "pages",
        "rows_per_page",
        "total_rows",
        "my_host_indices",
        "my_device_indices",
        "my_rows_count",
        "padded_rows",
        "row_bytes",
        "scatter_rows_per_unit",
        "scatter_total_units",
        "scatter_padded_units",
        "scatter_dtype",
        "scatter_cols",
        "is_even_split",
        "rank_unit_counts",
        "contig_dst_range",
        "device_rows_src",
        "device_rows",
        "pf_src_ptrs",
        "pf_op_page_size",
        "pf_my_src_indices",
        "pf_dst_indices",
        "pf_rank_page_counts",
    )


def _prepare_pf_wave_indices(
    op_src_indices: torch.Tensor,
    op_dst_indices: torch.Tensor,
    op_page_size: int,
    w_pages: int,
    world: int,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Deterministically sort each rank's slice by host page ID for H2D coalescing.

    Because every rank observes identical ``host_indices`` and ``device_indices``,
    sorting each rank's contiguous page slice independently requires zero
    communication while letting ``transfer_kv_all_layer_direct_pf_h2d`` merge
    adjacent host pages into large DMA copies and keeping ``dst_indices`` aligned
    across all ranks for ``scatter_kv_pages_direct_pf_lf``.
    """
    src_cpu = (
        op_src_indices if op_src_indices.device.type == "cpu" else op_src_indices.cpu()
    ).to(dtype=torch.int64)
    dst_cpu = (
        op_dst_indices if op_dst_indices.device.type == "cpu" else op_dst_indices.cpu()
    ).to(dtype=torch.int64)

    rank_counts: list[int] = []
    dst_parts: list[torch.Tensor] = []
    my_src_sorted: Optional[torch.Tensor] = None
    any_reordered = False

    for r in range(world):
        r0, r1, _ = _contiguous_page_range(w_pages, world, r)
        n_r = r1 - r0
        rank_counts.append(n_r)
        if n_r <= 0:
            if r == rank:
                my_src_sorted = torch.empty((0,), dtype=torch.int64)
            continue
        s0, s1 = r0 * op_page_size, r1 * op_page_size
        r_src = src_cpu[s0:s1]
        r_dst = dst_cpu[s0:s1]
        r_pages = (
            r_src if op_page_size == 1 else (r_src[::op_page_size] // op_page_size)
        )

        if n_r > 1 and bool((r_pages[1:] < r_pages[:-1]).any()):
            any_reordered = True
            order = torch.argsort(r_pages, stable=True)
            if op_page_size == 1:
                r_dst = r_dst[order]
                if r == rank:
                    r_src = r_src[order]
            else:
                r_dst = r_dst.reshape(n_r, op_page_size)[order].reshape(-1)
                if r == rank:
                    r_src = r_src.reshape(n_r, op_page_size)[order].reshape(-1)

        dst_parts.append(r_dst)
        if r == rank:
            my_src_sorted = r_src

    assert my_src_sorted is not None
    final_dst = torch.cat(dst_parts) if any_reordered else dst_cpu
    return my_src_sorted, final_dst, tuple(rank_counts)


def _build_pf_shard_plan(
    entry: _PoolEntry,
    sub_h: torch.Tensor,
    sub_rows: torch.Tensor,
    shard,
    world: int,
    rank: int,
) -> Optional[_ShardPlan]:
    pages, start_p, end_p, padded_pages, sliced = shard
    if padded_pages <= 0 or entry.row_bytes <= 0:
        return None
    src_ptrs, wave_op_src, op_page_size = kunlun_hicache.resolve_pf_direct_h2d_args(
        entry.transfer.host_pool, entry.transfer.device_pool, sub_h
    )
    my_src_sorted, final_dst, rank_counts = _prepare_pf_wave_indices(
        wave_op_src, sub_rows, op_page_size, pages, world, rank
    )

    plan = _ShardPlan()
    plan.pages = pages
    plan.rows_per_page = entry.rows_per_page
    plan.total_rows = pages * entry.rows_per_page
    plan.my_host_indices = sliced["host_indices"]
    plan.my_device_indices = sliced["device_indices"]
    plan.my_rows_count = (end_p - start_p) * entry.rows_per_page
    plan.padded_rows = padded_pages * entry.rows_per_page
    plan.row_bytes = entry.row_bytes
    plan.scatter_rows_per_unit = 0
    plan.scatter_total_units = 0
    plan.scatter_padded_units = 0
    plan.scatter_dtype = torch.uint8
    plan.scatter_cols = 0
    plan.is_even_split = (pages % world) == 0
    plan.rank_unit_counts = ()
    plan.contig_dst_range = None
    plan.device_rows_src = None
    plan.device_rows = None
    plan.pf_src_ptrs = src_ptrs
    plan.pf_op_page_size = op_page_size
    plan.pf_my_src_indices = my_src_sorted
    plan.pf_dst_indices = final_dst
    plan.pf_rank_page_counts = rank_counts
    return plan


def _build_shard_plan(
    rows: torch.Tensor,
    rows_per_page: int,
    shard,
    world: int,
    buffers,
) -> Optional[_ShardPlan]:
    pages, start_p, end_p, padded_pages, sliced = shard
    if padded_pages <= 0:
        return None
    ref = buffers[0]
    row_bytes = ref[0].numel() * ref.element_size()
    if row_bytes <= 0:
        return None

    plan = _ShardPlan()
    plan.pages = pages
    plan.rows_per_page = rows_per_page
    plan.total_rows = pages * rows_per_page
    plan.my_host_indices = sliced["host_indices"]
    plan.my_device_indices = sliced["device_indices"]
    plan.my_rows_count = (end_p - start_p) * rows_per_page
    plan.padded_rows = padded_pages * rows_per_page
    plan.row_bytes = row_bytes

    folded_pages = _try_fold_to_pages(rows, pages, rows_per_page, ref.shape[0])
    if folded_pages is not None:
        scatter_rows = folded_pages
        plan.scatter_rows_per_unit = rows_per_page
        plan.scatter_total_units = pages
        plan.scatter_padded_units = padded_pages
        scatter_unit_bytes = rows_per_page * row_bytes
        units_per_page = 1
    else:
        scatter_rows = rows
        plan.scatter_rows_per_unit = 1
        plan.scatter_total_units = pages * rows_per_page
        plan.scatter_padded_units = padded_pages * rows_per_page
        scatter_unit_bytes = row_bytes
        units_per_page = rows_per_page

    plan.scatter_dtype, plan.scatter_cols = _scatter_dtype_and_cols(scatter_unit_bytes)
    plan.is_even_split = (pages % world) == 0
    if plan.is_even_split:
        plan.rank_unit_counts = ()
    else:
        base, rem = divmod(pages, world)
        plan.rank_unit_counts = tuple(
            (base + (1 if r < rem else 0)) * units_per_page for r in range(world)
        )
    plan.contig_dst_range = _detect_contiguous_range(scatter_rows)
    plan.device_rows_src = None if plan.contig_dst_range is not None else scatter_rows
    plan.device_rows = None
    plan.pf_src_ptrs = None
    plan.pf_op_page_size = 0
    plan.pf_my_src_indices = None
    plan.pf_dst_indices = None
    plan.pf_rank_page_counts = ()
    return plan


def _symm_mem_context(coordinator):
    """Enter symmetric memory allocation when supported by ``coordinator``."""
    if coordinator is None or getattr(coordinator, "pynccl_comm", None) is None:
        return contextlib.nullcontext()
    try:
        from sglang.srt.distributed.device_communicators.pynccl_allocator import (
            is_symmetric_memory_enabled,
            use_symmetric_memory,
        )

        if not is_symmetric_memory_enabled():
            return contextlib.nullcontext()
        return use_symmetric_memory(coordinator, disabled=False)
    except Exception:
        return contextlib.nullcontext()


class _StagingWorkspace:
    """Persistent grow-only raw-byte staging workspace per ``(device, rank)``.

    Eliminates all per-request / per-chunk dynamic ``torch.empty`` allocations:
      - ``send_bufs[0..1]``: Ping-Pong H2D destination / All-Gather input slots;
      - ``recv_buf``: All-Gather output buffer on ``hicache_comm_stream``;
      - ``pack_buf``: Reorganized ``[C, total_units, cols]`` scratch buffer on
        ``hicache_comm_stream`` (replaces dynamic ``transpose().contiguous()``
        and ``index_select`` allocations that previously caused caching-allocator
        fragmentation across repeated long-prefix requests).
    """

    _PINNED_SLOTS = 4

    def __init__(self, device: torch.device):
        self.device = device
        self.send_bufs: list[Optional[torch.Tensor]] = [None, None]
        self.recv_buf: Optional[torch.Tensor] = None
        self.pack_buf: Optional[torch.Tensor] = None
        self._retained_symm: list[torch.Tensor] = []
        self._cpu_arange: Optional[torch.Tensor] = None
        self._dev_arange: Optional[torch.Tensor] = None
        self._pinned_rows: list[Optional[torch.Tensor]] = [None] * self._PINNED_SLOTS
        self._pinned_events: list[Optional[object]] = [None] * self._PINNED_SLOTS
        self._pinned_cursor = 0
        self._pin_supported: Optional[bool] = None

    def _align(self, nbytes: int) -> int:
        granularity = (
            _STAGING_ALIGN_BYTES if self.device.type != "cpu" else _CPU_ALIGN_BYTES
        )
        return ((max(nbytes, 1) + granularity - 1) // granularity) * granularity

    def ensure(
        self,
        send_bytes: int,
        world: int,
        pack_bytes: int,
        coordinator=None,
    ) -> tuple[list[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        """Ensure staging buffers are large enough, growing them if needed.

        Returns ``(send_bufs, recv_buf, pack_buf)``. When ``pack_bytes <= 0``
        (the page-first direct + fused scatter path), ``pack_buf`` is not
        allocated at all, cutting temporary device memory nearly in half.
        """
        need_pack = pack_bytes > 0
        aligned_send = self._align(send_bytes)
        aligned_recv = aligned_send * world
        aligned_pack = self._align(pack_bytes) if need_pack else 0

        cur_send = 0 if self.send_bufs[0] is None else self.send_bufs[0].numel()
        cur_recv = 0 if self.recv_buf is None else self.recv_buf.numel()
        cur_pack = 0 if self.pack_buf is None else self.pack_buf.numel()

        if (
            aligned_send <= cur_send
            and aligned_recv <= cur_recv
            and (not need_pack or aligned_pack <= cur_pack)
        ):
            return self.send_bufs, self.recv_buf, self.pack_buf  # type: ignore[return-value]

        new_send = max(aligned_send, cur_send)
        new_recv = max(aligned_recv, cur_recv, new_send * world)
        new_pack = max(aligned_pack, cur_pack) if need_pack else cur_pack

        symm_ctx = _symm_mem_context(coordinator)
        is_symm = not isinstance(symm_ctx, contextlib.nullcontext)
        if aligned_send > cur_send or aligned_recv > cur_recv:
            with symm_ctx:
                if is_symm:
                    for old in (*self.send_bufs, self.recv_buf):
                        if old is not None:
                            self._retained_symm.append(old)
                send0 = torch.empty(new_send, dtype=torch.uint8, device=self.device)
                send1 = torch.empty(new_send, dtype=torch.uint8, device=self.device)
                recv = torch.empty(new_recv, dtype=torch.uint8, device=self.device)
        else:
            send0, send1 = self.send_bufs[0], self.send_bufs[1]  # type: ignore[assignment]
            recv = self.recv_buf  # type: ignore[assignment]

        if need_pack and (aligned_pack > cur_pack or self.pack_buf is None):
            pack: Optional[torch.Tensor] = torch.empty(
                new_pack, dtype=torch.uint8, device=self.device
            )
        else:
            pack = self.pack_buf

        # Cache workspace whenever recv fits within 2x the configured recv budget
        # (wave sizing keeps normal batches <= 1x budget).
        cache_limit = max_staging_mb() * 1024 * 1024 * 2
        if is_symm or new_recv <= cache_limit:
            self.send_bufs = [send0, send1]
            self.recv_buf = recv
            if pack is not None:
                self.pack_buf = pack
        return [send0, send1], recv, pack

    def contig_indices(
        self, length: int, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Return a contiguous index tensor of ``length`` on the given device.

        Caches and reuses an ``arange`` buffer per device, growing it when the
        requested length or dtype exceeds the cached capacity.
        """
        if device.type == "cpu":
            if (
                self._cpu_arange is None
                or self._cpu_arange.numel() < length
                or self._cpu_arange.dtype != dtype
            ):
                cap = max(length, 4096)
                self._cpu_arange = torch.arange(cap, dtype=dtype, device="cpu")
            return self._cpu_arange[:length]
        if (
            self._dev_arange is None
            or self._dev_arange.numel() < length
            or self._dev_arange.dtype != dtype
            or self._dev_arange.device != device
        ):
            cap = max(length, 4096)
            self._dev_arange = torch.arange(cap, dtype=dtype, device=device)
        return self._dev_arange[:length]

    def upload_int64_chunks(self, chunks: list[torch.Tensor], stream) -> torch.Tensor:
        """Pack CPU int64 index chunks into a reusable pinned ring and async-H2D."""
        if self.device.type == "cpu":
            return chunks[0] if len(chunks) == 1 else torch.cat(chunks)
        total = sum(int(c.numel()) for c in chunks)
        if self._pin_supported is not False:
            slot = self._pinned_cursor % self._PINNED_SLOTS
            self._pinned_cursor += 1
            prev_ev = self._pinned_events[slot]
            if prev_ev is not None:
                try:
                    if not prev_ev.query():
                        sync = getattr(prev_ev, "synchronize", None)
                        if callable(sync):
                            sync()
                except Exception:
                    pass
            buf = self._pinned_rows[slot]
            if buf is None or buf.numel() < total:
                cap = max(total, 4096)
                try:
                    buf = torch.empty(cap, dtype=torch.int64, pin_memory=True)
                    self._pinned_rows[slot] = buf
                    self._pin_supported = True
                except (RuntimeError, NotImplementedError):
                    self._pin_supported = False
                    buf = None
            if buf is not None:
                off = 0
                for c in chunks:
                    n = int(c.numel())
                    buf[off : off + n].copy_(c)
                    off += n
                dev = buf[:total].to(device=self.device, non_blocking=True)
                ev = prev_ev if prev_ev is not None else device_module.Event()
                ev.record(stream)
                self._pinned_events[slot] = ev
                return dev
        flat_cpu = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
        return flat_cpu.to(device=self.device, non_blocking=True)


_workspaces: dict[tuple[torch.device, int], _StagingWorkspace] = {}


def _get_workspace(device: torch.device, rank: int = 0) -> _StagingWorkspace:
    key = (device, rank)
    ws = _workspaces.get(key)
    if ws is None:
        ws = _StagingWorkspace(device)
        _workspaces[key] = ws
    return ws


def _unpack_into_pack_buf(
    recv_slice: torch.Tensor,
    pack_buf: torch.Tensor,
    *,
    world: int,
    c_num: int,
    plan: _ShardPlan,
) -> torch.Tensor:
    """Unpack ``recv_slice`` into ``[c_num, total_units, cols]`` with ZERO allocations.

    - Even split (``pages % world == 0``, true for every full wave) & ``c_num == 1``
      & contiguous: zero-copy view directly over ``recv_slice``;
    - Even split & ``c_num > 1``: 1 single strided ``copy_`` into persistent
      ``pack_buf``;
    - Uneven tail wave (``pages % world != 0``): copies each rank's valid prefix
      straight into ``pack_buf`` (eliminates both ``transpose().contiguous()``
      and ``index_select`` allocations).
    """
    dtype = plan.scatter_dtype
    cols = plan.scatter_cols
    padded_u = plan.scatter_padded_units
    total_u = plan.scatter_total_units
    unit_bytes = plan.scatter_rows_per_unit * plan.row_bytes

    typed = recv_slice.view(dtype)
    recv_p = typed.view(world, c_num, padded_u, cols)

    if plan.is_even_split:
        if c_num == 1 and typed.is_contiguous():
            return typed.view(1, total_u, cols)
        pack_bytes = c_num * total_u * unit_bytes
        pack_4d = pack_buf[:pack_bytes].view(dtype).view(c_num, world, padded_u, cols)
        pack_4d.copy_(recv_p.transpose(0, 1))
        return pack_4d.view(c_num, total_u, cols)

    pack_bytes = c_num * total_u * unit_bytes
    pack_3d = pack_buf[:pack_bytes].view(dtype).view(c_num, total_u, cols)
    u_off = 0
    for r, u_r in enumerate(plan.rank_unit_counts):
        if u_r > 0:
            pack_3d[:, u_off : u_off + u_r, :].copy_(recv_p[r, :, :u_r, :])
            u_off += u_r
    return pack_3d


def _scatter_plan_layers(
    packed: torch.Tensor,
    buffers,
    buf_slots: list[int],
    plan: _ShardPlan,
) -> None:
    """Write ``packed`` ``[C, total_units, scatter_cols]`` into target L1 ``buffers``."""
    unit_bytes = plan.scatter_rows_per_unit * plan.row_bytes
    for idx, slot in enumerate(buf_slots):
        buf = buffers[slot]
        num_units = buf.shape[0] // plan.scatter_rows_per_unit
        raw = buf if buf.dtype == torch.uint8 else buf.view(torch.uint8)
        flat = raw.view(num_units, unit_bytes).view(plan.scatter_dtype)
        if plan.contig_dst_range is not None:
            d0, d1 = plan.contig_dst_range
            flat[d0:d1].copy_(packed[idx])
        else:
            flat.index_copy_(0, plan.device_rows, packed[idx])


def _all_gather_bytes(
    coordinator, group, recv_chunk: torch.Tensor, send_chunk: torch.Tensor
) -> None:
    """Run byte-level all-gather with an OOM cache-flush retry guard."""
    for attempt in range(2):
        try:
            if coordinator is not None:
                coordinator.all_gather_into_tensor(recv_chunk, send_chunk)
            else:
                torch.distributed.all_gather_into_tensor(
                    recv_chunk, send_chunk, group=group
                )
            return
        except (ValueError, RuntimeError) as exc:
            if attempt == 0 and "out of memory" in str(exc).lower():
                logger.warning(
                    "HICACHE_H2D_ALLGATHER: all-gather hit OOM (%s); "
                    "clearing PyTorch allocator cache and retrying once.",
                    exc,
                )
                torch.cuda.empty_cache()
                continue
            raise


def _ensure_pipeline_resources(engine):
    comm_stream = getattr(engine, "_hicache_comm_stream", None)
    if comm_stream is None:
        comm_stream = device_module.Stream()
        engine._hicache_comm_stream = comm_stream
        engine._hicache_h2d_events = [
            device_module.Event(),
            device_module.Event(),
        ]
        engine._hicache_ag_events = [
            device_module.Event(),
            device_module.Event(),
        ]
        engine._hicache_pt_event = device_module.Event()
    elif getattr(engine, "_hicache_pt_event", None) is None:
        engine._hicache_pt_event = device_module.Event()
    return (
        comm_stream,
        engine._hicache_h2d_events,
        engine._hicache_ag_events,
        engine._hicache_pt_event,
    )


def _map_global_layer(transfer, primary, global_layer_id: int) -> Optional[int]:
    local_layer_id = (
        transfer.layer_mapper(global_layer_id)
        if transfer.layer_mapper is not None
        else global_layer_id
    )
    if local_layer_id is None or (
        transfer is not primary
        and transfer.layer_mapper is None
        and global_layer_id >= transfer.host_pool.layer_num
    ):
        return None
    if (
        not transfer.is_draft
        and transfer.device_pool is not None
        and hasattr(transfer.device_pool, "layer_num")
        and hasattr(transfer.host_pool, "_is_device_layer_owned")
        and not transfer.host_pool._is_device_layer_owned(
            transfer.device_pool, local_layer_id
        )
    ):
        return None
    return local_layer_id


class _PoolEntry:
    """Resolved shardable pool with optional merged packed MTP draft buffers."""

    __slots__ = (
        "transfer",
        "rows",
        "rows_per_page",
        "page_size",
        "pages",
        "row_bytes",
        "buffers",
        "global_to_pairs",
        "all_host_lids",
        "all_buf_slots",
    )


class _StepPoolTask:
    """One pool's H2D + All-Gather + Scatter slice inside a pipeline step."""

    __slots__ = (
        "transfer",
        "buffers",
        "host_lids",
        "buf_slots",
        "plan",
    )

    def __init__(self, transfer, buffers, host_lids, buf_slots, plan):
        self.transfer = transfer
        self.buffers = buffers
        self.host_lids = host_lids
        self.buf_slots = buf_slots
        self.plan = plan


class _PipelineStep:
    """One Ping-Pong wave (either a page-wave across all layers or a layer-chunk)."""

    __slots__ = ("pool_tasks", "passthrough_g_range", "done_layers")

    def __init__(self, pool_tasks, passthrough_g_range, done_layers):
        self.pool_tasks: list[_StepPoolTask] = pool_tasks
        self.passthrough_g_range: tuple[int, int] = passthrough_g_range
        self.done_layers: list[int] = done_layers


def _try_merge_draft_transfer(
    draft_transfer,
    entries: list[_PoolEntry],
    layer_num: int,
) -> bool:
    """Fold a packed MTP ``is_draft=True`` transfer into its parent ``_PoolEntry``.

    Merging ``is_draft=True`` achieves two wins at once:
      1. Draft KV/Indexer pages are sharded 1/N + All-Gathered instead of every
         rank reading 100% of draft pages via uncoalesced per-layer H2D;
      2. ``len(all_host_lids)`` matches ``host_pool.layer_num`` (e.g. 78 + 1 = 79),
         closing the 1-layer gap in ``page_first_direct`` ``[page, 79, ...]`` so
         adjacent host pages become 100% byte-contiguous for ``_v1`` DMA!
    """
    if draft_transfer.layer_mapper is None:
        return False
    for entry in entries:
        parent = entry.transfer
        if draft_transfer.host_pool is not parent.host_pool:
            continue
        if (
            draft_transfer.host_indices.shape != parent.host_indices.shape
            or draft_transfer.device_indices.shape != parent.device_indices.shape
            or draft_transfer.host_indices.data_ptr() != parent.host_indices.data_ptr()
            or draft_transfer.device_indices.data_ptr()
            != parent.device_indices.data_ptr()
        ):
            continue
        mapped = [(g, draft_transfer.layer_mapper(g)) for g in range(layer_num)]
        mapped = [(g, hlid) for g, hlid in mapped if hlid is not None]
        if not mapped:
            return False
        ref = entry.buffers[0]
        resolved_pairs = []
        for g, host_lid in mapped:
            draft_buf = _resolve_draft_buffer(draft_transfer, host_lid)
            if (
                draft_buf is None
                or draft_buf.shape != ref.shape
                or draft_buf.dtype != ref.dtype
                or draft_buf.device != ref.device
                or not draft_buf.is_contiguous()
            ):
                return False
            resolved_pairs.append((g, host_lid, draft_buf))

        for g, host_lid, draft_buf in resolved_pairs:
            slot_idx = len(entry.buffers)
            entry.buffers.append(draft_buf)
            entry.global_to_pairs.setdefault(g, []).append((slot_idx, host_lid))
        return True
    return False


def _filter_redundant_passthrough_drafts(
    passthrough_transfers: list,
    primary,
    layer_num: int,
    io_backend: str,
) -> tuple[list, int]:
    """Skip packed ``is_draft=True`` DSV4 passthroughs already copied by their parent.

    Under ``io_backend == "direct"`` + ``page_first_direct`` with all-layer
    coalescing (``getattr(kunlun_hicache, "_H2D_LAYER_CHUNK", None) is None``), ``_dsv4_load``
    for ``DeepSeekV4PagedHostPool`` copies every tensor in ``device_buffers``
    (target layers AND packed draft SWA layers) in one call at ``layer_id == 0``.
    Re-running the ``is_draft=True`` passthrough entries would re-copy those
    same draft layers per-layer on ``h2d_stream``.
    """
    if (
        not passthrough_transfers
        or io_backend != "direct"
        or getattr(kunlun_hicache, "_H2D_LAYER_CHUNK", None) is not None
    ):
        return passthrough_transfers, 0

    covered_parents = []
    for pt in passthrough_transfers:
        if pt.is_draft or _is_logical_noop_pool(pt.host_pool):
            continue
        hp = pt.host_pool
        if type(hp).__name__ != "DeepSeekV4PagedHostPool" and not getattr(
            hp, "_dsv4_all_layer_covers_packed_draft", False
        ):
            continue
        if (
            getattr(hp, "layout", None) != "page_first_direct"
            or not getattr(hp, "device_buffers", None)
            or pt.host_indices is None
            or pt.device_indices is None
            or pt.host_indices.numel() == 0
            or pt.host_indices.numel() != pt.device_indices.numel()
        ):
            continue
        ps = _transfer_page_size(hp)
        if pt.host_indices.numel() % ps != 0:
            continue
        if any(_map_global_layer(pt, primary, g) == 0 for g in range(layer_num)):
            covered_parents.append(pt)

    if not covered_parents:
        return passthrough_transfers, 0

    kept = []
    dedup = 0
    for pt in passthrough_transfers:
        if not pt.is_draft or pt.layer_mapper is None:
            kept.append(pt)
            continue
        matched = False
        for parent in covered_parents:
            if pt.host_pool is not parent.host_pool:
                continue
            if (
                pt.host_indices.shape != parent.host_indices.shape
                or pt.device_indices.shape != parent.device_indices.shape
                or pt.host_indices.data_ptr() != parent.host_indices.data_ptr()
                or pt.device_indices.data_ptr() != parent.device_indices.data_ptr()
            ):
                continue
            buf_count = len(parent.host_pool.device_buffers)
            mapped_lids = [
                lid
                for g in range(layer_num)
                if (lid := _map_global_layer(pt, primary, g)) is not None
            ]
            if mapped_lids and all(0 <= lid < buf_count for lid in mapped_lids):
                matched = True
                break
        if matched:
            dedup += 1
        else:
            kept.append(pt)
    return kept, dedup


def _build_page_wave_steps(
    entries: list[_PoolEntry],
    layer_num: int,
    world: int,
    rank: int,
    *,
    use_pf_fused: bool = False,
) -> list[_PipelineStep]:
    """Slice large batches along the **page** axis across **all layers**."""
    recv_budget = max_staging_mb() * 1024 * 1024
    full_recv_bytes = 0
    for entry in entries:
        _, _, padded_p = _contiguous_page_range(entry.pages, world, 0)
        send_p = _align_pool_slice(
            len(entry.all_host_lids) * padded_p * entry.rows_per_page * entry.row_bytes
        )
        full_recv_bytes += world * send_p

    if full_recv_bytes <= recv_budget:
        target_waves = 1
    else:
        target_waves = (full_recv_bytes + recv_budget - 1) // recv_budget

    wave_page_steps: list[int] = []
    for entry in entries:
        if target_waves <= 1:
            wave_page_steps.append(entry.pages)
        else:
            raw_wp = max(1, (entry.pages + target_waves - 1) // target_waves)
            # Round to a multiple of ``world`` so every non-tail wave divides
            # evenly across ranks with zero padding!
            wp = max(world, ((raw_wp + world - 1) // world) * world)
            wave_page_steps.append(wp)

    # Ensure rounding ``wp`` up to ``world`` did not push a wave over budget.
    if target_waves > 1:
        while any(wp >= 2 * world for wp in wave_page_steps):
            wave_recv = sum(
                world
                * _align_pool_slice(
                    len(e.all_host_lids)
                    * ((min(wp, e.pages) + world - 1) // world)
                    * e.rows_per_page
                    * e.row_bytes
                )
                for e, wp in zip(entries, wave_page_steps)
            )
            if wave_recv <= recv_budget:
                break
            wave_page_steps = [
                (wp - world if wp >= 2 * world else wp) for wp in wave_page_steps
            ]

    num_waves = max(
        (entry.pages + wp - 1) // wp for entry, wp in zip(entries, wave_page_steps)
    )

    steps: list[_PipelineStep] = []
    for w in range(num_waves):
        tasks: list[_StepPoolTask] = []
        for entry, wp in zip(entries, wave_page_steps):
            p0 = min(w * wp, entry.pages)
            p1 = min((w + 1) * wp, entry.pages)
            if p0 >= p1:
                continue
            w_pages = p1 - p0
            ps = entry.page_size
            rpp = entry.rows_per_page
            sub_h = entry.transfer.host_indices[p0 * ps : p1 * ps]
            sub_d = entry.transfer.device_indices[p0 * ps : p1 * ps]
            sub_rows = entry.rows[p0 * rpp : p1 * rpp]

            my_s, my_e, padded_p = _contiguous_page_range(w_pages, world, rank)
            sliced = {
                "host_indices": sub_h[my_s * ps : my_e * ps],
                "device_indices": sub_d[my_s * ps : my_e * ps],
            }
            if use_pf_fused:
                plan = _build_pf_shard_plan(
                    entry,
                    sub_h,
                    sub_rows,
                    (w_pages, my_s, my_e, padded_p, sliced),
                    world,
                    rank,
                )
            else:
                plan = _build_shard_plan(
                    sub_rows,
                    rpp,
                    (w_pages, my_s, my_e, padded_p, sliced),
                    world,
                    entry.buffers,
                )
            if plan is None:
                return []
            tasks.append(
                _StepPoolTask(
                    entry.transfer,
                    entry.buffers,
                    entry.all_host_lids,
                    entry.all_buf_slots,
                    plan,
                )
            )

        # Schedule passthrough on the final wave AFTER h2d_events[slot] so
        # h2d_stream stays idle-free and overlaps passthrough with the final
        # wave's All-Gather + unpack + scatter on comm_stream.
        pt_range = (0, layer_num) if w == num_waves - 1 else (0, 0)
        done = list(range(layer_num)) if w == num_waves - 1 else []
        steps.append(_PipelineStep(tasks, pt_range, done))
    return steps


def _sharded_submit(engine, transfers, layer_num, start_event, on_layer_done):
    """Run the pipelined sharded H2D load, or return ``None`` to decline."""
    global _prev_completion
    use_pf_fused = (
        engine.io_backend == "direct" and kunlun_hicache.has_pf_direct_allgather_ops()
    )
    if engine.io_backend == "direct" and not use_pf_fused:
        _warn_once(
            "missing_pf_direct_ops",
            "HICACHE_H2D_ALLGATHER: XSpeedGate C1 fused PF ops unavailable; "
            "gracefully degrading to v1 staging (load_chunk_into_buffers) + "
            "all_gather + scatter.",
        )
    coordinator = (
        shared_host_kv.allgather_coordinator()
        if hasattr(shared_host_kv, "allgather_coordinator")
        else None
    )
    group = shared_host_kv.allgather_group()
    if coordinator is not None:
        world = coordinator.world_size
        rank = coordinator.rank_in_group
    elif group is not None:
        world = torch.distributed.get_world_size(group=group)
        rank = torch.distributed.get_rank(group=group)
    else:
        _info_once(
            "nogroup",
            "Sharded H2D declined: no private communicator (the sharing-group "
            "layout was not derived at startup; see shared_host_kv).",
        )
        return None

    if world <= 1:
        _info_once(
            "world1",
            "Sharded H2D declined: the sharing group holds %d rank, so there "
            "is nothing to spread.",
            world,
        )
        return None

    primary = transfers[0]
    entries: list[_PoolEntry] = []
    draft_candidates = []
    passthrough_transfers = []
    target_device: Optional[torch.device] = None
    saw_small = False

    for transfer in transfers:
        if _is_logical_noop_pool(transfer.host_pool):
            passthrough_transfers.append(transfer)
            continue
        if transfer.is_draft:
            draft_candidates.append(transfer)
            continue

        resolved = _resolve(transfer, engine.io_backend)
        if resolved is None:
            _info_once(
                "unresolved",
                "Sharded H2D declined: pool %s (device_pool=%s, layout=%s, "
                "io_backend=%s) is not eligible for page-sharded H2D.",
                type(transfer.host_pool).__name__,
                type(transfer.device_pool).__name__,
                getattr(transfer.host_pool, "layout", "?"),
                engine.io_backend,
            )
            return None

        rows, rows_per_page, buffers = resolved
        buf_device = buffers[0].device
        if target_device is None:
            target_device = buf_device
        elif buf_device != target_device:
            return None

        page_size = _transfer_page_size(transfer.host_pool)
        tokens = transfer.host_indices.numel()
        if tokens % page_size != 0:
            _info_once(
                "unaligned",
                "Sharded H2D declined: %d tokens is not a multiple of "
                "page_size=%d on %s.",
                tokens,
                page_size,
                type(transfer.host_pool).__name__,
            )
            return None

        pages = tokens // page_size
        if pages < max(min_pages(), world):
            saw_small = True
            passthrough_transfers.append(transfer)
            continue

        if rows.numel() != pages * rows_per_page:
            _info_once(
                "rowmismatch",
                "Sharded H2D declined: %d rows from device_indices against %d "
                "pages x %d rows per page.",
                rows.numel(),
                pages,
                rows_per_page,
            )
            return None

        ref = buffers[0]
        row_bytes = ref[0].numel() * ref.element_size()
        if row_bytes <= 0:
            return None

        global_to_pairs: dict[int, list[tuple[int, int]]] = {}
        host_pool = transfer.host_pool
        has_host_idx = hasattr(host_pool, "_host_layer_index") and not (
            hasattr(host_pool, "device_buffers")
            or hasattr(host_pool, "device_page_views")
        )
        for g in range(layer_num):
            lid = _map_global_layer(transfer, primary, g)
            if lid is not None and 0 <= lid < len(buffers):
                hlid = host_pool._host_layer_index(lid) if has_host_idx else lid
                global_to_pairs.setdefault(g, []).append((lid, hlid))

        if not global_to_pairs:
            passthrough_transfers.append(transfer)
            continue

        entry = _PoolEntry()
        entry.transfer = transfer
        entry.rows = rows
        entry.rows_per_page = rows_per_page
        entry.page_size = page_size
        entry.pages = pages
        entry.row_bytes = row_bytes
        entry.buffers = buffers
        entry.global_to_pairs = global_to_pairs
        entries.append(entry)

    if not entries or target_device is None:
        if saw_small:
            t0 = transfers[0]
            ps = _transfer_page_size(t0.host_pool)
            toks = t0.host_indices.numel()
            _info_once(
                "toosmall",
                "Sharded H2D declined: %d tokens with page_size=%d gives %d "
                "pages, below max(min_pages=%d, world=%d).",
                toks,
                ps,
                toks // ps,
                min_pages(),
                world,
            )
        return None

    # Merge packed MTP draft transfers directly into their parent sharded pools!
    merged_drafts = 0
    for dt in draft_candidates:
        if _try_merge_draft_transfer(dt, entries, layer_num):
            merged_drafts += 1
        else:
            passthrough_transfers.append(dt)

    passthrough_transfers, dedup_drafts = _filter_redundant_passthrough_drafts(
        passthrough_transfers, primary, layer_num, engine.io_backend
    )
    active_passthrough = [
        pt for pt in passthrough_transfers if not _is_logical_noop_pool(pt.host_pool)
    ]

    for entry in entries:
        unique_pairs = sorted(
            {
                (hlid, slot_idx)
                for pairs in entry.global_to_pairs.values()
                for slot_idx, hlid in pairs
            }
        )
        entry.all_host_lids = [h for h, _ in unique_pairs]
        entry.all_buf_slots = [s for _, s in unique_pairs]
        if use_pf_fused and len(entry.all_buf_slots) > _SCATTER_MAX_BASES:
            _info_once(
                "too_many_layers",
                "Sharded H2D declined: %d layers exceeds scatter SM limit (%d).",
                len(entry.all_buf_slots),
                _SCATTER_MAX_BASES,
            )
            return None

    steps = _build_page_wave_steps(
        entries, layer_num, world, rank, use_pf_fused=use_pf_fused
    )
    mode = f"page_wave_pf({len(steps)})" if use_pf_fused else f"page_wave({len(steps)})"

    if not steps:
        return None

    max_step_send_bytes = 0
    max_single_pack_bytes = 0
    total_recv_bytes = 0
    for step in steps:
        step_send = 0
        for task in step.pool_tasks:
            c_num = len(task.host_lids)
            send_p = _align_pool_slice(
                c_num * task.plan.padded_rows * task.plan.row_bytes
            )
            step_send += send_p
            if not use_pf_fused:
                pack_b = (
                    c_num
                    * task.plan.scatter_total_units
                    * task.plan.scatter_rows_per_unit
                    * task.plan.row_bytes
                )
                if pack_b > max_single_pack_bytes:
                    max_single_pack_bytes = pack_b
        total_recv_bytes += world * step_send
        if step_send > max_step_send_bytes:
            max_step_send_bytes = step_send

    if max_step_send_bytes <= 0:
        return None

    total_my_rows = sum(
        (
            _contiguous_page_range(e.pages, world, rank)[1]
            - _contiguous_page_range(e.pages, world, rank)[0]
        )
        * e.rows_per_page
        for e in entries
    )
    total_padded_rows = sum(
        _contiguous_page_range(e.pages, world, rank)[2] * e.rows_per_page
        for e in entries
    )
    batch_id = _log_active(
        world,
        rank,
        len(entries),
        merged_drafts,
        len(passthrough_transfers),
        total_my_rows,
        total_padded_rows,
        layer_num,
        len(steps),
        mode,
        dedup_drafts=dedup_drafts,
        recv_bytes=total_recv_bytes,
    )

    workspace = _get_workspace(target_device, rank)
    send_bufs, recv_buf, pack_buf = workspace.ensure(
        max_step_send_bytes, world, max_single_pack_bytes, coordinator
    )
    comm_stream, h2d_events, ag_events, pt_event = _ensure_pipeline_resources(engine)
    h2d_stream = engine.host_to_device_stream

    start_event = engine._start_event(start_event)
    ack_start, ack_finish, timing_enabled = make_timing_event_pair()

    # Coalesce all non-contiguous destination row tensors across waves into one
    # single async H2D copy on h2d_stream before wave 0 records h2d_events[0].
    unique_plans: dict[int, _ShardPlan] = {}
    for step in steps:
        for task in step.pool_tasks:
            unique_plans[id(task.plan)] = task.plan

    cpu_row_chunks: list[torch.Tensor] = []
    cpu_row_plans: list[_ShardPlan] = []
    for plan in unique_plans.values():
        if plan.device_rows_src is not None:
            if plan.device_rows_src.device == target_device:
                plan.device_rows = plan.device_rows_src.to(dtype=torch.int64)
            else:
                cpu_row_chunks.append(plan.device_rows_src.to(dtype=torch.int64))
                cpu_row_plans.append(plan)

    packed_dev_rows: Optional[torch.Tensor] = None
    with device_module.stream(h2d_stream):
        start_event.wait(h2d_stream)
        ack_start.record()
        if cpu_row_chunks:
            packed_dev_rows = workspace.upload_int64_chunks(cpu_row_chunks, h2d_stream)
            off = 0
            for plan, src in zip(cpu_row_plans, cpu_row_chunks):
                n = src.numel()
                plan.device_rows = packed_dev_rows[off : off + n]
                off += n

    with device_module.stream(comm_stream):
        start_event.wait(comm_stream)

    idx_device = target_device if engine.io_backend == "kernel" else torch.device("cpu")

    for step_idx, step in enumerate(steps):
        slot = step_idx % 2
        send_slot = send_bufs[slot]
        g0, g1 = step.passthrough_g_range
        has_pt = bool(active_passthrough and g0 < g1)

        # Stage 1 (DMA stream): H2D straight into send_buf[slot].
        # In direct mode this keeps page-first layout (no internal staging or
        # intermediate scatter); in kernel mode it loads per-layer MLA slices.
        with device_module.stream(h2d_stream):
            if step_idx >= 2:
                h2d_stream.wait_event(ag_events[slot])
            offset = 0
            for task in step.pool_tasks:
                plan = task.plan
                c_num = len(task.host_lids)
                send_bytes_p = c_num * plan.padded_rows * plan.row_bytes
                if use_pf_fused:
                    if plan.pf_my_src_indices.numel() > 0:
                        dst_staging = send_slot[offset : offset + send_bytes_p]
                        kunlun_hicache.load_pf_into_staging(
                            plan.pf_src_ptrs,
                            dst_staging,
                            plan.pf_my_src_indices,
                            task.host_lids,
                            plan.pf_op_page_size,
                        )
                elif plan.my_rows_count > 0:
                    send_view_p = send_slot[offset : offset + send_bytes_p].view(
                        c_num, plan.padded_rows, plan.row_bytes
                    )
                    ref = task.buffers[task.buf_slots[0]]
                    staging_layers = [
                        send_view_p[i, : plan.my_rows_count, :]
                        .view(ref.dtype)
                        .reshape(plan.my_rows_count, *ref.shape[1:])
                        for i in range(c_num)
                    ]
                    contig_dst = workspace.contig_indices(
                        plan.my_rows_count,
                        device=idx_device,
                        dtype=plan.my_host_indices.dtype,
                    )
                    kunlun_hicache.load_chunk_into_buffers(
                        task.transfer.host_pool,
                        task.transfer.device_pool,
                        plan.my_host_indices,
                        contig_dst,
                        task.host_lids,
                        staging_layers,
                        engine.io_backend,
                    )
                offset += _align_pool_slice(send_bytes_p)

            # Signal comm_stream BEFORE running passthrough H2D so All-Gather
            # starts immediately and overlaps with passthrough on h2d_stream.
            h2d_events[slot].record(h2d_stream)

            if has_pt:
                for g in range(g0, g1):
                    for pt in active_passthrough:
                        local_lid = _map_global_layer(pt, primary, g)
                        if local_lid is None:
                            continue
                        pt.host_pool.load_to_device_per_layer(
                            pt.device_pool,
                            pt.host_indices,
                            pt.device_indices,
                            local_lid,
                            engine.io_backend,
                            is_draft=pt.is_draft,
                        )
                pt_event.record(h2d_stream)

        # Stage 2 (Comm stream): All-Gather + fused D2D scatter (direct mode)
        # or zero-alloc unpack + int32 scatter (layer_first/kernel mode).
        total_send_bytes = offset
        active_pool_count = len(step.pool_tasks)
        with device_module.stream(comm_stream):
            comm_stream.wait_event(h2d_events[slot])
            if total_send_bytes > 0:
                send_chunk = send_slot[:total_send_bytes]
                recv_chunk = recv_buf[: world * total_send_bytes]
                _all_gather_bytes(coordinator, group, recv_chunk, send_chunk)
                ag_events[slot].record(comm_stream)

                is_single_pool = active_pool_count == 1
                recv_matrix = recv_chunk.view(world, total_send_bytes)
                read_off = 0
                for task in step.pool_tasks:
                    plan = task.plan
                    c_num = len(task.host_lids)
                    send_bytes_p = c_num * plan.padded_rows * plan.row_bytes
                    if use_pf_fused:
                        recv_slice = recv_matrix[:, read_off : read_off + send_bytes_p]
                        dst_ptrs = [task.buffers[s] for s in task.buf_slots]
                        kunlun_hicache.scatter_pf_from_staging(
                            recv_slice,
                            dst_ptrs,
                            plan.pf_dst_indices,
                            plan.pf_rank_page_counts,
                            plan.pf_op_page_size,
                            num_tensors=len(plan.pf_src_ptrs),
                        )
                    else:
                        recv_slice = (
                            recv_chunk[: world * send_bytes_p]
                            if (is_single_pool and send_bytes_p == total_send_bytes)
                            else recv_matrix[:, read_off : read_off + send_bytes_p]
                        )
                        packed = _unpack_into_pack_buf(
                            recv_slice,
                            pack_buf,
                            world=world,
                            c_num=c_num,
                            plan=plan,
                        )
                        _scatter_plan_layers(packed, task.buffers, task.buf_slots, plan)
                    read_off += _align_pool_slice(send_bytes_p)
            else:
                ag_events[slot].record(comm_stream)

            if on_layer_done is not None and step.done_layers:
                if has_pt:
                    comm_stream.wait_event(pt_event)
                for g in step.done_layers:
                    on_layer_done(g)

    with device_module.stream(h2d_stream):
        h2d_stream.wait_stream(comm_stream)
        ack_finish.record()
        engine._record_stream(transfers, h2d_stream)
    engine._record_stream(transfers, comm_stream)
    if packed_dev_rows is not None and packed_dev_rows.is_cuda:
        packed_dev_rows.record_stream(comm_stream)
    else:
        for plan in unique_plans.values():
            if plan.device_rows is not None and plan.device_rows.is_cuda:
                plan.device_rows.record_stream(comm_stream)

    if timing_enabled:
        _prev_completion = (ack_start, ack_finish, batch_id)

    return TransferCompletion(ack_start, ack_finish, timing_enabled)


@plugin_hook(
    "sglang.srt.mem_cache.l2_transfer.L2TransferEngine.submit_host_to_device",
    type=HookType.AROUND,
)
def sharded_host_to_device(
    original_fn,
    self,
    transfers,
    *,
    transfer_layer_id_max,
    start_event=None,
    on_layer_done=None,
):
    """Load each host page once per group instead of once per rank."""
    if enabled() and shared_host_kv.active() and transfers:
        if start_event is not None and on_layer_done is not None:
            completion = _sharded_submit(
                self, transfers, transfer_layer_id_max, start_event, on_layer_done
            )
            if completion is not None:
                return completion
    return original_fn(
        self,
        transfers,
        transfer_layer_id_max=transfer_layer_id_max,
        start_event=start_event,
        on_layer_done=on_layer_done,
    )


# ---------------------------------------------------------------------------
# D2H: every rank writes a disjoint contiguous slice of the shared host buffer
# ---------------------------------------------------------------------------

_in_retraction = False


@plugin_hook(
    "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.backup_kv_cache",
    type=HookType.AROUND,
)
def mark_retraction_backup(original_fn, self, *args, **kwargs):
    """Keep the retraction backup on the leader-only write path."""
    global _in_retraction
    previous = _in_retraction
    _in_retraction = True
    try:
        return original_fn(self, *args, **kwargs)
    finally:
        _in_retraction = previous


def _split_d2h_transfers(transfers, world: int, rank: int):
    """Split one D2H batch into (sliced, declined) for this rank."""
    sliced, declined = [], []
    for transfer in transfers:
        shard = _shard_pages(transfer, world, rank)
        if shard is None:
            declined.append(transfer)
        else:
            sliced.append(transfer._replace(**shard[4]))
    return sliced, declined


@plugin_hook(
    "sglang.srt.mem_cache.l2_transfer.L2TransferEngine.submit_device_to_host",
    type=HookType.AROUND,
)
def sharded_device_to_host(original_fn, self, transfers):
    """Write each host page once per group, from its owner rank."""
    if not (d2h_enabled() and shared_host_kv.active() and transfers):
        return original_fn(self, transfers)
    if _in_retraction:
        return original_fn(self, transfers)
    world = shared_host_kv.group_size()
    rank = shared_host_kv.group_rank()
    if world <= 1:
        return original_fn(self, transfers)

    sliced, declined = _split_d2h_transfers(transfers, world, rank)
    if not sliced:
        return original_fn(self, transfers)

    start_event = self._start_event(None)
    ack_start, ack_finish, timing_enabled = make_timing_event_pair()
    with device_module.stream(self.device_to_host_stream):
        start_event.wait(self.device_to_host_stream)
        ack_start.record()
        with shared_host_kv.d2h_shard_scope():
            for transfer in sliced:
                transfer.host_pool.backup_from_device_all_layer(
                    transfer.device_pool,
                    transfer.host_indices,
                    transfer.device_indices,
                    self.io_backend,
                )
        for transfer in declined:
            if rank != 0:
                continue
            transfer.host_pool.backup_from_device_all_layer(
                transfer.device_pool,
                transfer.host_indices,
                transfer.device_indices,
                self.io_backend,
            )
        ack_finish.record()
        self._record_stream(transfers, self.device_to_host_stream)
    return TransferCompletion(ack_start, ack_finish, timing_enabled)
