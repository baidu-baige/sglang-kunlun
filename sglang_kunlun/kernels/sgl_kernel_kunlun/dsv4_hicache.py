"""Kunlun-backed DeepSeek V4 HiCache host<->device transfer kernels.

The Kunlun runtime exposes the layer-first MLA operators and the
page-first-direct family (``*_direct_lf_pf`` / ``*_direct_pf_lf``). These
wrappers make them importable from the Kunlun kernel layer; the HiCache hooks in
``hooks/mem_cache/kunlun_hicache.py`` call through here instead of invoking the
raw ops.

The ``*_lf_pf`` name means "layer-first source, page-first destination" -- the
device-to-host direction.  ``*_pf_lf`` is the reverse.  Every ``*_direct_*``
operator takes whole tensors (or pointer/layer lists) and folds indices itself
via ``page_size``.

Wrapper names deliberately omit the operator's ``_v1`` suffix: the version is an
implementation detail of the XSpeedGate op and is called out in each docstring
where it applies.  Do not add or remove the suffix on the Python side.
"""

from __future__ import annotations

import torch


def _ops():
    # The pre-import shim binds these functions before runtime extensions load.
    import xspeedgate_ops  # noqa: F401

    return torch.ops.xspeedgate_ops


def transfer_kv_all_layer_mla(
    src_layers,
    dst_layers,
    src_indices,
    dst_indices,
    item_size: int,
    num_layers: int,
    block_quota: int = 2,
    num_warps_per_block: int = 32,
) -> None:
    """Back up all layers of a DSV4 MLA pool from device to host."""
    _ops().transfer_kv_all_layer_mla(
        src_layers=src_layers,
        dst_layers=dst_layers,
        src_indices=src_indices,
        dst_indices=dst_indices,
        item_size=item_size,
        num_layers=num_layers,
        block_quota=block_quota,
        num_warps_per_block=num_warps_per_block,
    )


def transfer_kv_per_layer_mla(
    src,
    dst,
    src_indices,
    dst_indices,
    item_size: int,
    block_quota: int = 2,
    num_warps_per_block: int = 32,
) -> None:
    """Use the H2D kernel for loads and a one-layer D2H table for backups."""
    ops = _ops()
    if src.device.type != "cpu":
        src_layers = torch.tensor([src.data_ptr()], dtype=torch.uint64, device=src.device)
        dst_layers = torch.tensor([dst.data_ptr()], dtype=torch.uint64, device=src.device)
        ops.transfer_kv_all_layer_mla(
            src_layers=src_layers, dst_layers=dst_layers,
            src_indices=src_indices, dst_indices=dst_indices,
            item_size=item_size, num_layers=1,
            block_quota=block_quota, num_warps_per_block=num_warps_per_block,
        )
        return
    ops.transfer_kv_per_layer_mla(
        src=src,
        dst=dst,
        src_indices=src_indices,
        dst_indices=dst_indices,
        item_size=item_size,
        block_quota=block_quota,
        num_warps_per_block=num_warps_per_block,
    )


def transfer_kv_all_layer_direct_lf_pf(
    src_ptrs,
    dst_ptrs,
    src_indices,
    dst_indices,
    page_size: int,
) -> None:
    """Device-to-host backup of every layer for the page-first-direct layout.

    ``src_ptrs`` is the per-layer list of device buffers.  ``dst_ptrs`` holds
    the page-first host buffer shaped ``[total_pages, num_layers, page_size,
    ...]``.  Indices are page-row indices, so callers pass ``page_size=1``.

    This is the ``_v1`` implementation: it gathers pages into a device staging
    buffer and coalesces the D2H into a few large copies.
    """
    _ops().transfer_kv_all_layer_direct_lf_pf_v1.default(
        src_ptrs, dst_ptrs, src_indices, dst_indices, page_size
    )


def transfer_kv_per_layer_direct_pf_lf(
    src_ptrs,
    dst_ptrs,
    src_indices,
    dst_indices,
    layer_id: int,
    page_size: int,
) -> None:
    """Host-to-device load of one layer for the page-first-direct layout.

    ``src_ptrs`` holds the single page-first host buffer and ``layer_id`` picks
    the layer inside its per-page stride.
    """
    _ops().transfer_kv_per_layer_direct_pf_lf.default(
        src_ptrs, dst_ptrs, src_indices, dst_indices, layer_id, page_size
    )


def transfer_kv_all_layer_direct_pf_lf(
    src_ptrs,
    dst_ptrs,
    src_indices,
    dst_indices,
    page_size: int,
) -> None:
    """Host-to-device load of every layer for the page-first-direct layout.

    This is the default H2D path: it gathers contiguous host page spans into a
    device staging buffer and scatters them to the per-layer device buffers in
    one operation, instead of issuing one small copy per layer and page.  There
    is no ``layer_ids`` argument: host layer ``s`` is written to ``dst_ptrs[s]``,
    so callers pass the device buffers in host layer order.

    This is the ``_v1`` implementation.  The non-``_v1`` operator does not exist
    for this direction.
    """
    _ops().transfer_kv_all_layer_direct_pf_lf_v1.default(
        src_ptrs, dst_ptrs, src_indices, dst_indices, page_size
    )


def transfer_kv_chunk_layer_direct_pf_lf(
    src_ptrs,
    dst_ptrs,
    src_indices,
    dst_indices,
    layer_ids,
    page_size: int,
) -> None:
    """Host-to-device load of a layer chunk for the page-first-direct layout.

    Semantically identical to ``transfer_kv_per_layer_direct_pf_lf``, but moves
    ``layer_ids`` in one call so the operator can gather pages into a device
    staging buffer and coalesce the H2D instead of issuing one small copy per
    layer and page.  ``layer_ids`` are absolute host layer indices, ascending;
    ``layer_ids[s]`` is written to ``dst_ptrs[s]``.
    """
    _ops().transfer_kv_chunk_layer_direct_pf_lf.default(
        src_ptrs, dst_ptrs, src_indices, dst_indices, layer_ids, page_size
    )


def has_pf_direct_allgather_ops() -> bool:
    """Return whether XSpeedGate provides the PF direct H2D + fused scatter ops."""
    try:
        ns = _ops()
    except ImportError:
        ns = getattr(torch.ops, "xspeedgate_ops", None)
    if ns is None:
        return False
    return hasattr(ns, "transfer_kv_all_layer_direct_pf_h2d") and hasattr(
        ns, "scatter_kv_pages_direct_pf_lf"
    )


def transfer_kv_all_layer_direct_pf_h2d(
    src_ptrs,
    dst_staging,
    src_indices,
    layer_ids,
    page_size: int,
) -> None:
    """Host-to-device page-first load straight into a device staging buffer.

    Used by ``HICACHE_H2D_ALLGATHER``: copies coalesced host page runs in
    page-first layout into ``dst_staging`` without an internal staging
    allocation or intermediate D2D scatter.
    """
    _ops().transfer_kv_all_layer_direct_pf_h2d.default(
        src_ptrs, dst_staging, src_indices, layer_ids, page_size
    )


def scatter_kv_pages_direct_pf_lf(
    src_staging,
    dst_ptrs,
    dst_indices,
    rank_page_counts,
    num_tensors: int,
    page_size: int,
) -> None:
    """Fused device-to-device scatter from gathered page-first staging into L1.

    Used by ``HICACHE_H2D_ALLGATHER``: reads valid pages across all ranks from
    ``src_staging`` (1-D or strided 2-D ``[world, row_bytes]``) and scatters
    every layer directly into ``dst_ptrs`` in one XPU kernel launch per batch,
    eliminating ``pack_buf`` and per-layer ``index_copy_``.
    """
    _ops().scatter_kv_pages_direct_pf_lf.default(
        src_staging,
        dst_ptrs,
        dst_indices,
        rank_page_counts,
        num_tensors,
        page_size,
    )
