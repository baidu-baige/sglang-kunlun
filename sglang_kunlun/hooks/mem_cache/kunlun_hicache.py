"""Kunlun DeepSeek V4 HiCache transfer hooks.

The Kunlun runtime exposes only the layer-first, full-page MLA transfer
operators (``torch.ops.xspeedgate_ops.transfer_kv_*``), so the page-granular
path keeps using them.  Two cases cannot: the token-granular DSv4 C4 transfers
(HiSparse staging, its per-``compress_ratio`` eager backup and the short-sequence
preload) and the CUDA token-granular ``transfer_cache_dsv4_mla`` fallback.
Those go through the torch-native page-padded item mover in
``sglang_kunlun.kernels.sgl_kernel_kunlun.dsv4_hisparse`` instead of the
unavailable JIT kernel.  The pool-shape adaptation and hook wiring stay here.
"""

from __future__ import annotations

import logging

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)
from sglang_kunlun.kernels.sgl_kernel_kunlun.dsv4_hicache import (
    transfer_kv_all_layer_mla,
    transfer_kv_per_layer_mla,
)
from sglang_kunlun.kernels.sgl_kernel_kunlun.dsv4_hisparse import (
    DSV4_ROW_BYTES,
    DSV4_SCALE_BYTES,
    DSV4_VALUE_BYTES,
    copy_items,
    copy_items_all_layer_d2h,
)

from . import shared_host_kv


def _require_matching_size(pool, host_indices, device_indices) -> None:
    if host_indices is None or device_indices is None:
        return
    if host_indices.numel() != device_indices.numel():
        raise ValueError(
            f"{pool.pool_name} transfer index size mismatch: "
            f"host={host_indices.numel()}, device={device_indices.numel()}"
        )


def _supports_token_granular(pool) -> bool:
    """True when the pool exposes per-layer buffers a token copy can address.

    Only the paged C4/C128 host pools carry ``device_buffers``; the state host
    pool does not (it uses ``device_page_views``), and its layout is not the C4
    item layout anyway.
    """
    return hasattr(pool, "device_buffers") and pool.layout == "layer_first"


def _is_full_page_transfer(pool, host_indices, device_indices) -> bool:
    page_size = _pool_page_size(pool)
    return (
        host_indices.numel() % page_size == 0
        and device_indices.numel() % page_size == 0
    )


def _pool_token_bytes(pool) -> int:
    """Bytes one token occupies inside a host page row.

    The paged host pool is built with ``item_bytes`` = the *page row* size
    (``device_pool.bytes_per_page_padded``).  Upstream's C4 row is
    ``DSV4_ROW_BYTES`` (64 x 576B values + 64 x 8B scales + padding), so a token
    is 584B there; Kunlun's half-cache row is page_size x token_bytes, so the
    token size is the row divided by the slot page size.
    """
    row_bytes = _pool_item_bytes(pool)
    if row_bytes == DSV4_ROW_BYTES:
        return DSV4_VALUE_BYTES + DSV4_SCALE_BYTES
    page_size = _pool_page_size(pool)
    if row_bytes % page_size != 0:
        raise ValueError(
            f"{pool.pool_name}: host page row {row_bytes}B is not a multiple of "
            f"the slot page size {page_size}"
        )
    return row_bytes // page_size


def _copy_token_granular(pool, src_buffers, dst_buffers, src_indices, dst_indices) -> None:
    """Move C4 tokens one by one through the torch-native item mover.

    The all-layer device->host backup takes a batched route: one gather per layer
    into a shared device buffer, then a single crossing, instead of two blocking
    copies per layer.  See ``copy_items_all_layer_d2h`` for the measurement that
    motivated it.  Any other shape or direction keeps the per-layer path.
    """
    src_indices = src_indices.to(torch.int64)
    dst_indices = dst_indices.to(torch.int64)
    item_size_bytes = _pool_token_bytes(pool)
    page_size = _pool_page_size(pool)
    if len(src_buffers) > 1 and copy_items_all_layer_d2h(
        src_buffers, dst_buffers, src_indices, dst_indices, item_size_bytes, page_size
    ):
        return
    for layer_id in range(len(src_buffers)):
        copy_items(
            src_buffers[layer_id],
            dst_buffers[layer_id],
            src_indices,
            dst_indices,
            item_size_bytes,
            is_dsv4_layout=True,
            page_size=page_size,
        )


def _page_rows(indices: torch.Tensor, page_size: int) -> torch.Tensor:
    return indices.reshape(-1, page_size)[:, 0] // page_size


def _same_device(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.device == b.device


def _copy_full_page(pool, src_buffers, dst_buffers, src_indices, dst_indices) -> None:
    """Move whole page rows with plain torch indexing.

    ``transfer_kv_all_layer_mla`` / ``transfer_kv_per_layer_mla`` hardcode the
    transfer direction (D2H / H2D) -- see the comments in the XSpeedGate
    wrappers.  That is fine while the host pool really is host memory, but the
    HiSparse cold pool is re-homed onto the device (so its swap-in can be
    captured into the decode graph), and then both ends are device memory and
    the direction has to come from the tensors.
    """
    page_size = _pool_page_size(pool)
    src_rows = _page_rows(src_indices, page_size)
    dst_rows = _page_rows(dst_indices, page_size)
    for src_buffer, dst_buffer in zip(src_buffers, dst_buffers):
        s_max = int(src_rows.max()) if src_rows.numel() else -1
        d_max = int(dst_rows.max()) if dst_rows.numel() else -1
        oob = s_max >= src_buffer.shape[0] or d_max >= dst_buffer.shape[0]
        if oob:
            logger.error(
                "HISPARSE_DIAG copy_full_page pool=%s page_size=%d n_layers=%d "
                "src_idx[min=%d max=%d n=%d] dst_idx[min=%d max=%d n=%d] "
                "src_rows[max=%d] dst_rows[max=%d] src_buf=%s dst_buf=%s OOB=%s",
                getattr(pool, "pool_name", "?"), page_size, len(src_buffers),
                int(src_indices.min()), int(src_indices.max()), src_indices.numel(),
                int(dst_indices.min()), int(dst_indices.max()), dst_indices.numel(),
                s_max, d_max, tuple(src_buffer.shape), tuple(dst_buffer.shape), oob,
            )
        if oob:
            # Skip instead of letting the XPU index_put hard-fault (which crashes
            # the whole scheduler).  A skipped preload just leaves those tokens out
            # of the device buffer for that request; keeps the server alive so the
            # geometry logged above can be read and the real fix derived.
            continue
        dst_buffer[dst_rows.to(dst_buffer.device)] = src_buffer[
            src_rows.to(src_buffer.device)
        ].to(dst_buffer.device)


def _pool_page_size(pool) -> int:
    return pool.slot_page_size if hasattr(pool, "slot_page_size") else pool.swa_page_size


def _pool_item_bytes(pool) -> int:
    return pool.item_bytes if hasattr(pool, "item_bytes") else pool.state_page_bytes


_SUPPORTED_LAYOUT_IO = (
    ("kernel", "layer_first"),
    ("direct", "layer_first"),
    ("direct", "page_first_direct"),
)


def require_supported_config(layout: str, io_backend: str, label: str = "DSV4") -> None:
    """Raise when the layout/backend pair has no Kunlun transfer operator."""
    if (io_backend, layout) not in _SUPPORTED_LAYOUT_IO:
        raise ValueError(
            f"{label}: Kunlun DeepSeek V4 HiCache supports layer_first/kernel "
            f"and page_first_direct/direct, got {layout}/{io_backend}. "
            "Note that upstream rewrites layer_first to page_first* when "
            "--hicache-storage-backend is set; pass --hicache-mem-layout "
            "page_first_direct --hicache-io-backend direct explicitly."
        )


def _require_supported_layout(pool, io_backend: str) -> None:
    require_supported_config(pool.layout, io_backend, pool.pool_name)


def _transfer_all_layer(pool, host_indices, device_indices, io_backend: str) -> None:
    _require_matching_size(pool, host_indices, device_indices)
    if host_indices is None or host_indices.numel() == 0:
        return
    _require_supported_layout(pool, io_backend)
    if not _is_full_page_transfer(pool, host_indices, device_indices):
        if not _supports_token_granular(pool):
            raise ValueError(
                f"{pool.pool_name} DeepSeek V4 HiCache only supports full-page "
                f"transfer: host_numel={host_indices.numel()}, "
                f"device_numel={device_indices.numel()}, "
                f"slot_page_size={_pool_page_size(pool)}"
            )
        # HiSparse stages the prefill tail and one eager-backup token per
        # compress_ratio decode steps; those are token-granular.
        _copy_token_granular(
            pool, pool.device_buffers, pool.data_refs, device_indices, host_indices
        )
        return
    if _same_device(pool.data_refs[0], pool.device_buffers[0]):
        _copy_token_granular(
            pool, pool.device_buffers, pool.data_refs, device_indices, host_indices
        )
        return
    page_size = _pool_page_size(pool)
    transfer_kv_all_layer_mla(
        src_layers=pool.device_ptrs,
        dst_layers=pool.data_ptrs,
        src_indices=_page_rows(device_indices, page_size),
        dst_indices=_page_rows(host_indices, page_size),
        item_size=_pool_item_bytes(pool),
        num_layers=pool.layer_num,
    )



def _pool_device_buffers(pool):
    return (
        pool.device_buffers
        if hasattr(pool, "device_buffers")
        else pool.device_page_views
    )


def _transfer_all_layer_direct(pool, host_indices, device_indices) -> None:
    """Copy all layers D2H via XSpeedGate direct operators."""
    _require_matching_size(pool, host_indices, device_indices)
    if host_indices is None or host_indices.numel() == 0:
        return
    page_size = _pool_page_size(pool)
    src_rows = _page_rows(device_indices, page_size)
    dst_rows = _page_rows(host_indices, page_size)
    device_buffers = _pool_device_buffers(pool)
    ops = torch.ops.xspeedgate_ops
    if pool.layout == "layer_first":
        ops.transfer_kv_direct(
            src_layers=device_buffers,
            dst_layers=pool.data_refs,
            src_indices=src_rows,
            dst_indices=dst_rows,
            page_size=1,
        )
        return
    if pool.layout != "page_first_direct":
        raise ValueError(f"Unsupported DSV4 direct layout: {pool.layout}")
    backup_op = getattr(
        ops,
        "transfer_kv_all_layer_direct_lf_pf_v1",
        ops.transfer_kv_all_layer_direct_lf_pf,
    )
    backup_op(
        src_ptrs=device_buffers,
        dst_ptrs=[pool.kv_buffer],
        src_indices=src_rows,
        dst_indices=dst_rows,
        page_size=1,
    )


def _transfer_per_layer_direct(
    pool, host_indices, device_indices, layer_id, *, is_draft: bool = False
) -> None:
    """Copy DSV4 host layers H2D via merged or per-layer XSpeedGate direct ops."""
    _require_matching_size(pool, host_indices, device_indices)
    if host_indices is None or host_indices.numel() == 0:
        return
    page_size = _pool_page_size(pool)
    src_rows = _page_rows(host_indices, page_size)
    dst_rows = _page_rows(device_indices, page_size)
    device_buffers = _pool_device_buffers(pool)
    ops = torch.ops.xspeedgate_ops
    if pool.layout == "layer_first":
        ops.transfer_kv_direct(
            src_layers=[pool.data_refs[layer_id]],
            dst_layers=[device_buffers[layer_id]],
            src_indices=src_rows,
            dst_indices=dst_rows,
            page_size=1,
        )
        return
    if pool.layout != "page_first_direct":
        raise ValueError(f"Unsupported DSV4 direct layout: {pool.layout}")
    if not is_draft and hasattr(ops, "transfer_kv_all_layer_direct_pf_lf_v1"):
        if layer_id == 0:
            ops.transfer_kv_all_layer_direct_pf_lf_v1(
                src_ptrs=[pool.kv_buffer],
                dst_ptrs=list(device_buffers),
                src_indices=src_rows,
                dst_indices=dst_rows,
                page_size=1,
            )
        return
    ops.transfer_kv_per_layer_direct_pf_lf(
        src_ptrs=[pool.kv_buffer],
        dst_ptrs=[device_buffers[layer_id]],
        src_indices=src_rows,
        dst_indices=dst_rows,
        layer_id=layer_id,
        page_size=1,
    )

def _transfer_per_layer(
    pool, host_indices, device_indices, layer_id, io_backend: str
) -> None:
    _require_matching_size(pool, host_indices, device_indices)
    if host_indices is None or host_indices.numel() == 0:
        return
    _require_supported_layout(pool, io_backend)
    device_buffers = (
        pool.device_buffers
        if hasattr(pool, "device_buffers")
        else pool.device_page_views
    )
    if not _is_full_page_transfer(pool, host_indices, device_indices):
        if not _supports_token_granular(pool):
            raise ValueError(
                f"{pool.pool_name} DeepSeek V4 HiCache only supports full-page "
                f"transfer: host_numel={host_indices.numel()}, "
                f"device_numel={device_indices.numel()}, "
                f"slot_page_size={_pool_page_size(pool)}"
            )
        # Short-sequence HiSparse preload is token-granular.
        _copy_token_granular(
            pool,
            pool.data_refs[layer_id : layer_id + 1],
            device_buffers[layer_id : layer_id + 1],
            host_indices,
            device_indices,
        )
        return
    if _same_device(pool.data_refs[layer_id], device_buffers[layer_id]):
        _copy_token_granular(
            pool,
            pool.data_refs[layer_id : layer_id + 1],
            device_buffers[layer_id : layer_id + 1],
            host_indices,
            device_indices,
        )
        return
    page_size = _pool_page_size(pool)
    transfer_kv_per_layer_mla(
        src=pool.data_refs[layer_id],
        dst=device_buffers[layer_id],
        src_indices=_page_rows(host_indices, page_size),
        dst_indices=_page_rows(device_indices, page_size),
        item_size=_pool_item_bytes(pool),
    )


@plugin_hook(
    "sglang.srt.mem_cache.memory_pool_host.DeepSeekV4PagedHostPool."
    "backup_from_device_all_layer",
    type=HookType.AROUND,
)
def dsv4_paged_backup_kunlun(
    original_fn, self, device_pool, host_indices, device_indices, io_backend
):
    """Back up all layers of the DSV4 paged host pool.

    Only the leader rank writes host when shared host KV is on. The
    kernel/layer_first pair uses the Kunlun kernel; `direct`/`page_first_direct`
    is left to upstream, which calls the vendor direct transfer itself.
    """
    if shared_host_kv.skip_write():
        return None
    if io_backend == "direct":
        # Upstream's direct branch calls `sgl_kernel.kvcacheio`, which is a
        # NotImplementedError stub on Kunlun; the same transfer exists as an
        # XSpeedGate op, so issue it here instead.
        _transfer_all_layer_direct(self, host_indices, device_indices)
        return None
    _transfer_all_layer(self, host_indices, device_indices, io_backend)


@plugin_hook(
    "sglang.srt.mem_cache.memory_pool_host.DeepSeekV4PagedHostPool."
    "load_to_device_per_layer",
    type=HookType.AROUND,
)
def dsv4_paged_load_kunlun(
    original_fn,
    self,
    device_pool,
    host_indices,
    device_indices,
    layer_id,
    io_backend,
    *,
    is_draft: bool = False,
):
    """Load one layer of the DSV4 paged host pool with the Kunlun kernel.

    ``is_draft`` selects the draft worker's device pool upstream; the Kunlun
    transfer reads the pool off ``self``, so it is accepted (no caller passes it
    today, but omitting the name makes any future one a TypeError) and ignored.
    """
    if io_backend == "direct":
        _transfer_per_layer_direct(
            self, host_indices, device_indices, layer_id, is_draft=is_draft
        )
        return None
    _transfer_per_layer(self, host_indices, device_indices, layer_id, io_backend)


@plugin_hook(
    "sglang.srt.mem_cache.memory_pool_host.DeepSeekV4StateHostPool."
    "backup_from_device_all_layer",
    type=HookType.AROUND,
)
def dsv4_state_backup_kunlun(
    original_fn, self, device_pool, host_indices, device_indices, io_backend
):
    """Back up all layers of the DSV4 state host pool on Kunlun."""
    if shared_host_kv.skip_write():
        return None
    if io_backend == "direct":
        _transfer_all_layer_direct(self, host_indices, device_indices)
        return None
    _transfer_all_layer(self, host_indices, device_indices, io_backend)


@plugin_hook(
    "sglang.srt.mem_cache.memory_pool_host.DeepSeekV4StateHostPool."
    "load_to_device_per_layer",
    type=HookType.AROUND,
)
def dsv4_state_load_kunlun(
    original_fn,
    self,
    device_pool,
    host_indices,
    device_indices,
    layer_id,
    io_backend,
    *,
    is_draft: bool = False,
):
    """Load DSV4 state host pool layers on Kunlun."""
    if io_backend == "direct":
        _transfer_per_layer_direct(
            self, host_indices, device_indices, layer_id, is_draft=is_draft
        )
        return None
    _transfer_per_layer(self, host_indices, device_indices, layer_id, io_backend)
