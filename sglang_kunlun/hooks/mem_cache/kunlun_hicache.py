"""Kunlun DeepSeek V4 HiCache transfer hooks.

The XSpeedGate runtime exposes the layer-first MLA operators and the
page-first-direct family (``*_direct_lf_pf`` / ``*_direct_pf_lf``), so the hooks
accept ``layer_first`` + ``kernel`` and ``page_first_direct`` + ``direct``.
Upstream's ``resolve_layout_io_compatibility`` rewrites a ``page_first_direct`` +
kernel pairing to ``direct``, so the direct family is what a page-first config
actually exercises.

Two cases cannot go through those operators: the token-granular DSv4 C4 transfers
(HiSparse staging, its per-``compress_ratio`` eager backup and the short-sequence
preload) and the CUDA token-granular ``transfer_cache_dsv4_mla`` fallback.
Those go through the torch-native page-padded item mover in
``sglang_kunlun.kernels.sgl_kernel_kunlun.dsv4_hisparse`` instead of the
unavailable JIT kernel.  The pool-shape adaptation and hook wiring stay here.
"""

from __future__ import annotations

import logging
import os

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)
from sglang_kunlun.kernels.sgl_kernel_kunlun.dsv4_hicache import (
    transfer_kv_all_layer_direct_lf_pf,
    transfer_kv_all_layer_direct_pf_lf,
    transfer_kv_all_layer_mla,
    transfer_kv_chunk_layer_direct_pf_lf,
    transfer_kv_per_layer_direct_pf_lf,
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


def _h2d_chunk_size():
    """Optional H2D chunk size; ``None`` selects the all-layer operator.

    By default H2D moves every layer in one ``transfer_kv_all_layer_direct_pf_lf``
    call.  Setting ``PAGE_FIRST_DIRECT_H2D_LAYER_CHUNK_SIZE`` to a positive value
    switches to ``transfer_kv_chunk_layer_direct_pf_lf`` with that many layers
    per call, which coalesces less but lets the load overlap with compute.
    Setting it to 0 keeps the all-layer operator.
    """
    raw = os.environ.get("PAGE_FIRST_DIRECT_H2D_LAYER_CHUNK_SIZE")
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "Ignoring invalid PAGE_FIRST_DIRECT_H2D_LAYER_CHUNK_SIZE=%r; "
            "using the all-layer H2D operator",
            raw,
        )
        return None
    return value if value > 0 else None


_H2D_LAYER_CHUNK = _h2d_chunk_size()

# Sentinel returned by ``_dsv4_h2d_plan`` for "move every layer in one call".
_H2D_ALL_LAYERS = object()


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


def _pool_device_buffers(pool):
    """Per-layer device tensors backing a DSV4 host pool.

    The paged pool stores them as ``device_buffers``; the state pool keeps
    ``device_page_views`` instead.
    """
    if hasattr(pool, "device_buffers"):
        return pool.device_buffers
    return pool.device_page_views


def _as_host_dtype(tensor, host):
    """Reinterpret a device buffer in the host buffer's dtype (metadata only).

    DSV4 host pools are byte-typed (``torch.uint8``) while the Kunlun device
    pools keep bf16/fp16 or int8 buffers.  The direct operators compare the
    two sides, so re-view the device tensor as the host dtype; ``view`` only
    touches metadata and preserves the byte layout.
    """
    if tensor.dtype == host.dtype:
        return tensor
    return tensor.view(host.dtype)


_SUPPORTED_LAYOUT_IO = (
    ("kernel", "layer_first"),
    # The 1.0 branch also serves layer_first over the direct backend through
    # XSpeedGate's ``transfer_kv_direct``; keep it next to the page-first family.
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
    device_buffers = _pool_device_buffers(pool)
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
            pool, device_buffers, pool.data_refs, device_indices, host_indices
        )
        return
    # data_refs only exists for layer_first; the page-first-direct pool writes
    # through the single kv_buffer instead.
    if pool.layout == "layer_first" and _same_device(
        pool.data_refs[0], device_buffers[0]
    ):
        _copy_token_granular(
            pool, device_buffers, pool.data_refs, device_indices, host_indices
        )
        return
    page_size = _pool_page_size(pool)
    host_rows = _page_rows(host_indices, page_size)
    device_rows = _page_rows(device_indices, page_size)
    if io_backend == "direct":
        if pool.layout == "layer_first":
            # 1.0 branch: layer_first over the direct backend has no page-first
            # host buffer, so XSpeedGate moves the per-layer tensors directly.
            torch.ops.xspeedgate_ops.transfer_kv_direct(
                src_layers=device_buffers,
                dst_layers=pool.data_refs,
                src_indices=device_rows,
                dst_indices=host_rows,
                page_size=1,
            )
            return
        host = pool.kv_buffer
        transfer_kv_all_layer_direct_lf_pf(
            src_ptrs=[_as_host_dtype(buffer, host) for buffer in device_buffers],
            dst_ptrs=[host],
            src_indices=device_rows,
            dst_indices=host_rows,
            page_size=1,
        )
        return
    transfer_kv_all_layer_mla(
        src_layers=pool.device_ptrs,
        dst_layers=pool.data_ptrs,
        src_indices=device_rows,
        dst_indices=host_rows,
        item_size=_pool_item_bytes(pool),
        num_layers=pool.layer_num,
    )


def _transfer_per_layer(
    pool, host_indices, device_indices, layer_id, io_backend: str
) -> None:
    _require_matching_size(pool, host_indices, device_indices)
    if host_indices is None or host_indices.numel() == 0:
        return
    _require_supported_layout(pool, io_backend)
    device_buffers = _pool_device_buffers(pool)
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
    # data_refs only exists for layer_first; the page-first-direct pool reads
    # through the single kv_buffer instead.
    if pool.layout == "layer_first" and _same_device(
        pool.data_refs[layer_id], device_buffers[layer_id]
    ):
        _copy_token_granular(
            pool,
            pool.data_refs[layer_id : layer_id + 1],
            device_buffers[layer_id : layer_id + 1],
            host_indices,
            device_indices,
        )
        return
    page_size = _pool_page_size(pool)
    host_rows = _page_rows(host_indices, page_size)
    device_rows = _page_rows(device_indices, page_size)
    if io_backend == "direct":
        if pool.layout == "layer_first":
            torch.ops.xspeedgate_ops.transfer_kv_direct(
                src_layers=[pool.data_refs[layer_id]],
                dst_layers=[device_buffers[layer_id]],
                src_indices=host_rows,
                dst_indices=device_rows,
                page_size=1,
            )
            return
        host = pool.kv_buffer
        transfer_kv_per_layer_direct_pf_lf(
            src_ptrs=[host],
            dst_ptrs=[_as_host_dtype(device_buffers[layer_id], host)],
            src_indices=host_rows,
            dst_indices=device_rows,
            layer_id=layer_id,
            page_size=1,
        )
        return
    transfer_kv_per_layer_mla(
        src=pool.data_refs[layer_id],
        dst=device_buffers[layer_id],
        src_indices=host_rows,
        dst_indices=device_rows,
        item_size=_pool_item_bytes(pool),
    )


# Pools already reported by ``_log_h2d_coalescing``; logs once per pool so a
# steady-state server does not print one line per cache load.
_H2D_LOGGED_POOLS: set[int] = set()


def _log_h2d_coalescing(pool, layer_id: int, moved: int) -> None:
    """Announce the first coalesced H2D of a pool.

    The skip path is silent by design: every layer covered by an earlier
    transfer returns without touching device memory, so a layer mapping that
    never reaches the coalescing anchor (pool-local layer 0, or a chunk
    boundary) would leave those layers unloaded and still report success.
    One log line per pool makes that visible; it is also the marker to grep
    for when validating a new model's layer mapping.
    """
    key = id(pool)
    if key in _H2D_LOGGED_POOLS:
        return
    _H2D_LOGGED_POOLS.add(key)
    logger.info(
        "H2D coalescing: %s moved %d layers from layer %d (chunk=%s)",
        getattr(pool, "pool_name", "?"),
        moved,
        layer_id,
        _H2D_LAYER_CHUNK,
    )


def _dsv4_h2d_plan(pool, layer_id: int):
    """Layer coalescing plan for DSV4 ``page_first_direct`` + ``direct`` H2D.

    Returns ``None`` when this call should use the per-layer operator, an empty
    list when the layer was already covered by an earlier call, ``_H2D_ALL_LAYERS``
    for the one-shot all-layer operator, or the list of layer ids for a chunk.
    The controller drives H2D one layer at a time, so the call that lands on
    the first layer (all-layer mode) or a chunk boundary (chunk mode) emits the
    transfer and the remaining calls in that span return an empty list.
    """
    total = len(_pool_device_buffers(pool))
    if not 0 <= layer_id < total:
        return None
    if _H2D_LAYER_CHUNK is None:
        return _H2D_ALL_LAYERS if layer_id == 0 else []
    if layer_id % _H2D_LAYER_CHUNK != 0:
        return []
    return list(range(layer_id, min(layer_id + _H2D_LAYER_CHUNK, total)))


def _dsv4_load(
    pool,
    host_indices,
    device_indices,
    layer_id: int,
    io_backend: str,
    *,
    is_draft: bool = False,
) -> None:
    """Load DSV4 host pool layers to device, coalescing across layers.

    Under ``page_first_direct`` + ``direct`` the host buffer interleaves every
    layer in one page, so a per-layer H2D read fetches a strided slice of each
    page.  Emitting one coalesced transfer on the first layer (or a chunk
    boundary) keeps the DMA in large contiguous spans; the remaining per-layer
    calls for the covered span return early.  MTP draft piggyback transfers,
    token-granular HiSparse preloads and the layer_first/kernel mode stay on
    the per-layer path.
    """
    if is_draft or io_backend != "direct" or pool.layout != "page_first_direct":
        _transfer_per_layer(pool, host_indices, device_indices, layer_id, io_backend)
        return
    _require_matching_size(pool, host_indices, device_indices)
    if host_indices is None or host_indices.numel() == 0:
        return
    plan = (
        _dsv4_h2d_plan(pool, layer_id)
        if _is_full_page_transfer(pool, host_indices, device_indices)
        else None
    )
    if plan is None:
        _transfer_per_layer(pool, host_indices, device_indices, layer_id, io_backend)
        return
    if plan is not _H2D_ALL_LAYERS and not plan:
        return
    page_size = _pool_page_size(pool)
    host_rows = _page_rows(host_indices, page_size)
    device_rows = _page_rows(device_indices, page_size)
    host = pool.kv_buffer
    device_buffers = _pool_device_buffers(pool)
    if plan is _H2D_ALL_LAYERS:
        _log_h2d_coalescing(pool, layer_id, len(device_buffers))
        transfer_kv_all_layer_direct_pf_lf(
            src_ptrs=[host],
            dst_ptrs=[_as_host_dtype(buffer, host) for buffer in device_buffers],
            src_indices=host_rows,
            dst_indices=device_rows,
            page_size=1,
        )
        return
    _log_h2d_coalescing(pool, layer_id, len(plan))
    transfer_kv_chunk_layer_direct_pf_lf(
        src_ptrs=[host],
        dst_ptrs=[_as_host_dtype(device_buffers[layer], host) for layer in plan],
        src_indices=host_rows,
        dst_indices=device_rows,
        layer_ids=plan,
        page_size=1,
    )


@plugin_hook(
    "sglang.srt.mem_cache.memory_pool_host.DeepSeekV4PagedHostPool."
    "backup_from_device_all_layer",
    type=HookType.AROUND,
)
def dsv4_paged_backup_kunlun(
    original_fn, self, device_pool, host_indices, device_indices, io_backend
):
    """Back up all layers of the DSV4 paged host pool with the Kunlun kernel.

    共享 host KV 开启时只有 leader rank 写 host（原实现在
    ``shared_host_kv_hooks`` 里以第二个 AROUND 短路表达；两个 hook 同 target
    会触发 "Multiple AROUND hooks" 提示且顺序敏感，这里合并为单一 hook）。
    """
    if shared_host_kv.skip_write():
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
    """Load DSV4 paged host pool layers to device (coalesced for direct).

    ``page_first_direct`` + ``direct`` loads are coalesced across layers inside
    ``_dsv4_load``; every other mode keeps the per-layer transfer.  ``is_draft``
    selects the draft worker's device pool upstream and is forwarded so the
    coalescing plan leaves draft layers on the per-layer operator.
    """
    _dsv4_load(
        self,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        is_draft=is_draft,
    )


@plugin_hook(
    "sglang.srt.mem_cache.memory_pool_host.DeepSeekV4StateHostPool."
    "backup_from_device_all_layer",
    type=HookType.AROUND,
)
def dsv4_state_backup_kunlun(
    original_fn, self, device_pool, host_indices, device_indices, io_backend
):
    """Back up all layers of the DSV4 state host pool with the Kunlun kernel.

    同 paged 版：合并了共享 host KV 的 leader-rank 短路判断。
    """
    if shared_host_kv.skip_write():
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
    """Load DSV4 state host pool layers to device (coalesced for direct).

    See ``dsv4_paged_load_kunlun``.
    """
    _dsv4_load(
        self,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        is_draft=is_draft,
    )
