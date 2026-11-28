"""Kunlun DSA indexer HiCache merged direct/page_first_direct transfer hooks."""

from __future__ import annotations

import logging

from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.utils import log_info_on_rank0

from .kunlun_hicache_mla import _ALL_LAYERS, _chunk_size, _ops

logger = logging.getLogger(__name__)

_announced: set[str] = set()


def _announce(kind: str) -> None:
    if kind in _announced:
        return
    _announced.add(kind)
    log_info_on_rank0(
        logger,
        f"sglang-kunlun: DSA indexer HiCache fast path active ({kind}, direct/page_first_direct)",
    )


def _fast_path(pool, io_backend: str) -> bool:
    return (
        io_backend == "direct"
        and getattr(pool, "layout", None) == "page_first_direct"
        and getattr(pool, "dcp_size", 1) == 1
    )


def _host_buffer_view(pool):
    """View uint8 host indexer buffer as the 1-byte device buffer dtype."""
    host_buffer = pool.index_k_with_scale_buffer
    device_dtype = pool.packed_device_index_buffers[0].dtype
    if host_buffer.dtype != device_dtype:
        host_buffer = host_buffer.view(device_dtype)
    return host_buffer


def _h2d_plan(pool, device_pool, layer_id: int):
    """Select all-layer, chunk, skip ([]), or upstream-filter (None) for layer_id."""
    owned = pool._owned_device_layer_ids(device_pool)
    if layer_id not in owned:
        return None
    position = owned.index(layer_id)
    chunk = _chunk_size()
    if chunk is None:
        return _ALL_LAYERS if position == 0 else []
    if position % chunk != 0:
        return []
    return owned[position : position + chunk]


@plugin_hook(
    "sglang.srt.mem_cache.pool_host.dsa.DSAIndexerPoolHost."
    "backup_from_device_all_layer",
    type=HookType.AROUND,
)
def dsa_indexer_backup_kunlun(
    original_fn, self, device_pool, host_indices, device_indices, io_backend
):
    """Back up DSA indexer host pages with the merged v1 D2H operator."""
    if (
        getattr(self, "_is_dummy", False)
        or not _fast_path(self, io_backend)
        or self._is_device_layer_sharded(device_pool)
    ):
        return original_fn(
            self, device_pool, host_indices, device_indices, io_backend
        )

    from sglang_kunlun.hooks.mem_cache import shared_host_kv

    if shared_host_kv.skip_write():
        return None

    host_pages, device_pages = self._get_indexer_page_indices(
        host_indices, device_indices
    )
    if host_pages.numel() == 0:
        return None

    _announce("backup_v1")
    _ops().transfer_kv_all_layer_direct_lf_pf_v1(
        src_ptrs=self.packed_device_index_buffers,
        dst_ptrs=[_host_buffer_view(self)],
        src_indices=device_pages,
        dst_indices=host_pages,
        page_size=1,
    )
    return None


@plugin_hook(
    "sglang.srt.mem_cache.pool_host.dsa.DSAIndexerPoolHost."
    "load_to_device_per_layer",
    type=HookType.AROUND,
)
def dsa_indexer_load_kunlun(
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
    """Load DSA indexer pages with merged all-layer or chunked H2D operators."""
    if (
        is_draft
        or getattr(self, "_is_dummy", False)
        or not _fast_path(self, io_backend)
        or self._is_device_layer_sharded(device_pool)
    ):
        return original_fn(
            self,
            device_pool,
            host_indices,
            device_indices,
            layer_id,
            io_backend,
            is_draft=is_draft,
        )

    plan = _h2d_plan(self, device_pool, layer_id)
    if plan is None:
        return original_fn(
            self,
            device_pool,
            host_indices,
            device_indices,
            layer_id,
            io_backend,
            is_draft=is_draft,
        )
    if not plan:
        return None

    host_pages, device_pages = self._get_indexer_page_indices(
        host_indices, device_indices
    )
    if host_pages.numel() == 0:
        return None

    host_buffer = _host_buffer_view(self)
    if plan is _ALL_LAYERS:
        _announce("load_all_layers")
        _ops().transfer_kv_all_layer_direct_pf_lf_v1(
            src_ptrs=[host_buffer],
            dst_ptrs=[
                self.packed_device_index_buffers[self._host_layer_index(layer)]
                for layer in self._owned_device_layer_ids(device_pool)
            ],
            src_indices=host_pages,
            dst_indices=device_pages,
            page_size=1,
        )
        return None

    _announce("load_chunk")
    _ops().transfer_kv_chunk_layer_direct_pf_lf(
        src_ptrs=[host_buffer],
        dst_ptrs=[
            self.packed_device_index_buffers[self._host_layer_index(layer)]
            for layer in plan
        ],
        src_indices=host_pages,
        dst_indices=device_pages,
        layer_ids=[self._host_layer_index(layer) for layer in plan],
        page_size=1,
    )
    return None
