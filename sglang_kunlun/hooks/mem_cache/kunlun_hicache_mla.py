"""Kunlun MLA HiCache merged direct/page_first_direct transfer hooks."""

from __future__ import annotations

import logging
import os

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.utils import log_info_on_rank0

logger = logging.getLogger(__name__)

_CHUNK_ENV = "PAGE_FIRST_DIRECT_H2D_LAYER_CHUNK_SIZE"
_ALL_LAYERS = object()
_announced: set[str] = set()


def _announce(kind: str) -> None:
    if kind in _announced:
        return
    _announced.add(kind)
    log_info_on_rank0(
        logger,
        f"sglang-kunlun: MLA HiCache fast path active ({kind}, direct/page_first_direct)",
    )


def _chunk_size():
    """Return optional H2D layer chunk size, or None for one-shot all-layer H2D."""
    raw = os.environ.get(_CHUNK_ENV)
    if raw is None or not raw.strip():
        return None
    try:
        return max(1, int(raw))
    except ValueError:
        logger.warning(
            "Ignoring invalid %s=%r; using the all-layer H2D operator",
            _CHUNK_ENV,
            raw,
        )
        return None


def _ops():
    import xspeedgate_ops  # noqa: F401

    return torch.ops.xspeedgate_ops


def _fast_path_applies(pool, io_backend: str) -> bool:
    """Return True when non-sharded direct + page_first_direct transfer applies."""
    return (
        io_backend == "direct"
        and getattr(pool, "layout", None) == "page_first_direct"
        and not getattr(pool, "_layer_shard_enabled", False)
    )


def _owned_layers(pool) -> list[int]:
    """Return target device layer IDs owned by this rank."""
    return list(pool._target_layer_indices)


def _h2d_plan(pool, layer_id: int):
    """Select all-layer, chunk, skip ([]), or upstream-filter (None) for layer_id."""
    owned = _owned_layers(pool)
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
    "sglang.srt.mem_cache.pool_host.mla.MLATokenToKVPoolHost."
    "backup_from_device_all_layer",
    type=HookType.AROUND,
)
def mla_backup_kunlun(
    original_fn, self, device_pool, host_indices, device_indices, io_backend
):
    """Back up all MLA host layers with the merged D2H v1 operator."""
    if not _fast_path_applies(self, io_backend):
        return original_fn(self, device_pool, host_indices, device_indices, io_backend)

    from sglang_kunlun.hooks.mem_cache import shared_host_kv

    if shared_host_kv.skip_write():
        return None

    from sglang.srt.layers.dcp.layout import maybe_dcp_kernel_indices

    host_indices = maybe_dcp_kernel_indices(host_indices, self.dcp_size, self.dcp_rank)
    device_indices = maybe_dcp_kernel_indices(
        device_indices, self.dcp_size, self.dcp_rank
    )
    if host_indices is None or host_indices.numel() == 0:
        return None

    _announce("backup_v1")
    self._require_packed_device_rows("transfer_kv_all_layer_direct_lf_pf_v1")
    _ops().transfer_kv_all_layer_direct_lf_pf_v1(
        src_ptrs=self.device_kv_buffers,
        dst_ptrs=[self.kv_buffer],
        src_indices=device_indices,
        dst_indices=host_indices,
        page_size=self.page_size,
    )
    return None


@plugin_hook(
    "sglang.srt.mem_cache.pool_host.mla.MLATokenToKVPoolHost."
    "load_to_device_per_layer",
    type=HookType.AROUND,
)
def mla_load_kunlun(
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
    """Load MLA host layers with the merged all-layer or chunked H2D operator."""
    if is_draft or not _fast_path_applies(self, io_backend):
        return original_fn(
            self,
            device_pool,
            host_indices,
            device_indices,
            layer_id,
            io_backend,
            is_draft=is_draft,
        )

    from sglang.srt.layers.dcp.layout import maybe_dcp_kernel_indices

    plan = _h2d_plan(self, layer_id)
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

    host_indices = maybe_dcp_kernel_indices(host_indices, self.dcp_size, self.dcp_rank)
    device_indices = maybe_dcp_kernel_indices(
        device_indices, self.dcp_size, self.dcp_rank
    )
    if host_indices is None or host_indices.numel() == 0:
        return None

    _announce("load_all_layers" if plan is _ALL_LAYERS else "load_chunk")
    self._require_packed_device_rows("transfer_kv_all_layer_direct_pf_lf_v1")
    buffer_index = self._buffer_index_by_layer
    if plan is _ALL_LAYERS:
        owned = _owned_layers(self)
        _ops().transfer_kv_all_layer_direct_pf_lf_v1(
            src_ptrs=[self.kv_buffer],
            dst_ptrs=[self.device_kv_buffers[buffer_index[l]] for l in owned],
            src_indices=host_indices,
            dst_indices=device_indices,
            page_size=self.page_size,
        )
        return None

    host_layer_by_controller = self._host_layer_by_controller
    _ops().transfer_kv_chunk_layer_direct_pf_lf(
        src_ptrs=[self.kv_buffer],
        dst_ptrs=[self.device_kv_buffers[buffer_index[l]] for l in plan],
        src_indices=host_indices,
        dst_indices=device_indices,
        layer_ids=[host_layer_by_controller[l] for l in plan],
        page_size=self.page_size,
    )
    return None
