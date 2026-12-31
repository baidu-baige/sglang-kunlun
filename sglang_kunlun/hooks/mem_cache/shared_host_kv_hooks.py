"""Hook registration for shared host KV storage (DeepSeek V4 + GLM-5.x/DSA).

Adapted for SGLang 0.5.23:
  * Configures shared host KV ahead of ``auto_size_hicache`` and
    ``UnifiedRadixCache.__init__`` (retiring the deleted 0.5.19
    ``HiRadixCache``, ``build_anchor_sidecar_stack``, and
    ``HybridCacheController.start_writing`` hooks).
  * Scales ``host_memory_budget_bytes(requested_bytes=0, *, auto_size=False)``
    only outside ``host_memory_budget_scope`` (``_host_memory_budget.get() is
    None``), avoiding ``group_size ** 2`` double scaling.
  * Deduplicates L3 storage writers without mutating 0.5.23's read-only
    ``HiCacheController.backup_skip`` / ``HiCacheStorageConfig.is_storage_writer``
    properties: wraps the ``is_storage_writer`` property getter to honor a
    per-instance override applied right after ``_generate_storage_config``
    (before backend construction) and re-verified after
    ``attach_storage_backend``.
  * Adapts ``UnifiedRadixCache.check_prefetch_progress(request)`` to 0.5.23's
    ``CacheRequestHandle`` parameter for shared prefetch verification.
  * Installs startup and runtime attach fail-fast guardrails rejecting
    ``--enable-dsa-cache-layer-split`` together with an L3 storage backend
    (upstream 0.5.23 ``MooncakeStore`` leaves ``mla_suffix=""`` when
    ``dcp_size == 1``, which would silently overwrite CP layer shards).
"""

from __future__ import annotations

import logging

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

from . import shared_host_kv

logger = logging.getLogger(__name__)


def _parallel():
    from sglang.srt.runtime_context import get_parallel

    return get_parallel()


def _memory():
    try:
        from sglang.srt.runtime_context import get_memory

        return get_memory()
    except Exception:
        return None


def _cfg_view(server_args):
    if getattr(server_args, "_resolved_overrides", None) is not None:
        try:
            from sglang.srt.arg_groups.overrides import resolving_view

            return resolving_view(server_args)
        except Exception:
            pass
    return server_args


def _is_shareable_kvcache(kvcache) -> bool:
    """Whether a KV pool's host content is replicated across the sharing group.

    Only replicated pools qualify: the DSV4 compressed KV, and the MLA latent +
    DSA indexer (num_head=1). MHA shards by head, and HiSparse decode pools
    manage their own host-radix arena and IBGDA MR lifecycle.
    """
    if kvcache is None:
        return False
    cls_name = type(kvcache).__name__
    if "HiSparse" in cls_name:
        return False
    if "DeepSeekV4" in cls_name:
        return True
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

    return isinstance(kvcache, MLATokenToKVPool)


def _select_sharing_group_with_name(params):
    """Pick the widest replicated-content group and return ``(group, name)``."""
    candidates = (
        ("attn_cp_cache_group", getattr(params, "attn_cp_cache_group", None)),
        ("attn_tp_cache_group", getattr(params, "attn_tp_cache_group", None)),
        ("tp_cache_group", getattr(params, "tp_cache_group", None)),
    )
    best, best_name, best_size = None, "tp_cache_group", 0
    for name, group in candidates:
        if group is None:
            continue
        size = torch.distributed.get_world_size(group=group)
        if size > best_size:
            best, best_name, best_size = group, name, size
    if best is not None:
        return best, best_name
    return getattr(params, "tp_cache_group", None), "tp_cache_group"


def _select_sharing_group(params):
    """Pick the widest replicated-content group to share one host buffer over.

    ``params.tp_cache_group`` collapses under DSA CP with DP attention
    (``tp / (dp * attn_cp) == 1``), so ``attn_cp_cache_group`` and
    ``attn_tp_cache_group`` are considered alongside it. Cross-node groups are
    automatically split into node-local subgroups inside ``configure()``.
    """
    group, _ = _select_sharing_group_with_name(params)
    return group


def _configure(params, kvcache, *, strict: bool = True) -> None:
    if not shared_host_kv.is_enabled() or shared_host_kv.is_configured():
        return
    parallel = _parallel()
    memory = _memory()
    reason = shared_host_kv._skip_reason(parallel, memory, kvcache)
    if reason is not None:
        shared_host_kv.disable(reason)
        return
    if not _is_shareable_kvcache(kvcache):
        msg = (
            "HICACHE_SHARED_HOST_KV only supports models whose host KV is "
            "replicated across the sharing group (DeepSeek V4 / MLA-DSA such "
            f"as GLM-5), got kvcache={type(kvcache).__name__}"
        )
        shared_host_kv.disable(msg)
        if strict:
            raise RuntimeError(msg)
        return
    group, group_source = _select_sharing_group_with_name(params)
    rank = torch.distributed.get_rank(group=group) if group is not None else 0
    shared_host_kv.configure(
        rank,
        group,
        group_source=group_source,
        parallel_summary=shared_host_kv._format_parallel_summary(parallel),
    )


# ---------------------------------------------------------------------------
# Fail-fast guardrail: layer-split + L3 storage is unsafe on upstream 0.5.23
# ---------------------------------------------------------------------------


@plugin_hook(
    "sglang.srt.arg_groups.hicache_hook.handle_hicache",
    type=HookType.AROUND,
)
def guard_layer_split_with_l3_storage(original_fn, server_args):
    """Reject ``--enable-dsa-cache-layer-split`` combined with L3 storage.

    Upstream 0.5.23 ``MooncakeStore`` sets ``mla_suffix=""`` whenever
    ``dcp_size == 1``, ignoring ``enable_dsa_cache_layer_split``. Every CP rank
    would read and write disjoint layer subsets under the exact same L3 key,
    silently corrupting cached KV.
    """
    cfg = _cfg_view(server_args)
    if (
        getattr(cfg, "enable_dsa_cache_layer_split", False)
        and getattr(cfg, "hicache_storage_backend", None) is not None
    ):
        raise ValueError(
            "--enable-dsa-cache-layer-split is incompatible with "
            "--hicache-storage-backend (L3 storage) on SGLang 0.5.23: "
            "upstream MooncakeStore uses an empty mla_suffix when dcp_size=1, "
            "so CP ranks holding disjoint layer subsets would silently "
            "overwrite each other's L3 objects. Disable "
            "--enable-dsa-cache-layer-split when enabling L3 HiCache."
        )
    return original_fn(server_args)


# ---------------------------------------------------------------------------
# Pre-sizing & pool-construction configuration hooks
# ---------------------------------------------------------------------------


@plugin_hook(
    "sglang.srt.mem_cache.hicache_auto_size.auto_size_hicache",
    type=HookType.AROUND,
)
def configure_before_auto_size_hicache(
    original_fn, params, draft_plan, *, enabled
):
    """Configure shared host KV before ``auto_size_hicache`` queries host RAM.

    ``auto_size_hicache`` calls ``host_memory_budget_bytes(auto_size=True)``
    before ``UnifiedRadixCache`` or any host pool is constructed; configuring
    here ensures the budget is scaled by ``group_size()`` on the very first
    query and avoids late lazy-init drift.
    """
    if (
        enabled
        and shared_host_kv.is_enabled()
        and not shared_host_kv.is_configured()
    ):
        allocator = getattr(params, "token_to_kv_pool_allocator", None)
        if allocator is not None:
            kvcache = allocator.get_kvcache()
            _configure(params, kvcache, strict=False)
        else:
            shared_host_kv.ensure_configured()
    return original_fn(params, draft_plan, enabled=enabled)


@plugin_hook(
    "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler."
    "build_deepseek_v4_hicache_stack",
    type=HookType.AROUND,
)
def configure_dsv4_hicache(original_fn, *args, **kwargs):
    """Configure shared DSV4 host KV before the HiCache pool stack is built."""
    from . import kunlun_hicache
    kunlun_hicache.require_supported_config(
        _memory().hicache_mem_layout, _memory().hicache_io_backend
    )
    if shared_host_kv.is_enabled() and not shared_host_kv.is_configured():
        params = kwargs.get("params")
        kvcache = kwargs.get("kvcache")
        if params is None or kvcache is None:
            raise RuntimeError(
                "Unable to configure shared DSV4 host KV: missing params or kvcache"
            )
        _configure(params, kvcache)
    return original_fn(*args, **kwargs)


@plugin_hook(
    "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.__init__",
    type=HookType.AROUND,
)
def configure_unified_radix_shared_host_kv(original_fn, self, *args, **kwargs):
    """Configure shared host KV before ``UnifiedRadixCache`` builds host pools."""
    params = kwargs.get("params", args[0] if args else None)
    if shared_host_kv.is_enabled() and not shared_host_kv.is_configured():
        if params is None:
            shared_host_kv.ensure_configured()
        else:
            allocator = getattr(params, "token_to_kv_pool_allocator", None)
            if allocator is not None:
                kvcache = allocator.get_kvcache()
                _configure(params, kvcache, strict=False)
            else:
                shared_host_kv.ensure_configured()
    return original_fn(self, *args, **kwargs)


@plugin_hook(
    "sglang.srt.mem_cache.pool_host.common.alloc_with_host_register",
    type=HookType.AROUND,
)
def alloc_with_shared_host_kv(
    original_fn,
    dims,
    dtype,
    device,
    pin_memory,
    allocator,
    registration_granularity_bytes=None,
):
    """Allocate from the shared region when active, else use the registered path."""
    shared = shared_host_kv.maybe_shared_alloc(dims, dtype, device)
    if shared is not None:
        return shared
    return original_fn(
        dims,
        dtype=dtype,
        device=device,
        pin_memory=pin_memory,
        allocator=allocator,
        registration_granularity_bytes=registration_granularity_bytes,
    )


@plugin_hook(
    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store."
    "MooncakeBaseStore.register_buffer",
    type=HookType.AROUND,
)
def register_shared_buffer_span(original_fn, self, tensor):
    """Register the padded 2 MiB span of a shared host buffer, not its exact size.

    SPDK's ``spdk_mem_register`` requires a 2 MiB-aligned range whose length is
    a multiple of 2 MiB. Shared allocations already pad the mmap to a 2 MiB
    multiple, so registering the full span is legal without moving data, and
    each span is registered at most once per store.
    """
    padded = shared_host_kv.registration_tensor(tensor)
    if padded is None:
        return original_fn(self, tensor)
    registered = getattr(self, "_shared_host_kv_spans", None)
    if registered is None:
        registered = set()
        self._shared_host_kv_spans = registered
    if padded.data_ptr() in registered:
        return None
    result = original_fn(self, padded)
    registered.add(padded.data_ptr())
    return result


_budget_logged = False


@plugin_hook(
    "sglang.srt.mem_cache.pool_host.base.host_memory_budget_plain_hugetlb",
    type=HookType.AROUND,
)
def host_memory_budget_shared(original_fn, *args, **kwargs):
    """Scale per-rank host RAM budget by group_size() on SGLang 1.0."""
    global _budget_logged
    plain, hugetlb = original_fn(*args, **kwargs)
    group = shared_host_kv.group_size()
    if group <= 1:
        return plain, hugetlb
    if not _budget_logged:
        _budget_logged = True
        logger.info(
            "Shared host KV: per-rank host budget %.1f GiB plain / %.1f GiB "
            "hugetlb scaled x%d",
            plain / 1024**3,
            hugetlb / 1024**3,
            group,
        )
    return plain * group, hugetlb * group


@plugin_hook(
    "sglang.srt.managers.cache_controller.HiCacheController.start_writing",
    type=HookType.AROUND,
)
def verify_shared_indices(original_fn, self, *args, **kwargs):
    """Verify queued host indices agree across replicated ranks before writing.

    0.5.23 keeps ``start_writing`` only on ``HiCacheController``;
    ``HybridCacheController`` inherits it, so the base class is the hook point.
    """
    if shared_host_kv.active() and shared_host_kv.VERIFY:
        for operation in self.write_queue:
            shared_host_kv.verify_indices(operation.host_indices)
    return original_fn(self, *args, **kwargs)


@plugin_hook(
    "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache."
    "check_prefetch_progress",
    type=HookType.BEFORE,
)
def accumulate_shared_prefetch_indices(self, request, *args, **kwargs):
    """Fold this prefetch's landing pages into the agreement digest.

    0.5.23 changed ``check_prefetch_progress`` from ``req_id: str`` to
    ``request: CacheRequestHandle`` (which is also the key of
    ``self.ongoing_prefetch``). In buffer-only mode ``info.host_indices`` may
    be populated on ``info.operation.host_indices``, so both are checked.
    """
    if shared_host_kv.active() and shared_host_kv.VERIFY:
        ongoing = getattr(self, "ongoing_prefetch", None) or {}
        info = ongoing.get(request)
        if info is None and hasattr(request, "rid"):
            info = ongoing.get(request.rid)
        if info is not None:
            host_indices = getattr(info, "host_indices", None)
            if host_indices is None:
                op = getattr(info, "operation", None)
                host_indices = (
                    getattr(op, "host_indices", None) if op is not None else None
                )
            shared_host_kv.verify_accumulate(host_indices)
    return None


@plugin_hook(
    "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache."
    "check_hicache_events",
    type=HookType.AFTER,
)
def flush_shared_prefetch_verification(result, self, *args, **kwargs):
    """Compare the accumulated prefetch digests once per scheduling pass."""
    shared_host_kv.verify_flush()
    return result


@plugin_hook(
    "sglang.srt.mem_cache.pool_host.group.HostPoolGroup.destroy",
    type=HookType.AROUND,
)
def shutdown_shared_host_kv(original_fn, self, *args, **kwargs):
    """Release shared host KV mappings when the host pool group is destroyed."""
    try:
        return original_fn(self, *args, **kwargs)
    finally:
        shared_host_kv.shutdown()


# ---------------------------------------------------------------------------
# L3 storage ownership under shared host KV / prefill CP
# ---------------------------------------------------------------------------


def _content_is_rank_partitioned(controller) -> bool:
    """True when each rank holds a different KV subset and must do its own L3 I/O."""
    parallel = _parallel()
    if (
        getattr(parallel, "dcp_enabled", False)
        or getattr(parallel, "attn_dcp_size", 1) > 1
        or getattr(parallel, "dcp_size", 1) > 1
    ):
        return True
    device_pool = getattr(controller, "mem_pool_device", None)
    return bool(getattr(device_pool, "layer_shard_enabled", False))


def _l3_backup_owner(controller):
    """``True`` for the rank that writes L3, ``False`` for followers, ``None`` for upstream.

    Upstream gates MLA L3 backup via ``HiCacheStorageConfig.is_storage_writer``
    (``tp_rank == dcp_rank``). Under DP attention with prefill CP,
    ``attn_tp_size`` collapses to 1 so every CP rank has ``tp_rank == 0`` and
    writes duplicate L3 objects. Under shared host KV, ``is_global_leader()``
    selects exactly one writer per replicated group (even across nodes); under
    unshared prefill CP, ``attn_cp_rank == 0`` owns the write.
    """
    if _content_is_rank_partitioned(controller):
        return None
    if shared_host_kv.active():
        return shared_host_kv.is_global_leader()
    parallel = _parallel()
    if getattr(parallel, "attn_cp_size", 1) > 1:
        return getattr(parallel, "attn_cp_rank", 0) == 0
    return None


def _wrap_is_storage_writer_property(config_cls) -> bool:
    """Wrap ``is_storage_writer`` read-only property to honor per-instance overrides.

    SGLang 0.5.23 made both ``HiCacheStorageConfig.is_storage_writer`` and
    ``HiCacheController.backup_skip`` read-only ``@property`` descriptors (with
    ``backup_skip`` delegating to ``not self.storage_config.is_storage_writer``).
    ``HookRegistry`` does not unwrap ``property`` descriptors, so wrapping the
    property getter directly on the defining class preserves descriptor
    semantics and keeps ``HiCacheFile``, ``HiCacheController.backup_skip``, and
    ``HybridCacheController.should_backup`` consistent without ever assigning to
    the read-only ``backup_skip`` property.
    """
    for cls in config_cls.__mro__:
        if "is_storage_writer" not in cls.__dict__:
            continue
        prop = cls.__dict__["is_storage_writer"]
        if not isinstance(prop, property):
            return False
        if getattr(prop.fget, "_kunlun_storage_writer_wrapped", False):
            return True
        orig_fget = prop.fget

        def _is_storage_writer(self) -> bool:
            override = getattr(self, "_kunlun_storage_writer_override", None)
            if override is not None:
                return bool(override)
            return bool(orig_fget(self))

        _is_storage_writer._kunlun_storage_writer_wrapped = True
        setattr(
            cls,
            "is_storage_writer",
            property(_is_storage_writer, prop.fset, prop.fdel, prop.__doc__),
        )
        return True
    return False


def _apply_l3_backup_owner(controller, storage_config=None) -> None:
    """Apply L3 writer deduplication on ``storage_config.is_storage_writer``."""
    config = (
        storage_config
        if storage_config is not None
        else getattr(controller, "storage_config", None)
    )
    if config is None:
        return
    owner = _l3_backup_owner(controller)
    if owner is None:
        if hasattr(config, "_kunlun_storage_writer_override"):
            config._kunlun_storage_writer_override = None
        return
    is_writer = (not bool(config.is_mla_model)) or bool(owner)
    if _wrap_is_storage_writer_property(type(config)):
        config._kunlun_storage_writer_override = is_writer
    else:
        config.is_storage_writer = is_writer


@plugin_hook(
    "sglang.srt.managers.cache_controller.HiCacheController."
    "_generate_storage_config",
    type=HookType.AFTER,
)
def l3_backup_owner_after_generate_config(result, self, *args, **kwargs):
    """Apply L3 writer ownership before storage backend construction reads it."""
    _apply_l3_backup_owner(self, storage_config=result)
    return result


@plugin_hook(
    "sglang.srt.managers.cache_controller.HiCacheController."
    "attach_storage_backend",
    type=HookType.BEFORE,
)
def guard_layer_split_on_attach(self, storage_backend=None, *args, **kwargs):
    """Fail fast on runtime L3 attach when DSA cache layer split is enabled."""
    if storage_backend is None:
        return None
    device_pool = getattr(self, "mem_pool_device", None)
    layer_split = bool(getattr(device_pool, "layer_shard_enabled", False))
    if not layer_split:
        try:
            layer_split = bool(
                getattr(_parallel(), "enable_dsa_cache_layer_split", False)
            )
        except Exception:
            layer_split = False
    if layer_split:
        raise ValueError(
            "--enable-dsa-cache-layer-split is incompatible with L3 storage "
            f"(storage_backend={storage_backend!r}) on SGLang 0.5.23: upstream "
            "MooncakeStore uses an empty mla_suffix when dcp_size=1, so CP "
            "ranks holding disjoint layer subsets would silently overwrite "
            "each other's L3 objects."
        )
    return None


@plugin_hook(
    "sglang.srt.managers.cache_controller.HiCacheController."
    "attach_storage_backend",
    type=HookType.AFTER,
)
def l3_backup_owner_after_attach(result, self, *args, **kwargs):
    """Re-verify L3 writer ownership after attach and log roles on local leader."""
    _apply_l3_backup_owner(self)
    if shared_host_kv.active() and shared_host_kv.is_leader():
        logger.info(
            "HiCache L3 ownership resolved on local shm leader: "
            "l3_backup=%s (global_leader_rank=%d), l3_prefetch=%s "
            "(local_leader_rank=%d), node_split=%s",
            "skipped" if getattr(self, "backup_skip", False) else "owner",
            shared_host_kv.global_leader_global_rank(),
            "skipped" if _skip_shared_prefetch_io(self) else "owner",
            shared_host_kv.local_leader_global_rank(),
            shared_host_kv.is_node_split(),
        )
    return result


def _skip_shared_prefetch_io(controller) -> bool:
    """True when another rank will fill the shared host buffer for this prefetch."""
    if not shared_host_kv.active():
        # Without sharing every rank owns its host pool and must fetch.
        return False
    if _content_is_rank_partitioned(controller):
        return False
    return not shared_host_kv.is_leader()


@plugin_hook(
    "sglang.srt.managers.cache_controller.HiCacheController."
    "_page_transfer_kv_batch",
    type=HookType.AROUND,
)
def prefetch_io_only_on_shared_leader(
    original_fn,
    self,
    operation,
    batch_hashes,
    batch_host_indices,
    extra_info,
    kv_derived_transfers,
):
    """Skip L3 reads on non-leaders; they read the shared host buffer instead.

    ``_storage_hit_query`` still runs on every rank (a metadata-only
    ``batch_exists``, and the hit count is MIN-reduced), so the control plane
    stays in agreement. Only the data fetch is gated. Reporting the full batch
    on followers keeps the per-batch ``PrefetchAck`` sequence aligned with the
    leader; if the leader's fetch fails, its lower count wins the MIN.
    """
    if _skip_shared_prefetch_io(self):
        return len(batch_hashes)
    return original_fn(
        self,
        operation,
        batch_hashes,
        batch_host_indices,
        extra_info,
        kv_derived_transfers,
    )
