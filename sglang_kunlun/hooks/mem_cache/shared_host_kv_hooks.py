"""Hook registration for shared DeepSeek V4 host KV storage."""

from __future__ import annotations

import logging

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

from . import shared_host_kv

logger = logging.getLogger(__name__)


def _is_shareable_kvcache(kvcache) -> bool:
    """Whether this KV pool's host content is replicated across the TP group.

    Only replicated pools qualify: the DSV4 compressed KV, and the MLA latent +
    DSA indexer (num_head=1). MHA shards by head, so ranks hold different data.
    """
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

    return "DeepSeekV4" in type(kvcache).__name__ or isinstance(
        kvcache, MLATokenToKVPool
    )


def _select_sharing_group(params):
    """Widest replicated-content group; ``tp_cache_group`` collapses under CP."""
    candidates = (
        getattr(params, "attn_cp_cache_group", None),
        getattr(params, "attn_tp_cache_group", None),
        params.tp_cache_group,
    )
    best, best_size = None, 0
    for group in candidates:
        if group is None:
            continue
        size = torch.distributed.get_world_size(group=group)
        if size > best_size:
            best, best_size = group, size
    return best if best is not None else params.tp_cache_group


def _configure_dsv4(params, kvcache, *, strict: bool = False) -> None:
    if not shared_host_kv.is_enabled():
        return
    if not _is_shareable_kvcache(kvcache):
        raise RuntimeError(
            "HICACHE_SHARED_HOST_KV only supports models whose host KV is "
            "replicated across the TP group (DeepSeek V4 / MLA-DSA such as "
            f"GLM5), got kvcache={type(kvcache).__name__}"
        )
    from sglang.srt.runtime_context import get_parallel

    if get_parallel().dcp_enabled:
        raise RuntimeError(
            "HICACHE_SHARED_HOST_KV is incompatible with DCP: each rank keeps "
            "a different slot subset of the host pool"
        )
    group = _select_sharing_group(params)
    rank = torch.distributed.get_rank(group=group) if group is not None else 0
    shared_host_kv.configure(rank, group, strict=strict)


@plugin_hook(
    "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler."
    "build_deepseek_v4_hicache_stack",
    type=HookType.AROUND,
)
def configure_dsv4_hicache(original_fn, *args, **kwargs):
    """Validate the HiCache layout and configure shared host KV before the
    DSV4 HiCache pool stack is built.

    The layout check runs unconditionally so an unsupported
    ``--hicache-mem-layout`` / ``--hicache-io-backend`` combination fails at
    startup instead of at the first transfer.
    """
    params = kwargs.get("params")
    kvcache = kwargs.get("kvcache")
    if params is None or kvcache is None:
        raise RuntimeError(
            "Unable to configure shared DSV4 host KV: missing params or kvcache"
        )
    from sglang.srt.runtime_context import get_memory

    from . import kunlun_hicache

    kunlun_hicache.require_supported_config(
        get_memory().hicache_mem_layout, get_memory().hicache_io_backend
    )
    _configure_dsv4(params, kvcache, strict=True)
    return original_fn(*args, **kwargs)


@plugin_hook(
    "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.__init__",
    type=HookType.AROUND,
)
def configure_dsv4_hiradix(original_fn, self, *args, **kwargs):
    """Configure shared host KV before UnifiedRadixCache attaches host pools.

    The unified cache is the default radix cache and is built even without
    HiCache, so this path stays non-strict: a degenerate sharing group just
    keeps the quiet no-op instead of failing startup (see
    ``shared_host_kv.configure``).
    """
    params = kwargs.get("params", args[0] if args else None)
    if shared_host_kv.is_enabled() and not shared_host_kv.active():
        if params is None:
            raise RuntimeError(
                "Unable to configure shared host KV: missing params"
            )
        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        if _is_shareable_kvcache(kvcache):
            _configure_dsv4(params, kvcache)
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
    """Allocate from shared /dev/shm host KV when enabled, else use host register."""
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


_budget_logged = False


@plugin_hook(
    "sglang.srt.mem_cache.pool_host.base.host_memory_budget_plain_hugetlb",
    type=HookType.AROUND,
)
def host_memory_budget_shared(original_fn, *args, **kwargs):
    """Give a sharing group the host-memory budget of a single rank's worth.

    Upstream divides the free host RAM by ``ranks_per_host()`` because every
    rank allocates its own pool, so N co-located ranks must not each size
    against the whole machine.  Under shared host KV one group of co-located
    ranks allocates exactly one buffer -- the leader creates it and the others
    mmap the same file -- so the number of independent consumers on this host
    is ``ranks_per_host() / group_size()``.  Scaling the per-rank budget back
    up by the group size restores that; without it the host pool is silently
    capped at 1/group_size of what sharing makes affordable.

    On SGLang 1.0 the ``ranks_per_host()`` split lives in
    ``host_memory_budget_plain_hugetlb``, which returns a (plain RAM, hugetlb
    pool) pair, so both halves are scaled.

    The one-time log line is the observable proof this hook fired; its absence
    means the budget was never scaled.
    """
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
    """Verify queued host indices agree across TP ranks before writing.

    0.5.22 keeps ``start_writing`` only on ``HiCacheController``;
    ``HybridCacheController`` inherits it (as ``BaseHiCacheController``), so the
    base class is the hook point.
    """
    if shared_host_kv.active() and shared_host_kv.VERIFY:
        for operation in self.write_queue:
            shared_host_kv.verify_indices(operation.host_indices)
    return original_fn(self, *args, **kwargs)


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
