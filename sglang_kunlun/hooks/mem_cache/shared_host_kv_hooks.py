"""Hook registration for shared DeepSeek V4 host KV storage."""

from __future__ import annotations

import logging

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

from . import shared_host_kv

logger = logging.getLogger(__name__)


def _select_sharing_group(params):
    """Pick the widest replicated-content group to share one host buffer over.

    ``params.tp_cache_group`` collapses under DP-attention + CP topologies
    (with ``--enable-dp-attention`` it shrinks to ``tp/(dp*attn_cp)``), while
    DSV4 latent KV is replicated along both attention dimensions, so the
    larger of the two attention cache groups is the better sharing group.
    Cross-node groups are rejected by ``shared_host_kv.configure()`` itself.
    """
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
    if "DeepSeekV4" not in type(kvcache).__name__:
        raise RuntimeError(
            "HICACHE_SHARED_HOST_KV is only supported for DeepSeek V4"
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
    """Configure shared DSV4 host KV lazily when the radix cache is constructed.

    0.5.22 merged ``HiRadixCache`` into ``UnifiedRadixCache``.  The unified
    cache is the default radix cache and is built even without HiCache, so
    this path stays non-strict: a degenerate sharing group just keeps the
    quiet no-op instead of failing startup (see ``shared_host_kv.configure``).
    """
    params = kwargs.get("params", args[0] if args else None)
    if shared_host_kv.is_enabled() and not shared_host_kv.active():
        if params is None:
            raise RuntimeError(
                "Unable to configure shared DSV4 host KV: missing params"
            )
        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        if "DeepSeekV4" in type(kvcache).__name__:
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
    """共享 host KV 生效时从共享区分配，否则走原注册分配。

    各 host pool 通过 ``ALLOC_MEMORY_FUNCS[device]`` 取值，其默认 factory 是
    ``lambda: alloc_with_host_register``——lambda 在**调用时**做全局名查找，
    而插件 apply 早于任何 host pool 构造（cuda 键的首次取值），所以包装本函数
    即可覆盖全部分配点；不再需要改上游 defaultdict 的 default_factory。
    """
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
    "sglang.srt.mem_cache.pool_host.base.host_memory_budget_bytes",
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

    The one-time log line is the observable proof this hook fired; its absence
    means the budget was never scaled.
    """
    global _budget_logged
    budget = original_fn(*args, **kwargs)
    group = shared_host_kv.group_size()
    if group <= 1:
        return budget
    if not _budget_logged:
        _budget_logged = True
        logger.info(
            "Shared host KV: per-rank host budget %.1f GiB scaled x%d",
            budget / 1024**3,
            group,
        )
    return budget * group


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
