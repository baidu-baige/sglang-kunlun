# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Hooks for ``sglang.srt.mem_cache.kv_cache_configurator``.

For out-of-tree platforms the allocator factory returns the plain paged
allocator (``KunlunPagedTokenToKVPoolAllocator``) even for hybrid-SWA models.
DeepSeek-V4 is hybrid-SWA and mainline wraps its dedicated c4/c128 pool with a
``SWATokenToKVPoolAllocator``, which registers ``full_to_swa_index_mapping`` on
the pool; without it the dsv4 attention backend has no mapping and the draft
(MTP) worker's ``isinstance(..., SWATokenToKVPoolAllocator)`` check fails.
"""

from __future__ import annotations

from sglang.srt.plugins.hook_registry import HookType, plugin_hook


@plugin_hook(
    "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._build_token_to_kv_pool_allocator",
    type=HookType.AROUND,
)
def build_token_to_kv_pool_allocator_kunlun(
    original_fn,
    self,
    *,
    sizes,
    token_to_kv_pool,
    is_dsv4_model,
    req_to_token_pool,
    token_to_kv_pool_allocator,
):
    """Give hybrid-SWA DeepSeek-V4 the SWA allocator on the Kunlun platform."""
    from sglang.srt.mem_cache.allocator import swa as swa_module
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator

    from sglang_kunlun.hooks.mem_cache.kunlun_allocator import (
        KunlunPagedTokenToKVPoolAllocator,
    )

    # SWATokenToKVPoolAllocator builds its per-window allocators from the
    # module-level paged allocator class; on Kunlun those need the XPU alloc
    # kernels instead of the upstream triton ones.
    swa_module.PagedTokenToKVPoolAllocator = KunlunPagedTokenToKVPoolAllocator

    build_swa = (
        is_dsv4_model
        and getattr(self, "is_hybrid_swa", False)
        and token_to_kv_pool_allocator is None
        and not self.is_draft_worker
        and sizes.full_max_total_num_tokens
    )
    if build_swa:
        # SWATokenToKVPoolAllocator.__init__ registers full_to_swa_index_mapping
        # on the pool.
        return SWATokenToKVPoolAllocator(
            sizes.full_max_total_num_tokens,
            sizes.swa_max_total_num_tokens,
            page_size=self.server_args.page_size,
            dtype=self.kv_cache_dtype,
            device=self.device,
            kvcache=token_to_kv_pool,
            need_sort=self.server_args.disaggregation_mode in ("decode", "prefill"),
        )

    return original_fn(
        self,
        sizes=sizes,
        token_to_kv_pool=token_to_kv_pool,
        is_dsv4_model=is_dsv4_model,
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool_allocator=token_to_kv_pool_allocator,
    )
