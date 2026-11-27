"""Hooks for sglang.srt.model_executor.model_runner_kv_cache_mixin."""

from __future__ import annotations

import logging

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)


@plugin_hook(
    "sglang.srt.model_executor.model_runner.ModelRunner._forward_raw",
    type=HookType.AROUND,
)
def _set_dsv4_hisparse_real_rows(original_fn, self, forward_batch, *args, **kwargs):
    """Keep TARGET_VERIFY HiSparse padding separate from live verify rows."""
    coordinator = getattr(self, "hisparse_coordinator", None)
    if (
        coordinator is not None
        and forward_batch.forward_mode.is_target_verify()
    ):
        spec_info = getattr(forward_batch, "spec_info", None)
        rows_per_req = int(getattr(spec_info, "num_tokens_per_req", 1) or 1)
        coordinator.num_real_reqs.fill_(forward_batch.batch_size * rows_per_req)
    return original_fn(self, forward_batch, *args, **kwargs)


@plugin_hook(
    "sglang.srt.model_executor.model_runner.ModelRunner.maybe_init_hisparse_coordinator",
    type=HookType.AROUND,
)
def _skip_hisparse_coordinator_on_draft(original_fn, self):
    """Skip HiSparse coordinator init on DSPARK draft worker without C4 layers."""
    if getattr(self, "is_draft_worker", False):
        from sglang.srt.mem_cache.allocator.hisparse import (
            DeepSeekV4HiSparseTokenToKVPoolAllocator,
        )
        from sglang.srt.utils.common import log_info_on_rank0

        allocator = getattr(self, "token_to_kv_pool_allocator", None)
        if isinstance(allocator, DeepSeekV4HiSparseTokenToKVPoolAllocator) and not hasattr(
            allocator.hisparse_kvcache, "bytes_per_page_padded"
        ):
            log_info_on_rank0(
                logger,
                "sglang-kunlun: draft worker has no C4 layers; skipping HiSparse coordinator.",
            )
            return None
    original_fn(self)
    if not getattr(self, "is_draft_worker", False):
        from sglang_kunlun.hooks.hisparse import move_cold_pool_to_device

        move_cold_pool_to_device(getattr(self, "hisparse_coordinator", None))
    return None


@plugin_hook(
    "sglang.srt.model_executor.model_runner.ModelRunner.configure_kv_cache_dtype",
    type=HookType.AROUND,
)
def _configure_fp16_kv_cache(original_fn, self):
    """Map --kv-cache-dtype fp16 and int8 on ModelRunner."""
    if self.server_args.kv_cache_dtype == "fp16":
        import torch

        self.kv_cache_dtype = torch.float16
        self.kv_cache_dtype_str = "fp16"
        return None
    if self.server_args.kv_cache_dtype == "int8":
        import torch

        self.kv_cache_dtype = torch.int8
        self.kv_cache_dtype_str = "int8"
        return None
    return original_fn(self)


@plugin_hook(
    "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator."
    "_build_token_to_kv_pool_allocator",
    type=HookType.AFTER,
)
def _fix_dsv4_swa_allocator(
    result,
    self,
    *,
    sizes,
    token_to_kv_pool,
    is_compressed_kv_model,
    req_to_token_pool,
    token_to_kv_pool_allocator,
):
    """Restore the hybrid-SWA allocator contract bypassed by the OOT branch."""
    del is_compressed_kv_model
    from sglang.srt.mem_cache.allocator.hisparse import (
        DeepSeekV4HiSparseTokenToKVPoolAllocator,
    )
    from sglang.srt.mem_cache.allocator.swa import (
        PureSWATokenToKVPoolAllocator,
        SWATokenToKVPoolAllocator,
    )
    from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool

    hisparse_wrapped = isinstance(result, DeepSeekV4HiSparseTokenToKVPoolAllocator)
    shared = token_to_kv_pool_allocator is not None
    if (
        not self.is_hybrid_swa
        or not isinstance(token_to_kv_pool, BaseSWAKVPool)
        or isinstance(result, SWATokenToKVPoolAllocator)
        or (hisparse_wrapped and shared)
    ):
        return result

    need_sort = self.server_args.disaggregation_mode in ("decode", "prefill")
    if sizes.full_max_total_num_tokens == 0:
        allocator = PureSWATokenToKVPoolAllocator(
            sizes.swa_max_total_num_tokens,
            page_size=self.page_size,
            dtype=self.kv_cache_dtype,
            device=self.device,
            kvcache=token_to_kv_pool,
            need_sort=need_sort,
        )
    else:
        allocator = SWATokenToKVPoolAllocator(
            sizes.full_max_total_num_tokens,
            sizes.swa_max_total_num_tokens,
            page_size=self.page_size,
            dtype=self.kv_cache_dtype,
            device=self.device,
            kvcache=token_to_kv_pool,
            need_sort=need_sort,
        )
    token_to_kv_pool.register_mapping(allocator.full_to_swa_index_mapping)
    if hisparse_wrapped:
        allocator = DeepSeekV4HiSparseTokenToKVPoolAllocator(allocator)
    if hasattr(req_to_token_pool, "register_dsv4_allocator"):
        req_to_token_pool.register_dsv4_allocator(allocator)
    return allocator
