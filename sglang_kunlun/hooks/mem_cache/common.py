# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Hooks for ``sglang.srt.mem_cache.common``."""

from __future__ import annotations

from sglang.srt.plugins.hook_registry import HookType, plugin_hook


@plugin_hook(
    "sglang.srt.mem_cache.common.maybe_cache_unfinished_req",
    type=HookType.AROUND,
)
def maybe_cache_unfinished_req_chunk_kunlun(original_fn, req, tree_cache, **kwargs):
    """Restore chunked-prefill prefix advancement under the fake bootstrap.

    ``Req.skip_radix_cache_insert`` is set when ``bootstrap_host ==
    FAKE_BOOTSTRAP_HOST`` (the 2.2.2.2 probe bootstrap) so a benchmark cannot
    inflate throughput through cross-request prefix reuse. But
    ``maybe_cache_unfinished_req`` is also the within-request bookkeeping that
    advances ``req.prefix_indices`` past the chunk just prefilled. Skipping it
    makes every chunk restart at token 0 (``#cached-token: 0`` forever): each
    step re-allocates the same KV and the pool grows monotonically until the
    engine wedges with ``pool memory leak detected``. A chunk cache has no
    prefix tree to pollute, so the skip intent does not apply to its bookkeeping.
    """
    if (
        kwargs.get("chunked")
        and getattr(req, "skip_radix_cache_insert", False)
        and tree_cache.is_chunk_cache()
    ):
        tree_cache.cache_unfinished_req(req, **kwargs)
        return None
    return original_fn(req, tree_cache, **kwargs)
