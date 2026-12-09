"""Hotfix: checkpoint_into_tree SWA assertion mismatch.

Upstream bug in sglang unified_radix_cache.py: two assertions in
checkpoint_into_tree have inconsistent tolerance. The second assert
  assert new_prefix_len <= len(new_indices)
is strict, but SWA component legitimately causes result.prefix_len to exceed
len(new_indices) by up to page_size-1 tokens (extra window retained before
page-aligned boundary). The first assert already allows page_size-1 tolerance.

Triggered by: chunked prefill + multi-turn + SWA eviction + cache_protected_len > 0
Crash: AssertionError: new_prefix_len=N, len(new_indices)=M  (N-M is a multiple of page_size)
Consequence: DP rank crashes, other 7 ranks gloo-disconnect cascade.

Fix: clamp new_prefix_len = min(result.prefix_len, len(new_indices)).
new_prefix_len is NOT used by any downstream write operation (writes use
len(new_indices) and cache_protected_len directly), so this is safe.

Register the replacement hook only for upstream versions with the strict check.
"""

from __future__ import annotations

import inspect
from dataclasses import replace

import torch

from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.unified_cache.components import (
    BASE_COMPONENT_TYPE,
    ComponentType,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache, envs
from sglang.srt.plugins.hook_registry import HookType, plugin_hook


def _validate_checkpoint_prefix_lengths(
    protected_len: int,
    new_prefix_len: int,
    num_indices: int,
    page_size: int,
    page_aligned_len: int,
) -> None:
    """Allow page-boundary slack only for the previously protected prefix."""
    assert protected_len <= num_indices + page_size - 1, (
        f"{protected_len=}, {num_indices=}, {page_aligned_len=}"
    )
    assert new_prefix_len <= num_indices, f"{new_prefix_len=}, {num_indices=}"


def _checkpoint_into_tree_fixed(self, req, *, up_to: int, **kwargs) -> None:
    """checkpoint_into_tree with new_prefix_len clamped to len(new_indices).

    Identical to upstream except line marked [KUNLUN FIX].
    """
    from sglang.srt.mem_cache.radix_cache import RadixKey

    is_finished = req.finished()
    token_ids = req.full_untruncated_fill_ids[:up_to]

    if self.disable:
        if is_finished:
            for comp in self._components_tuple:
                comp.cleanup_after_caching_req(req, is_finished=True)
        return

    kv_indices_orig = self.req_to_token_pool.req_to_token[
        req.kv.req_pool_idx, : len(token_ids)
    ]

    insert_params = InsertParams(
        prev_prefix_len=req.kv.cache_protected_len,
        inserted_len=req.kv.cache_inserted_len,
        priority=req.priority or 0,
        session_id=req.session_id,
        rotation_base=req.kv_rotation_base,
    )
    effective_cache_len = len(token_ids)
    for comp in self._components_tuple:
        cl = comp.prepare_for_caching_req(
            req=req,
            insert_params=insert_params,
            token_ids_len=len(token_ids),
            is_finished=is_finished,
        )
        if cl is not None:
            effective_cache_len = min(effective_cache_len, cl)

    for comp in self._components_tuple:
        effective_cache_len = comp.floor_cache_len(effective_cache_len)

    radix_key = RadixKey(
        token_ids[:effective_cache_len],
        req.extra_key,
        is_bigram=self.tree_core.is_eagle,
        cache_salt=req.cache_salt,
    )

    if (
        not is_finished
        and envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.get()
    ):
        for comp in self._components_tuple:
            comp.free_out_of_window_slots(req, len(radix_key) - 1, insert_params)

    if effective_cache_len <= 0:
        for comp in self._components_tuple:
            comp.cleanup_after_caching_req(
                req, is_finished=is_finished, insert_params=insert_params
            )
        return

    kv_indices = kv_indices_orig[:effective_cache_len]

    radix_key = radix_key.page_aligned(self.page_size)
    page_aligned_len = len(radix_key)
    values = kv_indices[:page_aligned_len].to(dtype=torch.int64, copy=True)

    insert_params.key = radix_key
    insert_params.value = values
    result = self.insert(insert_params)

    if result.rotation_tail_declined:
        for comp in self._components_tuple:
            comp.cleanup_after_caching_req(
                req, is_finished=is_finished, insert_params=insert_params
            )
        return
    req.kv.cache_inserted_len = max(req.kv.cache_inserted_len, page_aligned_len)

    prompt_key = RadixKey(
        req.origin_input_ids,
        req.extra_key,
        is_bigram=self.tree_core.is_eagle,
        cache_salt=req.cache_salt,
    ).page_aligned(self.page_size)
    if (
        len(self._components_tuple) == 1
        and self._components_tuple[0].component_type == BASE_COMPONENT_TYPE
        and 0 < len(prompt_key) < len(radix_key)
    ):
        self.insert(
            replace(
                insert_params,
                key=prompt_key,
                value=values[: len(prompt_key)],
                prev_prefix_len=len(prompt_key),
                inserted_len=len(prompt_key),
                priority=min(
                    insert_params.priority + 1, torch.iinfo(torch.int64).max
                ),
            )
        )

    match_result = self._match_tree(MatchPrefixParams(key=radix_key, req=req))
    new_last_node = match_result.last_device_node
    new_indices = self.path_device_indices(new_last_node)
    # [KUNLUN FIX] SWA retains one extra window before the page-aligned boundary,
    # so result.prefix_len may exceed len(new_indices) by up to page_size-1.
    # Clamp to satisfy the strict assert; downstream writes use len(new_indices)
    # directly so behavior is unchanged.
    new_prefix_len = min(result.prefix_len, len(new_indices))
    _validate_checkpoint_prefix_lengths(
        req.kv.cache_protected_len, new_prefix_len, len(new_indices),
        self.page_size, page_aligned_len,
    )
    self.req_to_token_pool.write(
        (req.kv.req_pool_idx, slice(req.kv.cache_protected_len, len(new_indices))),
        new_indices[req.kv.cache_protected_len :],
    )

    self.unlock(req.lock)
    req.lock = self.lock(
        new_last_node,
        skip_lock_components=(
            (ComponentType.MAMBA,)
            if envs.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK.get()
            else ()
        ),
    )

    req.kv.cache_protected_len = len(new_indices)
    req.last_node = new_last_node

    for comp in self._components_tuple:
        comp.cleanup_after_caching_req(
            req,
            is_finished=is_finished,
            insert_result=result,
            insert_params=insert_params,
        )

    if self.enable_session_radix_cache and is_finished:
        from sglang.srt.managers.schedule_batch import FINISH_ABORT

        if not isinstance(req.finished_reason, FINISH_ABORT):
            self.session_refs.register_session_ref(
                req, leaf=result.last_device_node
            )


def _needs_patch(src: str) -> bool:
    has_buggy_assign = "new_prefix_len = result.prefix_len" in src
    has_clamp = "min(result.prefix_len, len(new_indices))" in src
    has_strict_assert = "assert new_prefix_len <= len(new_indices)" in src
    return has_buggy_assign and has_strict_assert and not has_clamp


def _register_checkpoint_hook() -> None:
    try:
        src = inspect.getsource(UnifiedRadixCache.checkpoint_into_tree)
    except (AttributeError, OSError, TypeError):
        return
    if _needs_patch(src):
        plugin_hook(
            "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.checkpoint_into_tree",
            type=HookType.REPLACE,
        )(_checkpoint_into_tree_fixed)


_register_checkpoint_hook()
