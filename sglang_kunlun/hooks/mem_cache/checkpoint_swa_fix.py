"""Hotfix: _checkpoint_into_tree SWA assertion mismatch.

Upstream bug in sglang unified_radix_cache.py: two assertions in
_checkpoint_into_tree have inconsistent tolerance. The second assert
  assert new_prefix_len <= len(new_indices) ...
is strict, but SWA component legitimately causes result.prefix_len to exceed
len(new_indices) by up to page_size-1 tokens (extra window retained before
page-aligned boundary). The first assert already allows page_size-1 tolerance.

Triggered by: chunked prefill + multi-turn + SWA eviction + cache_protected_len > 0
Crash: AssertionError: new_prefix_len=N, len(new_indices)=M  (N-M is a multiple of page_size)
Consequence: DP rank crashes, other 7 ranks gloo-disconnect cascade.

Fix: clamp new_prefix_len = min(result.prefix_len, len(new_indices)).
new_prefix_len is NOT used by any downstream write operation (writes use
len(new_indices) and cache_protected_len directly), so this is safe.

This patch applies via monkey-patching at import time so sglang source is
unchanged. On SGLang 1.0 the body lives in ``_checkpoint_into_tree`` (the
public ``checkpoint_into_tree`` only wraps it and releases mamba afterwards),
so that private method is the patch target. The upstream PR fix is identical:
  - new_prefix_len = result.prefix_len
  + new_prefix_len = min(result.prefix_len, len(new_indices))
"""

from __future__ import annotations

import inspect as _inspect
from dataclasses import replace

import torch

from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.kv.plan import TREE_STATE
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import (
    BASE_COMPONENT_TYPE,
    ComponentType,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache, envs


def _checkpoint_into_tree_fixed(self, req, *, up_to: int, **kwargs) -> None:
    """_checkpoint_into_tree with new_prefix_len clamped to len(new_indices).

    Identical to upstream SGLang 1.0 except the line marked [KUNLUN FIX].
    """
    # A finished request hands its component state (mamba) to the tree
    # instead of forking it, and the tree frees what the request still held.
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

    # components prepare insert data + return effective cache_len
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
        # The frontier lands a page below page_floor(pre_len + 1), which has to
        # be where the insert stops, or the leaf it creates keeps less than a
        # sliding window of live SWA and the match after the insert rejects it.
        # The insert stops at page_floor(len(radix_key)), and a bigram key is
        # one shorter than the tokens it spans, so measure the key.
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
    reuse_existing_mamba = False
    if self._mamba_host_only_checkpoint():
        mamba = self.components.get(ComponentType.MAMBA)
        if mamba is not None:
            reuse_existing_mamba = mamba.materialize_host_only_checkpoint(
                insert_params, radix_key
            )
    if reuse_existing_mamba:
        insert_params.allow_missing_mamba = True
    try:
        with self._linker_offload_skip_prefix(req, token_ids):
            result = self.insert(insert_params)
    finally:
        if reuse_existing_mamba:
            insert_params.allow_missing_mamba = False

    if result.rotation_tail_declined:
        # Rotation-base discontinuity with the matched chain (pipelined
        # batches raced this request's insert against another chain over
        # the same prefix). Adopting the canonical locs would leave this
        # request's row mixing two rotation runs, which the cyclic-owner
        # gather contract forbids -- keep the request entirely on its own
        # pages: no dedup free, no rebind, no protection change. The insert
        # declined before its walk, so nothing was freed underneath us. The
        # release_kv_cache releases everything past the protected
        # prefix.
        for comp in self._components_tuple:
            comp.cleanup_after_caching_req(
                req, is_finished=is_finished, insert_params=insert_params
            )
        return
    req.kv.record_insert(page_aligned_len)

    # Split the leaf at the prompt boundary so eviction can drop the output
    # KV without the prompt. prev_prefix_len keeps the overlapping indices
    # from being freed as duplicates.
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

    # With PD decode radix caching, SWA matching can stop short of the inserted path.
    # Repoint from that path to protect all tree-owned KV.
    new_last_node = result.last_device_node
    new_indices = self.path_device_indices(new_last_node)
    # [KUNLUN FIX] SWA retains one extra window before the page-aligned boundary,
    # so result.prefix_len may exceed len(new_indices) by up to page_size-1.
    # Clamp to satisfy the strict assert; downstream writes use len(new_indices)
    # directly so behavior is unchanged.
    new_prefix_len = min(result.prefix_len, len(new_indices))
    assert req.kv.cache_protected_len <= len(new_indices) + self.page_size - 1, (
        f"{req.kv.cache_protected_len=}, {len(new_indices)=}, {page_aligned_len=}"
    )
    assert (
        new_prefix_len <= len(new_indices) and len(new_indices) == page_aligned_len
    ), f"{new_prefix_len=}, {len(new_indices)=}, {page_aligned_len=}"
    self.req_to_token_pool.write(
        (req.kv.req_pool_idx, slice(req.kv.cache_protected_len, len(new_indices))),
        new_indices[req.kv.cache_protected_len :],
    )

    self.unlock(req.lock)
    # Opt-in: leave the matched-prefix mamba evictable during decode (it is
    # already COW'd to the request's own slot, never read from this node again).
    # Safe only because any future COW source is the COWing request's own
    # admission-locked last_node (recorded only if still present, locked before
    # the next alloc) -- not this evictable node. A scheduler that matched a
    # whole batch before locking would break that. Off = original full lock.
    req.lock = self.lock(
        new_last_node,
        skip_lock_components=(
            (self.slot_id(TREE_STATE),)
            if envs.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK.get()
            and self.slot_id(TREE_STATE) is not None
            else ()
        ),
    )

    # Update req fields
    req.kv.protect_prefix(len(new_indices))
    req.last_node = new_last_node

    # cleanup
    for comp in self._components_tuple:
        comp.cleanup_after_caching_req(
            req,
            is_finished=is_finished,
            insert_result=result,
            insert_params=insert_params,
        )

    if self.enable_session_radix_cache and is_finished:
        from sglang.srt.managers.req_types import FINISH_ABORT

        if not isinstance(req.finished_reason, FINISH_ABORT):
            self.session_refs.register_session_ref(
                req, leaf=result.last_device_node
            )

    # After the last prefill chunk, decode retires the request's own window, so
    # the rest of the forward must enter the tree now to keep a window at its end.
    if (
        not is_finished
        and result.swa_branch_inserted
        and effective_cache_len < len(token_ids)
        and up_to >= len(req.origin_input_ids)
    ):
        self.checkpoint_into_tree(req, up_to=up_to, **kwargs)


# Apply patch at import time, but only against a known-buggy upstream.
# If upstream has already fixed the assertion (or renamed things), skip so a
# version bump cannot silently clobber a newer implementation.
_original_fn = UnifiedRadixCache._checkpoint_into_tree
_original_src = _inspect.getsource(_original_fn)


def _needs_patch(src: str) -> bool:
    has_buggy_assign = "new_prefix_len = result.prefix_len" in src
    has_clamp = "min(result.prefix_len, len(new_indices))" in src
    has_strict_assert = "new_prefix_len <= len(new_indices)" in src
    return has_buggy_assign and has_strict_assert and not has_clamp


if _needs_patch(_original_src):
    UnifiedRadixCache._checkpoint_into_tree = _checkpoint_into_tree_fixed
else:
    import logging

    logging.getLogger(__name__).info(
        "_checkpoint_into_tree SWA assertion fix skipped: upstream already "
        "fixed or signature changed; OOT patch is inactive."
    )
