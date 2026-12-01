"""Kunlun runtime correctness hooks shared by scheduling and memory-cache code."""

from __future__ import annotations

import logging

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)


@plugin_hook("sglang.srt.layers.engram.EngramHasher.forward", type=HookType.AROUND)
def engram_hash_ids_idle_kunlun(original_fn, self, input_ids, forward_batch):
    """Padded IDLE ranks need valid dummy hashes during eager DSPARK forwards."""
    if forward_batch.forward_mode.is_idle():
        return torch.zeros(
            (input_ids.shape[0], self.primes.shape[0], self.offsets.shape[1]),
            dtype=torch.int64, device=input_ids.device,
        )
    return original_fn(self, input_ids, forward_batch)


@plugin_hook(
    "sglang.srt.managers.schedule_batch.ScheduleBatch._evict_swa",
    type=HookType.REPLACE,
)
def evict_swa_with_page_margin_kunlun(self, req, pre_len, *, eviction_interval: int = 1):
    """Keep the full one-page SWA eviction margin for chunk-cache batches.

    Upstream 0d4d571 replaced ``free_swa_out_of_window_slots`` with
    ``retire_window`` -> ``storage.advance``, which derives ``shares_prefixes``
    from the tree (``supports_prefix_sharing``). Kunlun's pool budget reserves
    the ``max(window, page)`` margin regardless of what the tree answers, so
    this mirrors ``retire_window`` with ``shares_prefixes=True``. The
    ``eviction_interval`` keyword reaches ``storage.advance`` the same way, so
    the decode-path amortization gate still applies.
    """
    from sglang.srt.mem_cache.allocation import _storage

    assert self.tree_cache.supports_swa(), "prefix cache must support swa"
    storage = _storage(self.tree_cache)
    for sub_pool, window, floor in self.tree_cache.window_retention(req):
        storage.advance(
            req,
            pre_len,
            window=window,
            retain_floor=floor,
            shares_prefixes=True,
            eviction_interval=eviction_interval,
            window_sub_pool=sub_pool,
        )


@plugin_hook(
    "sglang.srt.mem_cache.allocation.write_cache_indices",
    type=HookType.REPLACE,
)
def write_cache_indices_kunlun(
    out_cache_loc,
    req_pool_indices_tensor,
    req_pool_indices_cpu,
    prefix_lens_tensor,
    prefix_lens_cpu,
    seq_lens_tensor,
    seq_lens_cpu,
    extend_lens_tensor,
    extend_lens_cpu,
    prefix_tensors,
    req_to_token_pool,
):
    """Build prefix pointer tables directly on the consuming device."""
    from sglang_kunlun.kernels.kernel_ops import write_req_to_token_pool_triton

    prefix_pointers = torch.tensor(
        [tensor.data_ptr() for tensor in prefix_tensors],
        dtype=torch.uint64,
        device=req_to_token_pool.device,
    )
    write_req_to_token_pool_triton(
        req_to_token_pool.req_to_token,
        req_pool_indices_tensor,
        prefix_pointers,
        prefix_lens_tensor,
        seq_lens_tensor,
        extend_lens_tensor,
        out_cache_loc,
        req_to_token_pool.req_to_token.shape[1],
    )
    return


@plugin_hook(
    "sglang.srt.mem_cache.deepseek_v4_compress_state.CompressStatePool.__init__",
    type=HookType.AFTER,
)
def initialize_non_online_compress_state_kunlun(
    result,
    self,
    size,
    ring_size,
    overlap,
    head_dim,
    dtype,
    device,
    enable_memory_saver,
    ratio,
    online=False,
    # 0.5.22 inserted ``request_scoped`` between ``online`` and
    # ``swa_page_size``, and this hook was also missing the already-existing
    # trailing ``state_cache_page_size``. An AFTER hook is invoked as
    # ``hook(result, *args, **kwargs)``, and both factories call the pool with
    # keywords only (``deepseek_v4_memory_pool.py:1609`` and :1631, NPU
    # :350), so a missing name is an immediate TypeError on the DeepSeek-V4
    # path rather than a positional shift. Both are mirrored and unused here:
    # the hook only widens which non-online rows get cleared.
    request_scoped=False,
    swa_page_size=0,
    online_mtp_max_draft_tokens=0,
    state_cache_page_size=1,
):
    """Initialize every non-online KV row and score sentinel, not only the last."""
    if not online:
        self.kv_score_buffer.clear()
    return result


@plugin_hook(
    "sglang.srt.layers.attention.verify_mask.maybe_create_verify_mask",
    type=HookType.AROUND,
)
def _dsv4_disable_verify_mask(original_fn, *args, **kwargs):
    """Kunlun verify attention reads a FULL_MASK tree mask, so never hand it one.

    Upstream 0.5.17 lets the target backend own a preallocated verify mask
    (`VerifyMask`, created only when graph runners exist) and, for DeepSeek-V4,
    declares it write-only: mode=QLEN_ONLY, is_read=False. `build_eagle_verify_input`
    then keys three decisions off that object, so the tree mask handed to verify is a
    qlen-only buffer that nobody fills the prefix of. Upstream can afford this because
    its DSV4 kernels never read the mask -- but the Kunlun verify path does, with
    FULL_MASK indexing (`kunlun_backend.py:703`), and `generate_attn_arg_prefill`
    pads the short buffer with True (`eagle_info.py:123`). Every draft row therefore
    attends to its non-ancestors, and acceptance collapses at EAGLE 3/1/4 while the
    score barely moves.

    Returning None restores the 0.5.14 contract the Kunlun kernels were written
    against: the caller allocates and fills a FULL_MASK tree mask each iteration.
    Set DSV4_KUNLUN_VERIFY_MASK=1 to fall back to the upstream behaviour.
    """
    import os

    if os.environ.get("DSV4_KUNLUN_VERIFY_MASK") == "1":
        return original_fn(*args, **kwargs)
    return None
