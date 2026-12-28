"""Kunlun hook for the decoder tail graph's CP-local SWA store.

Under prefill CP the decoder tail graph replays this rank's local tail rows, so
its body must write the local KV rows to the local SWA slots (an eager break via
``bcg_tail_kv_store``).  The global ``swa_out_cache_loc`` the eager CP tail uses
points at the whole logically-ordered chunk, which does not match the local
``kv``/``positions`` the tail body stores.  Recompute the local SWA write
locations here, keyed by the same ``global_num_token_non_padded_cpu ==
tail.positions.shape[0]`` mark the tail body leaves on the batch.

Also carries the host-side mirrors the fused indexer geometry needs
(``req_pool_indices_cpu`` and ``extend_prefix_lens_cpu``) onto ``PrefillInputs``
so the geometry can be derived without a device->host readback.
"""

from __future__ import annotations

from typing import List, Optional

import torch

from sglang.srt.layers.attention.dsv4.v41_indexer.types import PrefillInputs
from sglang.srt.plugins.hook_registry import HookType, plugin_hook


@plugin_hook(
    "sglang.srt.layers.attention.deepseek_v4_backend.DeepseekV4AttnBackend.get_swa_out_cache_loc",
    type=HookType.REPLACE,
)
def get_swa_out_cache_loc_kunlun(self, forward_batch) -> torch.Tensor:
    """Idle never trusts its metadata, which may be stale or unset: it writes
    the request window's idle layout, or translates the zero-padded
    out_cache_loc to the dummy slot."""
    from sglang.srt.layers.attention.deepseek_v4_backend import DSV4Metadata
    from sglang.srt.model_executor.runner_utils.forked_metadata_prep import (
        join_in_graph_metadata_prep,
    )

    join_in_graph_metadata_prep()
    if self.pre_kv_store_hook is not None:
        self.pre_kv_store_hook()
    out_cache_loc = forward_batch.out_cache_loc
    window = self.token_to_kv_pool.request_window
    if forward_batch.forward_mode.is_idle():
        if window is not None:
            return window.activate_idle(out_cache_loc.shape[0])
        return self.token_to_kv_pool.translate_loc_from_full_to_swa(
            out_cache_loc
        ).to(torch.int32)
    metadata = self.forward_metadata
    if window is not None:
        layout = metadata.core_attn_metadata.request_window_layout
        window.activate(layout)
        return layout.write_loc
    if isinstance(metadata, DSV4Metadata) and metadata.late_layer_tail is not None:
        tail = metadata.late_layer_tail
        # The decoder tail graph stores this rank's local KV rows; its body
        # marks the live row count to match the local tail rows.
        if (
            tail.cp_metadata is not None
            and tail.global_token_indices is not None
            and forward_batch.global_num_token_non_padded_cpu
            == tail.positions.shape[0]
        ):
            # Precomputed once at metadata-build time (see the
            # _late_layer_tail_cp_layout hook below); recomputing here would run
            # a device-synchronizing nonzero on every layer's KV store.  Keyed by
            # the tail's global token rows so a stale value never leaks across
            # forwards.
            cached = getattr(self, "_kunlun_cp_tail_local_swa", None)
            if cached is not None and cached[0] == id(tail.global_token_indices):
                return cached[1]
            from sglang.srt.runtime_context import get_parallel

            cp_rank = get_parallel().attn_cp_rank
            cp_size = get_parallel().attn_cp_size
            token_indices = tail.global_token_indices
            owner_rank = token_indices % cp_size
            local_tail_rows = (owner_rank == cp_rank).nonzero().squeeze(1)
            pad_rows = tail.pad_rows
            local_out_cache_loc = torch.cat(
                [
                    forward_batch.out_cache_loc[token_indices[local_tail_rows]],
                    forward_batch.out_cache_loc.new_zeros(pad_rows),
                ]
            )
            return self.token_to_kv_pool.translate_loc_from_full_to_swa(
                local_out_cache_loc
            ).to(torch.int32)
        # The tail's q rows are a subset of the extend, so the full
        # out_cache_loc below would be the wrong length; the tail owns its own.
        return tail.swa_out_cache_loc
    core = getattr(self.forward_metadata, "core_attn_metadata", None)
    cached = core.swa_out_cache_loc if core is not None else None
    if cached is not None and cached.shape[0] == out_cache_loc.shape[0]:
        return cached
    return self.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc).to(
        torch.int32
    )


@plugin_hook(
    "sglang.srt.layers.attention.deepseek_v4_backend.DeepseekV4AttnBackend."
    "_late_layer_tail_cp_layout",
    type=HookType.AROUND,
)
def late_layer_tail_cp_layout_kunlun(
    original, self, forward_batch, token_indices, tail_lens
):
    """Precompute this rank's local SWA write locations at metadata-build time.

    The eager CP tail body stores this rank's local KV rows, so
    ``get_swa_out_cache_loc`` must return the local SWA loc, not the global
    chunk's.  Deriving ``local_tail_rows`` needs a ``nonzero``, which is a
    device-synchronizing readback; running it once here (before any tail layer)
    instead of on every layer's KV store keeps the replay hot path sync-free.
    """
    from sglang.srt.runtime_context import get_parallel

    cp_tail = original(self, forward_batch, token_indices, tail_lens)
    cp_rank = get_parallel().attn_cp_rank
    cp_size = get_parallel().attn_cp_size
    owner_rank = token_indices % cp_size
    local_tail_rows = (owner_rank == cp_rank).nonzero().squeeze(1)
    pad_rows = cp_tail["pad_rows"]
    local_out_cache_loc = torch.cat(
        [
            forward_batch.out_cache_loc[token_indices[local_tail_rows]],
            forward_batch.out_cache_loc.new_zeros(pad_rows),
        ]
    )
    self._kunlun_cp_tail_local_swa = (
        id(token_indices),
        self.token_to_kv_pool.translate_loc_from_full_to_swa(
            local_out_cache_loc
        ).to(torch.int32),
    )
    return cp_tail


@plugin_hook(
    "sglang.srt.layers.attention.dsv4.v41_indexer.types.PrefillInputs",
    type=HookType.REPLACE,
)
class PrefillInputsKunlun(PrefillInputs):
    """PrefillInputs with host mirrors of the per-request pool ids and prefix
    lengths, so the fused indexer geometry can derive its spec without a
    device->host readback."""

    req_pool_indices_cpu: Optional[List[int]] = None
    extend_prefix_lens_cpu: Optional[List[int]] = None


@plugin_hook(
    "sglang.srt.layers.attention.deepseek_v4_backend.DeepseekV4AttnBackend."
    "_make_low_ratio_prefill_indexer_inputs",
    type=HookType.AROUND,
)
def make_low_ratio_prefill_indexer_inputs_kunlun(
    original,
    self,
    layer,
    x,
    q_lora,
    req,
    pos,
    forward_batch,
    rows_per_request,
    *,
    allow_row_shard: bool = False,
):
    """Attach the host pool-id / prefix-length mirrors so the fused geometry
    avoids device readbacks."""
    inputs = original(
        self,
        layer,
        x,
        q_lora,
        req,
        pos,
        forward_batch,
        rows_per_request,
        allow_row_shard=allow_row_shard,
    )
    from msgspec.structs import replace

    from sglang.srt.layers.attention.deepseek_v4_backend import _as_int_list

    updates = {}
    req_pool_indices_cpu = getattr(forward_batch, "req_pool_indices_cpu", None)
    if req_pool_indices_cpu is not None:
        updates["req_pool_indices_cpu"] = _as_int_list(req_pool_indices_cpu)
    extend_prefix_lens_cpu = getattr(forward_batch, "extend_prefix_lens_cpu", None)
    if extend_prefix_lens_cpu is not None:
        updates["extend_prefix_lens_cpu"] = _as_int_list(extend_prefix_lens_cpu)
    if not updates:
        return inputs
    return replace(inputs, **updates)
