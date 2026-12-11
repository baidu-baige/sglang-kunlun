"""
Refresh the ngram-embedding history rows without blocking H2D copies.
For a prebuilt (PD decode) batch the row its first decode reads is
written here; ``slots`` and the row values used to be built
with ``torch.tensor(..., device=...)``, i.e. a pageable host->device copy per
admission.  They now use ``async_to_device``; the index_put below is on the
same stream, so the ordering is unchanged.

The body is upstream verbatim (SGLang 1.0).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.srt.model_executor.model_runner_components.ngram_embedding_manager import (
    async_h2d,
)

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

from sglang_kunlun.hooks.utils.async_h2d import async_to_device

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch


def _prepare_engram_history(self, batch: ScheduleBatch) -> None:
    """Refresh extend predecessors after prefix hits, retraction, or slot reuse."""
    n1 = self.engram_hasher.max_ngram_size - 1
    if batch.forward_mode.is_prebuilt():
        # PD decode runs no EXTEND for this request, so the row its first
        # DECODE reads is written here: the n - 1 tokens before the one
        # prefill sampled, which is the token decode feeds next.
        history = self.engram_hasher.history
        rows = []
        for req in batch.reqs:
            # full_untruncated_fill_ids is only refreshed on the extend and
            # decode paths, which a PD decode request has not run yet.
            # Slice the tail first: origin_input_ids can be ~100k tokens.
            tail = (req.origin_input_ids[-(n1 + 1) :] + req.output_ids)[-(n1 + 1) :]
            rows.append(self.engram_hasher.history_row(tail[:-1]))
        # Pinned copies keep the admission fence from stalling the CPU.
        slots = async_to_device(
            torch.tensor(
                [req.kv.req_pool_idx for req in batch.reqs], dtype=torch.int64
            ),
            history.device,
        )
        history[slots] = async_to_device(
            torch.tensor(rows, dtype=history.dtype), history.device
        ).view(len(rows), n1)
        return
    if not batch.forward_mode.is_extend_without_speculative():
        return
    rows = []
    for req, start in zip(batch.reqs, batch.prefix_lens, strict=True):
        lo = max(0, start - n1)
        ids = req.full_untruncated_fill_ids[lo:start]
        rows.append(self.engram_hasher.history_row(ids))
    # The forward stream waits on the schedule stream, which orders this copy.
    batch.engram_history = async_h2d(
        rows, dtype=torch.int32, device=self.engram_hasher.history.device
    ).view(len(rows), n1)


plugin_hook(
    "sglang.srt.model_executor.model_runner_components.ngram_embedding_manager."
    "NgramEmbeddingManager._prepare_engram_history",
    type=HookType.REPLACE,
)(_prepare_engram_history)
