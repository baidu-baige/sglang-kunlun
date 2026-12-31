# Copyright (c) 2026 Baidu, Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Do not count HiCache staged-prefetch deferrals while PD prefill holds KV.

Upstream SGLang v0.5.23's ``PrefillAdder._defer_staged_for_capacity_if_idle``
only suppresses ``device_capacity`` deferral counting when ``can_run_list`` or
``running_batch.reqs`` is non-empty. In PD disaggregation prefill mode
(``DisaggregationMode.PREFILL``), ``running_batch`` is always empty: completed
prefill requests sit in ``disagg_prefill_inflight_queue`` (renamed
``disagg_prefill_transfer_queue`` in later upstream commits) holding locked L1
KV slots until Decode finishes pulling them, and in overlap prefill mode the
currently executing GPU batch also holds L1 KV in ``result_queue`` before its
results move into the transfer queue.

When L1 holds 1-2 in-flight long requests (e.g. GLM-5.3 Round 6+ 112K-160K on
322K L1, especially once ``HICACHE_H2D_ALLGATHER=1`` speeds up the scheduler
loop), a waiting staged-prefetch request hits ``AddReqResult.NO_TOKEN`` and
burns through all 32 ``device_capacity`` deferrals within a single second,
dropping its L3 prefetch and forcing full GPU recomputation.

This hook backports upstream PR #48693 (``3dc9234891c``) cleanly in
``sglang-kunlun`` without modifying upstream ``sglang``, and additionally
guards the overlap prefill ``result_queue`` window, pending chunked-prefill
sends (``disagg_prefill_pending_chunk_rids``), in-flight HiCache D2H/H2D DMA
device locks (``ongoing_write_through`` / ``ongoing_load_back``), and direct
``BufferModePipeline.defer_staged_admission`` calls during admission. When the
server is genuinely idle (no running batch, no admitted batch, no PD transfer
or overlap prefill work, and no in-flight HiCache DMA locks), deferral
counting and the 32-deferral anti-deadlock drop run unchanged.
"""

from __future__ import annotations

import logging
import threading

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

_ADMISSION_STATE = threading.local()


def _is_disagg_prefill_scheduler(scheduler) -> bool:
    """Return True when ``scheduler`` is running in PD prefill mode."""
    mode = getattr(scheduler, "disaggregation_mode", None)
    if mode is None:
        return False
    value = getattr(mode, "value", mode)
    return str(value).lower() == "prefill"


def _tree_cache_has_inflight_device_locks(scheduler) -> bool:
    """Return True when in-flight HiCache DMA ops still hold L1 device locks.

    Only checks already-submitted DMA ops (``ongoing_write_through``,
    ``ongoing_load_back``, ``buffer_pipeline.ongoing_write_through``, and
    ``buffer_pipeline.ongoing_buffer_load_back``) that pin L1 nodes via
    ``inc_lock_ref`` and drain autonomously via ``check_hicache_events()``
    under TP/CP ``ReduceOp.MIN`` consensus. Deliberately excludes queued-only
    work (such as ``pending_write_queue``) which does not pin L1 and could
    wait on host staging space.
    """
    tree_cache = getattr(scheduler, "tree_cache", None)
    if tree_cache is None:
        return False
    if getattr(tree_cache, "ongoing_write_through", None):
        return True
    if getattr(tree_cache, "ongoing_load_back", None):
        return True
    buffer_pipeline = getattr(tree_cache, "buffer_pipeline", None)
    if buffer_pipeline is not None:
        if getattr(buffer_pipeline, "ongoing_write_through", None):
            return True
        if getattr(buffer_pipeline, "ongoing_buffer_load_back", None):
            return True
    return False


def _scheduler_has_kv_awaiting_release(scheduler) -> bool:
    """Return True when PD prefill or in-flight HiCache DMA holds releasable L1 KV.

    Every condition below is synchronized across attention TP/CP ranks and
    drains unconditionally without waiting for a new prefill batch to be
    admitted:
    1. ``disagg_prefill_inflight_queue`` (SGLang v0.5.23) — completed prefills
       holding KV until Decode finishes RDMA transfer.
    2. ``disagg_prefill_transfer_queue`` (newer upstream / PR #48693) — renamed
       equivalent of the inflight transfer queue.
    3. ``disagg_prefill_pending_chunk_rids`` — chunked prefills that already
       sent an earlier chunk and still hold KV awaiting the final chunk.
    4. ``result_queue`` in PD prefill mode — overlap prefill batches currently
       executing on device whose KV has not yet moved to the transfer queue.
    5. In-flight HiCache D2H/H2D DMA ops pinning L1 nodes via ``inc_lock_ref``
       until ``check_hicache_events()`` processes their completion acks.
    """
    if getattr(scheduler, "disagg_prefill_inflight_queue", None):
        return True
    if getattr(scheduler, "disagg_prefill_transfer_queue", None):
        return True
    if getattr(scheduler, "disagg_prefill_pending_chunk_rids", None):
        return True
    if _is_disagg_prefill_scheduler(scheduler) and getattr(
        scheduler, "result_queue", None
    ):
        return True
    if _tree_cache_has_inflight_device_locks(scheduler):
        return True
    return False


def _kv_awaiting_transfer_active() -> bool:
    return bool(getattr(_ADMISSION_STATE, "kv_awaiting_transfer", False))


@plugin_hook(
    "sglang.srt.managers.scheduler.Scheduler._get_new_batch_prefill_raw",
    type=HookType.AROUND,
)
def _track_disagg_kv_awaiting_transfer(original_fn, self, *args, **kwargs):
    """Propagate PD prefill KV-awaiting-release state into admission checks."""
    prev = getattr(_ADMISSION_STATE, "kv_awaiting_transfer", False)
    _ADMISSION_STATE.kv_awaiting_transfer = _scheduler_has_kv_awaiting_release(self)
    try:
        return original_fn(self, *args, **kwargs)
    finally:
        _ADMISSION_STATE.kv_awaiting_transfer = prev


@plugin_hook(
    "sglang.srt.managers.schedule_policy.PrefillAdder._defer_staged_for_capacity_if_idle",
    type=HookType.AROUND,
)
def _skip_staged_deferral_while_kv_awaiting_transfer(
    original_fn, self, *args, **kwargs
):
    """Backport PR #48693: do not burn deferrals while PD KV awaits transfer."""
    if _kv_awaiting_transfer_active():
        return None
    return original_fn(self, *args, **kwargs)


@plugin_hook(
    "sglang.srt.mem_cache.buffer_mode.pipeline.BufferModePipeline.defer_staged_admission",
    type=HookType.AROUND,
)
def _skip_buffer_pipeline_deferral_while_kv_awaiting_transfer(
    original_fn, self, *args, **kwargs
):
    """Also guard direct ``defer_staged_admission`` calls during PD admission.

    Covers ``init_load_back`` atomic allocation failures and Mamba slot checks
    called inside ``_get_new_batch_prefill_raw`` while PD prefill KV is still
    draining, as well as upstream versions where ``PrefillAdder`` relocated.
    """
    if _kv_awaiting_transfer_active():
        return None
    return original_fn(self, *args, **kwargs)
