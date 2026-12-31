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
"""Contract tests for PD disaggregation HiCache staged-prefetch admission hook.

Validates the sglang-kunlun backport of upstream PR #48693 (``3dc9234891c``)
plus overlap-batch ``result_queue``, pending chunk send, and in-flight HiCache
DMA lock protection in ``sglang_kunlun.hooks.managers.hicache_disagg_admission``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from collections import defaultdict, deque
from enum import Enum


def _install_sglang_stubs_if_absent() -> dict:
    """Install minimal sglang hook-registry stubs when sglang is not installed."""
    try:
        reg_mod = importlib.import_module("sglang.srt.plugins.hook_registry")
        if hasattr(reg_mod, "HookRegistry") and hasattr(reg_mod, "HookType"):
            return {"stubbed": False}
    except ImportError:
        pass

    def _ensure_pkg(name: str) -> types.ModuleType:
        mod = sys.modules.get(name)
        if mod is None:
            mod = types.ModuleType(name)
            mod.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = mod
            if "." in name:
                parent, child = name.rsplit(".", 1)
                setattr(_ensure_pkg(parent), child, mod)
        return mod

    for pkg in (
        "sglang",
        "sglang.srt",
        "sglang.srt.plugins",
        "sglang.srt.managers",
        "sglang.srt.managers.scheduler_components",
        "sglang.srt.mem_cache",
        "sglang.srt.mem_cache.buffer_mode",
    ):
        _ensure_pkg(pkg)

    hook_registry_mod = types.ModuleType("sglang.srt.plugins.hook_registry")

    class HookType(Enum):
        BEFORE = "before"
        AFTER = "after"
        AROUND = "around"
        REPLACE = "replace"

    class HookRegistry:
        _hooks: dict[str, list[tuple[HookType, object, object]]] = defaultdict(list)

        @classmethod
        def register(cls, target, hook, hook_type=HookType.AFTER, *, source=None):
            cls._hooks[target].append((hook_type, hook, source))

    def plugin_hook(target: str, type: HookType = HookType.AFTER):  # noqa: A002
        def _decorator(fn):
            HookRegistry.register(target, fn, type)
            return fn

        return _decorator

    hook_registry_mod.HookType = HookType  # type: ignore[attr-defined]
    hook_registry_mod.HookRegistry = HookRegistry  # type: ignore[attr-defined]
    hook_registry_mod.plugin_hook = plugin_hook  # type: ignore[attr-defined]
    sys.modules["sglang.srt.plugins.hook_registry"] = hook_registry_mod
    sys.modules["sglang.srt.plugins"].hook_registry = hook_registry_mod  # type: ignore[attr-defined]

    # Minimal stubs so importing ``sglang_kunlun.hooks.managers`` succeeds
    # in lightweight CPU-only environments without ``sglang`` installed.
    utils_mod = types.ModuleType("sglang.srt.utils")
    utils_mod.get_bool_env_var = (  # type: ignore[attr-defined]
        lambda name, default="false": os.environ.get(name, default).lower()
        in ("1", "true", "yes")
    )
    sys.modules["sglang.srt.utils"] = utils_mod
    sys.modules["sglang.srt"].utils = utils_mod  # type: ignore[attr-defined]

    dp_attn_mod = types.ModuleType("sglang.srt.managers.scheduler_components.dp_attn")

    class _DummyMLPSyncBatchInfo:
        def all_gather(self, *args, **kwargs):
            return None

    dp_attn_mod.MLPSyncBatchInfo = _DummyMLPSyncBatchInfo  # type: ignore[attr-defined]
    sys.modules["sglang.srt.managers.scheduler_components.dp_attn"] = dp_attn_mod
    sys.modules["sglang.srt.managers.scheduler_components"].dp_attn = dp_attn_mod  # type: ignore[attr-defined]
    return {"stubbed": True, "registry": HookRegistry}


_STUB_INFO = _install_sglang_stubs_if_absent()


def _load_admission_module():
    if importlib.util.find_spec("torch") is not None:
        from sglang_kunlun.hooks.managers import hicache_disagg_admission

        return hicache_disagg_admission
    mod_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "sglang_kunlun",
        "hooks",
        "managers",
        "hicache_disagg_admission.py",
    )
    spec = importlib.util.spec_from_file_location(
        "sglang_kunlun.hooks.managers.hicache_disagg_admission", mod_path
    )
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


mod = _load_admission_module()


class _DisaggMode(Enum):
    NULL = "null"
    PREFILL = "prefill"
    DECODE = "decode"


class _DummyReq:
    def __init__(self, rid: str, tokens: int):
        self.rid = rid
        self.cache_request_handle = rid
        self.tokens = tokens
        self.staged_prefetch_plan = object()


class _DummyBufferPipeline:
    def __init__(self, max_defers: int = 32):
        self.max_staged_admission_defers = max_defers
        self.staged_prefetches: dict[str, int] = {}
        self._staged_admission_defers: dict[str, int] = {}
        self.dropped: list[tuple[str, str]] = []
        self.ongoing_write_through: dict[int, object] = {}
        self.ongoing_buffer_load_back: dict[int, object] = {}
        self.pending_write_queue: deque = deque()

    def stage(self, req: _DummyReq) -> None:
        self.staged_prefetches[req.cache_request_handle] = req.tokens

    def defer_staged_admission(self, req: _DummyReq, pool: str) -> None:
        handle = req.cache_request_handle
        if handle not in self.staged_prefetches:
            return
        defers = self._staged_admission_defers.get(handle, 0) + 1
        self._staged_admission_defers[handle] = defers
        if defers >= self.max_staged_admission_defers:
            self.staged_prefetches.pop(handle, None)
            self._staged_admission_defers.pop(handle, None)
            req.staged_prefetch_plan = None
            self.dropped.append((req.rid, pool))


class _DummyTreeCache:
    def __init__(self, buffer_pipeline: _DummyBufferPipeline | None = None):
        self.buffer_pipeline = buffer_pipeline
        self.ongoing_write_through: dict[int, object] = {}
        self.ongoing_load_back: dict[int, object] = {}


class _DummyRunningBatch:
    def __init__(self, reqs=None):
        self.reqs = list(reqs or [])


class _DummyPrefillAdder:
    def __init__(self, tree_cache, running_batch, can_run_list=None):
        self.tree_cache = tree_cache
        self.running_batch = running_batch
        self.can_run_list = list(can_run_list or [])

    def _defer_staged_for_capacity_if_idle(self, req: _DummyReq, *, pool: str) -> None:
        if self.can_run_list or (
            self.running_batch is not None and self.running_batch.reqs
        ):
            return
        if self.tree_cache.buffer_pipeline is not None:
            self.tree_cache.buffer_pipeline.defer_staged_admission(req, pool)


class _DummyScheduler:
    def __init__(
        self,
        *,
        disaggregation_mode=_DisaggMode.PREFILL,
        inflight_queue=None,
        transfer_queue=None,
        pending_chunk_rids=None,
        result_queue=None,
        tree_cache=None,
    ):
        self.disaggregation_mode = disaggregation_mode
        if inflight_queue is not None:
            self.disagg_prefill_inflight_queue = inflight_queue
        if transfer_queue is not None:
            self.disagg_prefill_transfer_queue = transfer_queue
        if pending_chunk_rids is not None:
            self.disagg_prefill_pending_chunk_rids = pending_chunk_rids
        if result_queue is not None:
            self.result_queue = result_queue
        if tree_cache is not None:
            self.tree_cache = tree_cache


def _wrap_around(orig_fn, hook_fn):
    def _wrapped(*args, **kwargs):
        return hook_fn(orig_fn, *args, **kwargs)

    return _wrapped


class TestHicacheDisaggAdmissionContract(unittest.TestCase):
    def tearDown(self) -> None:
        mod._ADMISSION_STATE.kv_awaiting_transfer = False

    def test_expected_hook_targets_registered(self) -> None:
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType

        hooks = HookRegistry._hooks
        expected_targets = {
            "sglang.srt.managers.scheduler.Scheduler._get_new_batch_prefill_raw",
            "sglang.srt.managers.schedule_policy.PrefillAdder._defer_staged_for_capacity_if_idle",
            "sglang.srt.mem_cache.buffer_mode.pipeline.BufferModePipeline.defer_staged_admission",
        }
        for target in expected_targets:
            self.assertIn(target, hooks, f"Missing hook registration for {target}")
            hook_types = [entry[0] for entry in hooks[target]]
            self.assertIn(HookType.AROUND, hook_types)

    def test_scheduler_kv_awaiting_release_detection(self) -> None:
        # 1. v0.5.23 inflight queue non-empty -> True
        s1 = _DummyScheduler(inflight_queue=[_DummyReq("r1", 114700)])
        self.assertTrue(mod._scheduler_has_kv_awaiting_release(s1))

        # 2. Newer upstream transfer queue non-empty -> True
        s2 = _DummyScheduler(transfer_queue=[_DummyReq("r1", 114700)])
        self.assertTrue(mod._scheduler_has_kv_awaiting_release(s2))

        # 3. Chunked prefill with pending non-final chunk -> True
        s3 = _DummyScheduler(pending_chunk_rids={"req-chunk-1"})
        self.assertTrue(mod._scheduler_has_kv_awaiting_release(s3))

        # 4. Overlap PD prefill with active GPU batch in result_queue -> True
        s4 = _DummyScheduler(
            disaggregation_mode=_DisaggMode.PREFILL,
            inflight_queue=[],
            result_queue=deque([("batch", "res")]),
        )
        self.assertTrue(mod._scheduler_has_kv_awaiting_release(s4))

        # 5. Non-disagg scheduler with result_queue -> False (active work is in running_batch)
        s5 = _DummyScheduler(
            disaggregation_mode=_DisaggMode.NULL,
            inflight_queue=[],
            result_queue=deque([("batch", "res")]),
        )
        self.assertFalse(mod._scheduler_has_kv_awaiting_release(s5))

        # 6. Buffer-mode in-flight D2H write-through pinning L1 nodes -> True
        bp_d2h = _DummyBufferPipeline()
        bp_d2h.ongoing_write_through[-1] = object()
        s6 = _DummyScheduler(
            disaggregation_mode=_DisaggMode.PREFILL,
            inflight_queue=[],
            result_queue=deque(),
            tree_cache=_DummyTreeCache(bp_d2h),
        )
        self.assertTrue(mod._scheduler_has_kv_awaiting_release(s6))

        # 7. Buffer-mode queued-only pending_write_queue (no L1 lock!) -> False
        bp_queued = _DummyBufferPipeline()
        bp_queued.pending_write_queue.append(object())
        s7 = _DummyScheduler(
            disaggregation_mode=_DisaggMode.PREFILL,
            inflight_queue=[],
            result_queue=deque(),
            tree_cache=_DummyTreeCache(bp_queued),
        )
        self.assertFalse(mod._scheduler_has_kv_awaiting_release(s7))

        # 8. Truly idle PD prefill scheduler -> False
        s8 = _DummyScheduler(
            disaggregation_mode=_DisaggMode.PREFILL,
            inflight_queue=[],
            transfer_queue=[],
            pending_chunk_rids=set(),
            result_queue=deque(),
            tree_cache=_DummyTreeCache(_DummyBufferPipeline()),
        )
        self.assertFalse(mod._scheduler_has_kv_awaiting_release(s8))

    def test_inflight_queue_suppresses_deferrals_across_many_ticks(self) -> None:
        """GLM-5.3 Round 6 (112K) / Round 9 (160K): 100 ticks while KV transfers -> 0 drops."""
        pipeline = _DummyBufferPipeline(max_defers=32)
        tree_cache = _DummyTreeCache(pipeline)
        waiting_req = _DummyReq("req-r6-waiting", tokens=98304)
        pipeline.stage(waiting_req)

        inflight_req = _DummyReq("req-r6-inflight", tokens=114700)
        sched = _DummyScheduler(
            disaggregation_mode=_DisaggMode.PREFILL,
            inflight_queue=[inflight_req],
            result_queue=deque(),
            tree_cache=tree_cache,
        )

        adder = _DummyPrefillAdder(tree_cache, _DummyRunningBatch([]))
        hooked_adder_defer = _wrap_around(
            _DummyPrefillAdder._defer_staged_for_capacity_if_idle,
            mod._skip_staged_deferral_while_kv_awaiting_transfer,
        )
        hooked_pipe_defer = _wrap_around(
            _DummyBufferPipeline.defer_staged_admission,
            mod._skip_buffer_pipeline_deferral_while_kv_awaiting_transfer,
        )

        def raw_prefill_pass(scheduler_self):
            # Simulate NO_TOKEN on prefill_budget AND direct init_load_back deferral
            hooked_adder_defer(adder, waiting_req, pool="prefill_budget")
            hooked_pipe_defer(pipeline, waiting_req, "full")
            return None

        hooked_raw = _wrap_around(
            raw_prefill_pass, mod._track_disagg_kv_awaiting_transfer
        )

        for _ in range(100):
            hooked_raw(sched)

        self.assertIn(waiting_req.cache_request_handle, pipeline.staged_prefetches)
        self.assertEqual(pipeline._staged_admission_defers.get(waiting_req.rid, 0), 0)
        self.assertEqual(pipeline.dropped, [])
        self.assertIsNotNone(waiting_req.staged_prefetch_plan)
        self.assertFalse(mod._kv_awaiting_transfer_active())

    def test_overlap_result_queue_and_d2h_lock_suppress_deferrals(self) -> None:
        """Round 9 (160K): 1st request running in result_queue then draining D2H."""
        pipeline = _DummyBufferPipeline(max_defers=32)
        tree_cache = _DummyTreeCache(pipeline)
        waiting_req = _DummyReq("req-r9-waiting", tokens=147456)
        pipeline.stage(waiting_req)

        sched = _DummyScheduler(
            disaggregation_mode=_DisaggMode.PREFILL,
            inflight_queue=[],
            result_queue=deque([("active_gpu_batch", "future")]),
            tree_cache=tree_cache,
        )
        adder = _DummyPrefillAdder(tree_cache, _DummyRunningBatch([]))
        hooked_adder_defer = _wrap_around(
            _DummyPrefillAdder._defer_staged_for_capacity_if_idle,
            mod._skip_staged_deferral_while_kv_awaiting_transfer,
        )

        def raw_prefill_pass(scheduler_self):
            hooked_adder_defer(adder, waiting_req, pool="prefill_budget")
            return None

        hooked_raw = _wrap_around(
            raw_prefill_pass, mod._track_disagg_kv_awaiting_transfer
        )

        # Phase 1: 1st request executing on GPU (in result_queue)
        for _ in range(50):
            hooked_raw(sched)

        # Phase 2: GPU + RDMA done, now D2H write-through pins L1 nodes
        sched.result_queue.clear()
        pipeline.ongoing_write_through[-1] = object()
        for _ in range(50):
            hooked_raw(sched)

        self.assertIn(waiting_req.cache_request_handle, pipeline.staged_prefetches)
        self.assertEqual(pipeline._staged_admission_defers.get(waiting_req.rid, 0), 0)
        self.assertEqual(pipeline.dropped, [])

    def test_truly_idle_server_still_drops_after_32_deferrals(self) -> None:
        """Anti-deadlock preserved: genuinely oversized request still drops when idle."""
        pipeline = _DummyBufferPipeline(max_defers=32)
        tree_cache = _DummyTreeCache(pipeline)
        oversized_req = _DummyReq("req-oversized", tokens=400000)
        pipeline.stage(oversized_req)

        sched = _DummyScheduler(
            disaggregation_mode=_DisaggMode.PREFILL,
            inflight_queue=[],
            transfer_queue=[],
            pending_chunk_rids=set(),
            result_queue=deque(),
            tree_cache=tree_cache,
        )
        adder = _DummyPrefillAdder(tree_cache, _DummyRunningBatch([]))
        hooked_adder_defer = _wrap_around(
            _DummyPrefillAdder._defer_staged_for_capacity_if_idle,
            mod._skip_staged_deferral_while_kv_awaiting_transfer,
        )

        def raw_prefill_pass(scheduler_self):
            hooked_adder_defer(adder, oversized_req, pool="prefill_budget")
            return None

        hooked_raw = _wrap_around(
            raw_prefill_pass, mod._track_disagg_kv_awaiting_transfer
        )

        for _ in range(31):
            hooked_raw(sched)
        self.assertIn(oversized_req.cache_request_handle, pipeline.staged_prefetches)
        self.assertEqual(pipeline._staged_admission_defers[oversized_req.rid], 31)

        hooked_raw(sched)
        self.assertNotIn(oversized_req.cache_request_handle, pipeline.staged_prefetches)
        self.assertEqual(pipeline.dropped, [("req-oversized", "prefill_budget")])
        self.assertIsNone(oversized_req.staged_prefetch_plan)

    def test_exception_restores_thread_local_state(self) -> None:
        sched = _DummyScheduler(
            disaggregation_mode=_DisaggMode.PREFILL,
            inflight_queue=[_DummyReq("r1", 1024)],
        )

        def failing_raw(scheduler_self):
            self.assertTrue(mod._kv_awaiting_transfer_active())
            raise RuntimeError("boom")

        hooked_raw = _wrap_around(failing_raw, mod._track_disagg_kv_awaiting_transfer)
        with self.assertRaises(RuntimeError):
            hooked_raw(sched)
        self.assertFalse(mod._kv_awaiting_transfer_active())

    def test_managers_init_imports_hook_module(self) -> None:
        src = importlib.util.find_spec("sglang_kunlun.hooks.managers")
        self.assertIsNotNone(src)
        assert src is not None and src.origin is not None
        with open(src.origin, encoding="utf-8") as f:
            content = f.read()
        self.assertIn("hicache_disagg_admission", content)


if __name__ == "__main__":
    unittest.main()
