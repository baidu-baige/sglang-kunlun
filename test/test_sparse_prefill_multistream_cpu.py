"""CPU unit tests for dual-stream kunlun_ops.sparse_prefill_fwd_opt bridging."""
import ast
import contextlib
import logging
import os
from pathlib import Path
import types
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
NSA_PATH = ROOT / "sglang_kunlun/hooks/layers/attention/kunlun_nsa_backend.py"
ERNIE55_PATH = ROOT / "sglang_kunlun/hooks/layers/attention/kunlun_ernie55_backend.py"


def load_multistream_namespace():
    """Load the sparse_prefill_fwd_opt multistream helpers without importing sglang/XPU."""
    wanted_funcs = {
        "_gather_multistream_enabled",
        "_get_dsa_gather_streams",
        "sparse_prefill_fwd_opt_kunlun",
    }
    wanted_assigns = {
        "_DSA_GATHER_MULTISTREAM_ENV",
        "_DSA_GATHER_STREAMS",
    }
    tree = ast.parse(NSA_PATH.read_text(), filename=str(NSA_PATH))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in wanted_assigns for t in targets):
                selected.append(node)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id in wanted_assigns:
                selected.append(node)

    future = ast.ImportFrom(
        module="__future__",
        names=[ast.alias(name="annotations")],
        level=0,
    )
    mod = ast.fix_missing_locations(ast.Module(body=[future, *selected], type_ignores=[]))

    capturing_flag = [False]
    fake_kunlun_ops = types.SimpleNamespace(sparse_prefill_fwd_opt=None)
    namespace = {
        "os": os,
        "torch": torch,
        "Optional": object,
        "logger": logging.getLogger("test_sparse_prefill_multistream"),
        "kunlun_ops": fake_kunlun_ops,
        "_capturing": lambda: capturing_flag[0],
        "_set_capturing": lambda v: capturing_flag.__setitem__(0, bool(v)),
    }
    exec(compile(mod, str(NSA_PATH), "exec"), namespace)
    return namespace


class _FakeStream:
    def __init__(self, handle: int, name: str, events: list):
        self.cuda_stream = handle
        self.name = name
        self._events = events

    def wait_stream(self, other):
        self._events.append(("wait_stream", self.name, other.name))


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed Tensor subclass that reports is_cuda=True and logs record_stream."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, tag: str, events: list):
        t = torch.Tensor._make_subclass(cls, data, require_grad=False)
        t._tag = tag
        t._events = events
        return t

    @property
    def is_cuda(self) -> bool:
        return True

    def record_stream(self, stream):
        self._events.append(("record_stream", self._tag, stream.name))


class SparsePrefillMultistreamTest(unittest.TestCase):
    def setUp(self):
        self.ns = load_multistream_namespace()
        self.call_op = self.ns["sparse_prefill_fwd_opt_kunlun"]
        self.events = []

    def _make_inputs(self, batch_num=2, topk=2176, fake_cuda=False):
        q = torch.zeros(4, 2, 16)
        kv = torch.zeros(8, 16)
        indices = torch.zeros(4, 1, topk, dtype=torch.int32)
        out = torch.zeros(4, 2, 16)
        max_logits = torch.zeros(4, 2)
        lse = torch.zeros(4, 2)
        qlod_cpu = torch.arange(batch_num + 1, dtype=torch.int32)
        qlod_xpu = qlod_cpu.clone()
        kvlod_cpu = torch.arange(batch_num + 1, dtype=torch.int32)
        kvlod_xpu = kvlod_cpu.clone()
        if fake_cuda:
            q = _FakeCudaTensor(q, "q", self.events)
            kv = _FakeCudaTensor(kv, "kv", self.events)
            indices = _FakeCudaTensor(indices, "indices", self.events)
            out = _FakeCudaTensor(out, "out", self.events)
            max_logits = _FakeCudaTensor(max_logits, "max_logits", self.events)
            lse = _FakeCudaTensor(lse, "lse", self.events)
            qlod_xpu = _FakeCudaTensor(qlod_xpu, "qlod_xpu", self.events)
            kvlod_xpu = _FakeCudaTensor(kvlod_xpu, "kvlod_xpu", self.events)
        return dict(
            q=q,
            kv=kv,
            indices=indices,
            out=out,
            max_logits=max_logits,
            lse=lse,
            sm_scale=0.125,
            qlod_cpu=qlod_cpu,
            qlod_xpu=qlod_xpu,
            kvlod_cpu=kvlod_cpu,
            kvlod_xpu=kvlod_xpu,
            is_causal=True,
        )

    def _patch_cuda_streams(self, handles=(101, 202), caller_handle=7):
        created = []
        caller = _FakeStream(caller_handle, "caller", self.events)
        active = [caller]

        def make_stream(device=None):
            idx = len(created)
            handle = handles[idx] if idx < len(handles) else 1000 + idx
            s = _FakeStream(handle, f"s{idx}", self.events)
            created.append(s)
            self.events.append(("create_stream", s.name, handle))
            return s

        @contextlib.contextmanager
        def stream_ctx(s):
            prev = active[0]
            active[0] = s
            self.events.append(("enter_stream", s.name))
            try:
                yield
            finally:
                self.events.append(("exit_stream", s.name))
                active[0] = prev

        def forbid_sync(*args, **kwargs):
            raise AssertionError("torch.cuda.synchronize() must not be called")

        return (
            created,
            active,
            contextlib.ExitStack(),
            (
                patch.object(torch.cuda, "Stream", side_effect=make_stream),
                patch.object(torch.cuda, "current_stream", side_effect=lambda device=None: active[0]),
                patch.object(torch.cuda, "stream", side_effect=stream_ctx),
                patch.object(torch.cuda, "synchronize", side_effect=forbid_sync),
            ),
        )

    def test_single_stream_default_when_env_unset_or_zero(self):
        calls = []

        def fake_op(**kwargs):
            calls.append(kwargs)
            return 0

        self.ns["_set_capturing"](True)
        for env_val in (None, "", "0", "false"):
            calls.clear()
            env_patch = {} if env_val is None else {"XPU_DSA_USE_GATHER_MULTISTREAM": env_val}
            with patch.dict(os.environ, env_patch, clear=False):
                if env_val is None:
                    os.environ.pop("XPU_DSA_USE_GATHER_MULTISTREAM", None)
                with patch.object(
                    torch.cuda,
                    "Stream",
                    side_effect=AssertionError("Stream should not be created in single-stream mode"),
                ):
                    rc = self.call_op(**self._make_inputs(), op=fake_op)
            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 1)
            self.assertNotIn("side_stream", calls[0])

    def test_invalid_env_value_rejected(self):
        def fake_op(**kwargs):
            return 0

        with patch.dict(os.environ, {"XPU_DSA_USE_GATHER_MULTISTREAM": "true"}):
            with self.assertRaisesRegex(RuntimeError, "unsupported"):
                self.call_op(**self._make_inputs(), op=fake_op)

    def test_multistream_choreography_reuse_and_record_stream(self):
        created, active, stack, patches = self._patch_cuda_streams(handles=(101, 202))
        recorded_calls = []

        def fake_op(
            q, kv, indices, out, max_logits, lse, sm_scale,
            qlod_cpu=None, qlod_xpu=None, kvlod_cpu=None, kvlod_xpu=None,
            is_causal=True, side_stream=-1,
        ):
            self.events.append(("call_op", active[0].name, side_stream))
            recorded_calls.append((active[0].cuda_stream, side_stream))
            return 0

        with stack:
            for p in patches:
                stack.enter_context(p)
            stack.enter_context(patch.dict(os.environ, {"XPU_DSA_USE_GATHER_MULTISTREAM": "1"}))
            rc1 = self.call_op(**self._make_inputs(batch_num=4096, topk=2176, fake_cuda=True), op=fake_op)
            first_events = list(self.events)
            self.events.clear()
            rc2 = self.call_op(**self._make_inputs(batch_num=2, topk=2048, fake_cuda=True), op=fake_op)
            second_events = list(self.events)

        self.assertEqual((rc1, rc2), (0, 0))
        self.assertEqual(len(created), 2, "Streams must be created once and reused across calls")
        self.assertEqual(recorded_calls, [(101, 202), (101, 202)])

        # Verify exact stream ordering on first call (excluding record_stream entries)
        stream_ops = [e for e in first_events if e[0] != "record_stream"]
        self.assertEqual(
            stream_ops,
            [
                ("create_stream", "s0", 101),
                ("create_stream", "s1", 202),
                ("wait_stream", "s0", "caller"),
                ("wait_stream", "s1", "s0"),
                ("enter_stream", "s0"),
                ("call_op", "s0", 202),
                ("exit_stream", "s0"),
                ("wait_stream", "s0", "s1"),
                ("wait_stream", "caller", "s0"),
            ],
        )

        # Verify record_stream called for every CUDA tensor on both streams (and NOT CPU lods)
        rs = {(e[1], e[2]) for e in first_events if e[0] == "record_stream"}
        expected_tags = {"q", "kv", "indices", "out", "max_logits", "lse", "qlod_xpu", "kvlod_xpu"}
        self.assertEqual(rs, {(t, s) for t in expected_tags for s in ("s0", "s1")})

        # Second call must not create new streams
        self.assertFalse(any(e[0] == "create_stream" for e in second_events))

    def test_multistream_rejects_graph_capture(self):
        def fake_op(side_stream=-1, **kwargs):
            return 0

        self.ns["_set_capturing"](True)
        with patch.dict(os.environ, {"XPU_DSA_USE_GATHER_MULTISTREAM": "1"}):
            with self.assertRaisesRegex(RuntimeError, "Graph capture"):
                self.call_op(**self._make_inputs(), op=fake_op)

    def test_multistream_rejects_odd_topk(self):
        def fake_op(side_stream=-1, **kwargs):
            return 0

        with patch.dict(os.environ, {"XPU_DSA_USE_GATHER_MULTISTREAM": "1"}):
            with self.assertRaisesRegex(RuntimeError, "even topk"):
                self.call_op(**self._make_inputs(topk=2175), op=fake_op)

    def test_multistream_rejects_default_or_duplicate_stream_handles(self):
        def fake_op(side_stream=-1, **kwargs):
            return 0

        for bad_handles in ((0, 202), (101, 0), (101, 101)):
            self.ns["_DSA_GATHER_STREAMS"].clear()
            _, _, stack, patches = self._patch_cuda_streams(handles=bad_handles)
            with stack:
                for p in patches:
                    stack.enter_context(p)
                stack.enter_context(patch.dict(os.environ, {"XPU_DSA_USE_GATHER_MULTISTREAM": "1"}))
                with self.assertRaisesRegex(RuntimeError, "distinct non-default streams"):
                    self.call_op(**self._make_inputs(), op=fake_op)

    def test_multistream_joins_streams_even_if_op_raises(self):
        _, _, stack, patches = self._patch_cuda_streams(handles=(101, 202))

        def failing_op(side_stream=-1, **kwargs):
            self.events.append(("call_op_raise", side_stream))
            raise ValueError("boom")

        with stack:
            for p in patches:
                stack.enter_context(p)
            stack.enter_context(patch.dict(os.environ, {"XPU_DSA_USE_GATHER_MULTISTREAM": "1"}))
            with self.assertRaisesRegex(ValueError, "boom"):
                self.call_op(**self._make_inputs(fake_cuda=True), op=failing_op)

        self.assertIn(("wait_stream", "s0", "s1"), self.events)
        self.assertIn(("wait_stream", "caller", "s0"), self.events)
        self.assertIn(("record_stream", "indices", "s0"), self.events)
        self.assertIn(("record_stream", "indices", "s1"), self.events)

    def test_all_call_sites_routed_through_helper(self):
        """Ensure neither DSA backend calls sparse_prefill_fwd_opt directly outside the helper."""
        for path in (NSA_PATH, ERNIE55_PATH):
            tree = ast.parse(path.read_text(), filename=str(path))
            direct_calls = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func = node.func
                    if isinstance(func, ast.Attribute) and func.attr in (
                        "sparse_prefill_fwd_opt",
                        "_native_packed_mla",
                    ):
                        direct_calls.append(f"{path.name}:{node.lineno}")
            self.assertEqual(
                direct_calls,
                [],
                f"Direct unguarded call(s) found: {direct_calls}",
            )


if __name__ == "__main__":
    unittest.main()
