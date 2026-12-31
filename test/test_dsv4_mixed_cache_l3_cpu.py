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
"""CPU unit tests for DSV4.1 mixed-cache L3 scratch error clearing and backoff.

Loads the L3 scratch helpers by AST so the tests run off-device without
importing SGLang or ``torch_xmlir``.
"""

import ast
import contextlib
import logging
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "sglang_kunlun/hooks/layers/attention/kunlun_deepseek_v4_backend.py"

_HELPER_FUNCS = {
    "_clear_cuda_last_error",
    "_call_xpu_malloc",
    "_mixed_cache_l3_buffer",
}


class _FakeDevice:
    def __init__(self, dev, index=None):
        if isinstance(dev, _FakeDevice):
            self.type = dev.type
            self.index = dev.index if index is None else index
        elif isinstance(dev, str) and ":" in dev:
            self.type, idx = dev.split(":", 1)
            self.index = int(idx)
        else:
            self.type = str(dev)
            self.index = index

    def __eq__(self, other):
        return (
            isinstance(other, _FakeDevice)
            and self.type == other.type
            and self.index == other.index
        )

    def __hash__(self):
        return hash((self.type, self.index))


class _FakeTensor:
    def __init__(self, size, ptr=0xDEADBEEF):
        self._size = size
        self._ptr = ptr

    def data_ptr(self):
        return self._ptr


def _make_fake_torch(empty_calls):
    @contextlib.contextmanager
    def _cuda_device(_device):
        yield

    def _empty(nbytes, dtype=None, device=None):
        empty_calls.append((nbytes, dtype, device))
        return _FakeTensor(nbytes, ptr=0x10000000 + len(empty_calls))

    return SimpleNamespace(
        device=_FakeDevice,
        uint8="uint8",
        empty=_empty,
        cuda=SimpleNamespace(
            device=_cuda_device,
            current_device=lambda: 0,
        ),
    )


def _load_l3_helpers(*, req_mb=90, explicit=False, backoff_mb=(80, 64)):
    tree = ast.parse(BACKEND.read_text(), filename=str(BACKEND))
    module = ast.Module(
        body=[
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name in _HELPER_FUNCS
        ],
        type_ignores=[],
    )
    empty_calls = []
    scope = {
        "torch": _make_fake_torch(empty_calls),
        "logger": logging.getLogger(__name__),
        "XPU_MEM_L3": 1,
        "_CUDA_GET_LAST_ERROR": None,
        "_MIXED_CACHE_L3_BYTES": req_mb * 1024 * 1024,
        "_MIXED_CACHE_L3_EXPLICIT": explicit,
        "_MIXED_CACHE_L3_BACKOFF_MB": backoff_mb,
        "_MIXED_CACHE_L3_BUFFERS": {},
    }
    exec(compile(module, str(BACKEND), "exec"), scope)
    return scope, empty_calls


@contextlib.contextmanager
def _fake_torch_xmlir_use_l3():
    use_l3_entered = []

    @contextlib.contextmanager
    def use_l3():
        use_l3_entered.append(True)
        yield

    pkg = types.ModuleType("torch_xmlir")
    xpu = types.ModuleType("torch_xmlir.xpu")
    mem = types.ModuleType("torch_xmlir.xpu.memory")
    mem.use_l3 = use_l3
    xpu.memory = mem
    pkg.xpu = xpu

    saved = {
        name: sys.modules.get(name)
        for name in ("torch_xmlir", "torch_xmlir.xpu", "torch_xmlir.xpu.memory")
    }
    sys.modules["torch_xmlir"] = pkg
    sys.modules["torch_xmlir.xpu"] = xpu
    sys.modules["torch_xmlir.xpu.memory"] = mem
    try:
        yield use_l3_entered
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


class DSV4MixedCacheL3Test(unittest.TestCase):
    def test_call_xpu_malloc_clears_sticky_cuda_error_on_failure(self):
        scope, _ = _load_l3_helpers()
        cleared_calls = []

        def fake_get_last_error():
            cleared_calls.append(True)
            return 2  # cudaErrorMemoryAllocation

        scope["_CUDA_GET_LAST_ERROR"] = fake_get_last_error

        def failing_xpu_malloc(ptr_ref, size, mem_type):
            return -705

        with self.assertRaises(RuntimeError) as ctx:
            scope["_call_xpu_malloc"](failing_xpu_malloc, 90 * 1024 * 1024)

        self.assertEqual(len(cleared_calls), 1)
        self.assertIn("ret=-705", str(ctx.exception))
        self.assertIn("cleared cudaGetLastError=2", str(ctx.exception))

    def test_call_xpu_malloc_does_not_clear_on_success(self):
        scope, _ = _load_l3_helpers()
        cleared_calls = []

        def fake_get_last_error():
            cleared_calls.append(True)
            return 0

        scope["_CUDA_GET_LAST_ERROR"] = fake_get_last_error

        def ok_xpu_malloc(ptr_ref, size, mem_type):
            ptr_ref._obj.value = 0xABC00000
            return 0

        ptr = scope["_call_xpu_malloc"](ok_xpu_malloc, 80 * 1024 * 1024)
        self.assertEqual(ptr, 0xABC00000)
        self.assertEqual(cleared_calls, [])

    def test_default_budget_steps_down_to_on_chip_l3_before_gm_fallback(self):
        scope, empty_calls = _load_l3_helpers(req_mb=90, explicit=False)
        attempts = []

        def fake_xpu_malloc_l3(nbytes):
            attempts.append(nbytes // (1024 * 1024))
            if nbytes > 80 * 1024 * 1024:
                raise RuntimeError("xpu_malloc(XPU_MEM_L3) failed, ret=-705")
            return 0xCAFE0000

        scope["_xpu_malloc_l3"] = fake_xpu_malloc_l3
        stream = SimpleNamespace(cuda_stream=0x1)

        ptr, nbytes = scope["_mixed_cache_l3_buffer"]("cuda:0", stream)
        self.assertEqual(attempts, [90, 80])
        self.assertEqual(ptr, 0xCAFE0000)
        self.assertEqual(nbytes, 80 * 1024 * 1024)
        self.assertEqual(empty_calls, [])

        # Subsequent call returns the cached L3 entry without reallocating.
        ptr2, nbytes2 = scope["_mixed_cache_l3_buffer"]("cuda:0", stream)
        self.assertEqual((ptr2, nbytes2), (0xCAFE0000, 80 * 1024 * 1024))
        self.assertEqual(attempts, [90, 80])

    def test_explicit_env_preserves_sweep_semantics_without_backoff(self):
        scope, empty_calls = _load_l3_helpers(req_mb=90, explicit=True)
        attempts = []

        def always_fail(nbytes):
            attempts.append(nbytes // (1024 * 1024))
            raise RuntimeError("xpu_malloc(XPU_MEM_L3) failed, ret=-705")

        scope["_xpu_malloc_l3"] = always_fail
        stream = SimpleNamespace(cuda_stream=0x1)

        with _fake_torch_xmlir_use_l3() as use_l3_entered:
            ptr, nbytes = scope["_mixed_cache_l3_buffer"]("cuda:0", stream)

        self.assertEqual(attempts, [90])
        self.assertEqual(len(use_l3_entered), 1)
        self.assertEqual(len(empty_calls), 1)
        self.assertEqual(nbytes, 90 * 1024 * 1024)
        self.assertEqual(ptr, 0x10000001)

    def test_gm_fallback_used_when_all_l3_candidates_fail(self):
        scope, empty_calls = _load_l3_helpers(req_mb=90, explicit=False)
        attempts = []

        def always_fail(nbytes):
            attempts.append(nbytes // (1024 * 1024))
            raise RuntimeError("xpu_malloc(XPU_MEM_L3) failed, ret=-705")

        scope["_xpu_malloc_l3"] = always_fail
        stream = SimpleNamespace(cuda_stream=0x1)

        with _fake_torch_xmlir_use_l3() as use_l3_entered:
            ptr, nbytes = scope["_mixed_cache_l3_buffer"]("cuda:0", stream)

        self.assertEqual(attempts, [90, 80, 64])
        self.assertEqual(len(use_l3_entered), 1)
        self.assertEqual(len(empty_calls), 1)
        self.assertEqual(nbytes, 90 * 1024 * 1024)
        self.assertEqual(ptr, 0x10000001)


if __name__ == "__main__":
    unittest.main()
