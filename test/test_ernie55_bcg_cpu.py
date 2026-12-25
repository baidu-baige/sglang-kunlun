"""CPU-only regression checks for ERNIE's prefill graph break hooks."""

import ast
from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref


HOOKS = Path(__file__).resolve().parents[1] / "sglang_kunlun/hooks"
RUNNER = "sglang.srt.model_executor"


def load_hooks(path, names, **dependencies):
    # The source imports the XPU runtime; load just the functions under test.
    path = HOOKS / path
    nodes = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    scope = {"plugin_hook": lambda *a, **kw: lambda fn: fn,
             "HookType": SimpleNamespace(AROUND=None), **dependencies}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return SimpleNamespace(**scope)


class CpuBuffer:
    dtype = "float16"
    device = "cpu"

    def __init__(self, rows):
        self.shape = (rows, 4)
        self.value = None

    def copy_(self, value):
        self.value = value


class Ernie55BCGTest(unittest.TestCase):
    def setUp(self):
        self.captured = SimpleNamespace(request=0, prefix=0)
        self.live = self.captured
        self.replays = []
        self.in_bcg = True

        def record(_enabled):
            def decorate(fn):
                def wrapper(*args):
                    self.replays.append(partial(fn, *args))
                return wrapper
            return decorate

        modules = {
            RUNNER + ".runner_utils.forward_batch":
                SimpleNamespace(get_forward_batch=lambda: self.live),
            RUNNER + ".runner_backend_utils.breakable_cuda_graph":
                SimpleNamespace(
                    is_in_breakable_cuda_graph=lambda: self.in_bcg,
                    eager_on_graph=record,
                ),
            "sglang.srt.runtime_context":
                SimpleNamespace(get_parallel=lambda: SimpleNamespace(attn_cp_size=1)),
        }
        self.enterContext(patch.dict(sys.modules, modules))
        self.mla = load_hooks(
            "models/ernie55.py",
            {"_bcg_mla_output_buffer", "_ernie_mla_forward_bcg_impl",
             "_get_ernie_mla_forward_eager", "ernie_mla_forward_bcg_kunlun"},
            _ernie_mla_forward_eager=None,
            torch=SimpleNamespace(empty_like=lambda buf: CpuBuffer(buf.shape[0])),
        )
        self.compressor = load_hooks(
            "layers/cp/bcg.py",
            {"_forward_core_compressor_impl", "forward_core_compressor_kunlun"},
            _compressor_runs_eager=lambda: self.in_bcg,
        )
        self.compressor.forward_core_compressor_kunlun.__globals__[
            "_eager_forward_core_compressor"
        ] = record(True)(self.compressor._forward_core_compressor_impl)

    def test_mla_break_reads_current_batch_on_every_replay(self):
        attention = self.mla.ernie_mla_forward_bcg_kunlun
        original = lambda layer, pos, x, batch, allocator: (batch.request, batch.prefix)
        owner, x = SimpleNamespace(), CpuBuffer(8)
        output = attention(original, owner, None, x, self.captured, None)
        self.assertIsNone(output.value)
        for request, prefix in ((7, 2048), (2, 8192)):
            self.live = SimpleNamespace(request=request, prefix=prefix)
            self.replays[0]()
            self.assertEqual(output.value, (request, prefix))
        self.in_bcg = False
        self.assertEqual(attention(original, owner, None, x, self.captured, None), (0, 0))

    def test_compressor_break_reads_current_batch_on_every_replay(self):
        compressor = self.compressor.forward_core_compressor_kunlun
        out = CpuBuffer(8)

        def original(owner, x, batch, layer_id, op):
            x.copy_((batch.request, batch.prefix))

        compressor(original, None, out, self.captured, 4, None)
        for request, prefix in ((7, 2048), (2, 8192)):
            self.live = SimpleNamespace(request=request, prefix=prefix)
            self.replays[0]()
            self.assertEqual(out.value, (request, prefix))
        self.in_bcg = False
        compressor(original, None, out, self.captured, 4, None)
        self.assertEqual(out.value, (0, 0))

    def test_smaller_bucket_does_not_release_larger_output(self):
        output = self.mla._bcg_mla_output_buffer
        owner = SimpleNamespace()
        # Model the recorder's non-owning tensor alias.
        larger = weakref.ref(output(owner, CpuBuffer(8)))
        smaller = output(owner, CpuBuffer(4))
        self.assertIsNotNone(larger())
        self.assertIsNot(smaller, larger())
        self.assertIs(output(owner, CpuBuffer(8)), larger())


if __name__ == "__main__":
    unittest.main()
