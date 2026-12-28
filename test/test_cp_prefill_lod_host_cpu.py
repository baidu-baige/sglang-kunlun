"""CP per-token LoD rebuilt on the host instead of read back.

`_make_cp_prefill_lod` used to read `core_metadata.seq_lens_casual` back to the
host: one stream synchronize per prefill step, measured at ~53 ms every step on
P800 because the host runs a whole layer stack ahead. The vector is a pure
function of the scheduler's host lengths, so these tests pin the rebuild:

* each request contributes [seq_len - extend_len + 1 .. seq_len],
* the fused batch's padding rows are ones,
* CP takes every cp_size-th row from cp_rank,
* the result is trimmed/padded to the query count like the read-back path.
"""

import ast
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "sglang_kunlun/hooks/layers/attention/kunlun_deepseek_v4_backend.py"

FUNCS = ("_cp_lod_host_enabled", "_host_int_list", "_cp_lod_from_host_lengths")


def load_helpers():
    """Load the helpers with exactly the globals the module gives them.

    No `get_parallel` stub: the CP rank/size are parameters, so a helper that
    reaches for a module global the real module happens to miss fails here too
    (that NameError took the prefill server down once).
    """
    tree = ast.parse(SRC.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in FUNCS]
    assert {n.name for n in nodes} == set(FUNCS), sorted(n.name for n in nodes)
    ns = {"os": os, "torch": torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SRC), "exec"), ns)
    return ns


def batch(seq_lens, extend_lens):
    return SimpleNamespace(seq_lens_cpu=seq_lens, extend_seq_lens_cpu=extend_lens)


def reference(seq_lens, extend_lens, total_rows, rank, size, num_queries):
    """The device formula of expand_prefill_causally + the CP slice."""
    values = []
    for seq_len, extend_len in zip(seq_lens, extend_lens):
        values.extend(range(seq_len - extend_len + 1, seq_len + 1))
    values.extend([1] * (total_rows - len(values)))
    local = values[rank::size][:num_queries]
    local.extend([1] * (num_queries - len(local)))
    return local


class CpLodHostTest(unittest.TestCase):
    def check(self, seq_lens, extend_lens, total_rows, num_queries, rank, size=8):
        ns = load_helpers()
        got = ns["_cp_lod_from_host_lengths"](
            batch(seq_lens, extend_lens), total_rows, num_queries, rank, size
        )
        want = reference(seq_lens, extend_lens, total_rows, rank, size, num_queries)
        self.assertEqual(got, want)

    def test_single_request_unpadded(self):
        self.check([13390], [13390], 13390, 1674, rank=3)

    def test_single_request_padded(self):
        # padding rows land between ranks, so the slice must see them
        self.check([13390], [13390], 13392, 1674, rank=3)

    def test_ragged_requests(self):
        self.check([32768, 32703], [32768, 32703], 65472, 8184, rank=5)

    def test_many_requests(self):
        self.check([100, 37, 900], [100, 37, 900], 1040, 130, rank=7)

    def test_cp_size_four(self):
        self.check([50], [50], 50, 13, rank=3, size=4)

    def test_short_batch_padded_to_query_count(self):
        # num_queries larger than the local row count: pad with ones
        self.check([128], [128], 128, 32, rank=7)

    def test_seq_lens_as_cpu_tensor(self):
        """`ForwardBatch.seq_lens_cpu` is a CPU tensor, not a list."""
        ns = load_helpers()
        got = ns["_cp_lod_from_host_lengths"](
            SimpleNamespace(
                seq_lens_cpu=torch.tensor([13390], dtype=torch.int64),
                extend_seq_lens_cpu=[13390],
            ),
            13392,
            1674,
            3,
            8,
        )
        self.assertEqual(got, reference([13390], [13390], 13392, 3, 8, 1674))

    def test_empty_tensor_returns_none(self):
        ns = load_helpers()
        out = ns["_cp_lod_from_host_lengths"](
            SimpleNamespace(
                seq_lens_cpu=torch.tensor([], dtype=torch.int64),
                extend_seq_lens_cpu=[],
            ),
            0,
            1,
            0,
            8,
        )
        self.assertIsNone(out)

    def test_host_int_list(self):
        ns = load_helpers()
        self.assertEqual(ns["_host_int_list"]([1, 2]), [1, 2])
        self.assertEqual(ns["_host_int_list"](torch.tensor([1, 2])), [1, 2])
        self.assertIsNone(ns["_host_int_list"](None))
        self.assertIsNone(ns["_host_int_list"](torch.tensor([])))
        self.assertIsNone(ns["_host_int_list"]([]))

    def test_missing_host_lengths_returns_none(self):
        ns = load_helpers()
        empty = SimpleNamespace(seq_lens_cpu=None, extend_seq_lens_cpu=None)
        self.assertIsNone(ns["_cp_lod_from_host_lengths"](empty, 10, 2, 0, 8))

    def test_env_switch(self):
        ns = load_helpers()
        os.environ["SGLANG_KUNLUN_CP_LOD_HOST"] = "0"
        try:
            self.assertFalse(ns["_cp_lod_host_enabled"]())
        finally:
            os.environ.pop("SGLANG_KUNLUN_CP_LOD_HOST", None)
        self.assertTrue(ns["_cp_lod_host_enabled"]())


if __name__ == "__main__":
    unittest.main()
