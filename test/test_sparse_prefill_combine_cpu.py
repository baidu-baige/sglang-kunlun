"""Scalar-oracle coverage of sparse prefill coordinates, holes and output reuse."""
import ast
import os
from pathlib import Path
import random
import types
import unittest
from unittest import mock

import torch


def load_function():
    path = Path(__file__).resolve().parents[1] / "sglang_kunlun/kernels/kernel_ops.py"
    wanted = {"combine_topk_swa_indices_kunlun", "_owned_rows"}
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in wanted]
    for node in nodes:
        node.decorator_list = []
    namespace = {"torch": torch, "os": os, "_LAST_OWNED_ROWS": None}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["combine_topk_swa_indices_kunlun"]


class SparsePrefillCombineTest(unittest.TestCase):
    def test_coordinates_and_reused_strided_outputs(self):
        combine = load_function()
        rng = random.Random(94122)
        generator = torch.Generator().manual_seed(94122)
        for case in range(100):
            counts = [rng.randrange(5) for _ in range(rng.randrange(1, 5))]
            total = sum(counts)
            n = total + 2  # padding queries must overwrite stale output values
            base = rng.randrange(20)
            starts = [base]
            for count in counts:
                starts.append(starts[-1] + count)
            seq = [rng.randrange(8, 24) for _ in counts]
            gather = [rng.randrange(1, s + 1) for s in seq]
            pos = [rng.randrange(s) for s, count in zip(seq, counts) for _ in range(count)]
            pos += [999, 999]
            topk, window, ratio = rng.randrange(6), rng.randrange(1, 6), rng.randrange(1, 5)
            tops = torch.randint(-1, 12, (n, max(topk, 1)), generator=generator, dtype=torch.int32)
            explicit = case % 2 == 0
            windows = torch.randint(-1, 20, (n, window), generator=generator, dtype=torch.int32)
            lengths = torch.randint(0, window + 1, (n,), generator=generator, dtype=torch.int32)
            cb, sb = [100 * r for r in range(len(seq))], [1000 + 100 * r for r in range(len(seq))]
            width = ((topk + window + 127) // 128) * 128
            output = torch.full((n, width * 2), -99, dtype=torch.int32)[:, ::2]
            out_lens = torch.full((n * 2,), -99, dtype=torch.int32)[::2]
            t = lambda values: torch.tensor(values, dtype=torch.int32)
            actual, actual_lens = combine(
                tops, t(starts), t(pos), t(seq), t(gather), t(cb), t(sb),
                window, ratio, topk, output, out_lens,
                windows if explicit else None, lengths if explicit else None,
            )
            self.assertIs(actual, output)
            self.assertIs(actual_lens, out_lens)
            for row in range(n):
                expected = [-1] * width
                length = 0
                if row < total:
                    request = max(r for r in range(len(counts)) if starts[r] - base <= row)
                    k = min((pos[row] + 1) // ratio, topk)
                    w = int(lengths[row]) if explicit else min(pos[row] + 1, window)
                    for j in range(k):
                        value = int(tops[row, j])
                        expected[j] = value + cb[request] if value >= 0 else -1
                    for j in range(w):
                        if explicit:
                            value = int(windows[row, j])
                            expected[k + j] = value + sb[request] if value >= 0 else -1
                        else:
                            expected[k + j] = (
                                sb[request] + pos[row] - w + 1
                                - (seq[request] - gather[request]) + j
                            )
                    length = k + w
                self.assertEqual(actual[row].tolist(), expected, (case, row))
                self.assertEqual(actual_lens[row].item(), length)

    def test_empty_requests_and_tokens(self):
        combine = load_function()
        empty = torch.empty(0, dtype=torch.int32)
        for rows in (0, 3):
            values, lengths = combine(
                torch.empty((rows, 1), dtype=torch.int32),
                torch.tensor([7], dtype=torch.int32),
                torch.zeros(rows, dtype=torch.int32),
                empty, empty, empty, empty, 128, 1, 0,
            )
            self.assertEqual(values.shape, (rows, 128))
            self.assertTrue((values == -1).all())
            self.assertTrue((lengths == 0).all())


class VendorOpRoutingTest(unittest.TestCase):
    """The XSpeedGate op is taken only where its contract allows it."""

    def setUp(self):
        self.combine = load_function()
        self.calls = []

        def fake(out_indices, out_lens, topk_indices, query_start_loc,
                 query_pos, seq_lens, gather_lens, compressed_base, swa_base,
                 window_size, compress_ratio, topk):
            self.calls.append((out_indices, out_lens, topk_indices,
                               query_start_loc, query_pos, seq_lens,
                               gather_lens, compressed_base, swa_base,
                               window_size, compress_ratio, topk))

        self.fake = fake
        self.n, self.topk, self.window = 6, 4, 2
        self.width = ((self.topk + self.window + 127) // 128) * 128
        t = lambda values: torch.tensor(values, dtype=torch.int32)
        self.topk_indices = t(
            [[0, 1, -1, 2], [1, -1, 3, 0], [2, 2, 2, 2],
             [0, -1, -1, -1], [1, 0, 3, -1], [-1, -1, -1, -1]]
        )
        self.args = dict(
            query_start_loc=t([0, 3, 6]),
            query_pos=t([0, 1, 2, 0, 1, 2]),
            seq_lens=t([3, 3]),
            gather_lens=t([3, 3]),
            compressed_base=t([100, 200]),
            swa_base=t([1000, 2000]),
        )
        self.out_indices = torch.empty((self.n, self.width), dtype=torch.int32)
        self.out_lens = torch.empty(self.n, dtype=torch.int32)

    def call(self, **overrides):
        kwargs = dict(self.args)
        kwargs.update(overrides)
        return self.combine(
            self.topk_indices, kwargs["query_start_loc"], kwargs["query_pos"],
            kwargs["seq_lens"], kwargs["gather_lens"],
            kwargs["compressed_base"], kwargs["swa_base"],
            self.window, 1, self.topk,
            self.out_indices, self.out_lens,
        )

    def patch_op(self, fake=None):
        ns = types.SimpleNamespace(combine_topk_swa_indices=fake or self.fake)
        return mock.patch.object(torch.ops, "xspeedgate_ops", ns, create=True)

    def env(self, value):
        return mock.patch.dict(
            os.environ, {"SGLANG_KUNLUN_FUSED_COMBINE_TOPK": value}
        )

    def test_padding_rows_are_masked_back_to_torch_semantics(self):
        """The vendor op fills padding rows as if they owned a query row; the
        wrapper must restore ``-1`` / length 0 like the torch body does."""

        def vendor_like(out_indices, out_lens, topk_indices, query_start_loc,
                        query_pos, seq_lens, gather_lens, compressed_base,
                        swa_base, window_size, compress_ratio, topk):
            self.calls.append(1)
            out_indices.fill_(7)
            out_lens.fill_(1)
            out_indices[-2:, 0] = int(swa_base[-1])  # the tail rows' "real" slot

        pad = 2
        rows = self.n + pad
        topk_indices = torch.zeros((rows, 1), dtype=torch.int32)
        pos = torch.cat(
            [self.args["query_pos"], torch.zeros(pad, dtype=torch.int32)]
        )
        out_indices = torch.empty((rows, self.width), dtype=torch.int32)
        out_lens = torch.empty(rows, dtype=torch.int32)

        with self.patch_op(vendor_like), self.env("1"):
            self.combine(
                topk_indices, self.args["query_start_loc"], pos,
                self.args["seq_lens"], self.args["gather_lens"],
                self.args["compressed_base"], self.args["swa_base"],
                self.window, 1, 0, out_indices, out_lens,
            )
        self.assertEqual(len(self.calls), 1)
        # Owned rows keep what the op wrote; the tail is back to torch's contract.
        self.assertTrue((out_indices[:self.n] == 7).all())
        self.assertTrue((out_lens[:self.n] == 1).all())
        self.assertTrue((out_indices[self.n:] == -1).all())
        self.assertTrue((out_lens[self.n:] == 0).all())

    def test_no_padding_rows_keeps_the_op_output_untouched(self):
        """Without padding the mask is skipped -- no extra kernels on the hot path."""

        def vendor_like(out_indices, out_lens, *_args):
            self.calls.append(1)
            out_indices.fill_(7)
            out_lens.fill_(1)

        with self.patch_op(vendor_like), self.env("1"):
            out, lens = self.call()
        self.assertEqual(len(self.calls), 1)
        self.assertTrue((out == 7).all())
        self.assertTrue((lens == 1).all())

    def test_default_is_the_op(self):
        # Unset env -> vendor op (the tail mask keeps padding rows bit-exact).
        with self.patch_op(), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_KUNLUN_FUSED_COMBINE_TOPK", None)
            self.call()
        self.assertEqual(len(self.calls), 1)

    def test_supported_layout_uses_one_op_and_forwards_abi(self):
        with self.patch_op(), self.env("1"):
            out, lens = self.call()
        self.assertEqual(len(self.calls), 1)
        self.assertIs(out, self.out_indices)
        self.assertIs(lens, self.out_lens)
        (out_indices, out_lens, topk_indices, qsl, qpos, seq, gather,
         cb, sb, window, ratio, topk) = self.calls[0]
        self.assertIs(out_indices, self.out_indices)
        self.assertIs(out_lens, self.out_lens)
        self.assertIs(topk_indices, self.topk_indices)
        self.assertIs(qsl, self.args["query_start_loc"])
        self.assertIs(qpos, self.args["query_pos"])
        self.assertIs(seq, self.args["seq_lens"])
        self.assertIs(gather, self.args["gather_lens"])
        self.assertIs(cb, self.args["compressed_base"])
        self.assertIs(sb, self.args["swa_base"])
        self.assertEqual((window, ratio, topk), (self.window, 1, self.topk))

    def test_explicit_swa_indices_stay_on_torch(self):
        swa = torch.tensor([[0, 1]] * self.n, dtype=torch.int32)
        lens = torch.full((self.n,), 2, dtype=torch.int32)
        with self.patch_op(), self.env("1"):
            self.combine(
                self.topk_indices, self.args["query_start_loc"],
                self.args["query_pos"], self.args["seq_lens"],
                self.args["gather_lens"], self.args["compressed_base"],
                self.args["swa_base"], self.window, 1, self.topk,
                self.out_indices, self.out_lens, swa, lens,
            )
        self.assertEqual(self.calls, [])
        # Window values land right after each row's top-k prefix (ratio 1).
        top_lens = ((self.args["query_pos"] + 1).clamp_max(self.topk)).tolist()
        bases = [1000] * 3 + [2000] * 3
        for row, (start, base) in enumerate(zip(top_lens, bases)):
            self.assertEqual(
                self.out_indices[row, start:start + 2].tolist(),
                [base, base + 1],
                row,
            )

    def test_non_contiguous_or_non_int32_stay_on_torch(self):
        strided = torch.empty((self.n, self.width * 2), dtype=torch.int32)[:, ::2]
        with self.patch_op(), self.env("1"):
            self.combine(
                self.topk_indices, self.args["query_start_loc"],
                self.args["query_pos"], self.args["seq_lens"],
                self.args["gather_lens"], self.args["compressed_base"],
                self.args["swa_base"], self.window, 1, self.topk,
                strided, self.out_lens,
            )
        self.assertEqual(self.calls, [])

        with self.patch_op(), self.env("1"):
            self.call(query_pos=self.args["query_pos"].to(torch.int64))
        self.assertEqual(self.calls, [])

    def test_kill_switch_and_mismatched_prefix_table_stay_on_torch(self):
        with self.patch_op(), self.env("0"):
            self.call()
        self.assertEqual(self.calls, [])

        with self.patch_op(), self.env("1"):
            self.call(query_start_loc=torch.tensor([0, 3], dtype=torch.int32))
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
