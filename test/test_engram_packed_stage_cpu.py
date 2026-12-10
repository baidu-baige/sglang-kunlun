"""Packed engram host layout: byte layout, stride-aware gather, numeric parity.

The packed layout interleaves each row as ``[dim int8 | one bf16 scale]`` so
the stage gather needs a single random stream per row.  These CPU tests pin:

* the carving helper reproduces the interleaved byte layout exactly,
* ``engram_gather_kunlun`` with ``row_stride`` matches the torch reference,
* the packed and two-region layouts are bitwise equal for every lookup, and
* the stage's device-side view arithmetic (bf16 view + scale column + mul)
  reproduces the reference dequant exactly.
"""

import ast
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
INT8_SOURCE = ROOT / "sglang_kunlun/hooks/models/dsv41_engram_int8.py"

DIM = 256
STRIDE = DIM + 2


def load_packed_helpers():
    """Load `_packed_views`/`_packed_enabled` without importing the plugin."""
    tree = ast.parse(INT8_SOURCE.read_text())
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in ("_packed_views", "_packed_enabled")
    ]
    assert {n.name for n in nodes} == {"_packed_views", "_packed_enabled"}
    namespace = {"torch": torch, "os": __import__("os")}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(INT8_SOURCE), "exec"), namespace)
    return namespace["_packed_views"], namespace["_packed_enabled"]


def make_tables(n, gen):
    """Random int8 payload [n, DIM] and FINITE bf16 scales [n, 1], deterministic."""
    weight = torch.randint(-128, 128, (n, DIM), dtype=torch.int8, generator=gen)
    # Keep the bf16 exponent in [100, 180) so every scale is finite/non-NaN and
    # torch.equal (NaN != NaN) stays meaningful.
    sign = torch.randint(0, 2, (n,), generator=gen)
    exponent = torch.randint(100, 180, (n,), generator=gen)
    mantissa = torch.randint(0, 128, (n,), generator=gen)
    bits = ((sign << 15) | (exponent << 7) | mantissa).to(torch.int16)
    scales = bits.view(torch.bfloat16).view(n, 1)
    return weight, scales


def two_region_row_bytes(weight, scales):
    """One flat uint8 buffer holding the legacy two-region layout."""
    payload = weight.contiguous().view(torch.uint8).reshape(-1)
    scale_bytes = scales.contiguous().view(torch.uint8).reshape(-1)
    return torch.cat([payload, scale_bytes])


class PackedLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        packed_views, packed_enabled = load_packed_helpers()
        cls.packed_views = staticmethod(packed_views)
        cls.packed_enabled = staticmethod(packed_enabled)

    def setUp(self):
        self.gen = torch.Generator()
        self.gen.manual_seed(11)

    def test_views_reproduce_interleaved_bytes(self):
        n = 17
        weight, scales = make_tables(n, self.gen)
        raw = torch.zeros(n * STRIDE, dtype=torch.uint8)

        w_view, s_view, rows_view, stride = self.packed_views(raw, n, DIM)
        self.assertEqual(stride, STRIDE)
        self.assertEqual(tuple(w_view.shape), (n, DIM))
        self.assertEqual(tuple(s_view.shape), (n, 1))
        self.assertEqual(tuple(rows_view.shape), (n, STRIDE))

        w_view.copy_(weight)
        s_view.copy_(scales)

        # Byte layout: payload at [r*STRIDE, r*STRIDE+DIM), scale right after.
        flat = raw.view(torch.int8).view(n, STRIDE)
        self.assertTrue(torch.equal(flat[:, :DIM], weight))
        self.assertTrue(
            torch.equal(flat[:, DIM:].view(torch.bfloat16).view(n, 1), scales)
        )

    def test_packed_and_two_region_gathers_are_bitwise_equal(self):
        n = 4096
        weight, scales = make_tables(n, self.gen)
        raw = torch.zeros(n * STRIDE, dtype=torch.uint8)
        w_view, s_view, rows_view, _ = self.packed_views(raw, n, DIM)
        w_view.copy_(weight)
        s_view.copy_(scales)

        idx = torch.randint(0, n, (600,), generator=self.gen)

        # Legacy layout gather (torch handles the strided views correctly).
        legacy_w = weight[idx]
        legacy_s = scales[idx]

        packed = rows_view.index_select(0, idx)
        self.assertTrue(torch.equal(packed[:, :DIM], legacy_w))
        self.assertTrue(
            torch.equal(packed[:, DIM:].view(torch.bfloat16).view(-1, 1), legacy_s)
        )

    def test_stage_device_dequant_view_chain(self):
        """The stage's `dev.view(bf16)[:, dim//2] * dev[:, :dim]` arithmetic."""
        n = 512
        weight, scales = make_tables(n, self.gen)
        raw = torch.zeros(n * STRIDE, dtype=torch.uint8)
        w_view, s_view, rows_view, _ = self.packed_views(raw, n, DIM)
        w_view.copy_(weight)
        s_view.copy_(scales)

        idx = torch.randint(0, n, (128,), generator=self.gen)
        dev = rows_view.index_select(0, idx).contiguous()  # what H2D delivers

        got = torch.mul(
            dev[:, :DIM].to(torch.bfloat16),
            dev.view(torch.bfloat16)[:, DIM // 2 : DIM // 2 + 1],
        )
        expected = (weight[idx].float() * scales[idx].float()).to(torch.bfloat16)
        self.assertTrue(torch.equal(got, expected))

    def test_packed_enabled_env_switch(self):
        import os

        old = os.environ.pop("SGLANG_KUNLUN_ENGRAM_PACKED", None)
        try:
            self.assertTrue(self.packed_enabled())  # packed is the default
            for value in ("1", "true", "yes"):
                os.environ["SGLANG_KUNLUN_ENGRAM_PACKED"] = value
                self.assertTrue(self.packed_enabled())
            for value in ("0", "false", "no"):
                os.environ["SGLANG_KUNLUN_ENGRAM_PACKED"] = value
                self.assertFalse(self.packed_enabled())
        finally:
            os.environ.pop("SGLANG_KUNLUN_ENGRAM_PACKED", None)
            if old is not None:
                os.environ["SGLANG_KUNLUN_ENGRAM_PACKED"] = old


class GatherKernelStrideTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sglang_kunlun.kernels import dsv41_low_ratio

        cls.gather = staticmethod(dsv41_low_ratio.engram_gather_kunlun)
        packed_views, _ = load_packed_helpers()
        cls.packed_views = staticmethod(packed_views)

    def setUp(self):
        self.gen = torch.Generator()
        self.gen.manual_seed(13)

    def _reference(self, weight, scales, idx):
        return (weight[idx].float() * scales[idx].float()).to(torch.bfloat16)

    def test_row_stride_reads_packed_layout(self):
        n = 64
        weight, scales = make_tables(n, self.gen)
        raw = torch.zeros(n * STRIDE, dtype=torch.uint8)
        w_view, s_view, _rows, _ = self.packed_views(raw, n, DIM)
        w_view.copy_(weight)
        s_view.copy_(scales)

        idx = torch.randint(0, n, (23,), generator=self.gen)
        out = torch.empty(len(idx), DIM, dtype=torch.bfloat16)
        self.gather(
            w_view.data_ptr(),
            s_view.data_ptr(),
            idx,
            out,
            DIM,
            DIM,
            0,
            n,
            row_stride=STRIDE,
        )
        self.assertTrue(torch.equal(out, self._reference(weight, scales, idx)))

    def test_legacy_two_region_path_unchanged(self):
        """row_stride=0 must keep reading the contiguous two-region layout."""
        n = 64
        weight, scales = make_tables(n, self.gen)
        flat = two_region_row_bytes(weight, scales)
        weight_u8 = flat[: n * DIM]
        scale_u8 = flat[n * DIM :]

        idx = torch.randint(0, n, (23,), generator=self.gen)
        out = torch.empty(len(idx), DIM, dtype=torch.bfloat16)
        self.gather(
            weight_u8.data_ptr(),
            scale_u8.data_ptr(),
            idx,
            out,
            DIM,
            DIM,
            0,
            n,
        )
        self.assertTrue(torch.equal(out, self._reference(weight, scales, idx)))

class PhasedConsumptionOrderTest(unittest.TestCase):
    """Layer 1's H2D must be issued before layer 2's gather is awaited."""

    @staticmethod
    def _small_tables(n, dim, gen):
        weight = torch.randint(-128, 128, (n, dim), dtype=torch.int8, generator=gen)
        sign = torch.randint(0, 2, (n,), generator=gen)
        exponent = torch.randint(100, 180, (n,), generator=gen)
        mantissa = torch.randint(0, 128, (n,), generator=gen)
        bits = ((sign << 15) | (exponent << 7) | mantissa).to(torch.int16)
        return weight, bits.view(torch.bfloat16).view(n, 1)

    def test_h2d_issued_after_only_first_layer_completes(self):
        from types import MethodType

        from sglang_kunlun.hooks.models import dsv41_engram_int8 as int8_mod
        from sglang_kunlun.hooks.models import dsv41_engram_stage as stage_mod

        dim, cols, tokens, n_tab = 64, 24, 32, 2048
        rows = tokens * cols  # 768 >= 256 * 2 -> threads = 2
        gen = torch.Generator()
        gen.manual_seed(29)

        embeds = []
        pins = {"w": [], "s": [], "w_alt": [], "s_alt": []}
        for _slot in range(2):
            weight, scales = self._small_tables(n_tab, dim, gen)
            store = type("E", (), {})()
            store.weight = weight
            store.weight_scale = scales
            embeds.append(store)
            pins["w"].append(torch.zeros(rows, dim, dtype=torch.int8))
            pins["s"].append(torch.zeros(rows, 1, dtype=torch.bfloat16))
            pins["w_alt"].append(torch.zeros(rows, dim, dtype=torch.int8))
            pins["s_alt"].append(torch.zeros(rows, 1, dtype=torch.bfloat16))

        stager = stage_mod.EngramHostStager()
        stager._layers = [(0, embeds[0]), (1, embeds[1])]
        stager._cols = cols
        stager._dim = dim
        stager._max_rows = rows
        stager._gather_threads = 2
        stager._row_gen = [0, 0]
        stager._packed = False
        stager._pin_rows = pins["w"]
        stager._pin_scales = pins["s"]
        stager._pin_rows_alt = pins["w_alt"]
        stager._pin_scales_alt = pins["s_alt"]
        stager._stage = [torch.zeros(rows, dim, dtype=torch.bfloat16) for _ in range(2)]

        events = []

        class FakeFuture:
            def __init__(self, slot):
                self.slot = slot
                self.done = False

            def result(self):
                self.done = True

        class FakePool:
            def __init__(self):
                self.futures = []

            def submit(self, fn, job):
                fut = FakeFuture(job[0])
                self.futures.append(fut)
                fn(job)
                return fut

        fake = FakePool()

        def recorder(slot, gen_, rows_arg, pin_buffers):
            done = [f for f in fake.futures if f.done]
            events.append((slot, sorted({f.slot for f in done}), len(done)))

        old_pool = int8_mod._gather_pool
        old_issue = stage_mod.EngramHostStager._issue_layer_h2d
        int8_mod._gather_pool = lambda _threads: fake
        stage_mod.EngramHostStager._issue_layer_h2d = staticmethod(recorder)
        try:
            ids_host = torch.randint(0, n_tab, (tokens, 2, cols), generator=gen)
            ok = stager._stage_all_on_device(ids_host, rows)
        finally:
            int8_mod._gather_pool = old_pool
            stage_mod.EngramHostStager._issue_layer_h2d = old_issue

        self.assertTrue(ok)
        # Layer 0's H2D sees ONLY layer-0 chunks done; layer 1's sees all four.
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0], (0, [0], 2))
        self.assertEqual(events[1][0:2], (1, [0, 1]))
        self.assertEqual(events[1][2], 4)


@unittest.skipUnless(torch.cuda.is_available(), "requires the XPU/CUDA device")
class MergedPackedWaveDeviceTest(unittest.TestCase):
    """End to end: one wave fills both layers' stages from packed tables."""

    @classmethod
    def setUpClass(cls):
        from sglang_kunlun.hooks.models import dsv41_engram_stage as stage_mod

        cls.stage_mod = stage_mod
        packed_views, _ = load_packed_helpers()
        cls.packed_views = staticmethod(packed_views)

    def test_merged_wave_fills_both_stages(self):
        dim = 256
        stride = dim + 2
        cols = 24
        n_rows = 4096
        tokens = 32
        rows = tokens * cols
        device = torch.device("cuda", torch.cuda.current_device())
        gen = torch.Generator()
        gen.manual_seed(19)

        embeds = []
        tables = []
        legacy = []
        for _slot in range(2):
            weight, scales = make_tables(n_rows, gen)
            raw = torch.zeros(n_rows * stride, dtype=torch.uint8)
            w_view, s_view, rows_view, _ = self.packed_views(raw, n_rows, dim)
            w_view.copy_(weight)
            s_view.copy_(scales)

            class _Embed:
                pass

            embed = _Embed()
            embed.weight = w_view
            embed.weight_scale = s_view
            embed._packed_stride = stride
            embed._packed_rows = rows_view
            embeds.append(embed)
            tables.append(rows_view)
            legacy.append((weight, scales))

        stager = self.stage_mod.EngramHostStager()
        stager._layers = [(0, embeds[0]), (1, embeds[1])]
        stager._cols = cols
        stager._dim = dim
        stager._max_rows = rows
        stager._gather_threads = 2
        stager._row_gen = [0, 0]
        stager._packed = True
        stager._packed_stride = stride
        stager._packed_tables = tables
        stager._stage = [
            torch.zeros(rows, dim, dtype=torch.bfloat16, device=device) for _ in range(2)
        ]
        stager._pin_packed = [
            torch.zeros(rows, stride, dtype=torch.int8).pin_memory() for _ in range(2)
        ]
        stager._pin_packed_alt = [
            torch.zeros(rows, stride, dtype=torch.int8).pin_memory() for _ in range(2)
        ]
        stager._dev_packed = [
            torch.zeros(rows, stride, dtype=torch.int8, device=device) for _ in range(2)
        ]
        stager._dev_packed_alt = [
            torch.zeros(rows, stride, dtype=torch.int8, device=device) for _ in range(2)
        ]

        ids_host = torch.randint(0, n_rows, (tokens, 2, cols), generator=gen)
        self.assertTrue(stager._stage_all_on_device(ids_host, rows))
        torch.cuda.synchronize()

        for slot in range(2):
            weight, scales = legacy[slot]
            flat = ids_host[:, slot, :].reshape(-1)
            expected = (weight[flat].float() * scales[flat].float()).to(torch.bfloat16)
            got = stager._stage[slot].cpu()
            self.assertTrue(torch.equal(got, expected), f"layer {slot} mismatch")
        # One wave per layer advanced each generation exactly once.
        self.assertEqual(stager._row_gen, [1, 1])

    def test_merged_wave_legacy_layout(self):
        """The merged wave must keep the two-region path bitwise identical."""
        dim = 256
        cols = 24
        n_rows = 4096
        tokens = 32
        rows = tokens * cols
        device = torch.device("cuda", torch.cuda.current_device())
        gen = torch.Generator()
        gen.manual_seed(23)

        embeds = []
        legacy = []
        for _slot in range(2):
            weight, scales = make_tables(n_rows, gen)

            class _Embed:
                pass

            embed = _Embed()
            embed.weight = weight
            embed.weight_scale = scales
            embeds.append(embed)
            legacy.append((weight, scales))

        stager = self.stage_mod.EngramHostStager()
        stager._layers = [(0, embeds[0]), (1, embeds[1])]
        stager._cols = cols
        stager._dim = dim
        stager._max_rows = rows
        stager._gather_threads = 2
        stager._row_gen = [0, 0]
        stager._packed = False
        stager._stage = [
            torch.zeros(rows, dim, dtype=torch.bfloat16, device=device) for _ in range(2)
        ]
        stager._pin_rows = [
            torch.zeros(rows, dim, dtype=torch.int8).pin_memory() for _ in range(2)
        ]
        stager._pin_scales = [
            torch.zeros(rows, 1, dtype=torch.bfloat16).pin_memory() for _ in range(2)
        ]
        stager._pin_rows_alt = [
            torch.zeros(rows, dim, dtype=torch.int8).pin_memory() for _ in range(2)
        ]
        stager._pin_scales_alt = [
            torch.zeros(rows, 1, dtype=torch.bfloat16).pin_memory() for _ in range(2)
        ]
        stager._dev_rows = [
            torch.zeros(rows, dim, dtype=torch.int8, device=device) for _ in range(2)
        ]
        stager._dev_scales = [
            torch.zeros(rows, 1, dtype=torch.bfloat16, device=device) for _ in range(2)
        ]
        stager._dev_rows_alt = [
            torch.zeros(rows, dim, dtype=torch.int8, device=device) for _ in range(2)
        ]
        stager._dev_scales_alt = [
            torch.zeros(rows, 1, dtype=torch.bfloat16, device=device) for _ in range(2)
        ]

        ids_host = torch.randint(0, n_rows, (tokens, 2, cols), generator=gen)
        self.assertTrue(stager._stage_all_on_device(ids_host, rows))
        torch.cuda.synchronize()

        for slot in range(2):
            weight, scales = legacy[slot]
            flat = ids_host[:, slot, :].reshape(-1)
            expected = (weight[flat].float() * scales[flat].float()).to(torch.bfloat16)
            self.assertTrue(
                torch.equal(stager._stage[slot].cpu(), expected), f"layer {slot}"
            )
        self.assertEqual(stager._row_gen, [1, 1])

    def test_stage_all_declines_without_scale(self):
        stager = self.stage_mod.EngramHostStager()
        embed = type("E", (), {})()
        embed.weight = torch.zeros(8, 256, dtype=torch.int8)
        stager._layers = [(0, embed)]
        declined = stager._stage_all_on_device(
            torch.zeros(4, 1, 24, dtype=torch.int64), 96
        )
        self.assertFalse(declined)
        self.assertEqual(stager._row_gen, [])
if __name__ == "__main__":
    unittest.main()
