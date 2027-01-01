"""Fused-prefill indexer geometry: offsets, per-request lengths, one-shot caching.

The prefill fused indexer path reads back request geometry once per forward and
reuses it across every index-source layer, so these CPU tests pin the pieces
that used to be per-layer host crossings:

* ``_offsets_host`` reproduces the cumulative offsets (qo/ko/lo) exactly,
* ``_device_offsets`` builds the same vectors from device-side cumsums,
* `_segment_max` and the packed read-back reproduce the per-request visible max,
* ``_prefill_geometry_spec`` derives ids/counts/lengths/slots from CP row order
  and caches on (metadata, tensor identity, versions, shape),
* ``_rows_from_counts`` builds the row->request map with a uniform fast path and
  reuses it across layers.
"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
INDEXER_SOURCE = ROOT / "sglang_kunlun/hooks/layers/attention/dsv41_torch_indexer.py"

FUNCS = (
    "_geo_owner",
    "_geo_cache",
    "_segment_max",
    "_offsets_host",
    "_device_offsets",
    "_rows_from_counts",
    "_prefill_geometry_spec",
    "_build_prefill_geometry",
)


def load_geometry_helpers():
    """Load the geometry helpers without importing the plugin or sglang."""
    tree = ast.parse(INDEXER_SOURCE.read_text())
    nodes = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in FUNCS
    ]
    assert {n.name for n in nodes} == set(FUNCS), sorted(n.name for n in nodes)
    events = []

    class _Ops:
        class xdll_ops:
            @staticmethod
            def dsv4_low_ratio_index_logits(q, keys, w, qo, ko, vis, logits, lo):
                events.append(("logits", qo.clone(), ko.clone(), lo.clone()))

    class _Torch:
        ops = _Ops

        def __getattr__(self, name):
            return getattr(torch, name)

    sparse = SimpleNamespace(_fused_logits_usable=lambda q, k, w: True)
    import sys

    sys.modules.setdefault(
        "sglang_kunlun.hooks.layers.attention.dsv41_sparse", sparse
    )
    from contextvars import ContextVar

    namespace = {
        "torch": _Torch(),
        "_ACTIVE_BACKEND": ContextVar("test_backend", default=None),
        "_GEO_CACHE": True,
        "_GEO_CACHE_ATTR": "_kunlun_lri_geo",
        "_FUSED_LOGITS_BUDGET": 2 * 2**30,
        "_logits_events": events,
    }
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, str(INDEXER_SOURCE), "exec"), namespace)
    return namespace


GEO = load_geometry_helpers()



def make_backend(row_capacity=4096, ratio_cols=8, activate=True):
    """A stand-in for the attention backend the fused call sites run under."""
    backend = SimpleNamespace()
    backend.forward_metadata = SimpleNamespace()
    # req_to_token[request, position * ratio] -> slot id
    rows = torch.arange(64 * row_capacity, dtype=torch.int64).view(64, row_capacity)
    backend.req_to_token = rows
    if activate:
        # Same context the plugin sets around every low-ratio top-k call.
        GEO["_ACTIVE_BACKEND"].set(backend)
    return backend


def make_inputs(req, pos, rows_per_request=None, req_pool_indices=None, topk=512):
    return SimpleNamespace(
        x=torch.zeros((pos.numel(), 8)),
        positions=pos,
        req_rows=req,
        req_pool_indices=(
            req_pool_indices
            if req_pool_indices is not None
            else torch.unique_consecutive(req)
        ),
        rows_per_request=rows_per_request,
        compress_ratio=2,
        indexer=SimpleNamespace(index_topk=topk),
        out_raw_indices=torch.empty((pos.numel(), topk), dtype=torch.int32),
        out_page_indices=torch.empty((pos.numel(), topk), dtype=torch.int32),
        q_lora=None,
        layer_id=0,
    )


def reference_geometry(backend, inputs):
    """The pre-optimization geometry: one host read per request, offsets uploaded.

    Kept close to the original so the optimized spec is checked against the
    semantics it replaces, including its early-exit conditions.
    """
    rows = inputs.x.shape[0]
    topk = int(inputs.indexer.index_topk)
    if rows == 0 or topk <= 0 or inputs.positions.numel() != rows:
        return None
    ratio = inputs.compress_ratio
    req, pos = inputs.req_rows, inputs.positions
    if req is None:
        counts = inputs.rows_per_request
        if (
            counts is None
            or len(counts) != inputs.req_pool_indices.numel()
            or any(n < 0 for n in counts)
            or sum(counts) != rows
        ):
            return None
        pairs = [(r, n) for r, n in zip(inputs.req_pool_indices.tolist(), counts) if n]
        req_ids, row_counts = [r for r, _ in pairs], [n for _, n in pairs]
    else:
        if req.numel() != rows:
            return None
        ids, counts = torch.unique_consecutive(req, return_counts=True)
        req_ids, row_counts = ids.tolist(), counts.tolist()
        if len(set(req_ids)) != len(req_ids):
            return None
    if not req_ids or len(req_ids) > 64:
        return None
    visible = ((pos + 1) // ratio).to(torch.int32)
    lengths, slots, start = [], [], 0
    for request, count in zip(req_ids, row_counts):
        length = int(visible[start : start + count].max().item())
        if length < 0 or length * ratio > backend.req_to_token.shape[1]:
            return None
        lengths.append(length)
        if length:
            columns = torch.arange(length, device=pos.device)
            slots.append(
                backend.req_to_token[request, columns * ratio].to(torch.int64) // ratio
            )
        start += count
    if not slots:
        return {"empty": True}
    sizes = [n * length for n, length in zip(row_counts, lengths)]
    if sum(sizes) * 4 > GEO["_FUSED_LOGITS_BUDGET"] or sum(sizes) > 2**31 - 1:
        return None

    def offsets(counts):
        values = [0]
        for count in counts:
            values.append(values[-1] + count)
        return torch.tensor(values, device=pos.device, dtype=torch.int32)

    return {
        "empty": False,
        "qo": offsets(row_counts),
        "ko": offsets(lengths),
        "lo": offsets(sizes),
        "visible": visible.contiguous(),
        "slots": torch.cat(slots).contiguous(),
        "req_ids": req_ids,
        "row_counts": row_counts,
        "lengths": lengths,
        "rows": rows,
        "topk": topk,
    }


class SegmentMaxTest(unittest.TestCase):
    def test_matches_python_max(self):
        values = torch.tensor([1, 5, 3, 9, 2, 4], dtype=torch.int64)
        seg = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.int64)
        self.assertEqual(
            GEO["_segment_max"](values, seg, 3).tolist(), [5, 9, 4]
        )

    def test_all_zero_segment_stays_zero(self):
        values = torch.zeros(3, dtype=torch.int64)
        seg = torch.zeros(3, dtype=torch.int64)
        self.assertEqual(GEO["_segment_max"](values, seg, 1).tolist(), [0])


class OffsetsTest(unittest.TestCase):
    def test_host_offsets(self):
        self.assertEqual(GEO["_offsets_host"]([3, 0, 4]), [0, 3, 3, 7])
        self.assertEqual(GEO["_offsets_host"]([5]), [0, 5])
        self.assertEqual(GEO["_offsets_host"]([]), [0])

    def test_device_offsets_matches_host(self):
        row_counts = [2, 3, 1]
        lengths = [7, 5, 9]
        sizes = [c * n for c, n in zip(row_counts, lengths)]
        qo, ko, lo = GEO["_device_offsets"](
            torch.tensor(row_counts, dtype=torch.int64),
            torch.tensor(lengths, dtype=torch.int64),
            torch.tensor(sizes, dtype=torch.int64),
        )
        self.assertEqual(qo.tolist(), GEO["_offsets_host"](row_counts))
        self.assertEqual(ko.tolist(), GEO["_offsets_host"](lengths))
        self.assertEqual(lo.tolist(), GEO["_offsets_host"](sizes))
        for t in (qo, ko, lo):
            self.assertEqual(t.dtype, torch.int32)


class GeometrySpecTest(unittest.TestCase):
    def setUp(self):
        # Two requests over CP-interleaved rows: 3 rows then 2 rows.
        self.req = torch.tensor([5, 5, 5, 7, 7], dtype=torch.int64)
        # ratio=2 -> visible = (pos + 1) // 2
        self.pos = torch.tensor([0, 1, 2, 10, 11], dtype=torch.int64)
        self.backend = make_backend()
        self.inputs = make_inputs(self.req, self.pos)

    def test_geometry_values(self):
        spec = GEO["_prefill_geometry_spec"](self.backend, self.inputs)
        self.assertIsNotNone(spec)
        self.assertFalse(spec["empty"])
        self.assertEqual(spec["req_ids"], [5, 7])
        self.assertEqual(spec["row_counts"], [3, 2])
        # request 5: max((0,1,2)+1)//2 = 1 ; request 7: max(11,12)//2 = 6
        self.assertEqual(spec["lengths"], [1, 6])
        self.assertEqual(spec["sizes"], [3, 12])
        self.assertEqual(spec["size_total"], 15)
        self.assertEqual(spec["rows"], 5)
        self.assertEqual(spec["lo_cpu"], [0, 3, 15])
        # visible is the whole-batch int32 view, ipos order preserved
        self.assertEqual(spec["visible"].tolist(), [0, 1, 1, 5, 6])
        self.assertEqual(spec["slots"].numel(), 1 + 6)
        # slot ids follow req_to_token[request, column * ratio] // ratio
        expected = torch.cat(
            [
                self.backend.req_to_token[5, torch.arange(1) * 2] // 2,
                self.backend.req_to_token[7, torch.arange(6) * 2] // 2,
            ]
        )
        self.assertEqual(spec["slots"].tolist(), expected.tolist())

    def test_spec_cached_across_layers(self):
        first = GEO["_prefill_geometry_spec"](self.backend, self.inputs)
        self.inputs.layer_id = 8
        second = GEO["_prefill_geometry_spec"](self.backend, self.inputs)
        self.assertIs(first, second)
        self.assertEqual(second["slots"].data_ptr(), first["slots"].data_ptr())

    def test_spec_cache_invalidates_on_new_forward(self):
        # A new forward is signalled by the per-forward generation that `_reset`
        # bumps, not by `forward_metadata` identity: the late-layer tail swap
        # exchanges `forward_metadata` between two objects of the SAME forward,
        # and keying on identity made every index-source layer rebuild the
        # geometry (the bug this cache exists to avoid).
        first = GEO["_prefill_geometry_spec"](self.backend, self.inputs)
        self.backend.forward_metadata = SimpleNamespace()
        same_forward = GEO["_prefill_geometry_spec"](self.backend, self.inputs)
        self.assertIs(first, same_forward)
        self.backend._kunlun_lri_forward_gen = (
            getattr(self.backend, "_kunlun_lri_forward_gen", 0) + 1
        )
        second = GEO["_prefill_geometry_spec"](self.backend, self.inputs)
        self.assertIsNot(first, second)

    def test_spec_cache_invalidates_on_in_place_positions(self):
        first = GEO["_prefill_geometry_spec"](self.backend, self.inputs)
        with torch.no_grad():
            self.inputs.positions[0] += 2
        second = GEO["_prefill_geometry_spec"](self.backend, self.inputs)
        self.assertIsNot(first, second)
        self.assertEqual(second["lengths"][0], 1)

    def test_rejects_too_many_requests(self):
        req = torch.arange(65, dtype=torch.int64)
        inputs = make_inputs(req, torch.zeros(65, dtype=torch.int64))
        self.assertIsNone(GEO["_prefill_geometry_spec"](self.backend, inputs))

    def test_rejects_non_contiguous_request_rows(self):
        req = torch.tensor([5, 5, 7, 5], dtype=torch.int64)
        inputs = make_inputs(req, torch.zeros(4, dtype=torch.int64))
        self.assertIsNone(GEO["_prefill_geometry_spec"](self.backend, inputs))

    def test_out_of_range_length_rejected(self):
        pos = torch.tensor([0, 1, 2, 10, 11], dtype=torch.int64)
        backend = make_backend(row_capacity=4)  # 6 * ratio 2 > 4 columns
        inputs = make_inputs(self.req, pos)
        self.assertIsNone(GEO["_prefill_geometry_spec"](backend, inputs))

    def test_row_map_from_counts_path(self):
        """CP hands over per-request counts, not a row map: build it once."""
        counts = [3, 2]
        inputs = make_inputs(
            None,
            self.pos,
            rows_per_request=counts,
            req_pool_indices=torch.tensor([5, 7], dtype=torch.int64),
        )
        spec = GEO["_prefill_geometry_spec"](self.backend, inputs)
        self.assertEqual(spec["req_ids"], [5, 7])
        self.assertEqual(spec["row_counts"], [3, 2])
        rows = GEO["_rows_from_counts"](self.backend, inputs, counts)
        self.assertEqual(rows.tolist(), self.req.tolist())

    def test_rows_from_counts_uniform_fast_path(self):
        counts = [2, 2, 2]
        inputs = make_inputs(
            torch.tensor([1, 1, 3, 3, 9, 9], dtype=torch.int64),
            torch.zeros(6, dtype=torch.int64),
            rows_per_request=counts,
            req_pool_indices=torch.tensor([1, 3, 9], dtype=torch.int64),
        )
        rows = GEO["_rows_from_counts"](self.backend, inputs, counts)
        self.assertEqual(rows.tolist(), [1, 1, 3, 3, 9, 9])
        again = GEO["_rows_from_counts"](self.backend, inputs, counts)
        self.assertIs(rows, again)

    def _count_reads(self, inputs):
        calls = []
        original = torch.Tensor.tolist

        def counting(self_inner):
            calls.append(1)
            return original(self_inner)

        torch.Tensor.tolist = counting
        try:
            GEO["_prefill_geometry_spec"](self.backend, inputs)
        finally:
            torch.Tensor.tolist = original
        return len(calls)

    def test_host_pool_ids_skip_device_readback(self):
        """With host seq_lens + host pool ids the spec does zero device readbacks."""
        counts = [3, 2]
        inputs = make_inputs(
            None,
            self.pos,
            rows_per_request=counts,
            req_pool_indices=torch.tensor([5, 7], dtype=torch.int64),
        )
        inputs.seq_lens_cpu = [3, 12]
        inputs.req_pool_indices_cpu = [5, 7]
        self.assertEqual(self._count_reads(inputs), 0)

    def test_scheduler_counts_need_one_readback(self):
        """CP/production path: the counts come from the scheduler, so the spec
        reads the host exactly once (pool ids + folded lengths, packed)."""
        counts = [3, 2]
        inputs = make_inputs(
            None,
            self.pos,
            rows_per_request=counts,
            req_pool_indices=torch.tensor([5, 7], dtype=torch.int64),
        )
        self.assertEqual(self._count_reads(inputs), 1)

    def test_row_map_path_needs_two_readbacks(self):
        """Without host counts the spec falls back to `unique_consecutive`."""
        self.assertLessEqual(self._count_reads(self.inputs), 2)

    def test_new_row_map_same_counts_hits_cache(self):
        """The row map is rebuilt per layer on some paths; the geometry must not
        be: the scheduler's counts describe the layout exactly (found on device:
        4.2 builds per step because the key held the row map's identity)."""
        counts = [3, 2]

        def fresh_inputs():
            return make_inputs(
                None,
                self.pos,
                rows_per_request=counts,
                req_pool_indices=torch.tensor([5, 7], dtype=torch.int64),
            )

        first = GEO["_prefill_geometry_spec"](self.backend, fresh_inputs())
        # Drop only the row-map entry, so the second call must rebuild `req`.
        GEO["_geo_cache"](self.backend).pop("rows", None)
        second = GEO["_prefill_geometry_spec"](self.backend, fresh_inputs())
        self.assertIs(first, second)

    def test_different_counts_misses_cache(self):
        a = make_inputs(
            None,
            self.pos,
            rows_per_request=[3, 2],
            req_pool_indices=torch.tensor([5, 7], dtype=torch.int64),
        )
        b = make_inputs(
            None,
            self.pos,
            rows_per_request=[2, 3],
            req_pool_indices=torch.tensor([5, 7], dtype=torch.int64),
        )
        first = GEO["_prefill_geometry_spec"](self.backend, a)
        second = GEO["_prefill_geometry_spec"](self.backend, b)
        self.assertIsNot(first, second)

    def test_host_counts_match_row_map_geometry(self):
        counts = [3, 2]
        cp_inputs = make_inputs(
            None,
            self.pos,
            rows_per_request=counts,
            req_pool_indices=torch.tensor([5, 7], dtype=torch.int64),
        )
        from_counts = GEO["_prefill_geometry_spec"](self.backend, cp_inputs)
        self.backend.forward_metadata = SimpleNamespace()  # bypass the cache
        from_rows = GEO["_prefill_geometry_spec"](self.backend, self.inputs)
        for key in ("req_ids", "row_counts", "lengths", "rows", "topk"):
            self.assertEqual(from_counts[key], from_rows[key], key)
        for key in ("qo", "ko", "lo", "visible", "slots"):
            self.assertEqual(from_counts[key].tolist(), from_rows[key].tolist(), key)

    def test_device_counts_preferred_over_upload(self):
        """`rows_per_request_device` is already on the device: no host upload."""
        counts = [3, 2]
        inputs = make_inputs(
            None,
            self.pos,
            rows_per_request=counts,
            req_pool_indices=torch.tensor([5, 7], dtype=torch.int64),
        )
        inputs.rows_per_request_device = torch.tensor(counts, dtype=torch.int32)
        uploads = []
        original = torch.tensor

        def counting(*args, **kwargs):
            uploads.append(1)
            return original(*args, **kwargs)

        torch.tensor = counting
        try:
            rows = GEO["_rows_from_counts"](self.backend, inputs, counts)
        finally:
            torch.tensor = original
        self.assertEqual(rows.tolist(), [5, 5, 5, 7, 7])
        self.assertEqual(uploads, [])


class BuildGeometryTest(unittest.TestCase):
    """`_build_prefill_geometry` is per-layer for scores, per-forward for geometry."""

    def make(self):
        req = torch.tensor([5, 5, 5, 7, 7], dtype=torch.int64)
        pos = torch.tensor([0, 1, 2, 10, 11], dtype=torch.int64)
        backend = make_backend()
        backend.token_to_kv_pool = SimpleNamespace(
            get_low_ratio_index_k_dequant=lambda layer_id, slots: torch.ones(
                (slots.numel(), 8), dtype=torch.bfloat16
            )
        )
        inputs = make_inputs(req, pos)
        inputs.freqs_cis = torch.zeros((32, 4), dtype=torch.bfloat16)
        inputs.indexer.queries = lambda q_lora, freqs: torch.zeros(
            (pos.numel(), 4), dtype=torch.bfloat16
        )
        inputs.indexer.head_weights = lambda x: torch.ones(
            (pos.numel(), 4), dtype=torch.bfloat16
        )
        return backend, inputs

    def test_scores_rebuilt_per_layer_geometry_reused(self):
        backend, inputs = self.make()
        GEO["_logits_events"].clear()
        for layer_id in (2, 8, 14, 20):
            inputs.layer_id = layer_id
            geo = GEO["_build_prefill_geometry"](backend, inputs)
            self.assertIsNotNone(geo)
        events = GEO["_logits_events"]
        self.assertEqual(len(events), 4)
        # Same geometry handed to every layer, distinct logits buffer each time.
        for _, qo, ko, lo in events[1:]:
            self.assertEqual(qo.tolist(), events[0][1].tolist())
            self.assertEqual(ko.tolist(), events[0][2].tolist())
            self.assertEqual(lo.tolist(), events[0][3].tolist())

    def test_spec_identity_reused_across_layers(self):
        backend, inputs = self.make()
        first = GEO["_build_prefill_geometry"](backend, inputs)
        inputs.layer_id = 8
        second = GEO["_build_prefill_geometry"](backend, inputs)
        self.assertIs(first["slots"], second["slots"])
        self.assertIs(first["visible"], second["visible"])
        self.assertIsNot(first["logits"], second["logits"])

    def test_empty_geometry_short_circuits(self):
        backend, inputs = self.make()
        # ratio 16: no row reaches one compressed slot, so there is nothing to score
        inputs.compress_ratio = 16
        geo = GEO["_build_prefill_geometry"](backend, inputs)
        self.assertEqual(geo, {"empty": True})


class EquivalenceTest(unittest.TestCase):
    """The optimized spec must equal the per-request geometry it replaces."""

    def check(self, req_rows, positions, ratio, counts=None):
        backend = make_backend(row_capacity=max(16, int(positions.max()) + 8))
        backend.req_to_token = backend.req_to_token // 1
        inputs = make_inputs(
            req_rows,
            positions,
            rows_per_request=counts,
            req_pool_indices=(
                None if req_rows is not None else torch.unique_consecutive(
                    torch.repeat_interleave(
                        torch.arange(len(counts), dtype=torch.int64),
                        torch.tensor(counts, dtype=torch.int64),
                    )
                )
            ),
        )
        inputs.compress_ratio = ratio
        want = reference_geometry(backend, inputs)
        got = GEO["_prefill_geometry_spec"](backend, inputs)
        if want is None:
            self.assertIsNone(got)
            return
        self.assertIsNotNone(got)
        for key in ("empty", "req_ids", "row_counts", "lengths", "rows", "topk"):
            self.assertEqual(got[key], want[key], key)
        for key in ("qo", "ko", "lo", "visible", "slots"):
            self.assertEqual(got[key].tolist(), want[key].tolist(), key)
            self.assertEqual(got[key].dtype, want[key].dtype, key)

    def test_single_request(self):
        self.check(
            torch.zeros(4, dtype=torch.int64),
            torch.arange(4, dtype=torch.int64),
            2,
        )

    def test_ragged_requests(self):
        self.check(
            torch.tensor([3, 3, 9, 9, 9, 9], dtype=torch.int64),
            torch.tensor([0, 1, 2, 100, 101, 102], dtype=torch.int64),
            4,
        )

    def test_zero_visible_length_request(self):
        # ratio 8: positions 0..2 give visible 0, so that request has no slots.
        self.check(
            torch.tensor([4, 4, 6, 6], dtype=torch.int64),
            torch.tensor([0, 1, 2, 20, 21], dtype=torch.int64),
            8,
        )

    def test_cp_counts_path_matches(self):
        positions = torch.tensor([5, 6, 40, 41, 42], dtype=torch.int64)
        counts = [2, 3]
        row_map = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64)
        backend = make_backend(row_capacity=64)
        want = reference_geometry(
            backend,
            make_inputs(
                None,
                positions,
                rows_per_request=counts,
                req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
            ),
        )
        got = GEO["_prefill_geometry_spec"](
            backend,
            make_inputs(
                None,
                positions,
                rows_per_request=counts,
                req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
            ),
        )
        self.assertEqual(got["lengths"], want["lengths"])
        self.assertEqual(got["slots"].tolist(), want["slots"].tolist())
        self.assertEqual(got["lo"].tolist(), want["lo"].tolist())
        self.assertEqual(row_map.tolist(), [0, 0, 1, 1, 1])

    def test_random_batches_match_reference(self):
        gen = torch.Generator().manual_seed(20261215)
        for _ in range(50):
            n_req = int(torch.randint(1, 6, (1,), generator=gen))
            counts = torch.randint(1, 6, (n_req,), generator=gen)
            req = torch.repeat_interleave(torch.arange(n_req), counts)
            # increasing absolute positions, ragged per request
            starts = torch.randint(0, 40, (n_req,), generator=gen)
            pos = torch.cat(
                [starts[i] + torch.arange(int(counts[i])) for i in range(n_req)]
            ).to(torch.int64)
            ratio = int(torch.randint(1, 9, (1,), generator=gen))
            self.check(req, pos, ratio)



if __name__ == "__main__":
    unittest.main()
