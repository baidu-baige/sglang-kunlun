"""Engram id prefetch: the owned-id read-back moves ahead of the layer loop.

`_owned_only_gather` cannot touch the host table before it knows which ids this
shard owns, and `nonzero` makes the device report a data-dependent length, which
drains everything queued behind it. The model now calls `prefetch_ids` right
after hashing (before layer 0), where the queue is nearly empty. These CPU tests
pin the pieces that make that safe:

* the prefetched (positions, owned_rows) equal the inline computation,
* a prefetched entry is consumed exactly once and only for the identical slice,
* a slice mismatch (new batch, rewritten hash buffer) falls back to the inline
  path instead of reusing a stale entry,
* the env switch and the non-host-table path refuse to prefetch.
"""

import ast
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
ENGRAM_SOURCE = ROOT / "sglang_kunlun/hooks/models/dsv41_engram_int8.py"

FUNCS = ("_prefetch_key", "engram_prefetch_ids", "_take_prefetched_ids")


def load_helpers():
    tree = ast.parse(ENGRAM_SOURCE.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in FUNCS]
    assert {n.name for n in nodes} == set(FUNCS), sorted(n.name for n in nodes)
    namespace = {"torch": torch, "os": os, "Optional": object}
    code = compile(ast.Module(body=nodes, type_ignores=[]), str(ENGRAM_SOURCE), "exec")
    exec(code, namespace)
    return namespace


HOOK = load_helpers()


def make_embed(rows=8, row_start=100):
    return SimpleNamespace(
        _int8=True,
        host_table=object(),
        rows=rows,
        row_start=row_start,
        dim=4,
        _id_prefetch=None,
    )


def inline_reference(embed, indices):
    local = indices.reshape(-1) - int(embed.row_start)
    owned = (local >= 0) & (local < int(embed.rows))
    positions = torch.nonzero(owned, as_tuple=True)[0]
    return positions, local[positions].to("cpu", torch.int64)


class PrefetchRoundTripTest(unittest.TestCase):
    def setUp(self):
        os.environ.pop("SGLANG_KUNLUN_ENGRAM_PREFETCH_IDS", None)

    def test_prefetched_equals_inline(self):
        embed = make_embed()
        ids = torch.tensor(
            [100, 99, 107, 108, 104, 50, 1000, 103], dtype=torch.int64
        )
        want_pos, want_rows = inline_reference(embed, ids)
        HOOK["engram_prefetch_ids"](embed, ids, None)
        positions, owned_rows = HOOK["_take_prefetched_ids"](embed, ids)
        self.assertEqual(positions.tolist(), want_pos.tolist())
        self.assertEqual(owned_rows.tolist(), want_rows.tolist())

    def test_consumed_once(self):
        embed = make_embed()
        ids = torch.tensor([100, 101], dtype=torch.int64)
        HOOK["engram_prefetch_ids"](embed, ids, None)
        self.assertIsNotNone(HOOK["_take_prefetched_ids"](embed, ids))
        self.assertIsNone(HOOK["_take_prefetched_ids"](embed, ids))
        self.assertIsNone(embed._id_prefetch)

    def test_other_slice_falls_back(self):
        embed = make_embed()
        ids = torch.tensor([100, 101, 102], dtype=torch.int64)
        HOOK["engram_prefetch_ids"](embed, ids, None)
        other = ids[:2]
        self.assertIsNone(HOOK["_take_prefetched_ids"](embed, other))
        self.assertIsNone(embed._id_prefetch, "a stale entry must not survive")

    def test_rewritten_ids_fall_back(self):
        embed = make_embed()
        ids = torch.tensor([100, 101, 102], dtype=torch.int64)
        HOOK["engram_prefetch_ids"](embed, ids, None)
        with torch.no_grad():
            ids[0] = 105
        self.assertIsNone(HOOK["_take_prefetched_ids"](embed, ids))

    def test_slice_view_matches_like_the_model(self):
        """`hash_ids[:, idx]` twice: same storage, same offset, same entry."""
        embed = make_embed()
        hash_ids = torch.arange(12, dtype=torch.int64).reshape(4, 3) + 100
        HOOK["engram_prefetch_ids"](embed, hash_ids[:, 1], None)
        self.assertIsNotNone(HOOK["_take_prefetched_ids"](embed, hash_ids[:, 1]))

    def test_env_switch_disables_prefetch(self):
        embed = make_embed()
        ids = torch.tensor([100, 101], dtype=torch.int64)
        os.environ["SGLANG_KUNLUN_ENGRAM_PREFETCH_IDS"] = "0"
        try:
            HOOK["engram_prefetch_ids"](embed, ids, None)
        finally:
            os.environ.pop("SGLANG_KUNLUN_ENGRAM_PREFETCH_IDS", None)
        self.assertIsNone(embed._id_prefetch)

    def test_device_table_refuses(self):
        embed = make_embed()
        embed.host_table = None
        ids = torch.tensor([100, 101], dtype=torch.int64)
        HOOK["engram_prefetch_ids"](embed, ids, None)
        self.assertIsNone(embed._id_prefetch)

    def test_empty_or_unaligned_shard_refuses(self):
        embed = make_embed(rows=0)
        HOOK["engram_prefetch_ids"](embed, torch.tensor([100], dtype=torch.int64), None)
        self.assertIsNone(embed._id_prefetch)

    def test_no_owned_rows_prefetch_is_zero_rows(self):
        embed = make_embed()
        ids = torch.tensor([1, 2, 3], dtype=torch.int64)
        HOOK["engram_prefetch_ids"](embed, ids, None)
        positions, owned_rows = HOOK["_take_prefetched_ids"](embed, ids)
        self.assertEqual(positions.numel(), 0)
        self.assertEqual(owned_rows.numel(), 0)


if __name__ == "__main__":
    unittest.main()
