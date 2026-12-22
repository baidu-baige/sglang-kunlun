"""CPU checks for Kunlun paged indexer boundaries, without loading XPU hooks."""

import ast
import functools
import logging
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import torch

PLUGIN = Path(__file__).resolve().parents[1] / "sglang_kunlun"
ATTENTION = PLUGIN / "hooks/layers/attention"


def load_functions(path, names, **globals_):
    """Load only the tested functions, as the full backend imports XPU libraries."""
    nodes = [
        node for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in nodes} == set(names)
    namespace = dict(torch=torch, os=os, Optional=Optional, **globals_)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


class RaggedLogitsBudgetTest(unittest.TestCase):
    def test_chunks_query_rows_within_budget_without_shortening_keys(self):
        seq_len = torch.tensor([8], dtype=torch.int32)
        cu_q = torch.tensor([[0, 5]], dtype=torch.int32)
        cu_k = torch.tensor([[0, 8]], dtype=torch.int32)
        page_table = torch.arange(8, dtype=torch.int32)[None]
        causal_lengths = torch.arange(4, 9, dtype=torch.int32)
        metadata = SimpleNamespace(
            get_page_table_64=lambda: page_table[:, :1],
            get_page_table_1=lambda: page_table,
            get_indexer_seq_len_cpu=lambda: seq_len,
            get_indexer_seq_len=lambda: seq_len,
            get_indexer_kvcache_range=lambda: (
                torch.zeros_like(causal_lengths), causal_lengths
            ),
            get_seqlens_expanded=lambda: causal_lengths,
            topk_lengths=lambda lengths: lengths,
            get_token_to_batch_idx=lambda: torch.zeros_like(causal_lengths),
            get_cu_seqlens_q=lambda: cu_q,
            get_cu_seqlens_q_cpu=lambda: cu_q,
            get_cu_seqlens_k=lambda: cu_k,
            get_cu_seqlens_k_cpu=lambda: cu_k,
            topk_window=False,
        )
        pool = SimpleNamespace(
            page_size=64,
            get_index_k_scale_buffer=lambda **_: (
                torch.zeros((8, 2), dtype=torch.int8), torch.ones((8, 1))
            ),
        )
        indexer = SimpleNamespace(index_topk=1, _get_mqa_logits_budget_bytes=lambda _: 64)
        shapes = []

        def compute_logits(**kwargs):
            shapes.append(tuple(kwargs["logits"].shape))
            torch.testing.assert_close(kwargs["context_k_lens"][0], cu_k.reshape(-1))

        def transform(**kwargs):
            kwargs["dst_page_table"][:, 0].copy_(kwargs["lengths"])

        backend = load_functions(
            ATTENTION / "nsa/kunlun_dsa_indexer.py",
            {"_get_topk_ragged", "chunk_cu_seqlens"},
            ForwardBatch=SimpleNamespace,
            TYPE_CHECKING=False,
            _IS_HIP=False,
            get_token_to_kv_pool=lambda: pool,
            mqa_logits_should_chunk=lambda **kw: (True, kw["get_budget_bytes"]()),
            kunlun_ops=SimpleNamespace(I8_mqa_logits=compute_logits),
        )
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
            seq_lens_cpu=seq_len,
            extend_seq_lens_cpu=[5],
        )
        with (
            patch.object(torch.ops.xspeedgate_ops, "topk_transform", transform, create=True),
            patch.object(
                torch.ops.xspeedgate_ops, "mask_for_I8_mqa_logits",
                lambda **_: None, create=True,
            ),
        ):
            output = backend._get_topk_ragged(
                indexer, False, batch, 0, torch.zeros((5, 1, 2), dtype=torch.int8),
                torch.ones((5, 1)), metadata,
            )
        self.assertEqual(shapes, [(2, 8), (2, 8), (1, 8)])
        torch.testing.assert_close(output[:, 0], causal_lengths)


class PagedTopKSelfcheckTest(unittest.TestCase):
    def test_same_call_repair_and_preserves_environment(self):
        for slots, expect_repair in (
            ([17, 42, -1], True),
            ([17, -1, 23], True),
            ([17, 17, -1], True),
            ([23, 17, -1], False),
        ):
            for use_out in (False, True):
                with self.subTest(slots=slots, use_out=use_out):
                    self.check_output(slots, expect_repair, use_out)

    def check_output(self, slots, expect_repair, use_out):
        flag = "ERNIE55_FUSED_PAGED_TOPK"
        inputs = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
        lengths = torch.tensor([2], dtype=torch.int32)
        table = torch.tensor([[17, 23, 42, 56]], dtype=torch.int32)
        storage = torch.full((3, 3), -77, dtype=torch.int32)
        out = storage[1:2] if use_out else None
        backend = load_functions(
            ATTENTION / "kunlun_nsa_backend.py",
            {"_mark_fused_disabled", "_selfcheck_fused", "_paged_topk_transform"},
            logger=logging.getLogger(__name__),
            _capturing=lambda: False,
            _PAGED_TOPK_FUSED_DISABLED=False,
            _PAGED_TOPK_SELFCHECK_DONE=False,
            _PAGED_TOPK_PATH_SEEN=set(),
        )

        def injected_fused(score, lengths, table, dst, *args, **kwargs):
            dst[0].copy_(torch.tensor(slots))

        with patch.dict(os.environ), patch.object(
            torch.ops.xspeedgate_ops, "topk_transform", injected_fused, create=True
        ):
            os.environ.pop(flag, None)
            result = backend._paged_topk_transform(inputs, lengths, table, 3, None, out=out)
            self.assertNotIn(flag, os.environ)
            expected = [17, 23, -1] if expect_repair else slots
            self.assertEqual(result.tolist(), [expected])
            if use_out:
                self.assertIs(result, out)
                self.assertTrue(torch.all(storage[[0, 2]] == -77))


class PagedChunkCoverageTest(unittest.TestCase):
    def test_chunked_logits_preserve_row_mapping_and_workspace_address(self):
        for bs, verify_width, outer, inner in ((3, 5, 8, 4), (4, 7, 11, 6), (2, 7, 20, 3)):
            with self.subTest(bs=bs, verify_width=verify_width, outer=outer, inner=inner):
                self.check_bucket(bs * verify_width, outer, inner)

    def check_bucket(self, rows, outer, inner):
        width = 9
        lengths = torch.full((rows,), width, dtype=torch.int32)
        block_tables = torch.arange(rows, dtype=torch.int32).view(-1, 1)
        page_table = torch.arange(rows * width, dtype=torch.int32).view(rows, width)
        q = torch.arange(rows, dtype=torch.float32).view(rows, 1, 1)
        workspace = torch.empty((min(rows, outer), 1, width))
        offsets = []

        def gather_paged_scale(**kwargs):
            return kwargs["block_tables"].to(torch.float32)

        def compute_logits(**kwargs):
            query = kwargs["q"]
            scale = kwargs["fused_kv_cache"][1]
            torch.testing.assert_close(query[:, 0], scale)
            assert kwargs["out"].untyped_storage().data_ptr() == workspace.untyped_storage().data_ptr()
            offsets.append(kwargs["out"].storage_offset())
            kwargs["out"].copy_(query + torch.arange(width))

        def paged_topk(scores, lengths, table, topk, cu_seqlens_q, *, aligned_layout, out):
            self.assertTrue(aligned_layout)
            torch.testing.assert_close(scores[:, 0], table[:, 0].float() / width)
            out.copy_(table.gather(1, scores.topk(topk, dim=1).indices))
            return out

        metadata = SimpleNamespace(
            graph_scores_workspace=workspace,
            topk_lengths=lambda x: x,
            paged_topk_lengths=lambda x, aligned: x,
            run_paged_topk=paged_topk,
        )
        run = load_functions(
            ATTENTION / "nsa/kunlun_dsa_indexer.py", {"_get_topk_paged_chunked"},
            kunlun_ops=SimpleNamespace(I8_paged_mqa_logits=compute_logits),
            _SCALE_CHUNK_ROWS=inner, _FOLD_Q127=True, _PREFIX_SINK=0, _DIRECT_TOPK=True,
        )._get_topk_paged_chunked
        with patch.object(
            torch.ops.xspeedgate_ops, "gather_paged_scale", gather_paged_scale, create=True
        ):
            output = run(
                2, q, torch.ones_like(q), lengths, lengths, block_tables, page_table,
                metadata, None, None, 64, 128, outer,
            )
        torch.testing.assert_close(output, page_table[:, -2:].flip(1))
        self.assertIn(inner * width, offsets)


class PageTableBudgetTest(unittest.TestCase):
    def setUp(self):
        self.ops = load_functions(
            PLUGIN / "kernels/kernel_ops.py",
            {"_dsa_write_page_tables", "_dsa_page_table_chunk_config"},
            functools=functools,
        )

    def test_budget_defaults_and_overrides(self):
        config = self.ops._dsa_page_table_chunk_config
        names = (
            "ERNIE55_PAGE_TABLE_SHORT_MAX_COLS",
            "ERNIE55_PAGE_TABLE_SHORT_BUDGET_MIB_ELEMENTS",
            "ERNIE55_PAGE_TABLE_LONG_BUDGET_MIB_ELEMENTS",
        )
        with patch.dict(os.environ):
            for name in names:
                os.environ.pop(name, None)
            self.assertEqual(config(), (131072, 24 * 1024**2, 4 * 1024**2))
            config.cache_clear()
            os.environ.update(zip(names, ("65536", "32", "2")))
            self.assertEqual(config(), (65536, 32 * 1024**2, 2 * 1024**2))
            for name in names:
                with self.subTest(name=name), patch.dict(os.environ, {name: "0"}):
                    config.cache_clear()
                    with self.assertRaisesRegex(ValueError, "must be positive"):
                        config()

    def test_budgets_select_chunk_sizes_on_each_side_of_threshold(self):
        with patch.dict(os.environ, {
            "ERNIE55_PAGE_TABLE_SHORT_MAX_COLS": "65536",
            "ERNIE55_PAGE_TABLE_SHORT_BUDGET_MIB_ELEMENTS": "2",
            "ERNIE55_PAGE_TABLE_LONG_BUDGET_MIB_ELEMENTS": "1",
        }):
            for cols, expected in ((65536, [20]), (65537, [15, 5])):
                source = torch.arange(cols, dtype=torch.int32).unsqueeze(0)
                rows = torch.zeros(20, dtype=torch.int64)
                table = torch.empty((20, cols), dtype=torch.int32)
                with patch.object(torch, "where", wraps=torch.where) as where:
                    self.ops._dsa_write_page_tables(
                        source, torch.tensor([0]), rows, torch.full((20,), cols),
                        table, None, cols, 64,
                    )
                self.assertEqual([call.args[0].shape[0] for call in where.call_args_list], expected)
                torch.testing.assert_close(table, source.expand_as(table))

    def test_aligned_and_unaligned_destination_preserve_live_prefix_and_tail(self):
        write = self.ops._dsa_write_page_tables
        for columns in (65541, 131072, 131073, 524553):
            for source_dtype in (torch.int32, torch.int64):
                with self.subTest(columns=columns, source_dtype=source_dtype):
                    source = torch.arange(2 * (columns + 2), dtype=source_dtype).view(2, -1)
                    request_rows = torch.arange(14) % 2
                    requests = torch.tensor([1, 0])
                    lengths = torch.tensor([columns - 11, columns] * 7)
                    expected = source[requests[request_rows], :columns].to(torch.int32)
                    live = torch.arange(columns)[None, :] < lengths[:, None]
                    for aligned in (False, True):
                        table = torch.full((14, columns + int(aligned)), -2, dtype=torch.int32)
                        real = torch.full((14, (columns + 63) // 64), -3, dtype=torch.int32)
                        with patch.dict(os.environ, {
                            "ERNIE55_ALIGN_GRAPH_TOPK_PAGE_TABLE": str(int(aligned)),
                            "ERNIE55_PAGE_TABLE_SHORT_BUDGET_MIB_ELEMENTS": "3",
                        }):
                            self.ops._dsa_page_table_chunk_config.cache_clear()
                            write(source, requests, request_rows, lengths, table, real, columns, 64)
                        torch.testing.assert_close(table[:, :columns], torch.where(live, expected, -2))
                        self.assertTrue(torch.all(table[:, columns:] == -2))
                        torch.testing.assert_close(
                            real, torch.where(live[:, ::64], expected[:, ::64] // 64, -3)
                        )


if __name__ == "__main__":
    unittest.main()
