# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
from unittest import mock

import torch

from sglang_kunlun.kernels.kernel_ops import KernelLauncher, assign_draft_cache_locs_page_size_1
from sglang_kunlun.kernels.mtp_hook import assign_draft_cache_locs_contiguous
from sglang_kunlun.kernels.sgl_kernel_kunlun.speculative import verify_tree_greedy


def test_verify_greedy_native_dispatch_preserves_inplace_outputs():
    outputs = (torch.full((3,), -1, dtype=torch.int32),
               torch.full((1, 3), -1, dtype=torch.int32),
               torch.zeros(1, dtype=torch.int32))
    inputs = (torch.tensor([[0, 7, 8]]), torch.tensor([[0, 1, 2]]),
              torch.tensor([[1, -1, -1]]), torch.tensor([[-1, 2, -1]]),
              torch.tensor([[8, 9, 10]]))
    names = ("predicts", "accept_index", "accept_token_num", "candidates",
             "retrive_index", "retrive_next_token", "retrive_next_sibling", "target_predict")
    golden = tuple(t.clone() for t in outputs)
    with mock.patch.object(torch.Tensor, "is_cuda", True), mock.patch.object(
        torch.ops.xspeedgate_ops, "verify_tree_greedy", None, create=True
    ):
        verify_tree_greedy(**dict(zip(names, golden + inputs)))
    assert golden[0].tolist() == [8, -1, 10]
    assert golden[1].tolist() == [[0, 2, -1]]
    assert golden[2].tolist() == [1]

    def native(*args):
        assert all(a is b for a, b in zip(args[:7], (outputs + inputs)[:7]))
        assert args[-1].tolist() == [8, 9, 10]
        for dst, expected in zip(args[:3], golden):
            dst.copy_(expected)

    with mock.patch.object(torch.Tensor, "is_cuda", True), mock.patch.object(
        torch.ops.xspeedgate_ops, "verify_tree_greedy", side_effect=native, create=True
    ) as verify:
        verify_tree_greedy(**dict(zip(names, outputs + inputs)))
    verify.assert_called_once()
    assert [t.tolist() for t in outputs] == [t.tolist() for t in golden]


def test_cache_native_dispatch_writes_int64_output_and_respects_grid():
    table = torch.arange(30, dtype=torch.int32).reshape(3, 10)
    reqs = torch.tensor([2, 0, 1], dtype=torch.int32)
    lengths = torch.tensor([1, 3, 5], dtype=torch.int32)
    out = torch.full((10,), -1, dtype=torch.int64)
    golden = out.clone()
    assign_draft_cache_locs_contiguous(reqs, table, lengths, golden, 10, 2, 2, grid=(2,))
    assert golden.tolist() == [21, 22, 23, 24, 3, 4, 5, 6, -1, -1]

    def native(ids, mapping, offsets, slots, pool_len, topk, steps):
        assert ids.tolist() == [2, 0] and offsets.tolist() == [1, 3]
        assert ids.dtype == offsets.dtype == slots.dtype == torch.int64
        assert mapping is table and slots.data_ptr() == out.data_ptr()
        assert slots.numel() == 8 and (pool_len, topk, steps) == (10, 2, 2)
        slots.copy_(golden[:8])

    with mock.patch.object(torch.Tensor, "is_cuda", True), mock.patch.object(
        torch.ops.xspeedgate_ops, "assign_draft_cache_locs_page_size_1", side_effect=native, create=True
    ) as assign:
        KernelLauncher("assign_draft_cache_locs_contiguous", assign_draft_cache_locs_page_size_1)[(2,)](
            reqs, table, lengths, out, 10, 2, 2
        )
        assign_draft_cache_locs_contiguous(reqs, table, lengths, out, 10, 2, 2, grid=(0,))
    assign.assert_called_once()
    torch.testing.assert_close(out, golden)
