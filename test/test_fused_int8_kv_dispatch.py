# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Host checks for the fused mixed INT8 KV read dispatch and legacy layout."""

import importlib.util
from pathlib import Path
from unittest import mock

import torch

path = Path(__file__).resolve().parents[1] / "sglang_kunlun/hooks/mem_cache/int8_kv.py"
spec = importlib.util.spec_from_file_location("int8_kv_under_test", path)
int8_kv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(int8_kv)


def test_xpu_dispatch_preserves_prefix_and_requested_dtype():
    cache = mock.Mock(dtype=torch.int8, shape=(2, 3, 656), is_cuda=True)
    cache.is_contiguous.return_value = True
    dequant = mock.Mock()
    with mock.patch.object(torch.ops.xspeedgate_ops, "dequantize_mla_kv_rows", dequant, create=True):
        assert int8_kv.dequantize_row(cache, 512, 64, torch.float16) is dequant.return_value
        assert int8_kv.dequantize_row(cache, 512, 64) is dequant.return_value
    assert dequant.call_args_list == [mock.call(cache, torch.float16), mock.call(cache, torch.bfloat16)]


def test_cpu_read_preserves_mixed_row_layout():
    codes = torch.full((2, 512), -2, dtype=torch.int8)
    scales = torch.tensor([[0.5, 1.0, 1.5, 2.0]]).expand(2, -1).contiguous()
    rope = torch.full((2, 64), 3, dtype=torch.bfloat16)
    cache = torch.cat([codes, scales.view(torch.int8), rope.view(torch.int8)], dim=-1)
    cache = cache.unsqueeze(1)
    target = torch.cat([codes.float() * scales.repeat_interleave(128, dim=-1), rope.float()], dim=-1)
    out = int8_kv.dequantize_row(cache, 512, 64, torch.float16)
    torch.testing.assert_close(out, target.unsqueeze(1).half())
