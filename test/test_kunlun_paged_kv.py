# Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved.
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
"""Test physical page layout and logical token operations without an XPU."""

import importlib.util
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


@pytest.fixture
def pool_class(monkeypatch):
    path = Path(__file__).parents[1] / "sglang_kunlun/hooks/mem_cache/kunlun_pools.py"
    spec = importlib.util.spec_from_file_location("kunlun_pools", path)
    module = importlib.util.module_from_spec(spec)
    memory_pool = SimpleNamespace(
        DSATokenToKVPool=object,
        MHATokenToKVPool=object,
        MLATokenToKVPool=object,
        unwrap_write_loc=lambda info: (getattr(info, "loc", info), None),
    )
    with patch.dict(
        sys.modules,
        {
            "sglang.srt.constants": SimpleNamespace(GPU_MEMORY_TYPE_KV_CACHE="kv"),
            "sglang.srt.layers.radix_attention": SimpleNamespace(RadixAttention=object),
            "sglang.srt.mem_cache.memory_pool": memory_pool,
        },
    ):
        spec.loader.exec_module(module)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    return module.KunlunMHATokenToKVPool


def make_pool(pool_class, page_size, v_dim):
    pool = pool_class()
    pool.size = 3 * page_size + (page_size > 1)
    pool.start_layer, pool.layer_num = 3, 2
    pool.cpu_offloading_chunk_size = 2
    pool.device = "cpu"
    pool.page_size = page_size
    pool.head_dim, pool.v_head_dim, pool.head_num = 128, v_dim, 3
    pool.store_dtype = pool.dtype = torch.float16
    pool.memory_saver_adapter = SimpleNamespace(region=lambda _: nullcontext())
    pool.enable_custom_mem_pool = False
    pool._create_buffers()
    return pool


@pytest.mark.parametrize("page_size", [1, 4])
@pytest.mark.parametrize("v_dim", [64, 128])
def test_page_layout_and_round_trip(pool_class, page_size, v_dim):
    pool = make_pool(pool_class, page_size, v_dim)
    blocks = (pool.size + page_size - 1) // page_size + 1
    buffers = pool.k_buffer + pool.v_buffer
    for buf in buffers:
        assert buf.shape == (blocks, 3, page_size, 128)
        assert buf.is_contiguous()
    ptrs, lengths, items = pool.get_contiguous_buf_infos()
    assert ptrs == [b.data_ptr() for b in buffers]
    assert lengths == [b.nbytes for b in buffers]
    assert items == [page_size * 3 * 128 * 2] * len(buffers)
    assert pool.data_strides.tolist() == items

    slots = torch.tensor([3 * page_size, 2 * page_size - 1, 2 * page_size])
    indices = torch.arange(len(slots))
    for i, buf in enumerate(buffers):
        for j, slot in enumerate(slots.tolist()):
            block, offset = divmod(slot, page_size)
            for head in range(3):
                buf[block, head, offset].fill_(100 * i + 10 * j + head + 1)

    # SGLang's paged allocator forwards the optional Mamba argument even for MHA.
    copied = pool.get_cpu_copy(slots, mamba_indices=None)
    for i, buf in enumerate(buffers):
        chunks = copied[i % pool.layer_num]
        rows = torch.cat([pair[i // pool.layer_num] for pair in chunks])
        assert rows.shape == (3, 3, 128)
        for j in indices:
            assert rows[j, :, 0].tolist() == [
                100 * i + 10 * j + h + 1 for h in range(3)
            ]
        buf.zero_()

    pool.load_cpu_copy(copied, slots.flip(0), mamba_indices=None)
    for i, buf in enumerate(buffers):
        for j, slot in enumerate(slots.flip(0).tolist()):
            block, offset = divmod(slot, page_size)
            for head in range(3):
                assert torch.all(
                    buf[block, head, offset] == 100 * i + 10 * j + head + 1
                )
        assert not buf[0].any()
        assert torch.count_nonzero(buf) == len(slots) * 3 * 128


@pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)
@pytest.mark.parametrize("v_dim", [64, 128])
def test_reshape_and_cache_with_allocator_offload(v_dim):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc

    from sglang_kunlun.hooks.mem_cache.kunlun_allocator import (
        KunlunPagedTokenToKVPoolAllocator,
    )
    from sglang_kunlun.hooks.mem_cache.kunlun_pools import KunlunMHATokenToKVPool

    pool = KunlunMHATokenToKVPool(
        512,
        128,
        torch.float16,
        4,
        128,
        2,
        "cuda",
        False,
        v_head_dim=v_dim,
        start_layer=3,
        end_layer=5,
        enable_alt_stream=False,
    )
    pool.cpu_offloading_chunk_size = 2
    allocator = KunlunPagedTokenToKVPoolAllocator(
        512, 128, torch.float16, "cuda", pool, False
    )
    slots = torch.tensor([128, 255, 256, 398, 511, 607, 639], device="cuda")
    keys = torch.arange(7 * 4 * 128).reshape(7, 4, 128).remainder(997).half().cuda()
    for i in range(2):
        rows = keys + i
        pool.set_kv_buffer(
            SimpleNamespace(layer_id=i + 3),
            KVWriteLoc(slots, None),
            rows,
            -rows[..., :v_dim],
        )
    saved = allocator.get_cpu_copy(slots)
    for buf in pool.k_buffer + pool.v_buffer:
        buf.zero_()
    dst = slots.flip(0)
    allocator.load_cpu_copy(saved, dst)
    for i in range(2):
        k, v = pool.get_kv_buffer(i + 3)
        rows = keys + i
        assert torch.equal(k[dst // 128, :, dst % 128], rows)
        assert torch.equal(v[dst // 128, :, dst % 128, :v_dim], -rows[..., :v_dim])
        assert not k[0].any() and not v[0].any()
