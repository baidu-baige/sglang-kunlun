# Copyright (c) 2026 Baidu, Inc. All rights reserved.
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
"""Unit tests for KunlunNVMeDirectHiCacheStorage (Slot-Arena O_DIRECT L3)."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from unittest import mock


def _load_nvme_direct_module():
    mod_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "sglang_kunlun",
        "hooks",
        "mem_cache",
        "nvme_direct_store.py",
    )
    spec = importlib.util.spec_from_file_location(
        "sglang_kunlun.hooks.mem_cache.nvme_direct_store", mod_path
    )
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


_nvme_mod = _load_nvme_direct_module()
KunlunNVMeDirectHiCacheStorage = _nvme_mod.KunlunNVMeDirectHiCacheStorage
_DirectSlotArena = _nvme_mod._DirectSlotArena
_StripedSlotArena = _nvme_mod._StripedSlotArena
_parse_capacity_bytes = _nvme_mod._parse_capacity_bytes
register_nvme_direct_backend = _nvme_mod.register_nvme_direct_backend


def _make_storage_config(
    storage_dir: str,
    *,
    tp_rank: int = 0,
    tp_size: int = 8,
    attn_cp_rank: int = 0,
    attn_cp_size: int = 8,
    is_mla_model: bool = True,
    max_size: int = 64 * 1024 * 1024,
):
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig

    return HiCacheStorageConfig(
        tp_rank=tp_rank,
        tp_size=tp_size,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=attn_cp_rank,
        attn_cp_size=attn_cp_size,
        is_mla_model=is_mla_model,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name="DeepSeek-V4.1-Flash",
        extra_config={
            "file_storage_path": storage_dir,
            "max_size": max_size,
            "index_buckets": 4096,
            "read_workers": 4,
            "write_workers": 4,
        },
    )


class TestKunlunNVMeDirectHiCacheStorage(unittest.TestCase):
    def test_parse_capacity_bytes(self):
        self.assertEqual(_parse_capacity_bytes(1048576), 1048576)
        self.assertEqual(_parse_capacity_bytes("200GiB"), 200 * 1024**3)
        self.assertEqual(_parse_capacity_bytes("16MiB"), 16 * 1024**2)
        self.assertEqual(_parse_capacity_bytes("1GB") % 4096, 0)

    def test_arena_non_4k_dsv4_sizes_and_cross_rank_visibility(self):
        dsv4_sizes = [0, 154624, 33792, 77312, 16896, 65536]
        with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
            writer = _DirectSlotArena(
                tmpdir,
                capacity_bytes=32 * 1024 * 1024,
                num_buckets=1024,
                is_writer=True,
            )
            reader = _DirectSlotArena(
                tmpdir,
                capacity_bytes=32 * 1024 * 1024,
                num_buckets=1024,
                is_writer=False,
            )
            try:
                payloads = {}
                for i, sz in enumerate(dsv4_sizes):
                    key = f"pool_page_{i}"
                    data = bytearray(os.urandom(sz))
                    payloads[key] = bytes(data)
                    ok, written = writer.write(key, [memoryview(data)])
                    self.assertTrue(ok)
                    self.assertEqual(written, sz)

                    ok_dup, written_dup = writer.write(key, [memoryview(data)])
                    self.assertTrue(ok_dup)
                    self.assertEqual(written_dup, 0)

                for key, expected in payloads.items():
                    self.assertTrue(reader.contains(key))
                    out = bytearray(len(expected))
                    self.assertTrue(reader.read(key, [memoryview(out)]))
                    self.assertEqual(bytes(out), expected)

                self.assertFalse(reader.contains("nonexistent_key"))
                self.assertTrue(writer.clear())
                self.assertFalse(reader.contains("pool_page_0"))
            finally:
                reader.close()
                writer.close()

    def test_arena_ring_buffer_wraparound_eviction(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
            arena = _DirectSlotArena(
                tmpdir, capacity_bytes=512 * 1024, num_buckets=512, is_writer=True
            )
            try:
                page_sz = 64 * 1024
                for i in range(12):
                    data = bytearray([i & 0xFF] * page_sz)
                    ok, written = arena.write(f"k{i}", [memoryview(data)])
                    self.assertTrue(ok)
                    self.assertEqual(written, page_sz)

                self.assertFalse(arena.contains("k0"))
                self.assertFalse(arena.contains("k1"))
                for i in range(8, 12):
                    self.assertTrue(arena.contains(f"k{i}"))
                    out = bytearray(page_sz)
                    self.assertTrue(arena.read(f"k{i}", [memoryview(out)]))
                    self.assertEqual(out[0], i & 0xFF)
            finally:
                arena.close()

    @unittest.skipIf(
        KunlunNVMeDirectHiCacheStorage is None,
        "SGLang HiCacheFastFile not importable",
    )
    def test_mla_cp_ranks_share_namespace_and_roundtrip(self):
        import torch

        with mock.patch.object(
            KunlunNVMeDirectHiCacheStorage,
            "_shared_host_kv_enabled",
            return_value=True,
        ):
            with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
                cfg0 = _make_storage_config(tmpdir, tp_rank=0, attn_cp_rank=0)
                cfg3 = _make_storage_config(tmpdir, tp_rank=3, attn_cp_rank=3)

                store0 = KunlunNVMeDirectHiCacheStorage(cfg0, {"dummy": True})
                store3 = KunlunNVMeDirectHiCacheStorage(cfg3, None)
                try:
                    self.assertEqual(store0.file_path, store3.file_path)
                    self.assertTrue(store0._arena.is_writer)
                    self.assertFalse(store3._arena.is_writer)
                    self.assertTrue(store3._dedup_shared_host_reads)

                    src = torch.randint(0, 255, (154624,), dtype=torch.uint8)
                    ok, nbytes = store0._write_page_buffers(
                        "page_hash_abc", [memoryview(src.numpy())]
                    )
                    self.assertTrue(ok)
                    self.assertEqual(nbytes, 154624)

                    self.assertTrue(store0.exists("page_hash_abc"))
                    self.assertTrue(store3.exists("page_hash_abc"))

                    dst0 = torch.zeros_like(src)
                    self.assertTrue(
                        store0._read_page_buffers(
                            "page_hash_abc", [memoryview(dst0.numpy())]
                        )
                    )
                    self.assertTrue(torch.equal(dst0, src))

                    dst3 = torch.zeros_like(src)
                    self.assertTrue(
                        store3._read_page_buffers(
                            "page_hash_abc", [memoryview(dst3.numpy())]
                        )
                    )
                finally:
                    store3.close()
                    store0.close()

    @unittest.skipIf(
        KunlunNVMeDirectHiCacheStorage is None,
        "SGLang HiCacheFastFile not importable",
    )
    def test_register_nvme_direct_backend(self):
        from sglang.srt.mem_cache.storage.backend_factory import (
            StorageBackendFactory,
        )

        register_nvme_direct_backend()
        self.assertIn("kunlun_nvme_direct", StorageBackendFactory._registry)

    def test_striped_arena_multi_disk_roundtrip(self):
        """Verify Multi-NVMe striping shards keys across directories cleanly."""
        with (
            tempfile.TemporaryDirectory(dir="/tmp") as d1,
            tempfile.TemporaryDirectory(dir="/tmp") as d2,
        ):
            writer = _StripedSlotArena(
                [d1, d2],
                capacity_bytes=16 * 1024 * 1024,
                num_buckets=1024,
                is_writer=True,
            )
            reader = _StripedSlotArena(
                [d1, d2],
                capacity_bytes=16 * 1024 * 1024,
                num_buckets=1024,
                is_writer=False,
            )
            try:
                for i in range(16):
                    key = f"stripe_key_{i}"
                    payload = bytearray(os.urandom(33792))
                    ok, written = writer.write(key, [memoryview(payload)])
                    self.assertTrue(ok)
                    self.assertEqual(written, 33792)
                    self.assertTrue(reader.contains(key))
                    out = bytearray(33792)
                    self.assertTrue(reader.read(key, [memoryview(out)]))
                    self.assertEqual(out, payload)
                self.assertTrue(writer.clear())
                self.assertFalse(reader.contains("stripe_key_0"))
            finally:
                reader.close()
                writer.close()


if __name__ == "__main__":
    unittest.main()
