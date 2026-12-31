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
"""Contract for Mooncake NVMe-oF (l3_nof) hooks, MC_DISABLE_NOF_PREREGISTER,
and GLM-5.3 DSAIndexerPoolHost 512 B block alignment.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def _load_l3_nof(extra_sys_modules: dict | None = None):
    """Load ``l3_nof.py`` with a lightweight fake hook registry."""
    registered: list[tuple[str, str, object]] = []

    class _FakeHookType:
        BEFORE = "before"
        AFTER = "after"
        AROUND = "around"
        REPLACE = "replace"

    def _fake_plugin_hook(target: str, type=None):
        def decorate(fn):
            registered.append((target, type, fn))
            return fn

        return decorate

    fake_registry = types.ModuleType("sglang.srt.plugins.hook_registry")
    fake_registry.HookType = _FakeHookType
    fake_registry.plugin_hook = _fake_plugin_hook

    overrides = {
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.plugins": types.ModuleType("sglang.srt.plugins"),
        "sglang.srt.plugins.hook_registry": fake_registry,
    }
    if extra_sys_modules:
        overrides.update(extra_sys_modules)

    saved = {name: sys.modules.get(name) for name in overrides}
    saved_target = sys.modules.get("sglang_kunlun.hooks.mem_cache.l3_nof")
    try:
        sys.modules.update(overrides)
        spec = importlib.util.spec_from_file_location(
            "sglang_kunlun.hooks.mem_cache.l3_nof",
            ROOT / "sglang_kunlun/hooks/mem_cache/l3_nof.py",
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod, registered
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        if saved_target is None:
            sys.modules.pop("sglang_kunlun.hooks.mem_cache.l3_nof", None)
        else:
            sys.modules["sglang_kunlun.hooks.mem_cache.l3_nof"] = saved_target


l3_nof, REGISTERED_HOOKS = _load_l3_nof()


class _FakeDSAIndexerPoolHost:
    """Stand-in mirroring SGLang 0.5.23 ``DSAIndexerPoolHost`` layout & buffer meta."""

    def __init__(
        self,
        *,
        live_layers: int,
        draft_layers: int = 0,
        page_size: int = 64,
        bytes_per_token_per_layer: int = 132,
        num_pages: int = 4,
        layout: str = "page_first_direct",
        pool_name: str = "indexer",
        is_dummy: bool = False,
        indexer_dtype: torch.dtype = torch.uint8,
    ):
        self._is_dummy = is_dummy
        self.page_size = page_size
        self.layout = layout
        self.indexer_dtype = indexer_dtype
        self._live_target_layers = list(range(live_layers))
        self.target_layer_num = live_layers
        self.mtp_draft_device_pools = tuple(
            types.SimpleNamespace(
                index_k_with_scale_buffer=[
                    torch.zeros(
                        num_pages,
                        page_size * bytes_per_token_per_layer,
                        dtype=torch.int8,
                    )
                ]
            )
            for _ in range(draft_layers)
        )
        self.layer_num = live_layers + draft_layers
        self.page_num = num_pages
        self.size = num_pages * page_size
        self.indexer_page_num = num_pages
        self.indexer_page_stride_size = (
            page_size * bytes_per_token_per_layer // indexer_dtype.itemsize
        )
        self.indexer_layout_dim = self.indexer_page_stride_size * self.layer_num
        self.size_per_token = bytes_per_token_per_layer * self.layer_num
        self.decl = types.SimpleNamespace(
            pool_name=pool_name,
            storage_info=types.SimpleNamespace(
                bytes_per_token_per_layer=bytes_per_token_per_layer,
                dtype=indexer_dtype,
            ),
        )
        self.device_pool = types.SimpleNamespace(
            index_k_with_scale_buffer=[
                torch.zeros(
                    num_pages, page_size * bytes_per_token_per_layer, dtype=torch.int8
                )
                for _ in range(live_layers)
            ]
        )
        self.alloc_granularity = None
        self.index_k_with_scale_buffer = None
        self.packed_device_index_buffers = None

    def init_kv_buffer(self):
        self.packed_device_index_buffers = [
            self.device_pool.index_k_with_scale_buffer[layer]
            for layer in self._live_target_layers
        ] + [
            buf
            for pool in self.mtp_draft_device_pools
            for buf in pool.index_k_with_scale_buffer
        ]
        self.index_k_device_ptrs = torch.tensor(
            [buf.data_ptr() for buf in self.packed_device_index_buffers],
            dtype=torch.uint64,
        )
        if self.layout == "layer_first":
            self.index_k_with_scale_buffer = torch.zeros(
                (self.layer_num, self.indexer_page_num, self.indexer_page_stride_size),
                dtype=self.indexer_dtype,
            )
        elif self.layout in ("page_first", "page_first_direct"):
            # Mirror upstream allocation with a 512 B-aligned base pointer.
            shape = (
                self.indexer_page_num,
                self.layer_num,
                1,
                self.indexer_page_stride_size,
            )
            total_bytes = (
                self.indexer_page_num
                * self.layer_num
                * self.indexer_page_stride_size
                * self.indexer_dtype.itemsize
            )
            backing = torch.zeros(total_bytes + 512, dtype=torch.uint8)
            offset = (512 - backing.data_ptr() % 512) % 512
            self.index_k_with_scale_buffer = (
                backing[offset : offset + total_bytes]
                .view(self.indexer_dtype)
                .reshape(shape)
            )
            self.alloc_granularity = self.indexer_layout_dim
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")

    def get_page_buffer_meta(self, indices):
        assert len(indices) % self.page_size == 0
        page_stride_bytes = (
            self.layer_num * self.indexer_page_stride_size * self.indexer_dtype.itemsize
        )
        base_ptr = self.index_k_with_scale_buffer.data_ptr()
        indices = indices.tolist()
        ptr_list = [
            base_ptr + (int(indices[i]) // self.page_size) * page_stride_bytes
            for i in range(0, len(indices), self.page_size)
        ]
        return ptr_list, [page_stride_bytes] * len(ptr_list)


class L3NofHookRegistrationContractTest(unittest.TestCase):
    def test_expected_0523_hooks_are_registered(self):
        self.assertEqual(
            [(target, kind) for target, kind, _fn in REGISTERED_HOOKS],
            [
                (
                    "sglang.srt.mem_cache.pool_host.dsa.DSAIndexerPoolHost.init_kv_buffer",
                    "around",
                ),
                (
                    "sglang.srt.mem_cache.memory_pool_host.DeepSeekV4PagedHostPool.__init__",
                    "around",
                ),
                (
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.MooncakeStore.register_mem_pool_host",
                    "after",
                ),
                (
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.MooncakeStore.register_mem_host_pool_v2",
                    "after",
                ),
                (
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.MooncakeStore.__init__",
                    "around",
                ),
                (
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.MooncakeStore._load_config",
                    "after",
                ),
                (
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.MooncakeStore.warmup",
                    "around",
                ),
                (
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.MooncakeStore.warmup",
                    "before",
                ),
                (
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.MooncakeStore.__init__",
                    "after",
                ),
            ],
        )

    def test_missing_dsv4_paged_host_pool_skips_registration_without_error(self):
        fake_mph = types.ModuleType("sglang.srt.mem_cache.memory_pool_host")
        _mod, regs = _load_l3_nof(
            extra_sys_modules={
                "sglang.srt.mem_cache": types.ModuleType("sglang.srt.mem_cache"),
                "sglang.srt.mem_cache.memory_pool_host": fake_mph,
            }
        )
        targets = [target for target, _kind, _fn in regs]
        self.assertNotIn(
            "sglang.srt.mem_cache.memory_pool_host.DeepSeekV4PagedHostPool.__init__",
            targets,
        )
        self.assertIn(
            "sglang.srt.mem_cache.pool_host.dsa.DSAIndexerPoolHost.init_kv_buffer",
            targets,
        )


class L3BlockAlignContractTest(unittest.TestCase):
    """L3 pages must be 512 B-aligned or the NoF backend silently drops them."""

    def setUp(self):
        self._l3_enabled = l3_nof._l3_enabled
        l3_nof._l3_enabled = lambda: True
        self._saved = {
            name: os.environ.pop(name, None)
            for name in (
                l3_nof.ENV_BLOCK_SIZE,
                l3_nof.ENV_NOF_REPLICA_NUM,
                l3_nof.ENV_DISABLE_NOF_PREREGISTER,
            )
        }

    def tearDown(self):
        l3_nof._l3_enabled = self._l3_enabled
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_alignment_unit(self):
        # 8448 = 16.5 * 512 -> even layer counts only.
        self.assertEqual(l3_nof.aligned_layer_num(21, 8448, 512), 22)
        self.assertEqual(l3_nof.aligned_layer_num(22, 8448, 512), 22)
        # Small sidecar pools (1-layer DRAFT_INDEXER -> 2, 3-layer -> 4) are
        # explicitly allowed (+1 virtual layer).
        self.assertEqual(l3_nof.aligned_layer_num(1, 8448, 512), 2)
        self.assertEqual(l3_nof.aligned_layer_num(2, 8448, 512), 2)
        self.assertEqual(l3_nof.aligned_layer_num(3, 8448, 512), 4)
        # Already aligned per layer: any count works.
        self.assertEqual(l3_nof.aligned_layer_num(21, 65536, 512), 21)
        self.assertEqual(l3_nof.aligned_layer_num(21, 16896, 512), 21)
        # Awkward strides (132 B -> unit 128; 4KB block on 8448 B -> unit 16)
        # still fail the budget guard even for small sidecars.
        self.assertIsNone(l3_nof.aligned_layer_num(21, 132, 512))
        self.assertIsNone(l3_nof.aligned_layer_num(1, 132, 512))
        self.assertIsNone(l3_nof.aligned_layer_num(1, 8448, 4096))
        self.assertIsNone(l3_nof.aligned_layer_num(21, 8448, 1 << 20))
        # Block size 0/1 disables the rounding.
        self.assertEqual(l3_nof.aligned_layer_num(21, 8448, 0), 21)

    def _call_dsv4(self, *args, **overrides):
        seen = {}
        if args:
            l3_nof.pad_dsv4_paged_pool_layers(
                lambda _self, **bound: seen.update(bound),
                object(),
                *args,
                **overrides,
            )
            return seen
        kwargs = {
            "pool_name": "deepseek_v4_c4_indexer",
            "device_buffers": [object() for _ in range(21)],
            "item_bytes": 8448,
            "num_host_pages": 10,
            "slot_page_size": 64,
            "layout": "page_first_direct",
            "page_aligned_only": True,
        }
        kwargs.update(overrides)
        l3_nof.pad_dsv4_paged_pool_layers(
            lambda _self, **bound: seen.update(bound), object(), **kwargs
        )
        return seen

    def test_dsv4_indexer_layers_are_padded_with_the_last_layer(self):
        bound = self._call_dsv4()
        buffers = bound["device_buffers"]
        self.assertEqual(len(buffers), 22)
        self.assertEqual((len(buffers) * 8448) % 512, 0)
        self.assertTrue(bound["page_aligned_only"])
        self.assertIs(buffers[21], buffers[20])

    def test_dsv4_accepts_0523_positional_page_aligned_only(self):
        buffers = [object() for _ in range(21)]
        bound = self._call_dsv4(
            "deepseek_v4_c4_indexer",
            buffers,
            8448,
            10,
            64,
            "page_first_direct",
            "cpu",
            True,
            "default",
            True,  # 10th positional arg: page_aligned_only in v0.5.23
        )
        self.assertEqual(len(bound["device_buffers"]), 22)
        self.assertIs(bound["page_aligned_only"], True)

    def test_dsv4_aligned_pool_is_untouched(self):
        buffers = [object() for _ in range(21)]
        bound = self._call_dsv4(item_bytes=65536, device_buffers=buffers)
        self.assertIs(bound["device_buffers"], buffers)

    def test_dsv4_layer_first_and_disabled_cases_are_untouched(self):
        buffers = [object() for _ in range(21)]
        self.assertIs(
            self._call_dsv4(layout="layer_first", device_buffers=buffers)[
                "device_buffers"
            ],
            buffers,
        )
        os.environ[l3_nof.ENV_BLOCK_SIZE] = "0"
        self.assertIs(
            self._call_dsv4(device_buffers=buffers)["device_buffers"], buffers
        )
        del os.environ[l3_nof.ENV_BLOCK_SIZE]
        l3_nof._l3_enabled = lambda: False
        self.assertIs(
            self._call_dsv4(device_buffers=buffers)["device_buffers"], buffers
        )

    def test_audit_flags_misaligned_pages(self):
        class _Pool:
            page_size = 64

            def __init__(self, size, ptr):
                self._size, self._ptr = size, ptr

            def get_page_buffer_meta(self, indices):
                return [self._ptr, self._ptr + self._size], [self._size] * 2

        with self.assertLogs(l3_nof.logger, level="WARNING") as logs:
            l3_nof._audit_pool(_Pool(177408, 512), "c4_indexer")
        self.assertIn("c4_indexer", logs.output[0])
        self.assertIn("177408", logs.output[0])

        # Aligned pool: nothing to report.
        with self.assertLogs(l3_nof.logger, level="DEBUG") as logs:
            l3_nof.logger.debug("probe")
            l3_nof._audit_pool(_Pool(185856, 512), "c4_indexer_padded")
        self.assertEqual(len(logs.output), 1)

    def test_cpu_affinity_is_restored_after_store_setup(self):
        calls = []
        fake_os = types.SimpleNamespace(
            sched_getaffinity=lambda _pid: {0} if calls else set(range(8)),
            sched_setaffinity=lambda _pid, mask: calls.append(("set", mask)),
            environ=os.environ,
        )
        saved_os = l3_nof.os
        try:
            l3_nof.os = fake_os
            result = l3_nof.keep_cpu_affinity_across_store_setup(
                lambda _self: calls.append(("init", None)) or "store", object()
            )
        finally:
            l3_nof.os = saved_os
        self.assertEqual(result, "store")
        self.assertEqual(calls, [("init", None), ("set", set(range(8)))])


class GLM53DSAIndexerAlignmentContractTest(unittest.TestCase):
    """GLM-5.3 DSAIndexerPoolHost 512 B NVMe-oF alignment & logical layer contract."""

    def setUp(self):
        self._l3_enabled = l3_nof._l3_enabled
        l3_nof._l3_enabled = lambda: True
        self._saved = {
            name: os.environ.pop(name, None)
            for name in (
                l3_nof.ENV_BLOCK_SIZE,
                l3_nof.ENV_NOF_REPLICA_NUM,
                l3_nof.ENV_DISABLE_NOF_PREREGISTER,
            )
        }

    def tearDown(self):
        l3_nof._l3_enabled = self._l3_enabled
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def _init_with_hook(self, pool: _FakeDSAIndexerPoolHost):
        l3_nof.pad_dsa_indexer_pool_layers(_FakeDSAIndexerPoolHost.init_kv_buffer, pool)
        return pool

    def test_21_layer_no_mtp_indexer_pads_to_22_and_sets_logical_layer_num(self):
        # GLM-5.3 without MTP: 21 full indexer layers * 8448 B = 177,408 B (mod 512 = 256).
        pool = self._init_with_hook(
            _FakeDSAIndexerPoolHost(
                live_layers=21, draft_layers=0, page_size=64, pool_name="indexer"
            )
        )
        self.assertEqual(pool.layer_num, 22)
        self.assertEqual(pool._kunlun_logical_layer_num, 21)
        self.assertEqual(pool.indexer_layout_dim, 22 * 8448)
        self.assertEqual(pool.alloc_granularity, 22 * 8448)
        self.assertEqual(pool.size_per_token, 22 * 132)
        # Host buffer carries 22 layers (185,856 B/page), while device buffers
        # stay exact length 21 for L2 transfer hooks.
        self.assertEqual(tuple(pool.index_k_with_scale_buffer.shape), (4, 22, 1, 8448))
        self.assertEqual(len(pool.packed_device_index_buffers), 21)

        # Mooncake zero-copy page metadata is 512 B aligned on every page.
        ptrs, sizes = pool.get_page_buffer_meta(torch.arange(4 * 64, dtype=torch.int64))
        self.assertEqual(sizes, [185856] * 4)
        self.assertTrue(all(size % 512 == 0 for size in sizes))
        self.assertTrue(all(ptr % 512 == 0 for ptr in ptrs))

        # Alignment audit emits no warnings.
        with self.assertLogs(l3_nof.logger, level="DEBUG") as logs:
            l3_nof.logger.debug("probe")
            l3_nof.audit_hybrid_pool_alignment(None, object(), pool, "indexer")
        self.assertEqual(len(logs.output), 1)

    def test_22_layer_packed_mtp_indexer_is_not_padded(self):
        # GLM-5.3 with PACKED MTP: 21 target + 1 draft = 22 layers -> 185,856 B (% 512 == 0).
        pool = self._init_with_hook(
            _FakeDSAIndexerPoolHost(
                live_layers=21, draft_layers=1, page_size=64, pool_name="indexer"
            )
        )
        self.assertEqual(pool.layer_num, 22)
        self.assertFalse(hasattr(pool, "_kunlun_logical_layer_num"))
        self.assertEqual(tuple(pool.index_k_with_scale_buffer.shape), (4, 22, 1, 8448))
        self.assertEqual(len(pool.packed_device_index_buffers), 22)

    def test_1_layer_sidecar_draft_indexer_pads_to_2(self):
        # GLM-5.3 with SIDECAR MTP: 1-layer DRAFT_INDEXER (8448 B, mod 512 = 256).
        # Small-sidecar relaxation must allow 1 -> 2 (+1 virtual layer).
        pool = self._init_with_hook(
            _FakeDSAIndexerPoolHost(
                live_layers=1,
                draft_layers=0,
                page_size=64,
                pool_name="draft_indexer",
            )
        )
        self.assertEqual(pool.layer_num, 2)
        self.assertEqual(pool._kunlun_logical_layer_num, 1)
        self.assertEqual(pool.indexer_layout_dim, 2 * 8448)
        self.assertEqual(pool.size_per_token, 2 * 132)
        self.assertEqual(tuple(pool.index_k_with_scale_buffer.shape), (4, 2, 1, 8448))
        self.assertEqual(len(pool.packed_device_index_buffers), 1)

        ptrs, sizes = pool.get_page_buffer_meta(torch.arange(4 * 64, dtype=torch.int64))
        self.assertEqual(sizes, [16896] * 4)
        self.assertTrue(all(size % 512 == 0 for size in sizes))
        self.assertTrue(all(ptr % 512 == 0 for ptr in ptrs))

    def test_dynamic_geometry_not_hardcoded_to_21_or_78(self):
        # Arbitrary odd layer count (e.g. 15) at page_size=64 pads 15 -> 16.
        odd_pool = self._init_with_hook(
            _FakeDSAIndexerPoolHost(live_layers=15, page_size=64)
        )
        self.assertEqual(odd_pool.layer_num, 16)
        self.assertEqual(odd_pool._kunlun_logical_layer_num, 15)

        # At page_size=128, single-layer page is 128 * 132 = 16,896 = 33 * 512,
        # so 21 layers are ALREADY 512 B aligned and must NOT be padded.
        aligned_128 = self._init_with_hook(
            _FakeDSAIndexerPoolHost(live_layers=21, page_size=128)
        )
        self.assertEqual(aligned_128.layer_num, 21)
        self.assertFalse(hasattr(aligned_128, "_kunlun_logical_layer_num"))

    def test_nof_replica_env_enables_padding_even_before_l3_attach(self):
        l3_nof._l3_enabled = lambda: False
        os.environ[l3_nof.ENV_NOF_REPLICA_NUM] = "1"
        pool = self._init_with_hook(
            _FakeDSAIndexerPoolHost(live_layers=21, page_size=64)
        )
        self.assertEqual(pool.layer_num, 22)
        self.assertEqual(pool._kunlun_logical_layer_num, 21)

    def test_disabled_or_layer_first_or_dummy_pool_is_not_padded(self):
        # layer_first cannot be aligned by layer padding.
        lf_pool = self._init_with_hook(
            _FakeDSAIndexerPoolHost(live_layers=21, page_size=64, layout="layer_first")
        )
        self.assertEqual(lf_pool.layer_num, 21)
        self.assertFalse(hasattr(lf_pool, "_kunlun_logical_layer_num"))

        # L3 disabled and NoF disabled -> untouched.
        l3_nof._l3_enabled = lambda: False
        no_l3_pool = self._init_with_hook(
            _FakeDSAIndexerPoolHost(live_layers=21, page_size=64)
        )
        self.assertEqual(no_l3_pool.layer_num, 21)
        self.assertFalse(hasattr(no_l3_pool, "_kunlun_logical_layer_num"))

        # Block size 0 disables alignment.
        l3_nof._l3_enabled = lambda: True
        os.environ[l3_nof.ENV_BLOCK_SIZE] = "0"
        zero_block_pool = self._init_with_hook(
            _FakeDSAIndexerPoolHost(live_layers=21, page_size=64)
        )
        self.assertEqual(zero_block_pool.layer_num, 21)
        self.assertFalse(hasattr(zero_block_pool, "_kunlun_logical_layer_num"))

        # Dummy pool is never padded.
        del os.environ[l3_nof.ENV_BLOCK_SIZE]
        dummy = _FakeDSAIndexerPoolHost(live_layers=21, page_size=64, is_dummy=True)
        l3_nof.pad_dsa_indexer_pool_layers(lambda _self: None, dummy)
        self.assertEqual(dummy.layer_num, 21)
        self.assertFalse(hasattr(dummy, "_kunlun_logical_layer_num"))

    def test_excessive_padding_logs_warning_and_leaves_unpadded(self):
        os.environ[l3_nof.ENV_BLOCK_SIZE] = "4096"
        pool = _FakeDSAIndexerPoolHost(live_layers=21, page_size=64)
        with self.assertLogs(l3_nof.logger, level="WARNING") as logs:
            self._init_with_hook(pool)
        self.assertEqual(pool.layer_num, 21)
        self.assertFalse(hasattr(pool, "_kunlun_logical_layer_num"))
        self.assertIn("4096", logs.output[0])

    def test_page_first_kernel_layout_skips_padding_with_warning(self):
        # Upstream kernel + page_first indexes index_k_device_ptrs[0..layer_num-1].
        # Padding layer_num without direct/page_first_direct would read OOB!
        pool = _FakeDSAIndexerPoolHost(
            live_layers=21, page_size=64, layout="page_first", pool_name="indexer"
        )
        with self.assertLogs(l3_nof.logger, level="WARNING") as logs:
            self._init_with_hook(pool)
        self.assertEqual(pool.layer_num, 21)
        self.assertFalse(hasattr(pool, "_kunlun_logical_layer_num"))
        self.assertEqual(len(pool.index_k_device_ptrs), 21)
        self.assertEqual(len(pool.packed_device_index_buffers), 21)
        self.assertEqual(tuple(pool.index_k_with_scale_buffer.shape), (4, 21, 1, 8448))
        self.assertIn("page_first_direct", logs.output[0])

    def test_mem_cache_init_order_wraps_setup_multi_rail_inside_cpu_affinity(self):
        # mem_cache/__init__.py must import mooncake_multi_rail BEFORE l3_nof
        # (and both before shared_host_kv_hooks) so HookRegistry wraps:
        #   - MooncakeStore.__init__: keep_cpu_affinity AROUND (orig + setup_multi_rail)
        #   - MooncakeBaseStore.register_buffer: register_shared_buffer_span AROUND register_buffer_on_rails
        import ast

        init_path = (
            Path(__file__).resolve().parents[1]
            / "sglang_kunlun"
            / "hooks"
            / "mem_cache"
            / "__init__.py"
        )
        tree = ast.parse(init_path.read_text())
        imports = [
            alias.name
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.level == 1
            for alias in node.names
        ]
        self.assertIn("mooncake_multi_rail", imports)
        self.assertIn("l3_nof", imports)
        self.assertIn("shared_host_kv_hooks", imports)
        idx_rail = imports.index("mooncake_multi_rail")
        idx_nof = imports.index("l3_nof")
        idx_shared = imports.index("shared_host_kv_hooks")
        self.assertLess(idx_rail, idx_nof)
        self.assertLess(idx_nof, idx_shared)

        # Verify actual v0.5.23 HookRegistry wrapping semantics with real hook_registry.py
        # when available (or equivalent exact wrapper chain).
        hr_path = (
            Path(__file__).resolve().parents[1]
            / "sglang-community"
            / "python"
            / "sglang"
            / "srt"
            / "plugins"
            / "hook_registry.py"
        )
        if hr_path.is_file():
            hr_spec = importlib.util.spec_from_file_location(
                "_verify_v0523_hook_registry_l3_nof", str(hr_path)
            )
            assert hr_spec is not None and hr_spec.loader is not None
            hr_mod = importlib.util.module_from_spec(hr_spec)
            hr_spec.loader.exec_module(hr_mod)
            HookRegistry = hr_mod.HookRegistry
            HookType = hr_mod.HookType
            HookRegistry.reset()

            events: list[str] = []
            saved_os = l3_nof.os
            current_affinity = [set(range(8))]

            def fake_getaffinity(_pid):
                return set(current_affinity[0])

            def fake_setaffinity(_pid, mask):
                events.append(f"restore:{sorted(mask)}")
                current_affinity[0] = set(mask)

            fake_os = types.SimpleNamespace(
                sched_getaffinity=fake_getaffinity,
                sched_setaffinity=fake_setaffinity,
                environ=os.environ,
            )

            class _FakeStore:
                def __init__(self):
                    events.append("primary_init")

            def _fake_setup_multi_rail(result, self, *args, **kwargs):
                events.append("setup_multi_rail:narrow")
                # Simulate an extra rail store.setup() narrowing CPU affinity to core 0
                current_affinity[0] = {0}
                return result

            def _fake_install_nof(result, self, *args, **kwargs):
                events.append("install_nof_replica_config")
                return result

            probe_mod = types.ModuleType("_probe_mc_init_order")
            probe_mod._FakeStore = _FakeStore
            sys.modules["_probe_mc_init_order"] = probe_mod
            try:
                l3_nof.os = fake_os
                # Registration order matching mem_cache/__init__.py:
                # 1. mooncake_multi_rail (AFTER setup_multi_rail)
                # 2. l3_nof (AROUND keep_cpu_affinity, AFTER install_nof)
                HookRegistry.register(
                    "_probe_mc_init_order._FakeStore.__init__",
                    _fake_setup_multi_rail,
                    HookType.AFTER,
                )
                HookRegistry.register(
                    "_probe_mc_init_order._FakeStore.__init__",
                    l3_nof.keep_cpu_affinity_across_store_setup,
                    HookType.AROUND,
                )
                HookRegistry.register(
                    "_probe_mc_init_order._FakeStore.__init__",
                    _fake_install_nof,
                    HookType.AFTER,
                )
                HookRegistry.apply_hooks()

                _FakeStore()
                self.assertEqual(current_affinity[0], set(range(8)))
                self.assertEqual(
                    events,
                    [
                        "primary_init",
                        "setup_multi_rail:narrow",
                        "restore:[0, 1, 2, 3, 4, 5, 6, 7]",
                        "install_nof_replica_config",
                    ],
                )
            finally:
                l3_nof.os = saved_os
                sys.modules.pop("_probe_mc_init_order", None)
                HookRegistry.reset()


class NofReplicaConfigContractTest(unittest.TestCase):
    """Every put must carry nof_replica_num, or a NoF-only pool has no replica.

    Upstream only sets ``group_ids`` / ``session_ids``, so without this the
    4 KB warmup put -- which gates startup -- fails on a cluster with no
    memory segment.
    """

    class _Config:
        def __init__(self):
            self.replica_num = 1
            self.nof_replica_num = 0
            self.preferred_nof_segments = []
            self.prefer_alloc_in_same_node = True

    class _Store:
        def __init__(self):
            self.calls = []

        def put(self, key, value, config=None):
            self.calls.append(("put", config))
            return 0

        def batch_put_from(self, keys, ptrs, sizes, config=None):
            self.calls.append(("batch_put_from", config))
            return [0] * len(keys)

        def batch_put_from_multi_buffers(self, keys, ptrs, sizes, config=None):
            self.calls.append(("batch_put_from_multi_buffers", config))
            return [0] * len(keys)

        def batch_get_into(self, keys, ptrs, sizes):
            self.calls.append(("batch_get_into", None))
            return [1] * len(keys)

    def setUp(self):
        self._saved = {
            name: os.environ.pop(name, None)
            for name in (
                l3_nof.ENV_NOF_REPLICA_NUM,
                l3_nof.ENV_MEMORY_REPLICA_NUM,
                l3_nof.ENV_PREFERRED_NOF_SEGMENTS,
            )
        }

    def tearDown(self):
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def _owner(self):
        return types.SimpleNamespace(
            store=self._Store(), _replicate_config_cls=self._Config
        )

    def test_disabled_by_default(self):
        owner = self._owner()
        raw = owner.store
        l3_nof.install_nof_replica_config(None, owner)
        self.assertIs(owner.store, raw)

    def test_config_is_attached_to_every_put(self):
        os.environ[l3_nof.ENV_NOF_REPLICA_NUM] = "1"
        os.environ[l3_nof.ENV_MEMORY_REPLICA_NUM] = "0"
        os.environ[l3_nof.ENV_PREFERRED_NOF_SEGMENTS] = "seg0, seg1"
        owner = self._owner()
        raw = owner.store
        l3_nof.install_nof_replica_config(None, owner)

        owner.store.put("k", b"v")
        owner.store.batch_put_from(["k"], [0], [1])
        owner.store.batch_put_from_multi_buffers(["k"], [[0]], [[1]])
        owner.store.batch_get_into(["k"], [0], [1])

        names = [name for name, _ in raw.calls]
        self.assertEqual(
            names,
            ["put", "batch_put_from", "batch_put_from_multi_buffers", "batch_get_into"],
        )
        for _name, config in raw.calls[:3]:
            self.assertEqual(config.nof_replica_num, 1)
            # memory_replica_num=0 means "write only to the NoF pool".
            self.assertEqual(config.replica_num, 0)
            self.assertEqual(config.preferred_nof_segments, ["seg0", "seg1"])
            # The master rejects NoF together with same-node preference.
            self.assertFalse(config.prefer_alloc_in_same_node)

    def test_caller_group_ids_and_0523_session_ids_are_preserved(self):
        os.environ[l3_nof.ENV_NOF_REPLICA_NUM] = "2"
        os.environ[l3_nof.ENV_MEMORY_REPLICA_NUM] = "0"
        owner = self._owner()
        raw = owner.store
        l3_nof.install_nof_replica_config(None, owner)

        caller_cfg = self._Config()
        caller_cfg.group_ids = ["g0"]
        caller_cfg.session_ids = ["sess-42"]
        owner.store.batch_put_from(["k"], [0], [1], caller_cfg)
        owner.store.batch_put_from_multi_buffers(["k"], [[0]], [[1]], caller_cfg)

        for _name, config in raw.calls:
            # Request-scoped copy preserves caller fields without mutating caller_cfg.
            self.assertIsNot(config, caller_cfg)
            self.assertEqual(config.group_ids, ["g0"])
            self.assertEqual(config.session_ids, ["sess-42"])
            self.assertEqual(config.nof_replica_num, 2)
            self.assertEqual(config.replica_num, 0)
            self.assertFalse(config.prefer_alloc_in_same_node)
        self.assertEqual(caller_cfg.nof_replica_num, 0)
        self.assertEqual(caller_cfg.replica_num, 1)
        self.assertTrue(caller_cfg.prefer_alloc_in_same_node)

    def test_missing_nof_support_fails_loudly(self):
        os.environ[l3_nof.ENV_NOF_REPLICA_NUM] = "1"

        class _OldConfig:
            def __init__(self):
                self.replica_num = 1

        owner = types.SimpleNamespace(
            store=self._Store(), _replicate_config_cls=_OldConfig
        )
        with self.assertRaisesRegex(RuntimeError, "USE_NOF"):
            l3_nof.install_nof_replica_config(None, owner)

    def test_install_is_idempotent(self):
        os.environ[l3_nof.ENV_NOF_REPLICA_NUM] = "1"
        owner = self._owner()
        l3_nof.install_nof_replica_config(None, owner)
        proxy = owner.store
        l3_nof.install_nof_replica_config(None, owner)
        self.assertIs(owner.store, proxy)

    def test_installed_before_the_warmup_put(self):
        # MooncakeStore.__init__ calls warmup() itself, and a failing warmup
        # raises before __init__ returns, so an AFTER hook on __init__ never
        # runs. The proxy therefore has to go in from warmup's BEFORE hook.
        os.environ[l3_nof.ENV_NOF_REPLICA_NUM] = "1"
        owner = self._owner()
        raw = owner.store

        def warmup(self):
            self.store.put("warmup", b"v")

        self.assertIsNone(l3_nof.install_nof_replica_config_before_warmup(owner))
        warmup(owner)

        _name, config = raw.calls[0]
        self.assertIsNotNone(config)
        self.assertEqual(config.nof_replica_num, 1)


class NofPreregisterDefaultContractTest(unittest.TestCase):
    """A non-NoF engine must not pay for SPDK, and an operator must stay in control.

    A mooncake built with ``-DUSE_NOF=ON`` brings up the SPDK/DPDK env during
    store setup. ``MC_DISABLE_NOF_PREREGISTER`` skips it, but mooncake reads
    the variable once and caches it, so the default has to be applied before
    ``store.setup()`` runs -- a regression here is silent: SPDK simply comes
    back and pins the scheduler thread again.
    """

    def setUp(self):
        self._saved = {
            name: os.environ.pop(name, None)
            for name in (
                l3_nof.ENV_DISABLE_NOF_PREREGISTER,
                l3_nof.ENV_NOF_REPLICA_NUM,
            )
        }

    def tearDown(self):
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_set_when_no_nof_pool_is_configured(self):
        l3_nof._apply_nof_preregister_default()
        self.assertEqual(os.environ[l3_nof.ENV_DISABLE_NOF_PREREGISTER], "1")

    def test_set_when_replica_num_is_explicitly_zero(self):
        os.environ[l3_nof.ENV_NOF_REPLICA_NUM] = "0"
        l3_nof._apply_nof_preregister_default()
        self.assertEqual(os.environ[l3_nof.ENV_DISABLE_NOF_PREREGISTER], "1")

    def test_left_unset_when_nof_replicas_are_requested(self):
        os.environ[l3_nof.ENV_NOF_REPLICA_NUM] = "2"
        l3_nof._apply_nof_preregister_default()
        self.assertNotIn(l3_nof.ENV_DISABLE_NOF_PREREGISTER, os.environ)

    def test_explicit_value_is_never_overwritten(self):
        # "0" means "do not disable" to mooncake's getenv, and it must survive
        # even though autodetection would have set "1" here.
        os.environ[l3_nof.ENV_DISABLE_NOF_PREREGISTER] = "0"
        l3_nof._apply_nof_preregister_default()
        self.assertEqual(os.environ[l3_nof.ENV_DISABLE_NOF_PREREGISTER], "0")

    def test_explicit_disable_survives_a_nof_pool(self):
        os.environ[l3_nof.ENV_DISABLE_NOF_PREREGISTER] = "1"
        os.environ[l3_nof.ENV_NOF_REPLICA_NUM] = "2"
        l3_nof._apply_nof_preregister_default()
        self.assertEqual(os.environ[l3_nof.ENV_DISABLE_NOF_PREREGISTER], "1")

    def test_default_is_applied_before_store_setup(self):
        """The value must be in place when ``__init__`` runs, not after."""
        seen = []
        fake_os = types.SimpleNamespace(
            sched_getaffinity=lambda _pid: set(range(8)),
            sched_setaffinity=lambda _pid, _mask: None,
            environ=os.environ,
        )
        saved_os = l3_nof.os
        try:
            l3_nof.os = fake_os
            l3_nof.keep_cpu_affinity_across_store_setup(
                lambda _self: seen.append(
                    os.environ.get(l3_nof.ENV_DISABLE_NOF_PREREGISTER)
                ),
                object(),
            )
        finally:
            l3_nof.os = saved_os
        self.assertEqual(seen, ["1"])


class MooncakePR37390ControlsContractTest(unittest.TestCase):
    """PR #37390 parity: replica_num, dfs_replica_num, and local_buffer_size controls."""

    class _FullReplicateConfig:
        def __init__(self):
            self.replica_num = 1
            self.dfs_replica_num = 0
            self.nof_replica_num = 0
            self.preferred_nof_segments = []
            self.prefer_alloc_in_same_node = True
            self.group_ids = None
            self.session_ids = None

    class _NoDfsReplicateConfig:
        def __init__(self):
            self.replica_num = 1
            self.nof_replica_num = 0
            self.preferred_nof_segments = []
            self.prefer_alloc_in_same_node = True
            self.group_ids = None
            self.session_ids = None

    class _MockRawStore:
        def __init__(self):
            self.setup_calls = []
            self.setup_dummy_calls = []
            self.put_calls = []
            self.batch_put_calls = []
            self.multi_put_calls = []

        def setup(self, *args, **kwargs):
            self.setup_calls.append((args, kwargs))
            return 0

        def setup_dummy(self, *args, **kwargs):
            self.setup_dummy_calls.append((args, kwargs))
            return 0

        def put(self, key, value, *args):
            if len(args) > 1 or (args and args[0] is None):
                raise TypeError("put expects omitted config or ReplicateConfig")
            self.put_calls.append((key, value, args))
            return 0

        def batch_put_from(self, keys, ptrs, sizes, *args):
            self.batch_put_calls.append((keys, ptrs, sizes, args))
            return [0] * len(keys)

        def batch_put_from_multi_buffers(self, keys, ptrs, sizes, *args):
            self.multi_put_calls.append((keys, ptrs, sizes, args))
            return [0] * len(keys)

    def setUp(self):
        self._env_keys = (
            l3_nof.ENV_NOF_REPLICA_NUM,
            l3_nof.ENV_MEMORY_REPLICA_NUM,
            l3_nof.ENV_PREFERRED_NOF_SEGMENTS,
            l3_nof.ENV_LOCAL_BUFFER_SIZE,
            l3_nof.ENV_CONFIG_PATH,
            l3_nof.ENV_OFFLOAD_BACKEND_DESCRIPTOR,
            "MC_G35_ENABLE",
            "MC_G35_ONLY",
        )
        self._saved = {k: os.environ.pop(k, None) for k in self._env_keys}

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _make_owner_and_config(
        self,
        *,
        extra_config=None,
        tenant_id="default",
        standalone_storage=False,
        enable_ssd_offload=False,
        ssd_offload_path=None,
        replicate_config_cls=_FullReplicateConfig,
    ):
        raw = self._MockRawStore()
        owner = types.SimpleNamespace(
            store=raw,
            _replicate_config_cls=replicate_config_cls,
            config=None,
        )
        cfg = types.SimpleNamespace(
            tenant_id=tenant_id,
            standalone_storage=standalone_storage,
            enable_ssd_offload=enable_ssd_offload,
            ssd_offload_path=ssd_offload_path,
        )
        storage_config = (
            types.SimpleNamespace(extra_config=extra_config)
            if extra_config is not None
            else None
        )
        return owner, raw, cfg, storage_config

    def test_parse_local_buffer_size_valid_and_invalid(self):
        self.assertEqual(l3_nof._parse_local_buffer_size(0), 0)
        self.assertEqual(l3_nof._parse_local_buffer_size(4096), 4096)
        self.assertEqual(l3_nof._parse_local_buffer_size(8192.0), 8192)
        self.assertEqual(l3_nof._parse_local_buffer_size("1024"), 1024)
        self.assertEqual(l3_nof._parse_local_buffer_size("1gb"), 1 << 30)
        self.assertEqual(l3_nof._parse_local_buffer_size(" 2 GB "), 2 << 30)
        for bad in (True, False, -1, -100, 1.5, "1.5gb", "-1gb", "abc", None, []):
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad!r}"):
                l3_nof._parse_local_buffer_size(bad)

    def test_local_buffer_size_precedence_and_setup_forwarding(self):
        import json as _json
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fp:
            _json.dump({"local_buffer_size": "2gb"}, fp)
            cfg_path = fp.name
        try:
            os.environ[l3_nof.ENV_CONFIG_PATH] = cfg_path
            os.environ[l3_nof.ENV_LOCAL_BUFFER_SIZE] = "4096"

            # 1. File beats env when extra_config omits local_buffer_size and endpoints.
            owner, raw, cfg, sc = self._make_owner_and_config(extra_config={})
            out = l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)
            self.assertEqual(out.local_buffer_size, 2 << 30)
            owner.store.setup("h", "m", 1024, 16 << 20, "rdma", "", "master", None)
            self.assertEqual(raw.setup_calls[0][0][3], 2 << 30)

            # 2. extra_config overrides file even when endpoints come from file.
            owner, raw, cfg, sc = self._make_owner_and_config(
                extra_config={"local_buffer_size": "1gb"}
            )
            out = l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)
            self.assertEqual(out.local_buffer_size, 1 << 30)
            owner.store.setup_dummy(1024, 16 << 20, "127.0.0.1:50052")
            self.assertEqual(raw.setup_dummy_calls[0][0][1], 1 << 30)

            # 3. extra_config endpoints without local_buffer_size use default 16 MiB,
            #    leaving store unwrapped.
            owner, raw, cfg, sc = self._make_owner_and_config(
                extra_config={"master_server_address": "127.0.0.1:50051"}
            )
            out = l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)
            self.assertEqual(out.local_buffer_size, l3_nof._DEFAULT_LOCAL_BUFFER_SIZE)
            self.assertIs(owner.store, raw)

            # 4. Env var applies when neither extra endpoints nor config file is set.
            os.environ.pop(l3_nof.ENV_CONFIG_PATH)
            owner, raw, cfg, sc = self._make_owner_and_config(extra_config=None)
            out = l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)
            self.assertEqual(out.local_buffer_size, 4096)
            owner.store.setup("h", "m", 1024, local_buffer_size=16 << 20)
            self.assertEqual(raw.setup_calls[0][1]["local_buffer_size"], 4096)
        finally:
            os.unlink(cfg_path)

    def test_local_buffer_size_zero_skips_warmup_and_keeps_proxy(self):
        owner, raw, cfg, sc = self._make_owner_and_config(
            extra_config={
                "master_server_address": "127.0.0.1:50051",
                "local_buffer_size": 0,
                "replica_num": 2,
            }
        )
        owner.config = l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)
        self.assertEqual(owner.config.local_buffer_size, 0)

        owner.store.setup("h", "m", 1024, 16 << 20, "rdma", "", "master", None)
        self.assertEqual(raw.setup_calls[0][0][3], 0)

        warmup_called = []
        l3_nof.control_warmup_for_buffer_and_replica(
            lambda _self: warmup_called.append(True), owner
        )
        self.assertEqual(warmup_called, [])

        # Subsequent writes still attach request-scoped replica_num=2.
        owner.store.batch_put_from(["k1"], [100], [64])
        self.assertEqual(raw.batch_put_calls[0][3][0].replica_num, 2)

    def test_replica_validation_and_env_conflict(self):
        for bad_extra in (
            {"replica_num": -1},
            {"replica_num": True},
            {"replica_num": "2"},
            {"dfs_replica_num": 2},
            {"dfs_replica_num": -1},
            {"dfs_replica_num": False},
            {"replica_num": 0, "dfs_replica_num": 0},
        ):
            owner, _raw, cfg, sc = self._make_owner_and_config(extra_config=bad_extra)
            with self.assertRaises(ValueError, msg=f"failed for {bad_extra!r}"):
                l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)

        # Conflict between extra_config.replica_num and SGLANG_MC_MEMORY_REPLICA_NUM (with NoF active).
        os.environ[l3_nof.ENV_NOF_REPLICA_NUM] = "1"
        os.environ[l3_nof.ENV_MEMORY_REPLICA_NUM] = "0"
        owner, _raw, cfg, sc = self._make_owner_and_config(
            extra_config={"replica_num": 2}
        )
        with self.assertRaisesRegex(ValueError, "Conflicting memory replica_num"):
            l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)

    def test_pure_nof_allowed_and_default_explicit_noop_on_old_mooncake(self):
        # Pure NoF (replica_num=0, nof=1) is valid.
        os.environ[l3_nof.ENV_NOF_REPLICA_NUM] = "1"
        owner, raw, cfg, sc = self._make_owner_and_config(
            extra_config={"replica_num": 0}
        )
        l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)
        owner.store.put("k", b"v")
        sent_cfg = raw.put_calls[0][2][0]
        self.assertEqual(sent_cfg.replica_num, 0)
        self.assertEqual(sent_cfg.nof_replica_num, 1)
        self.assertFalse(sent_cfg.prefer_alloc_in_same_node)

        # Explicit defaults (replica_num=1, dfs=0, nof=0) do not require ReplicateConfig.
        os.environ.pop(l3_nof.ENV_NOF_REPLICA_NUM)
        owner, raw, cfg, sc = self._make_owner_and_config(
            extra_config={"replica_num": 1, "dfs_replica_num": 0},
            replicate_config_cls=None,
        )
        l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)
        self.assertIs(owner.store, raw)
        self.assertFalse(owner._use_custom_replica_config)

    def test_embedded_and_standalone_dfs_prerequisites(self):
        # Embedded DFS rejects non-default tenant.
        owner, _raw, cfg, sc = self._make_owner_and_config(
            extra_config={"replica_num": 0, "dfs_replica_num": 1},
            tenant_id="tenant-a",
            enable_ssd_offload=True,
            ssd_offload_path="/tmp/mc",
        )
        os.environ[l3_nof.ENV_OFFLOAD_BACKEND_DESCRIPTOR] = (
            "distributed_storage_backend"
        )
        with self.assertRaisesRegex(ValueError, "tenant_id='default'"):
            l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)

        # Embedded DFS rejects local_buffer_size=0.
        owner, _raw, cfg, sc = self._make_owner_and_config(
            extra_config={
                "replica_num": 0,
                "dfs_replica_num": 1,
                "local_buffer_size": 0,
            },
            enable_ssd_offload=True,
            ssd_offload_path="/tmp/mc",
        )
        with self.assertRaisesRegex(ValueError, "positive local_buffer_size"):
            l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)

        # Embedded DFS rejects enable_ssd_offload=False.
        owner, _raw, cfg, sc = self._make_owner_and_config(
            extra_config={"replica_num": 0, "dfs_replica_num": 1},
            enable_ssd_offload=False,
            ssd_offload_path="/tmp/mc",
        )
        with self.assertRaisesRegex(ValueError, "enable_ssd_offload=true"):
            l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)

        # Embedded DFS rejects relative ssd_offload_path.
        owner, _raw, cfg, sc = self._make_owner_and_config(
            extra_config={"replica_num": 0, "dfs_replica_num": 1},
            enable_ssd_offload=True,
            ssd_offload_path="relative/path",
        )
        with self.assertRaisesRegex(ValueError, "absolute ssd_offload_path"):
            l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)

        # Embedded DFS rejects missing descriptor env var.
        os.environ.pop(l3_nof.ENV_OFFLOAD_BACKEND_DESCRIPTOR)
        owner, _raw, cfg, sc = self._make_owner_and_config(
            extra_config={"replica_num": 0, "dfs_replica_num": 1},
            enable_ssd_offload=True,
            ssd_offload_path="/tmp/mc",
        )
        with self.assertRaisesRegex(ValueError, "distributed_storage_backend"):
            l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)

        # Embedded DFS succeeds when all prerequisites are satisfied.
        os.environ[l3_nof.ENV_OFFLOAD_BACKEND_DESCRIPTOR] = (
            "distributed_storage_backend"
        )
        owner, raw, cfg, sc = self._make_owner_and_config(
            extra_config={
                "replica_num": 0,
                "dfs_replica_num": 1,
                "local_buffer_size": "1gb",
            },
            enable_ssd_offload=True,
            ssd_offload_path="/tmp/mc",
        )
        l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)
        owner.store.put("warmup", b"x")
        sent = raw.put_calls[0][2][0]
        self.assertEqual(sent.replica_num, 0)
        self.assertEqual(sent.dfs_replica_num, 1)

        # Standalone DFS does not require embedded SSD flags or positive local_buffer_size.
        os.environ.pop(l3_nof.ENV_OFFLOAD_BACKEND_DESCRIPTOR)
        owner, raw, cfg, sc = self._make_owner_and_config(
            extra_config={
                "replica_num": 0,
                "dfs_replica_num": 1,
                "local_buffer_size": 0,
            },
            standalone_storage=True,
            enable_ssd_offload=False,
            ssd_offload_path=None,
        )
        l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)
        self.assertEqual(owner.replica_num, 0)
        self.assertEqual(owner.dfs_replica_num, 1)

    def test_missing_dfs_capability_fails_fast(self):
        owner, _raw, cfg, sc = self._make_owner_and_config(
            extra_config={"replica_num": 0, "dfs_replica_num": 1},
            standalone_storage=True,
            replicate_config_cls=self._NoDfsReplicateConfig,
        )
        with self.assertRaisesRegex(RuntimeError, "dfs_replica_num"):
            l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)

    def test_request_scoped_isolation_and_single_level_proxy_unwrap(self):
        owner, raw, cfg, sc = self._make_owner_and_config(
            extra_config={"replica_num": 2, "local_buffer_size": "1gb"}
        )
        l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)
        # Re-installing via warmup BEFORE / __init__ AFTER must not nest a second proxy.
        l3_nof.install_nof_replica_config_before_warmup(owner)
        l3_nof.install_nof_replica_config(None, owner)
        self.assertIs(owner.store._store, raw)

        c1 = self._FullReplicateConfig()
        c1.group_ids = ["g1"]
        c1.session_ids = ["s1"]
        c1.data_type = "KV"
        owner.store.put("k0", b"v", c1)
        owner.store.batch_put_from(["k1"], [1], [64], c1)
        owner.store.batch_put_from_multi_buffers(["k2"], [[2]], [[64]], c1)
        sent0 = raw.put_calls[0][2][0]
        sent1 = raw.batch_put_calls[0][3][0]
        sent2 = raw.multi_put_calls[0][3][0]
        for sent in (sent0, sent1, sent2):
            self.assertIsNot(sent, c1)
            self.assertEqual(sent.replica_num, 2)
            self.assertEqual(sent.group_ids, ["g1"])
            self.assertEqual(sent.session_ids, ["s1"])
            self.assertEqual(sent.data_type, "KV")
        self.assertIsNot(sent1, sent2)
        self.assertEqual(c1.replica_num, 1)

        # Legacy _StoreWithReplicaConfig(store, config) path also stays non-mutating.
        legacy_own = self._FullReplicateConfig()
        legacy_own.nof_replica_num = 1
        legacy_own.replica_num = 0
        legacy_proxy = l3_nof._StoreWithReplicaConfig(raw, legacy_own)
        merged_legacy = legacy_proxy._merge(c1)
        self.assertIsNot(merged_legacy, c1)
        self.assertEqual(merged_legacy.data_type, "KV")
        self.assertEqual(merged_legacy.replica_num, 0)
        self.assertEqual(merged_legacy.nof_replica_num, 1)
        self.assertEqual(c1.replica_num, 1)
        self.assertEqual(c1.nof_replica_num, 0)

    def test_uninstantiable_replicate_config_fails_fast_at_startup(self):
        class _BadReplicateConfig:
            replica_num = 1

            def __init__(self, required_arg):
                self.required_arg = required_arg

        owner, _raw, cfg, sc = self._make_owner_and_config(
            extra_config={"replica_num": 2, "local_buffer_size": 0},
            replicate_config_cls=_BadReplicateConfig,
        )
        with self.assertRaisesRegex(RuntimeError, "Failed to instantiate"):
            l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)

    def test_legacy_memory_replica_env_semantics_preserved(self):
        # 1. Without NoF, SGLANG_MC_MEMORY_REPLICA_NUM is ignored (even 0 or 2).
        for raw_val in ("0", "2", "-1", "abc"):
            os.environ[l3_nof.ENV_MEMORY_REPLICA_NUM] = raw_val
            owner, raw, cfg, sc = self._make_owner_and_config(extra_config={})
            l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)
            self.assertEqual(owner.replica_num, 1)
            self.assertIs(owner.store, raw)

        # 2. With NoF=1, -1 means unset (default memory=1) and non-int warns & falls back.
        os.environ[l3_nof.ENV_NOF_REPLICA_NUM] = "1"
        os.environ[l3_nof.ENV_MEMORY_REPLICA_NUM] = "-1"
        owner, _raw, cfg, sc = self._make_owner_and_config(extra_config={})
        l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)
        self.assertEqual(owner.replica_num, 1)

        os.environ[l3_nof.ENV_MEMORY_REPLICA_NUM] = "not-an-int"
        owner, _raw, cfg, sc = self._make_owner_and_config(extra_config={})
        with self.assertLogs(l3_nof.logger, level="WARNING"):
            l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)
        self.assertEqual(owner.replica_num, 1)

        # 3. With NoF=1 and valid memory env, conflicting extra_config.replica_num still fails.
        os.environ[l3_nof.ENV_MEMORY_REPLICA_NUM] = "0"
        owner, _raw, cfg, sc = self._make_owner_and_config(
            extra_config={"replica_num": 2}
        )
        with self.assertRaisesRegex(ValueError, "Conflicting memory replica_num"):
            l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)

    def test_hook_registry_scoping_isolates_embedding_store_and_orders_warmup(self):
        """Simulate sglang 0.5.23 HookRegistry patching and MooncakeStore inheritance."""
        import functools

        def _wrap(original_fn, hook, kind):
            if kind == "before":

                @functools.wraps(original_fn)
                def w(*args, **kwargs):
                    res = hook(*args, **kwargs)
                    if res is not None:
                        args, kwargs = res
                    return original_fn(*args, **kwargs)

                return w
            if kind == "after":

                @functools.wraps(original_fn)
                def w(*args, **kwargs):
                    res = original_fn(*args, **kwargs)
                    mod = hook(res, *args, **kwargs)
                    return mod if mod is not None else res

                return w
            if kind == "around":

                @functools.wraps(original_fn)
                def w(*args, **kwargs):
                    return hook(original_fn, *args, **kwargs)

                return w
            raise AssertionError(kind)

        class _Base:
            def _load_config(self, storage_config=None):
                return types.SimpleNamespace(
                    tenant_id="default",
                    standalone_storage=False,
                    enable_ssd_offload=False,
                    ssd_offload_path=None,
                )

        class _EmbeddingStore(_Base):
            def __init__(self):
                # Mirrors v0.5.23 MooncakeEmbeddingStore: no _replicate_config_cls.
                self.store = MooncakePR37390ControlsContractTest._MockRawStore()
                self.config = self._load_config(None)

        warmup_events = []

        class _HiCacheStore(_Base):
            def __init__(self, storage_config=None):
                self._replicate_config_cls = (
                    MooncakePR37390ControlsContractTest._FullReplicateConfig
                )
                self.store = MooncakePR37390ControlsContractTest._MockRawStore()
                self.config = self._load_config(storage_config)
                self.store.setup("h", "m", 1024, 16 << 20, "rdma", "", "m", None)
                self.warmup()

            def warmup(self):
                warmup_events.append("original_warmup")
                self.store.put("warmup", b"v")

        # Apply registered hooks to _HiCacheStore in exact registration order.
        by_method = {"_load_config": [], "warmup": [], "__init__": []}
        for target, kind, fn in REGISTERED_HOOKS:
            if target.endswith("MooncakeStore._load_config"):
                by_method["_load_config"].append((kind, fn))
            elif target.endswith("MooncakeStore.warmup"):
                by_method["warmup"].append((kind, fn))
            elif target.endswith("MooncakeStore.__init__"):
                by_method["__init__"].append((kind, fn))
        self.assertEqual([k for k, _ in by_method["_load_config"]], ["after"])
        self.assertEqual([k for k, _ in by_method["warmup"]], ["around", "before"])

        for attr, hooks in by_method.items():
            wrapped = getattr(_HiCacheStore, attr)
            for kind, fn in hooks:
                wrapped = _wrap(wrapped, fn, kind)
            setattr(_HiCacheStore, attr, wrapped)

        # Sibling _EmbeddingStore is completely untouched even with NoF=1 & buf=0.
        os.environ[l3_nof.ENV_NOF_REPLICA_NUM] = "1"
        os.environ[l3_nof.ENV_LOCAL_BUFFER_SIZE] = "0"
        emb = _EmbeddingStore()
        self.assertFalse(hasattr(emb.config, "local_buffer_size"))
        self.assertIsInstance(emb.store, self._MockRawStore)

        # _HiCacheStore receives local_buffer_size=0 in setup, skips original_warmup,
        # and keeps single-level proxy active for writes.
        os.environ.pop(l3_nof.ENV_NOF_REPLICA_NUM)
        sc = types.SimpleNamespace(
            extra_config={
                "master_server_address": "127.0.0.1:50051",
                "local_buffer_size": 0,
                "replica_num": 2,
            }
        )
        hc = _HiCacheStore(sc)
        self.assertEqual(warmup_events, [])
        self.assertEqual(hc.store._store.setup_calls[0][0][3], 0)
        hc.store.batch_put_from(["k"], [1], [64])
        self.assertEqual(hc.store._store.batch_put_calls[0][3][0].replica_num, 2)

    def test_warmup_error_context_and_g35_warnings(self):
        # Default (1,0,0) + 16 MiB under MC_G35_ONLY=1 should NOT emit spurious warnings.
        os.environ["MC_G35_ONLY"] = "1"
        owner_def, _raw_def, cfg_def, sc_def = self._make_owner_and_config(
            extra_config={}
        )
        with self.assertNoLogs(l3_nof.logger, level="WARNING"):
            l3_nof.configure_mooncake_placement_and_buffer(cfg_def, owner_def, sc_def)

        # Custom policy or local_buffer_size=0 under MC_G35_ONLY=1 (even without
        # MC_G35_ENABLE=1) emits clear warnings.
        owner, _raw, cfg, sc = self._make_owner_and_config(
            extra_config={"replica_num": 2, "local_buffer_size": 0}
        )
        with self.assertLogs(l3_nof.logger, level="WARNING") as logs:
            l3_nof.configure_mooncake_placement_and_buffer(cfg, owner, sc)
        self.assertTrue(any("MC_G35_ONLY=1" in msg for msg in logs.output))
        self.assertTrue(any("local_buffer_size=0" in msg for msg in logs.output))

        # Custom NoF under MC_G35_ONLY=1 also warns.
        os.environ[l3_nof.ENV_NOF_REPLICA_NUM] = "1"
        owner_nof, _raw_nof, cfg_nof, sc_nof = self._make_owner_and_config(
            extra_config={}
        )
        with self.assertLogs(l3_nof.logger, level="WARNING") as logs_nof:
            l3_nof.configure_mooncake_placement_and_buffer(cfg_nof, owner_nof, sc_nof)
        self.assertTrue(any("nof_replica_num=1" in msg for msg in logs_nof.output))
        os.environ.pop(l3_nof.ENV_NOF_REPLICA_NUM)

        def failing_warmup(_self):
            raise RuntimeError("Warmup put failed")

        owner_w, _raw_w, cfg_w, sc_w = self._make_owner_and_config(
            extra_config={"replica_num": 2}
        )
        l3_nof.configure_mooncake_placement_and_buffer(cfg_w, owner_w, sc_w)
        with self.assertRaisesRegex(
            RuntimeError, r"replica_num=2, dfs_replica_num=0, nof_replica_num=0"
        ):
            l3_nof.control_warmup_for_buffer_and_replica(failing_warmup, owner_w)


if __name__ == "__main__":
    unittest.main()
