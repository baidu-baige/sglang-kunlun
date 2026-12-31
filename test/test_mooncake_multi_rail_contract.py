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
"""Contract for Mooncake multi-rail prefetch, parallel_get, and GLM-5.3 mixed-INT8 key isolation."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]


def _get_bool_env_var(name: str, default: str = "false") -> bool:
    return os.environ.get(name, default).strip().lower() in ("true", "1")


def _load_modules():
    """Import ``mooncake_multi_rail`` and ``shared_host_kv`` with or without sglang."""
    registered: dict[str, tuple[str, object]] = {}

    class _FakeHookType:
        BEFORE = "before"
        AFTER = "after"
        AROUND = "around"
        REPLACE = "replace"

    def _fake_plugin_hook(target: str, type=None):
        def decorate(fn):
            registered[target] = (type, fn)
            return fn

        return decorate

    fake_registry = types.ModuleType("sglang.srt.plugins.hook_registry")
    fake_registry.HookType = _FakeHookType
    fake_registry.plugin_hook = _fake_plugin_hook

    fake_utils = types.ModuleType("sglang.srt.utils")
    fake_utils.get_bool_env_var = _get_bool_env_var

    pkg_sglang = types.ModuleType("sglang")
    pkg_srt = types.ModuleType("sglang.srt")
    pkg_plugins = types.ModuleType("sglang.srt.plugins")

    pkg_kunlun = types.ModuleType("sglang_kunlun")
    pkg_kunlun.__path__ = [str(ROOT / "sglang_kunlun")]
    pkg_hooks = types.ModuleType("sglang_kunlun.hooks")
    pkg_hooks.__path__ = [str(ROOT / "sglang_kunlun/hooks")]
    pkg_mem_cache = types.ModuleType("sglang_kunlun.hooks.mem_cache")
    pkg_mem_cache.__path__ = [str(ROOT / "sglang_kunlun/hooks/mem_cache")]

    overrides = {
        "sglang": pkg_sglang,
        "sglang.srt": pkg_srt,
        "sglang.srt.plugins": pkg_plugins,
        "sglang.srt.plugins.hook_registry": fake_registry,
        "sglang.srt.utils": fake_utils,
        "sglang_kunlun": pkg_kunlun,
        "sglang_kunlun.hooks": pkg_hooks,
        "sglang_kunlun.hooks.mem_cache": pkg_mem_cache,
    }
    saved = {name: sys.modules.get(name) for name in overrides}
    saved_targets = {
        name: sys.modules.get(name)
        for name in (
            "sglang_kunlun.hooks.mem_cache.shared_host_kv",
            "sglang_kunlun.hooks.mem_cache.mooncake_multi_rail",
        )
    }
    try:
        sys.modules.update(overrides)

        shared_spec = importlib.util.spec_from_file_location(
            "sglang_kunlun.hooks.mem_cache.shared_host_kv",
            ROOT / "sglang_kunlun/hooks/mem_cache/shared_host_kv.py",
        )
        shared_mod = importlib.util.module_from_spec(shared_spec)
        sys.modules[shared_spec.name] = shared_mod
        shared_spec.loader.exec_module(shared_mod)
        pkg_mem_cache.shared_host_kv = shared_mod

        rail_spec = importlib.util.spec_from_file_location(
            "sglang_kunlun.hooks.mem_cache.mooncake_multi_rail",
            ROOT / "sglang_kunlun/hooks/mem_cache/mooncake_multi_rail.py",
        )
        rail_mod = importlib.util.module_from_spec(rail_spec)
        sys.modules[rail_spec.name] = rail_mod
        rail_spec.loader.exec_module(rail_mod)
        pkg_mem_cache.mooncake_multi_rail = rail_mod
        return rail_mod, shared_mod, registered
    finally:
        for name, mod in {**saved, **saved_targets}.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


mooncake_multi_rail, shared_host_kv, REGISTERED_HOOKS = _load_modules()


class _FakeRail:
    def __init__(self, results=None, error=None, register_rc=0):
        self.calls = []
        self.multi_calls = []
        self.registered = []
        self._results = results
        self._error = error
        self._register_rc = register_rc

    def batch_get_into(self, key_strs, ptrs, sizes):
        self.calls.append((list(key_strs), list(ptrs), list(sizes)))
        if self._error is not None:
            raise self._error
        if self._results is not None:
            return list(self._results)
        return [1] * len(key_strs)

    def batch_get_into_multi_buffers(self, key_strs, ptrs, sizes):
        self.multi_calls.append((list(key_strs), list(ptrs), list(sizes)))
        if self._error is not None:
            raise self._error
        if self._results is not None:
            return list(self._results)
        return [len(p) for p in ptrs]

    def register_buffer(self, ptr, size):
        self.registered.append((ptr, size))
        return self._register_rc


class _FakeHostPool:
    page_size = 2
    kv_buffer = object()


class _FakeMooncakeStore:
    def __init__(self, rails, *, multi_buffer: bool = False):
        self._multi_rail_stores = rails
        self._multi_buffer = multi_buffer
        self.mem_pool_host = _FakeHostPool()
        self.enable_storage_metrics = False
        self.is_mla_backend = True
        self.should_split_heads = False
        self.gb_per_page = 0.01

    def _tag_keys(self, keys):
        return list(keys)

    def _batch_preprocess(self, keys, host_indices):
        return list(keys), [0] * len(keys), [1] * len(keys)

    def _uses_multi_buffer(self, ptrs):
        return self._multi_buffer or (bool(ptrs) and isinstance(ptrs[0], (list, tuple)))

    def _batch_postprocess(self, results, is_set_operate=False):
        return list(results)


class MooncakeMultiRailContractTest(unittest.TestCase):
    ENV = "SGLANG_HICACHE_MOONCAKE_MULTI_RAIL"

    def setUp(self):
        self._old_env = os.environ.pop(self.ENV, None)
        self._old_devices = os.environ.pop(mooncake_multi_rail.ENV_DEVICES, None)
        self._old_min_pages = os.environ.pop(mooncake_multi_rail.ENV_MIN_PAGES, None)

    def tearDown(self):
        for name, value in (
            (self.ENV, self._old_env),
            (mooncake_multi_rail.ENV_DEVICES, self._old_devices),
            (mooncake_multi_rail.ENV_MIN_PAGES, self._old_min_pages),
        ):
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_expected_0523_hooks_are_registered(self):
        self.assertEqual(
            {target: kind for target, (kind, _fn) in REGISTERED_HOOKS.items()},
            {
                "sglang.srt.mem_cache.pool_host.mla.MLATokenToKVPoolHost.__init__": "after",
                "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.MooncakeStore.__init__": "after",
                "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.MooncakeBaseStore.register_buffer": "around",
                "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.MooncakeStore._get_batch_zero_copy_impl": "around",
            },
        )

    def test_device_env_override(self):
        os.environ[mooncake_multi_rail.ENV_DEVICES] = "mlx5_2, mlx5_4"
        self.assertEqual(mooncake_multi_rail._discover_devices(), ["mlx5_2", "mlx5_4"])

    def test_shard_slices(self):
        self.assertEqual(
            mooncake_multi_rail._shard_slices(10, 4),
            [(0, 3), (3, 6), (6, 8), (8, 10)],
        )
        self.assertEqual(mooncake_multi_rail._shard_slices(4, 2), [(0, 2), (2, 4)])
        self.assertEqual(mooncake_multi_rail._shard_slices(1, 4), [(0, 1)])

    def test_zero_copy_read_splits_keys_across_rails(self):
        rails = [_FakeRail(), _FakeRail()]
        owner = _FakeMooncakeStore(rails)
        keys = [f"k{i}" for i in range(8)]
        result = mooncake_multi_rail.parallel_batch_get_into(
            None, owner, keys, list(range(8)), [100] * 8
        )
        self.assertEqual([c[0] for c in rails[0].calls], [["k0", "k1", "k2", "k3"]])
        self.assertEqual([c[0] for c in rails[1].calls], [["k4", "k5", "k6", "k7"]])
        self.assertEqual(result, [1] * 8)

    def test_zero_copy_v2_multi_buffer_read_splits_across_rails(self):
        # 0.5.23 _batch_io_v2 normalizes multi-buffer ptrs/sizes into equal-length
        # list-of-lists; contiguous slicing must dispatch to
        # batch_get_into_multi_buffers and preserve result order.
        rails = [_FakeRail(), _FakeRail()]
        owner = _FakeMooncakeStore(rails, multi_buffer=True)
        keys = [f"v2_k{i}" for i in range(8)]
        ptrs = [[1000 + i, 2000 + i] if i % 2 == 0 else [3000 + i] for i in range(8)]
        sizes = [[64, 64] if i % 2 == 0 else [128] for i in range(8)]
        result = mooncake_multi_rail.parallel_batch_get_into(
            None, owner, keys, ptrs, sizes
        )
        self.assertEqual(rails[0].calls, [])
        self.assertEqual(rails[1].calls, [])
        self.assertEqual(rails[0].multi_calls, [(keys[:4], ptrs[:4], sizes[:4])])
        self.assertEqual(rails[1].multi_calls, [(keys[4:], ptrs[4:], sizes[4:])])
        self.assertEqual(result, [2, 1, 2, 1, 2, 1, 2, 1])

    def test_rail_failure_falls_back_to_one_serial_call(self):
        rails = [_FakeRail(), _FakeRail(error=RuntimeError("boom"))]
        owner = _FakeMooncakeStore(rails)
        keys = [f"k{i}" for i in range(8)]
        calls = []

        def original(self, key_strs, buffer_ptrs, buffer_sizes):
            calls.append(list(key_strs))
            return "primary"

        self.assertEqual(
            mooncake_multi_rail.parallel_batch_get_into(
                original, owner, keys, [0] * 8, [1] * 8
            ),
            "primary",
        )
        self.assertEqual(calls, [keys])

    def test_small_batches_bypass_the_rails(self):
        rails = [_FakeRail(), _FakeRail()]
        owner = _FakeMooncakeStore(rails)
        keys = ["k0", "k1"]
        calls = []

        def original(self, key_strs, buffer_ptrs, buffer_sizes):
            calls.append(list(key_strs))
            return [1] * len(key_strs)

        mooncake_multi_rail.parallel_batch_get_into(
            original, owner, keys, [0] * 2, [1] * 2
        )
        self.assertEqual(calls, [keys])
        self.assertEqual(rails[0].calls, [])

    def test_register_buffer_replicates_to_rails_and_handles_proxy(self):
        primary_rail = _FakeRail()
        extra_rail = _FakeRail()
        failing_rail = _FakeRail(register_rc=-1)
        owner = _FakeMooncakeStore([primary_rail, extra_rail, failing_rail])
        # Simulate l3_nof._StoreWithReplicaConfig wrapping the primary store.
        owner.store = types.SimpleNamespace(_store=primary_rail)
        tensor = torch.zeros(4, dtype=torch.uint8)
        primary = []

        def original(self, tensor):
            primary.append(tensor)
            return "ok"

        self.assertEqual(
            mooncake_multi_rail.register_buffer_on_rails(original, owner, tensor),
            "ok",
        )
        self.assertEqual(len(primary), 1)
        # Primary was already registered by original_fn; failing rail is dropped.
        self.assertEqual(primary_rail.registered, [])
        self.assertEqual(extra_rail.registered, [(tensor.data_ptr(), 4)])
        self.assertEqual(owner._multi_rail_stores, [primary_rail, extra_rail])

    def test_register_buffer_uses_shared_padded_span_and_dedups_per_rail(self):
        # Rails must register the same 2 MiB-aligned span as the primary store,
        # and a second view inside the same shared span must not re-register on
        # extra rails regardless of hook order.
        primary_rail = _FakeRail()
        extra_rail = _FakeRail()
        owner = _FakeMooncakeStore([primary_rail, extra_rail])
        owner.store = primary_rail
        span_tensor = torch.zeros(128, dtype=torch.uint8)
        logical_a = span_tensor[:100]
        logical_b = span_tensor[16:80]
        with mock.patch.object(
            shared_host_kv,
            "registration_tensor",
            new=lambda tensor: span_tensor,
            create=True,
        ):
            mooncake_multi_rail.register_buffer_on_rails(
                lambda self, tensor: "ok", owner, logical_a
            )
            mooncake_multi_rail.register_buffer_on_rails(
                lambda self, tensor: "ok", owner, logical_b
            )
        self.assertEqual(extra_rail.registered, [(span_tensor.data_ptr(), 128)])

    def test_setup_is_gated_by_leader_and_env(self):
        os.environ[self.ENV] = "1"
        old_active = shared_host_kv.active
        old_leader = shared_host_kv.is_leader
        old_discover = mooncake_multi_rail._discover_devices
        old_build = mooncake_multi_rail._build_rails
        try:
            shared_host_kv.active = lambda: True
            shared_host_kv.is_leader = lambda: True
            mooncake_multi_rail._discover_devices = lambda: ["mlx5_2", "mlx5_3"]
            mooncake_multi_rail._build_rails = lambda owner, cfg, devs: (
                ["s0", "s1"],
                list(devs),
            )
            owner = types.SimpleNamespace(
                config=types.SimpleNamespace(standalone_storage=False, device_name=""),
                store=object(),
            )
            mooncake_multi_rail.setup_multi_rail(None, owner, storage_config=object())
            self.assertEqual(owner._multi_rail_stores, ["s0", "s1"])
            self.assertEqual(owner._multi_rail_devices, ["mlx5_2", "mlx5_3"])

            # Not the leader: nothing is created.
            shared_host_kv.is_leader = lambda: False
            follower = types.SimpleNamespace(
                config=types.SimpleNamespace(standalone_storage=False, device_name=""),
                store=object(),
            )
            mooncake_multi_rail.setup_multi_rail(
                None, follower, storage_config=object()
            )
            self.assertFalse(hasattr(follower, "_multi_rail_stores"))
        finally:
            shared_host_kv.active = old_active
            shared_host_kv.is_leader = old_leader
            mooncake_multi_rail._discover_devices = old_discover
            mooncake_multi_rail._build_rails = old_build

    def test_create_rail_store_isolates_per_rail_ssd_offload_path(self):
        setup_calls = []

        class _FakeDistributedStore:
            def setup(self, *args, **kwargs):
                setup_calls.append((args, kwargs))
                return 0

        fake_mc_mod = types.ModuleType(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store"
        )
        fake_mc_mod.DEFAULT_LOCAL_BUFFER_SIZE = 16 * 1024 * 1024
        fake_mc_mod.DEFAULT_TENANT_ID = "default"

        with tempfile.TemporaryDirectory() as tmpdir:
            owner = types.SimpleNamespace(
                config=types.SimpleNamespace(
                    local_hostname="node0",
                    metadata_server="P2PHANDSHAKE",
                    global_segment_size=64 * 1024 * 1024,
                    protocol="rdma",
                    device_name="mlx5_0",
                    master_server_address="127.0.0.1:50051",
                    enable_ssd_offload=True,
                    ssd_offload_path=tmpdir,
                    tenant_id="tenant-a",
                ),
                _import_mooncake_store=lambda: _FakeDistributedStore,
            )
            storage_config = types.SimpleNamespace(
                dp_rank=1, tp_rank=2, tp_size=4, pp_rank=0, pp_size=2, attn_cp_rank=3
            )
            with mock.patch.dict(
                sys.modules,
                {
                    "sglang": types.ModuleType("sglang"),
                    "sglang.srt": types.ModuleType("sglang.srt"),
                    "sglang.srt.mem_cache": types.ModuleType("sglang.srt.mem_cache"),
                    "sglang.srt.mem_cache.storage": types.ModuleType(
                        "sglang.srt.mem_cache.storage"
                    ),
                    "sglang.srt.mem_cache.storage.mooncake_store": types.ModuleType(
                        "sglang.srt.mem_cache.storage.mooncake_store"
                    ),
                    fake_mc_mod.__name__: fake_mc_mod,
                },
            ):
                mooncake_multi_rail._create_rail_store(owner, storage_config, "mlx5_2")
                mooncake_multi_rail._create_rail_store(owner, storage_config, "mlx5_3")

            self.assertEqual(len(setup_calls), 2)
            args0, kw0 = setup_calls[0]
            args1, kw1 = setup_calls[1]
            self.assertEqual(args0[0], "node0-mlx5_2")
            self.assertEqual(args1[0], "node0-mlx5_3")
            self.assertEqual(args0[2], 64 * 1024 * 1024 // (4 * 2))
            self.assertEqual(kw0["tenant_id"], "tenant-a")
            self.assertEqual(kw0["enable_ssd_offload"], True)
            expected0 = os.path.join(tmpdir, "rank_1_2_0_3_rail_mlx5_2")
            expected1 = os.path.join(tmpdir, "rank_1_2_0_3_rail_mlx5_3")
            self.assertEqual(kw0["ssd_offload_path"], expected0)
            self.assertEqual(kw1["ssd_offload_path"], expected1)
            self.assertNotEqual(kw0["ssd_offload_path"], kw1["ssd_offload_path"])
            self.assertTrue(os.path.isdir(expected0))
            self.assertTrue(os.path.isdir(expected1))

    def test_create_rail_store_retries_without_unsupported_ssd_offload_kwargs(self):
        attempts = []

        class _LegacyDistributedStore:
            def setup(self, *args, **kwargs):
                attempts.append(dict(kwargs))
                if "enable_ssd_offload" in kwargs or "ssd_offload_path" in kwargs:
                    raise TypeError(
                        "setup() got unexpected keyword arguments: "
                        "'enable_ssd_offload', 'ssd_offload_path'"
                    )
                return 0

        fake_mc_mod = types.ModuleType(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store"
        )
        fake_mc_mod.DEFAULT_LOCAL_BUFFER_SIZE = 16 * 1024 * 1024
        fake_mc_mod.DEFAULT_TENANT_ID = "default"

        with tempfile.TemporaryDirectory() as tmpdir:
            owner = types.SimpleNamespace(
                config=types.SimpleNamespace(
                    local_hostname="node0",
                    metadata_server="P2PHANDSHAKE",
                    global_segment_size=64 * 1024 * 1024,
                    protocol="rdma",
                    device_name="mlx5_0",
                    master_server_address="127.0.0.1:50051",
                    enable_ssd_offload=True,
                    ssd_offload_path=tmpdir,
                    tenant_id="default",
                ),
                _import_mooncake_store=lambda: _LegacyDistributedStore,
            )
            with mock.patch.dict(
                sys.modules,
                {
                    "sglang": types.ModuleType("sglang"),
                    "sglang.srt": types.ModuleType("sglang.srt"),
                    "sglang.srt.mem_cache": types.ModuleType("sglang.srt.mem_cache"),
                    "sglang.srt.mem_cache.storage": types.ModuleType(
                        "sglang.srt.mem_cache.storage"
                    ),
                    "sglang.srt.mem_cache.storage.mooncake_store": types.ModuleType(
                        "sglang.srt.mem_cache.storage.mooncake_store"
                    ),
                    fake_mc_mod.__name__: fake_mc_mod,
                },
            ):
                mooncake_multi_rail._create_rail_store(owner, None, "mlx5_2")
        self.assertEqual(len(attempts), 2)
        self.assertIn("ssd_offload_path", attempts[0])
        self.assertEqual(attempts[1], {})

    def test_rail_executor_sizes_for_parallel_get_shards(self):
        old_executor = mooncake_multi_rail._executor
        old_parallel = os.environ.get(mooncake_multi_rail.ENV_PARALLEL_GET)
        try:
            mooncake_multi_rail._executor = None
            os.environ[mooncake_multi_rail.ENV_PARALLEL_GET] = "16"
            executor = mooncake_multi_rail._rail_executor(2)
            self.assertEqual(executor._max_workers, 16)
            executor.shutdown(wait=True)
        finally:
            mooncake_multi_rail._executor = old_executor
            if old_parallel is None:
                os.environ.pop(mooncake_multi_rail.ENV_PARALLEL_GET, None)
            else:
                os.environ[mooncake_multi_rail.ENV_PARALLEL_GET] = old_parallel

    def test_create_rail_store_rejects_unsupported_tenant_id(self):
        class _OldDistributedStore:
            def setup(self, *args, **kwargs):
                if "tenant_id" in kwargs:
                    raise TypeError(
                        "setup() got an unexpected keyword argument 'tenant_id'"
                    )
                return 0

        fake_mc_mod = types.ModuleType(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store"
        )
        fake_mc_mod.DEFAULT_LOCAL_BUFFER_SIZE = 16 * 1024 * 1024
        fake_mc_mod.DEFAULT_TENANT_ID = "default"

        owner = types.SimpleNamespace(
            config=types.SimpleNamespace(
                local_hostname="node0",
                metadata_server="P2PHANDSHAKE",
                global_segment_size=64 * 1024 * 1024,
                protocol="rdma",
                device_name="mlx5_0",
                master_server_address="127.0.0.1:50051",
                enable_ssd_offload=False,
                ssd_offload_path=None,
                tenant_id="tenant-a",
            ),
            _import_mooncake_store=lambda: _OldDistributedStore,
        )
        with mock.patch.dict(
            sys.modules,
            {
                "sglang": types.ModuleType("sglang"),
                "sglang.srt": types.ModuleType("sglang.srt"),
                "sglang.srt.mem_cache": types.ModuleType("sglang.srt.mem_cache"),
                "sglang.srt.mem_cache.storage": types.ModuleType(
                    "sglang.srt.mem_cache.storage"
                ),
                "sglang.srt.mem_cache.storage.mooncake_store": types.ModuleType(
                    "sglang.srt.mem_cache.storage.mooncake_store"
                ),
                fake_mc_mod.__name__: fake_mc_mod,
            },
        ):
            with self.assertRaisesRegex(RuntimeError, "tenant_id"):
                mooncake_multi_rail._create_rail_store(owner, None, "mlx5_2")

    def test_create_rail_store_forwards_config_local_buffer_size(self):
        seen_buf_sizes = []

        class _CapturingStore:
            def setup(self, *args, **kwargs):
                seen_buf_sizes.append(args[3])
                return 0

        fake_mc_mod = types.ModuleType(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store"
        )
        fake_mc_mod.DEFAULT_LOCAL_BUFFER_SIZE = 16 * 1024 * 1024
        fake_mc_mod.DEFAULT_TENANT_ID = "default"

        for custom_buf in (0, 1 << 30):
            owner = types.SimpleNamespace(
                config=types.SimpleNamespace(
                    local_hostname="node0",
                    metadata_server="P2PHANDSHAKE",
                    global_segment_size=64 * 1024 * 1024,
                    local_buffer_size=custom_buf,
                    protocol="rdma",
                    device_name="mlx5_0",
                    master_server_address="127.0.0.1:50051",
                    enable_ssd_offload=False,
                    ssd_offload_path=None,
                    tenant_id="default",
                ),
                _import_mooncake_store=lambda: _CapturingStore,
            )
            with mock.patch.dict(
                sys.modules,
                {
                    "sglang": types.ModuleType("sglang"),
                    "sglang.srt": types.ModuleType("sglang.srt"),
                    "sglang.srt.mem_cache": types.ModuleType("sglang.srt.mem_cache"),
                    "sglang.srt.mem_cache.storage": types.ModuleType(
                        "sglang.srt.mem_cache.storage"
                    ),
                    "sglang.srt.mem_cache.storage.mooncake_store": types.ModuleType(
                        "sglang.srt.mem_cache.storage.mooncake_store"
                    ),
                    fake_mc_mod.__name__: fake_mc_mod,
                },
            ):
                mooncake_multi_rail._create_rail_store(owner, None, "mlx5_2")
        self.assertEqual(seen_buf_sizes, [0, 1 << 30])


class ParallelZeroCopyGetContractTest(unittest.TestCase):
    """One store, many shards: the only fan-out that helps a single-NIC target.

    A single-NIC NVMe-oF measurement on production-sized objects gives
    8.1 GiB/s with one stream and 25.4 GiB/s with 16 threads, and the leader
    rank issues reads serially, so the read path runs at about one stream.
    """

    def setUp(self):
        self._saved = {
            name: os.environ.pop(name, None)
            for name in (
                mooncake_multi_rail.ENV_PARALLEL_GET,
                mooncake_multi_rail.ENV_PARALLEL_GET_MIN_KEYS,
            )
        }

    def tearDown(self):
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def _original(self, calls):
        def original(_self, key_strs, ptrs, sizes, *args, **kwargs):
            calls.append(list(key_strs))
            return [len(k) for k in key_strs]

        return original

    def test_serial_by_default(self):
        calls = []
        keys = [f"k{i}" for i in range(16)]
        result = mooncake_multi_rail.parallel_batch_get_into(
            self._original(calls), object(), keys, list(range(16)), [1] * 16
        )
        self.assertEqual(calls, [keys])
        self.assertEqual(result, [len(k) for k in keys])

    def test_batch_is_split_into_contiguous_shards(self):
        os.environ[mooncake_multi_rail.ENV_PARALLEL_GET] = "4"
        calls = []
        keys = [f"k{i}" for i in range(8)]
        result = mooncake_multi_rail.parallel_batch_get_into(
            self._original(calls), object(), keys, list(range(8)), [1] * 8
        )
        self.assertEqual(
            sorted(calls),
            sorted([["k0", "k1"], ["k2", "k3"], ["k4", "k5"], ["k6", "k7"]]),
        )
        # Results must stay in the caller's key order, not completion order.
        self.assertEqual(result, [len(k) for k in keys])

    def test_v2_multi_buffer_parallel_get_preserves_nested_slices(self):
        os.environ[mooncake_multi_rail.ENV_PARALLEL_GET] = "4"
        seen = []

        def original(_self, key_strs, ptrs, sizes, *args, **kwargs):
            seen.append((list(key_strs), list(ptrs), list(sizes)))
            return [sum(s) for s in sizes]

        keys = [f"v2_{i}" for i in range(8)]
        ptrs = [[10 * i, 10 * i + 1] for i in range(8)]
        sizes = [[i + 1, 10] for i in range(8)]
        result = mooncake_multi_rail.parallel_batch_get_into(
            original, object(), keys, ptrs, sizes
        )
        self.assertEqual(len(seen), 4)
        self.assertEqual(result, [i + 11 for i in range(8)])

    def test_small_batches_stay_serial(self):
        os.environ[mooncake_multi_rail.ENV_PARALLEL_GET] = "4"
        os.environ[mooncake_multi_rail.ENV_PARALLEL_GET_MIN_KEYS] = "16"
        calls = []
        keys = [f"k{i}" for i in range(8)]
        mooncake_multi_rail.parallel_batch_get_into(
            self._original(calls), object(), keys, list(range(8)), [1] * 8
        )
        self.assertEqual(calls, [keys])

    def test_shard_failure_falls_back_to_one_serial_call(self):
        os.environ[mooncake_multi_rail.ENV_PARALLEL_GET] = "4"
        calls = []

        def flaky(_self, key_strs, ptrs, sizes, *args, **kwargs):
            calls.append(list(key_strs))
            if len(calls) <= 4 and "k2" in key_strs:
                raise RuntimeError("boom")
            return [len(k) for k in key_strs]

        keys = [f"k{i}" for i in range(8)]
        result = mooncake_multi_rail.parallel_batch_get_into(
            flaky, object(), keys, list(range(8)), [1] * 8
        )
        self.assertEqual(calls[-1], keys)
        self.assertEqual(result, [len(k) for k in keys])


class MixedInt8StorageFormatTagContractTest(unittest.TestCase):
    """GLM-5.3 packed mixed-INT8 KV (656 B/tok) must not collide with fp16/bf16 in L3."""

    @staticmethod
    def _storage_model_name(model_name, host_pool):
        # Mirrors sglang.srt.managers.cache_controller.storage_model_name (v0.5.23).
        tag = host_pool.storage_format_tag
        if tag is None:
            return model_name
        return f"{model_name}-{tag}" if model_name else tag

    @staticmethod
    def _mooncake_prefix(model_name):
        return "-".join(model_name.split("/")) if model_name else None

    def test_mixed_int8_mla_pool_sets_storage_format_tag(self):
        # GLM-5.3 production: kv_lora_rank=512, qk_rope_head_dim=64,
        # quant_block_size=128 -> kv_cache_dim=656 B/tok, dtype=torch.int8.
        pool = types.SimpleNamespace(
            dtype=torch.int8,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dim=656,
            dsa_kv_cache_store_fp8=False,
            storage_format_tag=None,
        )
        mooncake_multi_rail.tag_mixed_int8_mla_host_pool(None, pool)
        self.assertEqual(pool.storage_format_tag, "kunlun-mixed-int8")
        tagged_name = self._storage_model_name("zai-org/GLM-5.3", pool)
        self.assertEqual(tagged_name, "zai-org/GLM-5.3-kunlun-mixed-int8")
        self.assertEqual(
            self._mooncake_prefix(tagged_name),
            "zai-org-GLM-5.3-kunlun-mixed-int8",
        )

    def test_fp16_bf16_and_fp8_pools_stay_untagged(self):
        for pool in (
            types.SimpleNamespace(
                dtype=torch.bfloat16,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                kv_cache_dim=576,
                dsa_kv_cache_store_fp8=False,
                storage_format_tag=None,
            ),
            types.SimpleNamespace(
                dtype=torch.float16,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                kv_cache_dim=576,
                dsa_kv_cache_store_fp8=False,
                storage_format_tag=None,
            ),
            types.SimpleNamespace(
                dtype=torch.int8,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                kv_cache_dim=576,
                dsa_kv_cache_store_fp8=False,
                storage_format_tag=None,
            ),
            types.SimpleNamespace(
                dtype=torch.int8,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                kv_cache_dim=656,
                dsa_kv_cache_store_fp8=True,
                storage_format_tag=None,
            ),
        ):
            mooncake_multi_rail.tag_mixed_int8_mla_host_pool(None, pool)
            self.assertIsNone(pool.storage_format_tag)
            self.assertEqual(
                self._storage_model_name("zai-org/GLM-5.3", pool),
                "zai-org/GLM-5.3",
            )

    def test_existing_storage_format_tag_is_preserved_and_idempotent(self):
        pool = types.SimpleNamespace(
            dtype=torch.int8,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dim=656,
            dsa_kv_cache_store_fp8=False,
            storage_format_tag="custom-layout",
        )
        mooncake_multi_rail.tag_mixed_int8_mla_host_pool(None, pool)
        self.assertEqual(pool.storage_format_tag, "custom-layout-kunlun-mixed-int8")
        # Re-applying does not duplicate the tag.
        mooncake_multi_rail.tag_mixed_int8_mla_host_pool(None, pool)
        self.assertEqual(pool.storage_format_tag, "custom-layout-kunlun-mixed-int8")


if __name__ == "__main__":
    unittest.main()
