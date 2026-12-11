"""CPU contract tests for the DSV4.1 HiCache page_first_direct adaptation.

Covers the direct-transfer branches in ``kunlun_hicache`` (D2H all-layer, H2D
per-layer, and the cross-layer H2D coalescing), the layout validation, the
dtype reinterpretation, and the shared host KV guards/budget hook.  The
XSpeedGate wrapper functions are replaced by recorders, so no XPU and no
``xspeedgate_ops`` build is required.
"""

import inspect
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang_kunlun.hooks.mem_cache import (
    kunlun_hicache,
    shared_host_kv,
    shared_host_kv_hooks,
)
from sglang_kunlun.kernels.sgl_kernel_kunlun import dsv4_hicache


class _Recorder:
    """Captures the transfer-operator calls made inside ``kunlun_hicache``."""

    def __init__(self):
        self.direct_d2h_all = []
        self.direct_per_layer = []
        self.direct_all_layer_h2d = []
        self.direct_chunk_layer = []
        self.mla_all = []
        self.mla_per = []

    def _make(self, bucket):
        def record(**kwargs):
            bucket.append(kwargs)

        return record

    def install(self):
        return patch.multiple(
            kunlun_hicache,
            transfer_kv_all_layer_direct_lf_pf=self._make(self.direct_d2h_all),
            transfer_kv_per_layer_direct_pf_lf=self._make(self.direct_per_layer),
            transfer_kv_all_layer_direct_pf_lf=self._make(self.direct_all_layer_h2d),
            transfer_kv_chunk_layer_direct_pf_lf=self._make(self.direct_chunk_layer),
            transfer_kv_all_layer_mla=self._make(self.mla_all),
            transfer_kv_per_layer_mla=self._make(self.mla_per),
        )


def _make_paged_pool(layout="page_first_direct", dtype=torch.uint8, layers=3):
    device_buffers = [torch.zeros((4, 8), dtype=dtype) for _ in range(layers)]
    return SimpleNamespace(
        pool_name="c4",
        layout=layout,
        slot_page_size=2,
        item_bytes=8,
        layer_num=layers,
        device_buffers=device_buffers,
        kv_buffer=torch.zeros((4, layers, 1, 8), dtype=torch.uint8),
        data_refs=[],
        data_ptrs=None,
        device_ptrs=torch.zeros(layers, dtype=torch.uint64),
    )


def _make_state_pool(layout="page_first_direct", dtype=torch.uint8, layers=3):
    device_page_views = [torch.zeros((4, 8), dtype=dtype) for _ in range(layers)]
    return SimpleNamespace(
        pool_name="c4_state",
        layout=layout,
        swa_page_size=2,
        state_page_bytes=8,
        layer_num=layers,
        device_page_views=device_page_views,
        kv_buffer=torch.zeros((4, layers, 1, 8), dtype=torch.uint8),
        data_refs=[],
        data_ptrs=None,
        device_ptrs=torch.zeros(layers, dtype=torch.uint64),
    )


def _make_kernel_paged_pool(layers=2):
    data_refs = [torch.zeros((4, 8), dtype=torch.uint8) for _ in range(layers)]
    device_buffers = [torch.zeros((4, 8), dtype=torch.uint8) for _ in range(layers)]
    return SimpleNamespace(
        pool_name="c4",
        layout="layer_first",
        slot_page_size=2,
        item_bytes=8,
        layer_num=layers,
        device_buffers=device_buffers,
        kv_buffer=None,
        data_refs=data_refs,
        data_ptrs=torch.zeros(layers, dtype=torch.uint64),
        device_ptrs=torch.zeros(layers, dtype=torch.uint64),
    )


def _make_kernel_state_pool(layers=2):
    # No ``device_buffers`` attribute on purpose: the state pool only carries
    # ``device_page_views``.  Fake devices keep the ``_same_device`` shortcut
    # from diverting the kernel path in tests.
    data_refs = [SimpleNamespace(device="cpu") for _ in range(layers)]
    device_page_views = [SimpleNamespace(device="xpu") for _ in range(layers)]
    return SimpleNamespace(
        pool_name="c4_state",
        layout="layer_first",
        swa_page_size=2,
        state_page_bytes=8,
        layer_num=layers,
        device_page_views=device_page_views,
        kv_buffer=None,
        data_refs=data_refs,
        data_ptrs=torch.zeros(layers, dtype=torch.uint64),
        device_ptrs=torch.zeros(layers, dtype=torch.uint64),
    )


class _DeepSeekV4FakeKV:
    pass


_HOST = torch.arange(8)
_DEVICE = torch.arange(8, 16)
_HOST_ROWS = torch.tensor([0, 1, 2, 3])
_DEVICE_ROWS = torch.tensor([4, 5, 6, 7])


class LayoutAndTransferContractTest(unittest.TestCase):
    def setUp(self):
        self.recorder = _Recorder()
        patcher = self.recorder.install()
        patcher.start()
        self.addCleanup(patcher.stop)
        self._chunk = kunlun_hicache._H2D_LAYER_CHUNK
        self.addCleanup(setattr, kunlun_hicache, "_H2D_LAYER_CHUNK", self._chunk)

    def test_layout_matrix(self):
        kunlun_hicache.require_supported_config("layer_first", "kernel")
        kunlun_hicache.require_supported_config("page_first_direct", "direct")
        # The 1.0 branch also serves layer_first over the direct backend through
        # XSpeedGate's ``transfer_kv_direct``, so that pair must not raise here.
        kunlun_hicache.require_supported_config("layer_first", "direct")
        for layout, backend in (
            ("page_first", "kernel"),
            ("page_first_direct", "kernel"),
            ("page_first", "direct"),
        ):
            with self.assertRaises(ValueError) as cm:
                kunlun_hicache.require_supported_config(layout, backend)
            self.assertIn(layout, str(cm.exception))
            self.assertIn(backend, str(cm.exception))
        # Pool-level wrapper forwards the pool name and layout.
        pool = _make_paged_pool(layout="layer_first")
        kunlun_hicache._require_supported_layout(pool, "kernel")

    def test_pool_device_buffers(self):
        paged = SimpleNamespace(device_buffers=[1], device_page_views=[2])
        self.assertEqual(kunlun_hicache._pool_device_buffers(paged), [1])
        state = SimpleNamespace(device_page_views=[2])
        self.assertEqual(kunlun_hicache._pool_device_buffers(state), [2])

    def test_paged_d2h_direct(self):
        pool = _make_paged_pool()
        kunlun_hicache._transfer_all_layer(pool, _HOST, _DEVICE, "direct")
        self.assertEqual(len(self.recorder.direct_d2h_all), 1)
        call = self.recorder.direct_d2h_all[0]
        self.assertIs(call["src_ptrs"][0], pool.device_buffers[0])
        self.assertIs(call["dst_ptrs"][0], pool.kv_buffer)
        self.assertTrue(torch.equal(call["src_indices"], _DEVICE_ROWS))
        self.assertTrue(torch.equal(call["dst_indices"], _HOST_ROWS))
        self.assertEqual(call["page_size"], 1)

    def test_paged_h2d_direct_per_layer(self):
        pool = _make_paged_pool()
        kunlun_hicache._transfer_per_layer(pool, _HOST, _DEVICE, 1, "direct")
        self.assertEqual(len(self.recorder.direct_per_layer), 1)
        call = self.recorder.direct_per_layer[0]
        self.assertIs(call["src_ptrs"][0], pool.kv_buffer)
        self.assertIs(call["dst_ptrs"][0], pool.device_buffers[1])
        self.assertEqual(call["layer_id"], 1)
        self.assertEqual(call["page_size"], 1)

    def test_bf16_buffers_viewed_as_uint8(self):
        pool = _make_paged_pool(dtype=torch.bfloat16)
        kunlun_hicache._transfer_all_layer(pool, _HOST, _DEVICE, "direct")
        call = self.recorder.direct_d2h_all[0]
        self.assertEqual(call["src_ptrs"][0].dtype, torch.uint8)
        self.assertEqual(call["src_ptrs"][0].shape, (4, 16))
        kunlun_hicache._transfer_per_layer(pool, _HOST, _DEVICE, 1, "direct")
        call = self.recorder.direct_per_layer[0]
        self.assertEqual(call["dst_ptrs"][0].dtype, torch.uint8)
        self.assertEqual(call["dst_ptrs"][0].shape, (4, 16))

    def test_int8_buffers_viewed_as_uint8(self):
        pool = _make_paged_pool(dtype=torch.int8)
        kunlun_hicache._transfer_all_layer(pool, _HOST, _DEVICE, "direct")
        call = self.recorder.direct_d2h_all[0]
        self.assertEqual(call["src_ptrs"][0].dtype, torch.uint8)
        self.assertEqual(call["src_ptrs"][0].shape, (4, 8))

    def test_state_pool_paths(self):
        # Direct D2H / H2D on the state pool use device_page_views.
        pool = _make_state_pool()
        kunlun_hicache._transfer_all_layer(pool, _HOST, _DEVICE, "direct")
        call = self.recorder.direct_d2h_all[0]
        self.assertIs(call["src_ptrs"][0], pool.device_page_views[0])
        self.assertIs(call["dst_ptrs"][0], pool.kv_buffer)
        kunlun_hicache._transfer_per_layer(pool, _HOST, _DEVICE, 1, "direct")
        call = self.recorder.direct_per_layer[0]
        self.assertIs(call["dst_ptrs"][0], pool.device_page_views[1])

        # layer_first + kernel backup no longer trips on the missing
        # ``device_buffers`` attribute.
        kernel_state = _make_kernel_state_pool()
        self.assertFalse(hasattr(kernel_state, "device_buffers"))
        kunlun_hicache._transfer_all_layer(kernel_state, _HOST, _DEVICE, "kernel")
        self.assertEqual(len(self.recorder.mla_all), 1)
        call = self.recorder.mla_all[0]
        self.assertEqual(call["item_size"], 8)
        self.assertEqual(call["num_layers"], 2)

    def test_non_full_page_direct_raises(self):
        pool = _make_paged_pool()
        host = torch.arange(5)
        device = torch.arange(5, 10)
        with self.assertRaises(ValueError) as cm:
            kunlun_hicache._transfer_all_layer(pool, host, device, "direct")
        self.assertIn("only supports full-page", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            kunlun_hicache._dsv4_load(pool, host, device, 0, "direct")
        self.assertIn("only supports full-page", str(cm.exception))

    def test_layer_first_token_granular_unchanged(self):
        pool = _make_kernel_paged_pool()
        host = torch.arange(3)
        device = torch.arange(3, 6)
        with patch.object(kunlun_hicache, "_copy_token_granular") as mover:
            kunlun_hicache._transfer_all_layer(pool, host, device, "kernel")
        mover.assert_called_once()
        args = mover.call_args[0]
        self.assertIs(args[0], pool)
        self.assertIs(args[1], pool.device_buffers)
        self.assertIs(args[2], pool.data_refs)
        self.assertIs(args[3], device)
        self.assertIs(args[4], host)

    def test_skip_write_short_circuits_backups(self):
        pool = _make_paged_pool()
        with patch.object(shared_host_kv, "skip_write", return_value=True):
            self.assertIsNone(
                kunlun_hicache.dsv4_paged_backup_kunlun(
                    None, pool, None, _HOST, _DEVICE, "direct"
                )
            )
            self.assertIsNone(
                kunlun_hicache.dsv4_state_backup_kunlun(
                    None, pool, None, _HOST, _DEVICE, "direct"
                )
            )
        self.assertEqual(self.recorder.direct_d2h_all, [])

    def test_wrapper_sources(self):
        for name in (
            "transfer_kv_all_layer_direct_lf_pf",
            "transfer_kv_per_layer_direct_pf_lf",
            "transfer_kv_all_layer_direct_pf_lf",
            "transfer_kv_chunk_layer_direct_pf_lf",
        ):
            src = inspect.getsource(getattr(dsv4_hicache, name))
            self.assertIn(".default", src, name)
        self.assertIn(
            "transfer_kv_all_layer_direct_lf_pf_v1",
            inspect.getsource(dsv4_hicache.transfer_kv_all_layer_direct_lf_pf),
        )
        self.assertIn(
            "transfer_kv_all_layer_direct_pf_lf_v1",
            inspect.getsource(dsv4_hicache.transfer_kv_all_layer_direct_pf_lf),
        )


class H2DCoalescingContractTest(unittest.TestCase):
    def setUp(self):
        self.recorder = _Recorder()
        patcher = self.recorder.install()
        patcher.start()
        self.addCleanup(patcher.stop)
        self._chunk = kunlun_hicache._H2D_LAYER_CHUNK
        self.addCleanup(setattr, kunlun_hicache, "_H2D_LAYER_CHUNK", self._chunk)
        self._logged = set(kunlun_hicache._H2D_LOGGED_POOLS)
        self.addCleanup(
            lambda: (
                kunlun_hicache._H2D_LOGGED_POOLS.clear(),
                kunlun_hicache._H2D_LOGGED_POOLS.update(self._logged),
            )
        )

    def test_coalescing_is_announced_once_per_pool(self):
        """The skip path is silent, so the first coalesced transfer must log.

        A layer mapping that never reaches the anchor leaves those layers
        unloaded without an error; this log line is the only signal.
        """
        kunlun_hicache._H2D_LAYER_CHUNK = None
        pool = _make_paged_pool(layers=3)
        with self.assertLogs(kunlun_hicache.logger, level="INFO") as captured:
            kunlun_hicache.dsv4_paged_load_kunlun(
                None, pool, None, _HOST, _DEVICE, 0, "direct"
            )
            kunlun_hicache.dsv4_paged_load_kunlun(
                None, pool, None, _HOST, _DEVICE, 0, "direct"
            )
        messages = [r.getMessage() for r in captured.records]
        coalesced = [m for m in messages if "H2D coalescing" in m]
        self.assertEqual(len(coalesced), 1, messages)
        self.assertIn("moved 3 layers from layer 0", coalesced[0])

    def test_default_coalesces_all_layers_and_skips_inner(self):
        kunlun_hicache._H2D_LAYER_CHUNK = None
        pool = _make_paged_pool(layers=3)
        kunlun_hicache.dsv4_paged_load_kunlun(None, pool, None, _HOST, _DEVICE, 0, "direct")
        kunlun_hicache.dsv4_paged_load_kunlun(None, pool, None, _HOST, _DEVICE, 1, "direct")
        self.assertEqual(len(self.recorder.direct_all_layer_h2d), 1)
        self.assertEqual(self.recorder.direct_per_layer, [])
        self.assertEqual(self.recorder.direct_chunk_layer, [])
        call = self.recorder.direct_all_layer_h2d[0]
        self.assertEqual(len(call["dst_ptrs"]), 3)
        self.assertIs(call["dst_ptrs"][0], pool.device_buffers[0])
        self.assertIs(call["src_ptrs"][0], pool.kv_buffer)
        self.assertEqual(call["page_size"], 1)

    def test_chunk_mode(self):
        kunlun_hicache._H2D_LAYER_CHUNK = 2
        pool = _make_paged_pool(layers=3)
        for layer_id in (0, 1, 2):
            kunlun_hicache.dsv4_paged_load_kunlun(
                None, pool, None, _HOST, _DEVICE, layer_id, "direct"
            )
        self.assertEqual(len(self.recorder.direct_chunk_layer), 2)
        self.assertEqual(self.recorder.direct_chunk_layer[0]["layer_ids"], [0, 1])
        self.assertEqual(self.recorder.direct_chunk_layer[1]["layer_ids"], [2])
        self.assertEqual(self.recorder.direct_all_layer_h2d, [])
        self.assertEqual(self.recorder.direct_per_layer, [])

    def test_coalescing_fallbacks(self):
        kunlun_hicache._H2D_LAYER_CHUNK = None
        pool = _make_paged_pool(layers=3)
        # MTP draft piggyback stays on the per-layer operator.
        kunlun_hicache.dsv4_paged_load_kunlun(
            None, pool, None, _HOST, _DEVICE, 1, "direct", is_draft=True
        )
        self.assertEqual(len(self.recorder.direct_per_layer), 1)
        self.assertEqual(self.recorder.direct_per_layer[0]["layer_id"], 1)
        self.assertEqual(self.recorder.direct_all_layer_h2d, [])
        # Out-of-range layer ids fall back to the per-layer plan.
        self.assertIsNone(kunlun_hicache._dsv4_h2d_plan(pool, 99))
        # layer_first + kernel keeps the unchanged per-layer path.
        kernel_pool = _make_kernel_state_pool()
        kunlun_hicache._transfer_per_layer(kernel_pool, _HOST, _DEVICE, 1, "kernel")
        self.assertEqual(len(self.recorder.mla_per), 1)
        call = self.recorder.mla_per[0]
        self.assertIs(call["src"], kernel_pool.data_refs[1])
        self.assertIs(call["dst"], kernel_pool.device_page_views[1])

    def test_state_pool_load_hook_coalesces(self):
        kunlun_hicache._H2D_LAYER_CHUNK = None
        pool = _make_state_pool(layers=3)
        kunlun_hicache.dsv4_state_load_kunlun(None, pool, None, _HOST, _DEVICE, 0, "direct")
        kunlun_hicache.dsv4_state_load_kunlun(None, pool, None, _HOST, _DEVICE, 1, "direct")
        self.assertEqual(len(self.recorder.direct_all_layer_h2d), 1)
        self.assertEqual(self.recorder.direct_per_layer, [])
        call = self.recorder.direct_all_layer_h2d[0]
        self.assertEqual(len(call["dst_ptrs"]), 3)
        self.assertIs(call["dst_ptrs"][0], pool.device_page_views[0])

    def test_h2d_chunk_size_parsing(self):
        env = "PAGE_FIRST_DIRECT_H2D_LAYER_CHUNK_SIZE"
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(env, None)
            self.assertIsNone(kunlun_hicache._h2d_chunk_size())
        for raw, expected in (("4", 4), ("0", None), ("-1", None), ("bogus", None), ("  ", None)):
            with patch.dict(os.environ, {env: raw}):
                self.assertEqual(kunlun_hicache._h2d_chunk_size(), expected, raw)


class SharedHostKvContractTest(unittest.TestCase):
    def setUp(self):
        shared_host_kv_hooks._budget_logged = False
        self._state = (
            shared_host_kv._active,
            shared_host_kv._tp_group,
            shared_host_kv._tp_rank,
        )
        self.addCleanup(self._restore)

    def _restore(self):
        (
            shared_host_kv._active,
            shared_host_kv._tp_group,
            shared_host_kv._tp_rank,
        ) = self._state

    def test_group_size(self):
        with patch.object(shared_host_kv, "_active", False):
            self.assertEqual(shared_host_kv.group_size(), 1)
        with patch.object(shared_host_kv, "_active", True), patch.object(
            shared_host_kv, "_tp_group", "g"
        ), patch("torch.distributed.get_world_size", return_value=8) as gws:
            self.assertEqual(shared_host_kv.group_size(), 8)
            gws.assert_called_with(group="g")

    def test_select_sharing_group(self):
        sizes = {"cp": 8, "tp": 4, "base": 2}
        params = SimpleNamespace(
            attn_cp_cache_group="cp",
            attn_tp_cache_group="tp",
            tp_cache_group="base",
        )
        with patch(
            "torch.distributed.get_world_size",
            side_effect=lambda group=None: sizes[group],
        ):
            self.assertEqual(shared_host_kv_hooks._select_sharing_group(params), "cp")
        fallback = SimpleNamespace(
            attn_cp_cache_group=None,
            attn_tp_cache_group=None,
            tp_cache_group="base",
        )
        with patch(
            "torch.distributed.get_world_size",
            side_effect=lambda group=None: sizes[group],
        ):
            self.assertEqual(
                shared_host_kv_hooks._select_sharing_group(fallback), "base"
            )

    def test_budget_hook(self):
        # On SGLang 1.0 the hook wraps ``host_memory_budget_plain_hugetlb``,
        # which returns a (plain RAM, hugetlb pool) pair; both halves scale.
        with patch.object(shared_host_kv, "group_size", return_value=8):
            self.assertEqual(
                shared_host_kv_hooks.host_memory_budget_shared(lambda: (100, 10)),
                (800, 80),
            )
        with patch.object(shared_host_kv, "group_size", return_value=1):
            self.assertEqual(
                shared_host_kv_hooks.host_memory_budget_shared(lambda: (100, 10)),
                (100, 10),
            )

    def test_degenerate_group_guard(self):
        fake_group = object()

        def gws(group=None):
            return 1 if group is fake_group else 8

        dist = patch.multiple(
            "torch.distributed",
            is_available=MagicMock(return_value=True),
            is_initialized=MagicMock(return_value=True),
            get_world_size=MagicMock(side_effect=gws),
        )
        with patch.object(shared_host_kv, "ENABLED", True), dist:
            with self.assertRaises(RuntimeError):
                shared_host_kv.configure(0, fake_group, strict=True)
            # Non-strict callers (e.g. the radix-cache hook) keep the quiet no-op.
            shared_host_kv.configure(0, fake_group, strict=False)
            self.assertFalse(shared_host_kv.active())
        # A true single-rank job never raises, strict or not.
        with patch.object(shared_host_kv, "ENABLED", True), patch.multiple(
            "torch.distributed",
            is_available=MagicMock(return_value=True),
            is_initialized=MagicMock(return_value=True),
            get_world_size=MagicMock(return_value=1),
        ):
            shared_host_kv.configure(0, fake_group, strict=True)

    def test_strict_wiring_between_hooks(self):
        with patch(
            "sglang.srt.runtime_context.get_memory"
        ) as get_memory, patch.object(
            shared_host_kv_hooks, "_configure_dsv4"
        ) as configure:
            get_memory.return_value = SimpleNamespace(
                hicache_mem_layout="page_first_direct",
                hicache_io_backend="direct",
            )
            original = MagicMock(return_value="built")
            result = shared_host_kv_hooks.configure_dsv4_hicache(
                original, params="P", kvcache="K"
            )
            self.assertEqual(result, "built")
            configure.assert_called_once_with("P", "K", strict=True)
            original.assert_called_once()

        kv = _DeepSeekV4FakeKV()
        params = SimpleNamespace(
            token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: kv)
        )
        with patch.object(
            shared_host_kv, "is_enabled", return_value=True
        ), patch.object(shared_host_kv, "active", return_value=False), patch.object(
            shared_host_kv_hooks, "_configure_dsv4"
        ) as configure:
            original = MagicMock(return_value="init")
            result = shared_host_kv_hooks.configure_dsv4_hiradix(
                original, object(), params
            )
            self.assertEqual(result, "init")
            # The lazy path passes no strict flag: it stays non-strict.
            configure.assert_called_once_with(params, kv)

    def test_dcp_guard(self):
        kv = _DeepSeekV4FakeKV()
        params = SimpleNamespace(tp_cache_group=None)
        with patch.object(
            shared_host_kv, "is_enabled", return_value=True
        ), patch("sglang.srt.runtime_context.get_parallel") as get_parallel:
            get_parallel.return_value = SimpleNamespace(dcp_enabled=True)
            with self.assertRaises(RuntimeError):
                shared_host_kv_hooks._configure_dsv4(params, kv)
        # Non-DSV4 kvcache is rejected too.
        with patch.object(shared_host_kv, "is_enabled", return_value=True):
            with self.assertRaises(RuntimeError):
                shared_host_kv_hooks._configure_dsv4(params, object())

    def test_startup_layout_check(self):
        with patch(
            "sglang.srt.runtime_context.get_memory"
        ) as get_memory, patch.object(
            shared_host_kv_hooks, "_configure_dsv4"
        ) as configure:
            get_memory.return_value = SimpleNamespace(
                hicache_mem_layout="page_first",
                hicache_io_backend="kernel",
            )
            original = MagicMock()
            with self.assertRaises(ValueError) as cm:
                shared_host_kv_hooks.configure_dsv4_hicache(
                    original, params="P", kvcache="K"
                )
            self.assertIn("page_first", str(cm.exception))
            self.assertIn("hicache-storage-backend", str(cm.exception))
            original.assert_not_called()
            configure.assert_not_called()


if __name__ == "__main__":
    unittest.main()
