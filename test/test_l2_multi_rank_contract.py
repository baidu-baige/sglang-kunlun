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
"""Contract for the sharded H2D load (1/N H2D into staging + All-Gather) and D2H.

The core invariant is that loading each contiguous page slice once into a
rank-local staging buffer, all-gathering over the sharing group, reorganizing,
and scattering into L1 must leave every rank's device pools byte-identical to a
full per-rank H2D load -- across MLA KV, DSA Indexer, MTP draft piggyback, and
DeepSeek-V4 Paged / State / Logical pools.
"""

from __future__ import annotations

import collections
import contextlib
import importlib.util
import os
import sys
import threading
import types
import unittest
from enum import Enum
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_l2_test_modules():
    """Load L2Transfer + mem_cache modules with lightweight stubs if sglang is absent."""
    try:
        from sglang.srt.mem_cache.l2_transfer import L2Transfer as _RealL2Transfer

        from sglang_kunlun.hooks.mem_cache import kunlun_hicache as _kh
        from sglang_kunlun.hooks.mem_cache import l2_multi_rank as _l2
        from sglang_kunlun.hooks.mem_cache import shared_host_kv as _sh

        return _RealL2Transfer, _kh, _l2, _sh
    except Exception:
        pass

    def _ensure_pkg(name: str) -> types.ModuleType:
        mod = sys.modules.get(name)
        if mod is None:
            mod = types.ModuleType(name)
            mod.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = mod
            if "." in name:
                parent, child = name.rsplit(".", 1)
                setattr(_ensure_pkg(parent), child, mod)
        return mod

    for pkg in (
        "sglang",
        "sglang.srt",
        "sglang.srt.distributed",
        "sglang.srt.mem_cache",
        "sglang.srt.plugins",
    ):
        _ensure_pkg(pkg)

    class _HookType(Enum):
        BEFORE = "before"
        AFTER = "after"
        AROUND = "around"
        REPLACE = "replace"

    def _plugin_hook(target: str, type: _HookType = _HookType.AFTER):  # noqa: A002
        def _dec(fn):
            return fn

        return _dec

    hr = types.ModuleType("sglang.srt.plugins.hook_registry")
    hr.HookType = _HookType  # type: ignore[attr-defined]
    hr.plugin_hook = _plugin_hook  # type: ignore[attr-defined]
    sys.modules["sglang.srt.plugins.hook_registry"] = hr
    sys.modules["sglang.srt.plugins"].hook_registry = hr  # type: ignore[attr-defined]

    utils = types.ModuleType("sglang.srt.utils")
    utils.get_bool_env_var = (  # type: ignore[attr-defined]
        lambda name, default="false": os.environ.get(name, default).strip().lower()
        in ("1", "true", "yes")
    )
    utils.log_info_on_rank0 = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    sys.modules["sglang.srt.utils"] = utils
    sys.modules["sglang.srt"].utils = utils  # type: ignore[attr-defined]

    ps = types.ModuleType("sglang.srt.distributed.parallel_state")
    ps._WORLD = None  # type: ignore[attr-defined]
    ps.init_model_parallel_group = None  # type: ignore[attr-defined]
    sys.modules["sglang.srt.distributed.parallel_state"] = ps
    sys.modules["sglang.srt.distributed"].parallel_state = ps  # type: ignore[attr-defined]

    class _StubEvent:
        def __init__(self, **_kwargs):
            pass

        def record(self, _stream=None):
            pass

        def synchronize(self):
            pass

    class _StubL2Transfer(NamedTuple):
        host_pool: Any
        device_pool: Any
        host_indices: torch.Tensor
        device_indices: torch.Tensor
        layer_mapper: Optional[Callable[[int], Optional[int]]] = None
        is_draft: bool = False
        device_translate: Optional[Callable[[torch.Tensor], torch.Tensor]] = None

    class _StubTransferCompletion(NamedTuple):
        start_event: Any
        finish_event: Any
        timing_enabled: bool

    l2t = types.ModuleType("sglang.srt.mem_cache.l2_transfer")
    l2t.L2Transfer = _StubL2Transfer  # type: ignore[attr-defined]
    l2t.TransferCompletion = _StubTransferCompletion  # type: ignore[attr-defined]
    l2t.device_module = types.SimpleNamespace(Event=_StubEvent)  # type: ignore[attr-defined]
    l2t.make_timing_event_pair = lambda: (_StubEvent(), _StubEvent(), False)  # type: ignore[attr-defined]
    sys.modules["sglang.srt.mem_cache.l2_transfer"] = l2t
    sys.modules["sglang.srt.mem_cache"].l2_transfer = l2t  # type: ignore[attr-defined]

    # Ensure sglang_kunlun subpackages exist without executing unrelated sibling
    # imports (e.g. mem_cache/__init__.py or sgl_kernel_kunlun/sampling.py -> kunlun_ops).
    for pkg, rel in (
        ("sglang_kunlun", "sglang_kunlun"),
        ("sglang_kunlun.hooks", "sglang_kunlun/hooks"),
        ("sglang_kunlun.hooks.mem_cache", "sglang_kunlun/hooks/mem_cache"),
        ("sglang_kunlun.kernels", "sglang_kunlun/kernels"),
        (
            "sglang_kunlun.kernels.sgl_kernel_kunlun",
            "sglang_kunlun/kernels/sgl_kernel_kunlun",
        ),
    ):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [str(_REPO_ROOT / rel)]  # type: ignore[attr-defined]
            sys.modules[pkg] = m

    def _load(mod_name: str, rel_path: str):
        spec = importlib.util.spec_from_file_location(mod_name, _REPO_ROOT / rel_path)
        assert spec is not None and spec.loader is not None
        m = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = m
        spec.loader.exec_module(m)
        return m

    sh = _load(
        "sglang_kunlun.hooks.mem_cache.shared_host_kv",
        "sglang_kunlun/hooks/mem_cache/shared_host_kv.py",
    )
    sys.modules["sglang_kunlun.hooks.mem_cache"].shared_host_kv = sh  # type: ignore[attr-defined]
    kh = _load(
        "sglang_kunlun.hooks.mem_cache.kunlun_hicache",
        "sglang_kunlun/hooks/mem_cache/kunlun_hicache.py",
    )
    sys.modules["sglang_kunlun.hooks.mem_cache"].kunlun_hicache = kh  # type: ignore[attr-defined]
    l2 = _load(
        "sglang_kunlun.hooks.mem_cache.l2_multi_rank",
        "sglang_kunlun/hooks/mem_cache/l2_multi_rank.py",
    )
    sys.modules["sglang_kunlun.hooks.mem_cache"].l2_multi_rank = l2  # type: ignore[attr-defined]
    return _StubL2Transfer, kh, l2, sh


L2Transfer, kunlun_hicache, l2_multi_rank, shared_host_kv = _load_l2_test_modules()


# ---------------------------------------------------------------------------
# Functional stand-ins for XSpeedGate operators (copy real bytes on CPU)
# ---------------------------------------------------------------------------


def _fake_transfer_kv_per_layer_mla(
    src, dst, src_indices, dst_indices, item_size, **_kwargs
):
    src_b = src.view(torch.uint8).reshape(src.shape[0], item_size)
    dst_b = dst.view(torch.uint8).reshape(dst.shape[0], item_size)
    dst_b[dst_indices.long()] = src_b[src_indices.long()]


def _fake_transfer_kv_per_layer_direct_pf_lf(
    src_ptrs, dst_ptrs, src_indices, dst_indices, layer_id, page_size
):
    host = src_ptrs[0]
    dst = dst_ptrs[0]
    num_pages = src_indices.numel() // page_size
    for p in range(num_pages):
        h_page = int(src_indices[p * page_size].item()) // page_size
        src_page_bytes = (
            host[h_page, layer_id].contiguous().view(torch.uint8).reshape(-1)
        )
        d_indices = dst_indices[p * page_size : (p + 1) * page_size].long()
        dst_rows = dst[d_indices]
        dst_bytes = src_page_bytes.view(dst.dtype).reshape(dst_rows.shape)
        dst[d_indices] = dst_bytes


def _fake_transfer_kv_chunk_layer_direct_pf_lf(
    src_ptrs, dst_ptrs, src_indices, dst_indices, layer_ids, page_size
):
    for dst, lid in zip(dst_ptrs, layer_ids):
        _fake_transfer_kv_per_layer_direct_pf_lf(
            src_ptrs, [dst], src_indices, dst_indices, lid, page_size
        )


def _fake_transfer_kv_all_layer_direct_pf_lf(
    src_ptrs, dst_ptrs, src_indices, dst_indices, page_size
):
    _fake_transfer_kv_chunk_layer_direct_pf_lf(
        src_ptrs,
        dst_ptrs,
        src_indices,
        dst_indices,
        list(range(len(dst_ptrs))),
        page_size,
    )


def _fake_transfer_kv_all_layer_direct_pf_h2d(
    src_ptrs, dst_staging, src_indices, layer_ids, page_size
):
    """Mirror ``transfer_kv_all_layer_direct_pf_h2d.cpp`` byte layout on CPU."""
    num_tensors = len(src_ptrs)
    num_pages = src_indices.numel() // page_size
    if num_pages == 0:
        return
    total_layers = src_ptrs[0].shape[1]
    sel_layers = list(layer_ids) if layer_ids else list(range(total_layers))
    num_sel = len(sel_layers)
    page_bytes = src_ptrs[0][0, 0].numel() * src_ptrs[0].element_size()
    span_bytes = num_sel * page_bytes
    dst_bytes = dst_staging.view(torch.uint8).reshape(-1)
    tensor_stride = 0 if num_tensors == 1 else (dst_bytes.numel() // num_tensors)
    for t, host in enumerate(src_ptrs):
        host_b = (
            host.contiguous()
            .view(torch.uint8)
            .reshape(host.shape[0], total_layers, page_bytes)
        )
        t_base = t * tensor_stride
        for p in range(num_pages):
            h_page = int(src_indices[p * page_size].item()) // page_size
            dst_off = t_base + p * span_bytes
            for s, lid in enumerate(sel_layers):
                dst_bytes[dst_off + s * page_bytes : dst_off + (s + 1) * page_bytes] = (
                    host_b[h_page, lid]
                )


def _fake_scatter_kv_pages_direct_pf_lf(
    src_staging, dst_ptrs, dst_indices, rank_page_counts, num_tensors, page_size
):
    """Mirror ``scatter_kv_pages_direct_pf_lf.cpp`` + XPU kernel on CPU."""
    num_pages = dst_indices.numel() // page_size
    if num_pages == 0:
        return
    num_layers = len(dst_ptrs) // num_tensors
    dst0 = dst_ptrs[0]
    dst_stride0_bytes = dst0.stride(0) * dst0.element_size()
    page_bytes = page_size * dst_stride0_bytes
    span_bytes = num_layers * page_bytes

    if src_staging.dim() == 1:
        world = 1
        row_bytes = src_staging.numel() * src_staging.element_size()
        rank_rows = [src_staging.view(torch.uint8).reshape(-1)]
    else:
        world = src_staging.shape[0]
        row_bytes = src_staging.shape[1] * src_staging.element_size()
        # Preserve exact 2-D strided slicing semantics (as on XPU).
        rank_rows = [src_staging[r].view(torch.uint8).reshape(-1) for r in range(world)]

    counts = list(rank_page_counts) if rank_page_counts else [num_pages]
    assert len(counts) == world and sum(counts) == num_pages
    tensor_stride = 0 if num_tensors == 1 else (row_bytes // num_tensors)

    dst_flat = [
        d.view(torch.uint8).reshape(d.shape[0], dst_stride0_bytes) for d in dst_ptrs
    ]
    page_cursor = 0
    for r in range(world):
        row = rank_rows[r]
        for p in range(counts[r]):
            dst_tok = int(dst_indices[page_cursor * page_size].item())
            page_cursor += 1
            for t in range(num_tensors):
                src_off = t * tensor_stride + p * span_bytes
                for l in range(num_layers):
                    chunk = row[
                        src_off + l * page_bytes : src_off + (l + 1) * page_bytes
                    ].reshape(page_size, dst_stride0_bytes)
                    dst_flat[t * num_layers + l][dst_tok : dst_tok + page_size] = chunk


@contextlib.contextmanager
def _patched_kunlun_h2d_ops(
    call_log: list | None = None,
    *,
    pf_ops_available: bool = True,
):
    names = {
        "transfer_kv_per_layer_mla": _fake_transfer_kv_per_layer_mla,
        "transfer_kv_per_layer_direct_pf_lf": _fake_transfer_kv_per_layer_direct_pf_lf,
        "transfer_kv_chunk_layer_direct_pf_lf": _fake_transfer_kv_chunk_layer_direct_pf_lf,
        "transfer_kv_all_layer_direct_pf_lf": _fake_transfer_kv_all_layer_direct_pf_lf,
        "transfer_kv_all_layer_direct_pf_h2d": _fake_transfer_kv_all_layer_direct_pf_h2d,
        "scatter_kv_pages_direct_pf_lf": _fake_scatter_kv_pages_direct_pf_lf,
    }
    saved = {}
    saved_has = kunlun_hicache.has_pf_direct_allgather_ops
    kunlun_hicache.has_pf_direct_allgather_ops = lambda: pf_ops_available
    for name, fn in names.items():
        saved[name] = getattr(kunlun_hicache, name)
        if call_log is None:
            setattr(kunlun_hicache, name, fn)
        else:

            def _wrapped(*args, _fn=fn, _name=name, **kwargs):
                call_log.append((_name, kwargs))
                return _fn(*args, **kwargs)

            setattr(kunlun_hicache, name, _wrapped)
    try:
        yield
    finally:
        kunlun_hicache.has_pf_direct_allgather_ops = saved_has
        for name, orig in saved.items():
            setattr(kunlun_hicache, name, orig)


# ---------------------------------------------------------------------------
# Fake runtime / stream / coordinator fixtures for multi-rank simulation
# ---------------------------------------------------------------------------


class _FakeEvent:
    def __init__(self, **_kwargs):
        self.recorded = False

    def record(self, _stream=None):
        self.recorded = True

    def wait(self, _stream=None):
        pass

    def query(self):
        return True


class _FakeStream:
    def wait_event(self, _event):
        pass

    def wait_stream(self, _stream):
        pass


class _FakeDeviceModule:
    Event = _FakeEvent
    Stream = _FakeStream

    @staticmethod
    @contextlib.contextmanager
    def stream(_s):
        yield


class _FakeEngine:
    def __init__(self, io_backend="direct"):
        self.io_backend = io_backend
        self.host_to_device_stream = _FakeStream()
        self.device_to_host_stream = _FakeStream()

    @staticmethod
    def _start_event(ev):
        return ev if ev is not None else _FakeEvent()

    @staticmethod
    def _record_stream(_transfers, _stream):
        pass


class _BarrierHub:
    """In-process ``all_gather_into_tensor`` across ``world`` worker threads."""

    def __init__(self, world: int, hook=None):
        self.world = world
        self._barrier = threading.Barrier(world)
        self._slots: list[torch.Tensor | None] = [None] * world
        self._hook = hook
        self.ag_calls = 0
        self._lock = threading.Lock()

    def coordinator_for(self, rank: int):
        hub = self

        class _Coord:
            world_size = hub.world
            rank_in_group = rank
            pynccl_comm = None

            @staticmethod
            def all_gather_into_tensor(output: torch.Tensor, input_: torch.Tensor):
                hub._slots[rank] = input_.detach().clone()
                hub._barrier.wait()
                if rank == 0:
                    with hub._lock:
                        hub.ag_calls += 1
                    if hub._hook is not None:
                        hub._hook(hub.ag_calls)
                hub._barrier.wait()
                gathered = torch.cat(hub._slots, dim=0)  # type: ignore[arg-type]
                output.copy_(gathered)
                hub._barrier.wait()

        return _Coord()


# ---------------------------------------------------------------------------
# Fake Host & Device Pools (MLA, DSA Indexer, DSV4 Paged/State/Logical)
# ---------------------------------------------------------------------------


def _deterministic_bytes(shape, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    return torch.randint(0, 256, shape, dtype=torch.uint8, generator=gen)


class _FakeMlaDevicePool:
    layer_shard_enabled = False

    def __init__(self, num_tokens: int, dim: int, layer_num: int, dtype=torch.bfloat16):
        self.layer_num = layer_num
        self.kv_buffer = [
            torch.zeros((num_tokens, 1, dim), dtype=dtype) for _ in range(layer_num)
        ]


class _FakeMlaHostPool:
    dcp_size = 1

    def __init__(
        self,
        num_pages: int,
        page_size: int,
        dim: int,
        target_layers: int,
        draft_layers: int = 0,
        dtype=torch.bfloat16,
        layout: str = "page_first_direct",
    ):
        self.page_size = page_size
        self.layout = layout
        self.dtype = dtype
        self.target_layer_num = target_layers
        self.layer_num = target_layers + draft_layers
        self.token_stride_size = dim * torch.empty((), dtype=dtype).element_size()
        elem_size = torch.empty((), dtype=dtype).element_size()
        if layout == "page_first_direct":
            raw = _deterministic_bytes(
                (num_pages, self.layer_num, page_size, 1, dim * elem_size),
                seed=101,
            )
            self.kv_buffer = raw.view(dtype)
        else:
            raw = _deterministic_bytes(
                (self.layer_num, num_pages * page_size, 1, dim * elem_size),
                seed=102,
            )
            self.kv_buffer = [raw[i].view(dtype) for i in range(self.layer_num)]

    def maybe_dcp_kernel_indices(self, idx):
        return idx

    def _is_device_layer_sharded(self, _dp=None):
        return False

    def _is_device_layer_owned(self, _dp, _lid):
        return True

    def _owned_device_layer_ids(self, dp):
        return list(range(dp.layer_num))

    def _host_layer_index(self, lid, _dp=None):
        return lid

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft=False,
    ):
        if host_indices.numel() == 0:
            return
        host_layer_id = layer_id if is_draft else self._host_layer_index(layer_id)
        device_layer_id = 0 if is_draft else layer_id
        if io_backend == "direct":
            kunlun_hicache.transfer_kv_per_layer_direct_pf_lf(
                src_ptrs=[self.kv_buffer],
                dst_ptrs=[device_pool.kv_buffer[device_layer_id]],
                src_indices=host_indices,
                dst_indices=device_indices,
                layer_id=host_layer_id,
                page_size=self.page_size,
            )
        else:
            kunlun_hicache.transfer_kv_per_layer_mla(
                src=self.kv_buffer[host_layer_id],
                dst=device_pool.kv_buffer[device_layer_id],
                src_indices=host_indices,
                dst_indices=device_indices,
                item_size=self.token_stride_size,
            )


class _FakeDsaIndexerDevicePool:
    layer_shard_enabled = False

    def __init__(self, num_pages: int, stride: int, layer_num: int):
        self.layer_num = layer_num
        self.index_k_with_scale_buffer = [
            torch.zeros((num_pages, stride), dtype=torch.int8) for _ in range(layer_num)
        ]


class _FakeDsaIndexerHostPool:
    dcp_size = 1

    def __init__(
        self,
        num_pages: int,
        page_size: int,
        stride: int,
        target_layers: int,
        draft_layers: int = 0,
        layout: str = "page_first_direct",
    ):
        self.page_size = page_size
        self.indexer_page_stride_size = stride
        self.layout = layout
        self.target_layer_num = target_layers
        self.layer_num = target_layers + draft_layers
        if layout == "page_first_direct":
            self.index_k_with_scale_buffer = _deterministic_bytes(
                (num_pages, self.layer_num, 1, stride), seed=202
            )
        else:
            raw = _deterministic_bytes((self.layer_num, num_pages, stride), seed=203)
            self.index_k_with_scale_buffer = [raw[i] for i in range(self.layer_num)]

    def _get_indexer_page_indices(self, host_indices, device_indices):
        if host_indices.numel() == 0:
            return host_indices, device_indices
        return (
            host_indices.reshape(-1, self.page_size)[:, 0] // self.page_size,
            device_indices.reshape(-1, self.page_size)[:, 0] // self.page_size,
        )

    def _is_device_layer_sharded(self, _dp=None):
        return False

    def _is_device_layer_owned(self, _dp, _lid):
        return True

    def _owned_device_layer_ids(self, dp):
        return list(range(dp.layer_num))

    def _host_layer_index(self, lid, _dp=None):
        return lid

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft=False,
    ):
        host_pages, device_pages = self._get_indexer_page_indices(
            host_indices, device_indices
        )
        if host_pages.numel() == 0:
            return
        host_layer_id = layer_id if is_draft else self._host_layer_index(layer_id)
        device_layer_id = 0 if is_draft else layer_id
        if io_backend == "direct":
            host_buffer = kunlun_hicache._indexer_host_buffer_view(self, device_pool)
            kunlun_hicache.transfer_kv_per_layer_direct_pf_lf(
                src_ptrs=[host_buffer],
                dst_ptrs=[device_pool.index_k_with_scale_buffer[device_layer_id]],
                src_indices=host_pages,
                dst_indices=device_pages,
                layer_id=host_layer_id,
                page_size=1,
            )
        else:
            kunlun_hicache.transfer_kv_per_layer_mla(
                src=self.index_k_with_scale_buffer[host_layer_id],
                dst=device_pool.index_k_with_scale_buffer[device_layer_id],
                src_indices=host_pages,
                dst_indices=device_pages,
                item_size=self.indexer_page_stride_size,
            )


class _FakeLogicalHostPool:
    """Stand-in for ``LogicalHostPool`` (DSV4 anchor with no backing buffer)."""

    layer_num = 0
    kv_buffer = None
    size_per_token = 0
    page_size = 4
    layout = "page_first_direct"

    def load_to_device_per_layer(self, *_args, **_kwargs):
        pass


class _FakeDsv4PagedHostPool:
    """Stand-in for ``DeepSeekV4PagedHostPool`` (supports bf16 half-cache or uint8)."""

    def __init__(
        self,
        pool_name: str,
        num_host_pages: int,
        num_dev_pages: int,
        slot_page_size: int,
        item_bytes: int,
        layer_num: int,
        dev_dtype=torch.bfloat16,
        layout: str = "page_first_direct",
        seed: int = 303,
        shared_kv_buffer: torch.Tensor | list[torch.Tensor] | None = None,
    ):
        self.pool_name = pool_name
        self.slot_page_size = slot_page_size
        self.page_size = slot_page_size
        self.item_bytes = item_bytes
        self.layer_num = layer_num
        self.layout = layout
        elem = torch.empty((), dtype=dev_dtype).element_size()
        self.device_buffers = [
            torch.zeros((num_dev_pages, item_bytes // elem), dtype=dev_dtype)
            for _ in range(layer_num)
        ]
        if shared_kv_buffer is not None:
            self.kv_buffer = shared_kv_buffer
        elif layout == "page_first_direct":
            self.kv_buffer = _deterministic_bytes(
                (num_host_pages, layer_num, 1, item_bytes), seed=seed
            )
        else:
            raw = _deterministic_bytes(
                (layer_num, num_host_pages, item_bytes), seed=seed
            )
            self.kv_buffer = [raw[i] for i in range(layer_num)]
        self.data_refs = list(self.kv_buffer) if layout == "layer_first" else []

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft=False,
    ):
        kunlun_hicache.dsv4_paged_load_kunlun(
            None,
            self,
            device_pool,
            host_indices,
            device_indices,
            layer_id,
            io_backend,
            is_draft=is_draft,
        )


class _FakeDsv4StateHostPool:
    """Stand-in for ``DeepSeekV4StateHostPool`` (``device_pool`` is ``None``)."""

    def __init__(
        self,
        pool_name: str,
        num_host_pages: int,
        num_dev_pages: int,
        swa_page_size: int,
        state_page_bytes: int,
        layer_num: int,
        layout: str = "page_first_direct",
        seed: int = 404,
        shared_kv_buffer: torch.Tensor | list[torch.Tensor] | None = None,
    ):
        self.pool_name = pool_name
        self.swa_page_size = swa_page_size
        self.page_size = swa_page_size
        self.state_page_bytes = state_page_bytes
        self.layer_num = layer_num
        self.layout = layout
        self.device_page_views = [
            torch.zeros((num_dev_pages, state_page_bytes), dtype=torch.uint8)
            for _ in range(layer_num)
        ]
        if shared_kv_buffer is not None:
            self.kv_buffer = shared_kv_buffer
        elif layout == "page_first_direct":
            self.kv_buffer = _deterministic_bytes(
                (num_host_pages, layer_num, 1, state_page_bytes), seed=seed
            )
        else:
            raw = _deterministic_bytes(
                (layer_num, num_host_pages, state_page_bytes), seed=seed
            )
            self.kv_buffer = [raw[i] for i in range(layer_num)]
        self.data_refs = list(self.kv_buffer) if layout == "layer_first" else []

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft=False,
    ):
        kunlun_hicache.dsv4_state_load_kunlun(
            None,
            self,
            device_pool,
            host_indices,
            device_indices,
            layer_id,
            io_backend,
            is_draft=is_draft,
        )


def _run_unsharded_reference(transfers, layer_num: int, io_backend: str):
    primary = transfers[0]
    for lid in range(layer_num):
        for t in transfers:
            local_lid = t.layer_mapper(lid) if t.layer_mapper is not None else lid
            if local_lid is None or (
                t is not primary
                and t.layer_mapper is None
                and lid >= t.host_pool.layer_num
            ):
                continue
            t.host_pool.load_to_device_per_layer(
                t.device_pool,
                t.host_indices,
                t.device_indices,
                local_lid,
                io_backend,
                is_draft=t.is_draft,
            )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestShardedLoadPipeline(unittest.TestCase):
    """End-to-end multi-rank verification of ``_sharded_submit``."""

    def setUp(self):
        self._saved_dm = l2_multi_rank.device_module
        self._saved_mtp = l2_multi_rank.make_timing_event_pair
        self._saved_coord = shared_host_kv.allgather_coordinator
        self._saved_group = shared_host_kv.allgather_group
        self._saved_env = {
            k: os.environ.get(k)
            for k in (
                l2_multi_rank.ENV_MIN_PAGES,
                l2_multi_rank.ENV_MAX_STAGING_MB,
            )
        }
        l2_multi_rank.device_module = _FakeDeviceModule
        l2_multi_rank.make_timing_event_pair = lambda: (
            _FakeEvent(),
            _FakeEvent(),
            False,
        )
        l2_multi_rank._workspaces.clear()

    def tearDown(self):
        l2_multi_rank.device_module = self._saved_dm
        l2_multi_rank.make_timing_event_pair = self._saved_mtp
        shared_host_kv.allgather_coordinator = self._saved_coord
        shared_host_kv.allgather_group = self._saved_group
        l2_multi_rank._workspaces.clear()
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _run_ranks(
        self,
        world: int,
        build_rank_transfers,
        layer_num: int,
        *,
        io_backend: str = "direct",
        ag_hook=None,
    ):
        tls = threading.local()
        hub = _BarrierHub(world, hook=ag_hook)
        shared_host_kv.allgather_coordinator = lambda: tls.coord
        shared_host_kv.allgather_group = lambda: None

        results = [None] * world
        done_orders: list[list[int]] = [[] for _ in range(world)]
        errors: list[BaseException] = []

        def worker(rank: int):
            try:
                tls.coord = hub.coordinator_for(rank)
                engine = _FakeEngine(io_backend=io_backend)
                transfers, state = build_rank_transfers(rank)
                completion = l2_multi_rank._sharded_submit(
                    engine,
                    transfers,
                    layer_num,
                    start_event=_FakeEvent(),
                    on_layer_done=lambda lid, r=rank: done_orders[r].append(lid),
                )
                results[rank] = (completion, state, engine)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        with _patched_kunlun_h2d_ops():
            orig_index_copy = torch.Tensor.index_copy_

            def _strict_xdnn_index_copy(self_t, dim, index, source):
                if self_t.dtype == torch.uint8 or source.dtype == torch.uint8:
                    raise RuntimeError(
                        "scalar type of (ret, index) : (kuint8, kint64) "
                        "combined is unsupported in xdnn_pytorch_wrapper"
                    )
                return orig_index_copy(self_t, dim, index, source)

            torch.Tensor.index_copy_ = _strict_xdnn_index_copy  # type: ignore[method-assign]
            try:
                threads = [
                    threading.Thread(target=worker, args=(r,)) for r in range(world)
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10)
            finally:
                torch.Tensor.index_copy_ = orig_index_copy  # type: ignore[method-assign]

        if errors:
            raise errors[0]
        for r in range(world):
            self.assertIsNotNone(results[r][0], f"rank {r} declined sharded H2D")
        return results, done_orders, hub

    def _verify_mla_case(
        self,
        *,
        world: int,
        pages: int,
        layers: int,
        contiguous_dst: bool = True,
        io_backend: str = "direct",
        dtype=torch.bfloat16,
    ):
        os.environ[l2_multi_rank.ENV_MIN_PAGES] = "1"

        page_size = 4
        dim = 8
        layout = "page_first_direct" if io_backend == "direct" else "layer_first"
        shared_host = _FakeMlaHostPool(
            num_pages=pages + 4,
            page_size=page_size,
            dim=dim,
            target_layers=layers,
            dtype=dtype,
            layout=layout,
        )
        # Non-trivial host page permutation to exercise slice indexing.
        perm_pages = torch.arange(pages, dtype=torch.int64).flip(0) + 2
        host_indices = (
            perm_pages[:, None] * page_size
            + torch.arange(page_size, dtype=torch.int64)[None, :]
        ).reshape(-1)

        if contiguous_dst:
            device_indices = torch.arange(pages * page_size, dtype=torch.int64) + 8
        else:
            dev_pages = torch.arange(pages, dtype=torch.int64) * 2 + 1
            device_indices = (
                dev_pages[:, None] * page_size
                + torch.arange(page_size, dtype=torch.int64)[None, :]
            ).reshape(-1)
        total_dev_tokens = int(device_indices.max().item()) + 16

        # Reference unsharded load.
        ref_dev = _FakeMlaDevicePool(total_dev_tokens, dim, layers, dtype=dtype)
        ref_transfers = [L2Transfer(shared_host, ref_dev, host_indices, device_indices)]
        with _patched_kunlun_h2d_ops():
            _run_unsharded_reference(ref_transfers, layers, io_backend)

        def build_for_rank(_rank: int):
            dev = _FakeMlaDevicePool(total_dev_tokens, dim, layers, dtype=dtype)
            t = L2Transfer(shared_host, dev, host_indices, device_indices)
            return [t], dev

        results, done_orders, hub = self._run_ranks(
            world, build_for_rank, layers, io_backend=io_backend
        )
        for rank, (_, dev, _) in enumerate(results):
            self.assertEqual(done_orders[rank], list(range(layers)))
            for lid in range(layers):
                self.assertTrue(
                    torch.equal(
                        dev.kv_buffer[lid].view(torch.uint8),
                        ref_dev.kv_buffer[lid].view(torch.uint8),
                    ),
                    f"rank={rank} layer={lid} mismatch",
                )
        return hub

    def test_divisible_pages_64_world_8_contiguous_and_scattered(self):
        hub_c = self._verify_mla_case(world=8, pages=64, layers=12, contiguous_dst=True)
        self.assertEqual(hub_c.ag_calls, 1)
        hub_s = self._verify_mla_case(
            world=8, pages=64, layers=12, contiguous_dst=False
        )
        self.assertEqual(hub_s.ag_calls, 1)

    def test_single_layer_zero_copy_pack_path(self):
        hub = self._verify_mla_case(world=8, pages=16, layers=1)
        self.assertEqual(hub.ag_calls, 1)

    def test_non_divisible_pages_9_world_8_and_13_world_4(self):
        self._verify_mla_case(world=8, pages=9, layers=7, contiguous_dst=False)
        self._verify_mla_case(world=4, pages=13, layers=9, contiguous_dst=True)

    def test_layer_first_kernel_backend_and_fp8_dtype(self):
        self._verify_mla_case(
            world=4,
            pages=11,
            layers=5,
            contiguous_dst=False,
            io_backend="kernel",
            dtype=torch.float8_e4m3fn,
        )

    def test_multi_wave_pipeline_61_layers_non_divisible_pages(self):
        """61 layers across multiple page waves under tight staging budget."""
        os.environ[l2_multi_rank.ENV_MIN_PAGES] = "1"
        os.environ[l2_multi_rank.ENV_MAX_STAGING_MB] = "1"

        world = 8
        pages = 33  # > 1 MB across 61 layers * 8 ranks, forces multi-wave
        layers = 61
        page_size = 4
        dim = 2048  # 4096 B/tok -> 16 KiB/page/layer -> ~976 KiB/page -> 33 pages ≈ 32 MiB > 16 MiB floor
        shared_host = _FakeMlaHostPool(
            num_pages=pages + 2,
            page_size=page_size,
            dim=dim,
            target_layers=layers,
        )
        host_indices = torch.arange(pages * page_size, dtype=torch.int64)
        device_indices = torch.arange(pages * page_size, dtype=torch.int64) + 4
        total_tokens = pages * page_size + 8

        ref_dev = _FakeMlaDevicePool(total_tokens, dim, layers)
        with _patched_kunlun_h2d_ops():
            _run_unsharded_reference(
                [L2Transfer(shared_host, ref_dev, host_indices, device_indices)],
                layers,
                "direct",
            )

        tls = threading.local()
        rank0_done: list[int] = []
        hub = _BarrierHub(world)
        shared_host_kv.allgather_coordinator = lambda: tls.coord
        shared_host_kv.allgather_group = lambda: None
        rank_devs = [None] * world

        def worker(rank: int):
            tls.coord = hub.coordinator_for(rank)
            dev = _FakeMlaDevicePool(total_tokens, dim, layers)
            engine = _FakeEngine("direct")
            cb = (
                (lambda lid: rank0_done.append(lid))
                if rank == 0
                else (lambda _lid: None)
            )
            comp = l2_multi_rank._sharded_submit(
                engine,
                [L2Transfer(shared_host, dev, host_indices, device_indices)],
                layers,
                start_event=_FakeEvent(),
                on_layer_done=cb,
            )
            assert comp is not None
            rank_devs[rank] = dev

        with _patched_kunlun_h2d_ops():
            threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15)

        self.assertGreaterEqual(hub.ag_calls, 2)
        self.assertEqual(rank0_done, list(range(61)))
        for rank, dev in enumerate(rank_devs):
            for lid in range(layers):
                self.assertTrue(
                    torch.equal(
                        dev.kv_buffer[lid].view(torch.uint8),
                        ref_dev.kv_buffer[lid].view(torch.uint8),
                    ),
                    f"rank={rank} layer={lid}",
                )

    def test_mixed_mla_dsa_indexer_and_mtp_draft_neither_declines_nor_corrupts(self):
        """GLM5 + MTP shape: MLA KV + DSA Indexer + 1-layer ``is_draft=True``."""
        os.environ[l2_multi_rank.ENV_MIN_PAGES] = "4"

        world = 4
        pages = 9
        page_size = 4
        target_layers = 7
        draft_layers = 1
        dim = 8
        idx_stride = 32

        mla_host = _FakeMlaHostPool(
            pages + 2, page_size, dim, target_layers, draft_layers=draft_layers
        )
        idx_host = _FakeDsaIndexerHostPool(
            pages + 2, page_size, idx_stride, target_layers, draft_layers=draft_layers
        )
        host_indices = torch.arange(pages * page_size, dtype=torch.int64) + page_size
        dev_pages = torch.arange(pages, dtype=torch.int64) * 2 + 1
        device_indices = (
            dev_pages[:, None] * page_size
            + torch.arange(page_size, dtype=torch.int64)[None, :]
        ).reshape(-1)
        max_tok = int(device_indices.max().item()) + 8
        max_page = max_tok // page_size + 2

        def make_transfers():
            mla_dev = _FakeMlaDevicePool(max_tok, dim, target_layers)
            mla_draft_dev = _FakeMlaDevicePool(max_tok, dim, 1)
            idx_dev = _FakeDsaIndexerDevicePool(max_page, idx_stride, target_layers)
            idx_draft_dev = _FakeDsaIndexerDevicePool(max_page, idx_stride, 1)

            target_mapper = lambda lid: lid if 0 <= lid < target_layers else None
            draft_mapper = lambda lid: target_layers if lid == 0 else None

            transfers = [
                L2Transfer(
                    mla_host,
                    mla_dev,
                    host_indices,
                    device_indices,
                    target_mapper,
                    False,
                ),
                L2Transfer(
                    idx_host,
                    idx_dev,
                    host_indices,
                    device_indices,
                    target_mapper,
                    False,
                ),
                L2Transfer(
                    mla_host,
                    mla_draft_dev,
                    host_indices,
                    device_indices,
                    draft_mapper,
                    True,
                ),
                L2Transfer(
                    idx_host,
                    idx_draft_dev,
                    host_indices,
                    device_indices,
                    draft_mapper,
                    True,
                ),
            ]
            return transfers, (mla_dev, mla_draft_dev, idx_dev, idx_draft_dev)

        ref_transfers, (ref_mla, ref_mla_d, ref_idx, ref_idx_d) = make_transfers()
        with _patched_kunlun_h2d_ops():
            _run_unsharded_reference(ref_transfers, target_layers, "direct")

        results, done_orders, hub = self._run_ranks(
            world, lambda _r: make_transfers(), target_layers
        )
        # MLA + Indexer (incl. draft) fuse into 1 AG in a single page wave!
        self.assertEqual(hub.ag_calls, 1)

        for rank, (_, (mla_dev, mla_d, idx_dev, idx_d), _) in enumerate(results):
            self.assertEqual(done_orders[rank], list(range(target_layers)))
            for lid in range(target_layers):
                self.assertTrue(
                    torch.equal(
                        mla_dev.kv_buffer[lid].view(torch.uint8),
                        ref_mla.kv_buffer[lid].view(torch.uint8),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        idx_dev.index_k_with_scale_buffer[lid],
                        ref_idx.index_k_with_scale_buffer[lid],
                    )
                )
            self.assertTrue(
                torch.equal(
                    mla_d.kv_buffer[0].view(torch.uint8),
                    ref_mla_d.kv_buffer[0].view(torch.uint8),
                )
            )
            self.assertTrue(
                torch.equal(
                    idx_d.index_k_with_scale_buffer[0],
                    ref_idx_d.index_k_with_scale_buffer[0],
                )
            )

    def test_deepseek_v4_all_pools_paged_state_logical_and_small_sidecar(self):
        """DSV4 stack: LogicalHostPool + SWA + C4 + C4 State + tiny C128 sidecar."""
        os.environ[l2_multi_rank.ENV_MIN_PAGES] = "8"

        world = 4
        transfer_layers = 6
        # Layers 0, 2, 4 -> C4 (3 layers); layers 1, 3, 5 -> C128 (3 layers); all 6 -> SWA
        c4_map = {0: 0, 2: 1, 4: 2}
        c128_map = {1: 0, 3: 1, 5: 2}
        full_map = {i: i for i in range(transfer_layers)}

        swa_ps = 4
        c4_ps = 8
        swa_pages = 18  # >= 8 -> sharded (non-divisible by 4!)
        c4_pages = 10  # >= 8 -> sharded (non-divisible by 4!)
        c128_pages = 2  # < 8  -> passthrough sidecar!

        # Shared host buffers across all simulated ranks.
        swa_master = _FakeDsv4PagedHostPool(
            "swa", swa_pages + 2, swa_pages + 4, swa_ps, 32, transfer_layers, seed=501
        )
        c4_master = _FakeDsv4PagedHostPool(
            "c4", c4_pages + 2, c4_pages + 4, c4_ps, 64, 3, seed=502
        )
        state_master = _FakeDsv4StateHostPool(
            "c4_state", swa_pages + 2, swa_pages + 4, swa_ps, 24, 3, seed=503
        )
        c128_master = _FakeDsv4PagedHostPool(
            "c128", c128_pages + 2, c128_pages + 4, c4_ps, 48, 3, seed=504
        )

        swa_h_idx = torch.arange(swa_pages * swa_ps, dtype=torch.int64)
        swa_d_idx = torch.arange(swa_pages * swa_ps, dtype=torch.int64) + swa_ps
        c4_h_idx = torch.arange(c4_pages * c4_ps, dtype=torch.int64)
        c4_d_idx = torch.arange(c4_pages * c4_ps, dtype=torch.int64) + c4_ps
        c128_h_idx = torch.arange(c128_pages * c4_ps, dtype=torch.int64)
        c128_d_idx = torch.arange(c128_pages * c4_ps, dtype=torch.int64) + c4_ps

        def make_dsv4_rank(_rank: int):
            logical = _FakeLogicalHostPool()
            swa = _FakeDsv4PagedHostPool(
                "swa",
                swa_pages + 2,
                swa_pages + 4,
                swa_ps,
                32,
                transfer_layers,
                shared_kv_buffer=swa_master.kv_buffer,
            )
            c4 = _FakeDsv4PagedHostPool(
                "c4",
                c4_pages + 2,
                c4_pages + 4,
                c4_ps,
                64,
                3,
                shared_kv_buffer=c4_master.kv_buffer,
            )
            state = _FakeDsv4StateHostPool(
                "c4_state",
                swa_pages + 2,
                swa_pages + 4,
                swa_ps,
                24,
                3,
                shared_kv_buffer=state_master.kv_buffer,
            )
            c128 = _FakeDsv4PagedHostPool(
                "c128",
                c128_pages + 2,
                c128_pages + 4,
                c4_ps,
                48,
                3,
                shared_kv_buffer=c128_master.kv_buffer,
            )
            transfers = [
                L2Transfer(logical, object(), c4_h_idx, c4_d_idx, full_map.get),
                L2Transfer(swa, object(), swa_h_idx, swa_d_idx, full_map.get),
                L2Transfer(c4, object(), c4_h_idx, c4_d_idx, c4_map.get),
                L2Transfer(state, None, swa_h_idx, swa_d_idx, c4_map.get),
                L2Transfer(c128, object(), c128_h_idx, c128_d_idx, c128_map.get),
            ]
            return transfers, (swa, c4, state, c128)

        ref_transfers, (ref_swa, ref_c4, ref_state, ref_c128) = make_dsv4_rank(0)
        with _patched_kunlun_h2d_ops():
            _run_unsharded_reference(ref_transfers, transfer_layers, "direct")

        results, _, hub = self._run_ranks(world, make_dsv4_rank, transfer_layers)
        self.assertEqual(hub.ag_calls, 1)

        for rank, (_, (swa, c4, state, c128), _) in enumerate(results):
            for l in range(transfer_layers):
                self.assertTrue(
                    torch.equal(
                        swa.device_buffers[l].view(torch.uint8),
                        ref_swa.device_buffers[l].view(torch.uint8),
                    ),
                    f"rank={rank} swa layer={l}",
                )
            for l in range(3):
                self.assertTrue(
                    torch.equal(
                        c4.device_buffers[l].view(torch.uint8),
                        ref_c4.device_buffers[l].view(torch.uint8),
                    ),
                    f"rank={rank} c4 layer={l}",
                )
                self.assertTrue(
                    torch.equal(
                        state.device_page_views[l], ref_state.device_page_views[l]
                    ),
                    f"rank={rank} state layer={l}",
                )
                self.assertTrue(
                    torch.equal(
                        c128.device_buffers[l].view(torch.uint8),
                        ref_c128.device_buffers[l].view(torch.uint8),
                    ),
                    f"rank={rank} c128 layer={l}",
                )

    def test_page_wave_mode_merges_mtp_draft_uses_v1_all_layer_and_zero_realloc(self):
        """Regression for 100K prefix slowdown:
        1) Page-wave mode slices along pages across ALL layers (incl. MTP draft),
           so every wave calls ``transfer_kv_all_layer_direct_pf_lf`` (_v1) and
           NEVER falls back to ``chunk_layer`` or ``per_layer``;
        2) Repeated requests reuse persistent ``send_bufs``/``recv_buf``/``pack_buf``
           with zero new workspace allocations.
        """
        os.environ[l2_multi_rank.ENV_MIN_PAGES] = "4"
        os.environ[l2_multi_rank.ENV_MAX_STAGING_MB] = "16"  # force multi-wave

        world = 4
        pages = 35  # non-divisible across both waves and ranks!
        page_size = 64
        target_layers = 12
        draft_layers = 1
        dim = 512  # 1024 B/tok -> 64 KiB/page/layer -> ~832 KiB/page across 13 layers
        idx_stride = (
            8448  # -> ~110 KiB/page across 13 layers; 35 pages ≈ 32 MiB > 16 MiB!
        )

        mla_host = _FakeMlaHostPool(
            pages + 2, page_size, dim, target_layers, draft_layers=draft_layers
        )
        idx_host = _FakeDsaIndexerHostPool(
            pages + 2, page_size, idx_stride, target_layers, draft_layers=draft_layers
        )
        host_indices = torch.arange(pages * page_size, dtype=torch.int64) + page_size
        dev_pages = torch.arange(pages, dtype=torch.int64) * 2 + 1
        device_indices = (
            dev_pages[:, None] * page_size
            + torch.arange(page_size, dtype=torch.int64)[None, :]
        ).reshape(-1)
        max_tok = (int(dev_pages.max().item()) + 4) * page_size
        max_page = max_tok // page_size

        def make_transfers():
            # Mirror real GLM5 ``DSATokenToKVPool``: one unified device_pool
            # carries BOTH ``kv_buffer`` AND ``index_k_with_scale_buffer``!
            mla_dev = _FakeMlaDevicePool(max_tok, dim, target_layers)
            idx_dev = _FakeDsaIndexerDevicePool(max_page, idx_stride, target_layers)
            mla_dev.index_k_with_scale_buffer = idx_dev.index_k_with_scale_buffer

            mla_draft_dev = _FakeMlaDevicePool(max_tok, dim, 1)
            idx_draft_dev = _FakeDsaIndexerDevicePool(max_page, idx_stride, 1)
            mla_draft_dev.index_k_with_scale_buffer = (
                idx_draft_dev.index_k_with_scale_buffer
            )

            target_mapper = lambda lid: lid if 0 <= lid < target_layers else None
            draft_mapper = lambda lid: target_layers if lid == 0 else None
            transfers = [
                L2Transfer(
                    mla_host,
                    mla_dev,
                    host_indices,
                    device_indices,
                    target_mapper,
                    False,
                ),
                L2Transfer(
                    idx_host,
                    mla_dev,
                    host_indices,
                    device_indices,
                    target_mapper,
                    False,
                ),
                L2Transfer(
                    mla_host,
                    mla_draft_dev,
                    host_indices,
                    device_indices,
                    draft_mapper,
                    True,
                ),
                L2Transfer(
                    idx_host,
                    mla_draft_dev,
                    host_indices,
                    device_indices,
                    draft_mapper,
                    True,
                ),
            ]
            return transfers, (mla_dev, mla_draft_dev, idx_dev, idx_draft_dev)

        ref_transfers, (ref_mla, ref_mla_d, ref_idx, ref_idx_d) = make_transfers()
        with _patched_kunlun_h2d_ops():
            _run_unsharded_reference(ref_transfers, target_layers, "direct")

        op_calls: list[tuple[str, dict]] = []
        tls = threading.local()
        hub = _BarrierHub(world)
        shared_host_kv.allgather_coordinator = lambda: tls.coord
        shared_host_kv.allgather_group = lambda: None
        rank_states = [None] * world

        def run_once():
            def worker(rank: int):
                tls.coord = hub.coordinator_for(rank)
                engine = _FakeEngine("direct")
                transfers, state = make_transfers()
                log_target = op_calls if rank == 0 else None
                comp = l2_multi_rank._sharded_submit(
                    engine,
                    transfers,
                    target_layers,
                    start_event=_FakeEvent(),
                    on_layer_done=lambda _lid: None,
                )
                assert comp is not None
                rank_states[rank] = state

            threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15)

        with _patched_kunlun_h2d_ops(call_log=op_calls):
            run_once()
            ws0 = l2_multi_rank._get_workspace(torch.device("cpu"), 0)
            # Page-first direct + fused scatter path never allocates pack_buf!
            self.assertIsNone(ws0.pack_buf)
            ptrs_after_first = (
                ws0.send_bufs[0].data_ptr(),
                ws0.send_bufs[1].data_ptr(),
                ws0.recv_buf.data_ptr(),
            )
            # Second identical run must reuse exact same workspace pointers!
            run_once()
            self.assertIsNone(ws0.pack_buf)
            ptrs_after_second = (
                ws0.send_bufs[0].data_ptr(),
                ws0.send_bufs[1].data_ptr(),
                ws0.recv_buf.data_ptr(),
            )

        self.assertEqual(ptrs_after_first, ptrs_after_second)
        # Multiple waves executed (2 runs * >=2 waves = >=4 AGs).
        self.assertGreaterEqual(hub.ag_calls, 4)
        # EVERY wave uses PF direct H2D + fused D2D scatter (never _v1 / chunk / per_layer)!
        op_names = {name for name, _ in op_calls}
        self.assertEqual(
            op_names,
            {
                "transfer_kv_all_layer_direct_pf_h2d",
                "scatter_kv_pages_direct_pf_lf",
            },
        )

        for rank, (mla_dev, mla_d, idx_dev, idx_d) in enumerate(rank_states):
            for lid in range(target_layers):
                self.assertTrue(
                    torch.equal(
                        mla_dev.kv_buffer[lid].view(torch.uint8),
                        ref_mla.kv_buffer[lid].view(torch.uint8),
                    ),
                    f"rank={rank} mla layer={lid}",
                )
                self.assertTrue(
                    torch.equal(
                        idx_dev.index_k_with_scale_buffer[lid],
                        ref_idx.index_k_with_scale_buffer[lid],
                    ),
                    f"rank={rank} idx layer={lid}",
                )
            self.assertTrue(
                torch.equal(
                    mla_d.kv_buffer[0].view(torch.uint8),
                    ref_mla_d.kv_buffer[0].view(torch.uint8),
                )
            )
            self.assertTrue(
                torch.equal(
                    idx_d.index_k_with_scale_buffer[0],
                    ref_idx_d.index_k_with_scale_buffer[0],
                )
            )

    def test_xdnn_scatter_dtype_never_uses_uint8_and_folds_aligned_pages(self):
        """Regression for XDNN index_copy_ rejecting (kuint8, kint64)."""
        self.assertEqual(
            l2_multi_rank._scatter_dtype_and_cols(1152), (torch.int32, 288)
        )
        self.assertEqual(l2_multi_rank._scatter_dtype_and_cols(6), (torch.bfloat16, 3))
        self.assertEqual(l2_multi_rank._scatter_dtype_and_cols(3), (torch.int8, 3))

        # Page-aligned MLA token indices fold 64x into page-level int32 rows.
        pages, page_size = 13, 64
        dev_pages = torch.arange(pages, dtype=torch.int64) * 2 + 1
        aligned_rows = (
            dev_pages[:, None] * page_size
            + torch.arange(page_size, dtype=torch.int64)[None, :]
        ).reshape(-1)
        buf = torch.zeros(((pages * 3) * page_size, 1, 576), dtype=torch.float8_e4m3fn)
        shard = (
            pages,
            0,
            4,
            4,
            {"host_indices": aligned_rows[:256], "device_indices": aligned_rows[:256]},
        )
        plan = l2_multi_rank._build_shard_plan(
            aligned_rows, page_size, shard, world=4, buffers=[buf]
        )
        self.assertEqual(plan.scatter_rows_per_unit, page_size)
        self.assertEqual(plan.scatter_total_units, pages)
        self.assertEqual(plan.scatter_dtype, torch.int32)
        self.assertEqual(plan.device_rows_src.numel(), pages)

        # Unaligned token indices (+3 offset) fall back to token rows, still int32/bf16/int8 (never uint8).
        unaligned_rows = aligned_rows + 3
        plan_unaligned = l2_multi_rank._build_shard_plan(
            unaligned_rows, page_size, shard, world=4, buffers=[buf]
        )
        self.assertEqual(plan_unaligned.scatter_rows_per_unit, 1)
        self.assertEqual(plan_unaligned.scatter_total_units, pages * page_size)
        self.assertEqual(plan_unaligned.scatter_dtype, torch.int32)

        # Also run end-to-end with 2-byte and 1-byte odd row widths + scattered indices
        # under the strict no-uint8 index_copy_ guard.
        for dim, dt in ((1, torch.bfloat16), (3, torch.float8_e4m3fn)):
            os.environ[l2_multi_rank.ENV_MIN_PAGES] = "1"
            p_num, ps, layers = 9, 4, 3
            host = _FakeMlaHostPool(p_num + 2, ps, dim, layers, dtype=dt)
            h_idx = torch.arange(p_num * ps, dtype=torch.int64)
            # +1 shift forces non-folded token scatter AND non-contiguous index_copy_ when reversed!
            d_idx = (
                (torch.arange(p_num, dtype=torch.int64).flip(0) * 2 + 1)[:, None] * ps
                + torch.arange(ps, dtype=torch.int64)[None, :]
                + 1
            ).reshape(-1)
            tot = int(d_idx.max().item()) + 8
            ref_d = _FakeMlaDevicePool(tot, dim, layers, dtype=dt)
            with _patched_kunlun_h2d_ops():
                _run_unsharded_reference(
                    [L2Transfer(host, ref_d, h_idx, d_idx)], layers, "direct"
                )
            results, _, _ = self._run_ranks(
                4,
                lambda _r: (
                    [
                        L2Transfer(
                            host,
                            d := _FakeMlaDevicePool(tot, dim, layers, dtype=dt),
                            h_idx,
                            d_idx,
                        )
                    ],
                    d,
                ),
                layers,
            )
            for _, d, _ in results:
                for lid in range(layers):
                    self.assertTrue(
                        torch.equal(
                            d.kv_buffer[lid].view(torch.uint8),
                            ref_d.kv_buffer[lid].view(torch.uint8),
                        )
                    )

    def test_passthrough_overlaps_comm_stream_and_dedups_packed_dsv4_drafts(self):
        """1) Passthrough H2D runs AFTER h2d_events[slot] is recorded and
        comm_stream waits on pt_event before firing on_layer_done;
        2) Redundant packed is_draft=True DSV4 SWA passthroughs are skipped
        when the parent SWA pool already runs all-layer direct _dsv4_load,
        while staying enabled when _H2D_LAYER_CHUNK is active."""
        os.environ[l2_multi_rank.ENV_MIN_PAGES] = "8"
        world = 4
        target_layers = 6
        draft_layers = 3
        total_swa_layers = target_layers + draft_layers
        c4_ps = 8
        swa_ps = 4
        c4_pages = 12  # >= 8 -> sharded
        swa_pages = 2  # < 8 -> passthrough (with 3 packed draft SWA layers!)

        c4_master = _FakeDsv4PagedHostPool(
            "c4", c4_pages + 2, c4_pages + 4, c4_ps, 64, target_layers, seed=701
        )
        swa_master = _FakeDsv4PagedHostPool(
            "swa",
            swa_pages + 2,
            swa_pages + 4,
            swa_ps,
            32,
            total_swa_layers,
            seed=702,
        )
        c4_h = torch.arange(c4_pages * c4_ps, dtype=torch.int64)
        c4_d = torch.arange(c4_pages * c4_ps, dtype=torch.int64) + c4_ps
        swa_h = torch.arange(swa_pages * swa_ps, dtype=torch.int64)
        swa_d = torch.arange(swa_pages * swa_ps, dtype=torch.int64) + swa_ps
        full_map = {i: i for i in range(target_layers)}

        draft_calls: list[int] = []
        event_trace: list[str] = []

        class _TracingEvent(_FakeEvent):
            def __init__(self, **_kwargs):
                super().__init__(**_kwargs)
                self.label = ""

            def record(self, _stream=None):
                super().record(_stream)
                if self.label:
                    event_trace.append(f"record:{self.label}")

        class _TracingStream(_FakeStream):
            def __init__(self, name=""):
                self.name = name

            def wait_event(self, ev):
                label = getattr(ev, "label", "")
                if label:
                    event_trace.append(f"{self.name}.wait:{label}")

        class _Dsv4AllLayerSwaPool(_FakeDsv4PagedHostPool):
            _dsv4_all_layer_covers_packed_draft = True

            def load_to_device_per_layer(
                self,
                device_pool,
                host_indices,
                device_indices,
                layer_id,
                io_backend,
                is_draft=False,
            ):
                if is_draft:
                    draft_calls.append(layer_id)
                elif layer_id == 0 and getattr(self, "_record_trace", False):
                    event_trace.append("passthrough:swa_all_layer")
                kunlun_hicache._dsv4_load(
                    self,
                    host_indices,
                    device_indices,
                    layer_id,
                    io_backend,
                    is_draft=is_draft,
                )

        def make_transfers(rank: int):
            logical = _FakeLogicalHostPool()
            c4 = _FakeDsv4PagedHostPool(
                "c4",
                c4_pages + 2,
                c4_pages + 4,
                c4_ps,
                64,
                target_layers,
                shared_kv_buffer=c4_master.kv_buffer,
            )
            swa = _Dsv4AllLayerSwaPool(
                "swa",
                swa_pages + 2,
                swa_pages + 4,
                swa_ps,
                32,
                total_swa_layers,
                shared_kv_buffer=swa_master.kv_buffer,
            )
            swa._record_trace = rank == 0
            transfers = [
                L2Transfer(logical, object(), c4_h, c4_d, full_map.get),
                L2Transfer(swa, object(), swa_h, swa_d, full_map.get),
                L2Transfer(c4, object(), c4_h, c4_d, full_map.get),
            ]
            for depth in range(draft_layers):
                host_lid = target_layers + depth
                transfers.append(
                    L2Transfer(
                        swa,
                        swa.device_buffers[host_lid],
                        swa_h,
                        swa_d,
                        lambda g, d=depth, hl=host_lid: hl if g == d else None,
                        is_draft=True,
                    )
                )
            return transfers, (c4, swa)

        ref_transfers, (ref_c4, ref_swa) = make_transfers(0)
        with _patched_kunlun_h2d_ops():
            _run_unsharded_reference(ref_transfers, target_layers, "direct")
        draft_calls.clear()
        event_trace.clear()

        saved_chunk = kunlun_hicache._H2D_LAYER_CHUNK
        try:
            kunlun_hicache._H2D_LAYER_CHUNK = None
            results, _, _ = self._run_ranks(world, make_transfers, target_layers)
            self.assertEqual(draft_calls, [])
            for _, (c4, swa), _ in results:
                for l in range(target_layers):
                    self.assertTrue(
                        torch.equal(
                            c4.device_buffers[l].view(torch.uint8),
                            ref_c4.device_buffers[l].view(torch.uint8),
                        )
                    )
                for l in range(total_swa_layers):
                    self.assertTrue(
                        torch.equal(
                            swa.device_buffers[l].view(torch.uint8),
                            ref_swa.device_buffers[l].view(torch.uint8),
                        )
                    )

            transfers0, _ = make_transfers(0)
            pt_only = [transfers0[0], transfers0[1], *transfers0[3:]]
            filtered, dedup = l2_multi_rank._filter_redundant_passthrough_drafts(
                pt_only, transfers0[0], target_layers, "direct"
            )
            self.assertEqual(dedup, draft_layers)
            self.assertEqual(len(filtered), 2)

            kunlun_hicache._H2D_LAYER_CHUNK = 4
            filtered_chunked, dedup_chunked = (
                l2_multi_rank._filter_redundant_passthrough_drafts(
                    pt_only, transfers0[0], target_layers, "direct"
                )
            )
            self.assertEqual(dedup_chunked, 0)
            self.assertEqual(len(filtered_chunked), len(pt_only))
        finally:
            kunlun_hicache._H2D_LAYER_CHUNK = saved_chunk

        # Trace exact ordering: record:h2d_0 -> passthrough -> record:pt_done -> comm.wait:pt_done -> done:0
        event_trace.clear()
        tls = threading.local()
        hub2 = _BarrierHub(2)
        shared_host_kv.allgather_coordinator = lambda: tls.coord
        shared_host_kv.allgather_group = lambda: None

        def trace_worker(r: int):
            tls.coord = hub2.coordinator_for(r)
            eng = _FakeEngine("direct")
            if r == 0:
                eng.host_to_device_stream = _TracingStream("h2d")
                eng._hicache_comm_stream = _TracingStream("comm")
                ev0, ev1 = _TracingEvent(), _TracingEvent()
                ev0.label, ev1.label = "h2d_0", "h2d_1"
                pev = _TracingEvent()
                pev.label = "pt_done"
                eng._hicache_h2d_events = [ev0, ev1]
                eng._hicache_ag_events = [_TracingEvent(), _TracingEvent()]
                eng._hicache_pt_event = pev
            tr, _ = make_transfers(r)
            done_cb = (
                (lambda g: event_trace.append(f"done:{g}"))
                if r == 0
                else (lambda _g: None)
            )
            with _patched_kunlun_h2d_ops():
                l2_multi_rank._sharded_submit(
                    eng, tr, target_layers, _FakeEvent(), done_cb
                )

        threads = [threading.Thread(target=trace_worker, args=(r,)) for r in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertLess(
            event_trace.index("record:h2d_0"),
            event_trace.index("passthrough:swa_all_layer"),
        )
        self.assertLess(
            event_trace.index("passthrough:swa_all_layer"),
            event_trace.index("record:pt_done"),
        )
        self.assertLess(
            event_trace.index("comm.wait:pt_done"),
            event_trace.index("done:0"),
        )

    def test_missing_pf_ops_disables_allgather_with_warning_and_falls_back(self):
        """When XSpeedGate lacks the new PF H2D / fused scatter ops, direct
        HICACHE_H2D_ALLGATHER logs a WARNING once and falls back to the
        standard non-allgather H2D path."""
        l2_multi_rank._warned.discard("missing_pf_direct_ops")
        os.environ[l2_multi_rank.ENV_MIN_PAGES] = "4"
        host = _FakeMlaHostPool(
            num_pages=16,
            page_size=4,
            dim=8,
            target_layers=4,
            layout="page_first_direct",
        )
        dev = _FakeMlaDevicePool(64, 8, 4)
        h_idx = torch.arange(32, dtype=torch.int64)
        d_idx = torch.arange(32, dtype=torch.int64)
        transfers = [L2Transfer(host, dev, h_idx, d_idx)]
        engine = _FakeEngine("direct")

        fallback_called = []

        def fake_original(
            eng, trs, *, transfer_layer_id_max, start_event=None, on_layer_done=None
        ):
            fallback_called.append((eng, len(trs), transfer_layer_id_max))
            return "standard_h2d"

        saved_env = os.environ.get(l2_multi_rank.ENV_ENABLE)
        saved_active = shared_host_kv.active
        try:
            os.environ[l2_multi_rank.ENV_ENABLE] = "1"
            shared_host_kv.active = lambda: True
            with _patched_kunlun_h2d_ops(pf_ops_available=False):
                with self.assertLogs(
                    "sglang_kunlun.hooks.mem_cache.l2_multi_rank", level="WARNING"
                ) as logs:
                    res1 = l2_multi_rank.sharded_host_to_device(
                        fake_original,
                        engine,
                        transfers,
                        transfer_layer_id_max=4,
                        start_event=_FakeEvent(),
                        on_layer_done=lambda _g: None,
                    )
                    res2 = l2_multi_rank.sharded_host_to_device(
                        fake_original,
                        engine,
                        transfers,
                        transfer_layer_id_max=4,
                        start_event=_FakeEvent(),
                        on_layer_done=lambda _g: None,
                    )
        finally:
            shared_host_kv.active = saved_active
            if saved_env is None:
                os.environ.pop(l2_multi_rank.ENV_ENABLE, None)
            else:
                os.environ[l2_multi_rank.ENV_ENABLE] = saved_env

        self.assertEqual(res1, "standard_h2d")
        self.assertEqual(res2, "standard_h2d")
        self.assertEqual(len(fallback_called), 2)
        # Warning logged once (not spammed per batch).
        self.assertEqual(len(logs.output), 1)
        self.assertIn("XSpeedGate C1 fused PF ops unavailable", logs.output[0])
        self.assertIn("gracefully degrading to v1 staging", logs.output[0])


class TestShardPages(unittest.TestCase):
    """The contiguous page split shared by H2D and D2H."""

    class _HostPool:
        layout = "page_first_direct"
        page_size = 2
        layer_num = 1

    def _shards(self, world, pages):
        host_pool = self._HostPool()
        page_size = host_pool.page_size
        host_indices = torch.arange(pages * page_size, dtype=torch.int64) + 100
        device_indices = torch.arange(pages * page_size, dtype=torch.int64) + 3
        transfer = L2Transfer(host_pool, None, host_indices, device_indices)
        return (
            [
                l2_multi_rank._shard_pages(transfer, world, rank)
                for rank in range(world)
            ],
            host_indices,
            device_indices,
        )

    def test_shards_partition_the_batch_contiguously(self):
        for world, pages in ((8, 64), (8, 9), (4, 13)):
            shards, host_indices, device_indices = self._shards(world, pages)
            for name, full in (
                ("host_indices", host_indices),
                ("device_indices", device_indices),
            ):
                pieces = [shard[4][name] for shard in shards]
                # Contiguous in rank order without sorting!
                concat = torch.cat(pieces)
                self.assertTrue(torch.equal(concat, full), name)

    def test_host_and_device_slices_stay_aligned(self):
        shards, _, _ = self._shards(4, 32)
        for shard in shards:
            host = shard[4]["host_indices"]
            device = shard[4]["device_indices"]
            self.assertTrue(torch.equal(host - 100, device - 3))

    def test_slices_are_zero_copy_views_and_page_aligned(self):
        page_size = self._HostPool.page_size
        shards, host_indices, _ = self._shards(8, 64)
        for shard in shards:
            host = shard[4]["host_indices"]
            self.assertEqual(host.numel() % page_size, 0)
            self.assertEqual(
                host.untyped_storage().data_ptr(),
                host_indices.untyped_storage().data_ptr(),
            )

    def test_even_split(self):
        shards, _, _ = self._shards(8, 64)
        sizes = {shard[4]["host_indices"].numel() for shard in shards}
        self.assertEqual(len(sizes), 1)

    def test_small_batch_declines(self):
        shards, _, _ = self._shards(8, 4)
        self.assertEqual(shards, [None] * 8)

    def test_blocked_page_ownership_is_contiguous_and_even(self):
        self.assertEqual(l2_multi_rank._page_owners(0, 4).numel(), 0)
        for world in (1, 2, 4, 8):
            for pages in range(1, 33):
                owners = l2_multi_rank._page_owners(pages, world)
                self.assertEqual(owners.shape, (pages,))
                if pages > 1:
                    self.assertTrue(bool((owners[1:] >= owners[:-1]).all()))
                counts = torch.bincount(owners, minlength=world)
                self.assertLessEqual(int(counts.max() - counts.min()), 1)

    def test_mixed_d2h_batch_splits_per_transfer(self):
        host_pool = self._HostPool()
        page_size = host_pool.page_size
        big_pages, small_pages = 64, 4
        fields = "host_pool device_pool host_indices device_indices"
        transfer_type = collections.namedtuple("TransferNT", fields)
        big = transfer_type(
            host_pool,
            None,
            torch.arange(big_pages * page_size, dtype=torch.int64),
            torch.arange(big_pages * page_size, dtype=torch.int64) + 3,
        )
        small = transfer_type(
            host_pool,
            None,
            torch.arange(small_pages * page_size, dtype=torch.int64) + 1000,
            torch.arange(small_pages * page_size, dtype=torch.int64) + 2000,
        )
        world = 4
        per_rank = [
            l2_multi_rank._split_d2h_transfers([big, small], world, rank)
            for rank in range(world)
        ]
        for sliced, declined in per_rank:
            self.assertEqual(len(sliced), 1)
            self.assertEqual(declined, [small])
        concat = torch.cat([s[0].host_indices for s, _ in per_rank])
        self.assertTrue(torch.equal(concat, big.host_indices))


class TestGroupTilingAndCoordinator(unittest.TestCase):
    """2D strided group tiling and GroupCoordinator wiring in ``shared_host_kv``."""

    def setUp(self):
        self.tiling = shared_host_kv._group_tiling

    def test_single_group_covering_the_world(self):
        self.assertEqual(self.tiling([0, 1, 2, 3, 4, 5, 6, 7], 8), [list(range(8))])

    def test_contiguous_blocks(self):
        self.assertEqual(
            self.tiling([8, 9, 10, 11, 12, 13, 14, 15], 16),
            [list(range(8)), list(range(8, 16))],
        )

    def test_strided_groups_dp1(self):
        self.assertEqual(self.tiling([1, 3, 5, 7], 8), [[0, 2, 4, 6], [1, 3, 5, 7]])

    def test_2d_strided_groups_dp2_cp4_tp2(self):
        """DP=2, CP=4, attn_TP=2 (world=16): previously raised RuntimeError."""
        expected = [
            [0, 2, 4, 6],
            [1, 3, 5, 7],
            [8, 10, 12, 14],
            [9, 11, 13, 15],
        ]
        for group in expected:
            with self.subTest(members=group):
                self.assertEqual(self.tiling(group, 16), expected)

    def test_2d_strided_groups_dp4_cp2_tp2(self):
        expected = [
            [0, 2],
            [1, 3],
            [4, 6],
            [5, 7],
            [8, 10],
            [9, 11],
            [12, 14],
            [13, 15],
        ]
        self.assertEqual(self.tiling([0, 2], 16), expected)
        self.assertEqual(self.tiling([13, 15], 16), expected)

    def test_cross_span_progression_is_refused(self):
        # [6, 8, 10, 12] has step=2, size=4, span=8, but straddles two DP blocks!
        self.assertIsNone(self.tiling([6, 8, 10, 12], 16))
        # [1, 2, 3, 4] has step=1, size=4, but is shifted off the block boundary!
        self.assertIsNone(self.tiling([1, 2, 3, 4], 8))

    def test_degenerate_group_of_one(self):
        self.assertEqual(self.tiling([3], 4), [[0], [1], [2], [3]])

    def test_non_progression_is_refused(self):
        self.assertIsNone(self.tiling([0, 1, 3, 7], 8))

    def test_membership_that_does_not_tile_is_refused(self):
        self.assertIsNone(self.tiling([0, 1, 2], 8))
        self.assertIsNone(self.tiling([0, 3], 8))

    def test_build_allgather_group_uses_init_model_parallel_group(self):
        import sys

        stubbed_zmq = False
        if "zmq" not in sys.modules:
            try:
                import zmq  # noqa: F401
            except ImportError:
                sys.modules["zmq"] = types.ModuleType("zmq")
                stubbed_zmq = True
        try:
            from sglang.srt.distributed import parallel_state
        finally:
            if stubbed_zmq:
                sys.modules.pop("zmq", None)

        saved_env = os.environ.get("HICACHE_H2D_ALLGATHER")
        saved_world = getattr(parallel_state, "_WORLD", None)
        saved_init = parallel_state.init_model_parallel_group
        saved_warmup = shared_host_kv._warmup_allgather_group
        saved_is_init = torch.distributed.is_initialized
        saved_ws = torch.distributed.get_world_size
        saved_ranks = torch.distributed.get_process_group_ranks
        saved_rank = torch.distributed.get_rank
        saved_backend = torch.distributed.get_backend

        seen = []
        warmed = []
        fake_coord = types.SimpleNamespace(device_group="ag_dev_group")
        try:
            os.environ["HICACHE_H2D_ALLGATHER"] = "1"
            torch.distributed.is_initialized = lambda: True
            torch.distributed.get_world_size = lambda group=None: 16
            torch.distributed.get_process_group_ranks = lambda _g: [0, 2, 4, 6]
            torch.distributed.get_rank = lambda group=None: 2
            torch.distributed.get_backend = lambda _g: "xccl"
            parallel_state._WORLD = types.SimpleNamespace(
                local_rank=2, device_group="world_dev"
            )
            parallel_state.init_model_parallel_group = (
                lambda tiling, local_rank, backend, **kw: (
                    seen.append((tiling, local_rank, backend, kw)) or fake_coord
                )
            )
            shared_host_kv._warmup_allgather_group = (
                lambda dev_group, group_size_n, local_rank=None: warmed.append(
                    (dev_group, group_size_n, local_rank)
                )
            )
            coord, dev_group = shared_host_kv._build_allgather_group("tp_group")
            self.assertIs(coord, fake_coord)
            self.assertEqual(dev_group, "ag_dev_group")
            self.assertEqual(len(seen), 1)
            self.assertEqual(warmed, [("ag_dev_group", 4, 2)])
            tiling, local_rank, backend, kw = seen[0]
            self.assertEqual(
                tiling,
                [[0, 2, 4, 6], [1, 3, 5, 7], [8, 10, 12, 14], [9, 11, 13, 15]],
            )
            self.assertEqual(local_rank, 2)
            self.assertEqual(backend, "xccl")
            self.assertEqual(kw["group_name"], "hicache_l2_ag")
            self.assertFalse(kw["use_message_queue_broadcaster"])
        finally:
            if saved_env is None:
                os.environ.pop("HICACHE_H2D_ALLGATHER", None)
            else:
                os.environ["HICACHE_H2D_ALLGATHER"] = saved_env
            parallel_state._WORLD = saved_world
            parallel_state.init_model_parallel_group = saved_init
            shared_host_kv._warmup_allgather_group = saved_warmup
            torch.distributed.is_initialized = saved_is_init
            torch.distributed.get_world_size = saved_ws
            torch.distributed.get_process_group_ranks = saved_ranks
            torch.distributed.get_rank = saved_rank
            torch.distributed.get_backend = saved_backend


if __name__ == "__main__":
    unittest.main()
