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
"""Concurrency and format isolation for the Mooncake L3 path on Kunlun.

With shared host KV only the sharing-group leader reads L3, and that single
process issues ``batch_get_into`` serially, one batch after another -- roughly
one stream's worth of bandwidth. Both fan-outs here hook the one function every
read path funnels through, ``MooncakeStore._get_batch_zero_copy_impl``, so they
cover ``batch_get_v1``, the generic ``batch_get`` and the v2 pool transfers
alike -- including GLM-5.3's ``DSAIndexerPoolHost`` / ``DRAFT_INDEXER`` and
DeepSeek V4's v2 pools.

1. Multi-rail reads (``SGLANG_HICACHE_MOONCAKE_MULTI_RAIL``). One extra store
   per RDMA NIC, each registering the same host buffer (an RDMA MR is
   protection-domain scoped, so MRs cannot be shared). One shard per rail means
   one NIC per shard, decided by construction: a rail's transfer engine
   discovers exactly one HCA. That matters because a single store picks the HCA
   from the topology entry of the buffer's *location*, and mooncake derives
   that location from the span's first page alone -- an interleaved host KV span
   gets labelled by wherever the faulting thread ran, so the same build pins
   every read to one card on one host and spreads over four on the next. Do not
   enable it against an NVMe-oF target: the per-store worker pools would race
   on the shared qpair.

   When ``ssd_offload_path`` is enabled on 0.5.23, each rail receives its own
   private sibling directory so multiple Mooncake clients in the same process
   never truncate each other's bucket files.

2. Parallel reads on one store (``SGLANG_HICACHE_MOONCAKE_PARALLEL_GET``). The
   fallback when there are no rails, and the only safe option under NVMe-oF.
   Read bandwidth scales with concurrency alone -- no extra stores, MRs or NICs
   -- but card selection is left to the location label above. Under NVMe-oF
   that is moot: the local NIC comes from the kernel's route lookup, and the
   concurrency ceiling is ``MC_NOF_WORKERS`` rather than the shard count.

3. GLM-5.3 mixed-INT8 storage key isolation (``storage_format_tag``). SGLang
   0.5.23's ``storage_model_name()`` appends ``host_pool.storage_format_tag``
   to ``HiCacheStorageConfig.model_name`` (and therefore MooncakeStore's
   ``config_prefix``). Kunlun's packed mixed-INT8 MLA layout (656 B/token:
   int8 nope + fp32 scales + bf16 rope) is incompatible with bf16/fp16
   (1152 B/token), so we tag such ``MLATokenToKVPoolHost`` instances with
   ``"kunlun-mixed-int8"`` to prevent L3 key collisions across runs.

Writes (backup) keep using the primary store serially: they are off the request
critical path, and segmented writes measured no faster.

Optional environment:
  SGLANG_HICACHE_MOONCAKE_MULTI_RAIL=1
  SGLANG_HICACHE_MOONCAKE_MULTI_RAIL_DEVICES=mlx5_2,mlx5_3,mlx5_4,mlx5_5
  SGLANG_HICACHE_MOONCAKE_MULTI_RAIL_MIN_PAGES=8
  SGLANG_HICACHE_MOONCAKE_PARALLEL_GET=16        # read shards; 0/1 = serial
  SGLANG_HICACHE_MOONCAKE_PARALLEL_GET_MIN_KEYS=8

Threading works because Mooncake's ``batch_get_into`` binding releases the GIL
(``py::gil_scoped_release``) around the blocking transfer.
"""

from __future__ import annotations

import functools
import glob
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import torch
from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.utils import get_bool_env_var

from . import shared_host_kv

logger = logging.getLogger(__name__)

ENV_ENABLE = "SGLANG_HICACHE_MOONCAKE_MULTI_RAIL"
ENV_DEVICES = "SGLANG_HICACHE_MOONCAKE_MULTI_RAIL_DEVICES"
ENV_MIN_PAGES = "SGLANG_HICACHE_MOONCAKE_MULTI_RAIL_MIN_PAGES"
ENV_PARALLEL_GET = "SGLANG_HICACHE_MOONCAKE_PARALLEL_GET"
ENV_PARALLEL_GET_MIN_KEYS = "SGLANG_HICACHE_MOONCAKE_PARALLEL_GET_MIN_KEYS"

MIXED_INT8_STORAGE_FORMAT_TAG = "kunlun-mixed-int8"

_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()


def is_enabled() -> bool:
    """Whether multi-rail Mooncake prefetch is enabled via env var."""
    return get_bool_env_var(ENV_ENABLE, "false")


def _min_pages() -> int:
    try:
        return max(1, int(os.environ.get(ENV_MIN_PAGES, "8")))
    except ValueError:
        return 8


def _parallel_get_shards() -> int:
    """Read shards per batch; ``<=1`` keeps the serial upstream path."""
    try:
        return max(0, int(os.environ.get(ENV_PARALLEL_GET, "0")))
    except ValueError:
        logger.warning("Ignoring non-integer %s", ENV_PARALLEL_GET)
        return 0


def _parallel_get_min_keys() -> int:
    try:
        return max(2, int(os.environ.get(ENV_PARALLEL_GET_MIN_KEYS, "8")))
    except ValueError:
        return 8


def _discover_devices() -> list[str]:
    """RDMA devices to use as rails; an explicit env list wins."""
    raw = os.environ.get(ENV_DEVICES, "").strip()
    if raw:
        return [item.strip() for item in raw.split(",") if item.strip()]
    devices = []
    for path in sorted(glob.glob("/sys/class/infiniband/mlx5_*")):
        try:
            with open(os.path.join(path, "device", "numa_node")) as handle:
                if int(handle.read().strip()) < 0:
                    continue
        except (OSError, ValueError):
            continue
        devices.append(os.path.basename(path))
    return devices


def _rail_executor(rails: int) -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            # Sized for whichever fan-out asks for the most threads: the pool is
            # created once and shared, so sizing it from the first caller alone
            # would silently cap the other one.
            _executor = ThreadPoolExecutor(
                max_workers=max(8, rails, _parallel_get_shards()),
                thread_name_prefix="mooncake-rail",
            )
        return _executor


def _shard_slices(count: int, parts: int) -> list[tuple[int, int]]:
    """Contiguous, balanced ``[start, end)`` slices of ``count`` items."""
    base, remainder = divmod(count, parts)
    slices = []
    start = 0
    for index in range(parts):
        size = base + (1 if index < remainder else 0)
        if size == 0:
            continue
        slices.append((start, start + size))
        start += size
    return slices


def _primary_device(owner) -> str:
    """The primary store's device, when it is a plain (non-JSON) name."""
    device = getattr(getattr(owner, "config", None), "device_name", "") or ""
    return device.strip() if not device.strip().startswith("{") else ""


def _rail_ssd_offload_path(base_path: str, storage_config, device: str) -> str:
    """Private SSD offload directory for one extra rail client.

    0.5.23 gives each rank ``rank_<dp>_<tp>_<pp>_<cp>`` because sharing an
    offload directory lets two Mooncake clients collide on bucket filenames
    (opened with ``O_CREAT|O_TRUNC``). Extra rails run as additional clients
    inside the same rank process, so each rail gets its own sibling directory.
    """
    safe_device = device.replace(os.sep, "_")
    if os.altsep:
        safe_device = safe_device.replace(os.altsep, "_")
    if storage_config is not None:
        rank_prefix = (
            f"rank_{getattr(storage_config, 'dp_rank', 0)}"
            f"_{getattr(storage_config, 'tp_rank', 0)}"
            f"_{getattr(storage_config, 'pp_rank', 0)}"
            f"_{getattr(storage_config, 'attn_cp_rank', 0)}"
        )
        return os.path.join(base_path, f"{rank_prefix}_rail_{safe_device}")
    return os.path.join(base_path, f"rail_{safe_device}")


def _create_rail_store(owner, storage_config, device: str):
    """Create one extra ``MooncakeDistributedStore`` bound to ``device``."""
    from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
        DEFAULT_LOCAL_BUFFER_SIZE,
        DEFAULT_TENANT_ID,
    )

    config = owner.config
    store = owner._import_mooncake_store()()
    # Give each rail a distinct client identity; several stores in one process
    # must not register under the same session name.
    client_hostname = f"{config.local_hostname or 'sglang'}-{device}"
    tp = getattr(storage_config, "tp_size", 1) or 1
    pp = getattr(storage_config, "pp_size", 1) or 1
    segment_size = config.global_segment_size // (tp * pp)

    setup_kwargs = {}
    if config.enable_ssd_offload:
        setup_kwargs["enable_ssd_offload"] = True
    if config.ssd_offload_path is not None:
        rail_ssd_path = _rail_ssd_offload_path(
            config.ssd_offload_path, storage_config, device
        )
        os.makedirs(rail_ssd_path, exist_ok=True)
        setup_kwargs["ssd_offload_path"] = rail_ssd_path
    if config.tenant_id != DEFAULT_TENANT_ID:
        setup_kwargs["tenant_id"] = config.tenant_id

    local_buffer_size = getattr(config, "local_buffer_size", DEFAULT_LOCAL_BUFFER_SIZE)

    while True:
        try:
            ret_code = store.setup(
                client_hostname,
                config.metadata_server,
                segment_size,
                local_buffer_size,
                config.protocol,
                device,
                config.master_server_address,
                None,
                **setup_kwargs,
            )
            break
        except TypeError as exc:
            unsupported = [key for key in list(setup_kwargs) if key in str(exc)]
            if not unsupported:
                raise
            if "tenant_id" in unsupported:
                raise RuntimeError(
                    "The installed Mooncake version does not support "
                    "tenant_id in MooncakeDistributedStore.setup(). "
                    "Please upgrade Mooncake to use non-default "
                    "Mooncake tenants with SGLang."
                ) from exc
            for key in unsupported:
                setup_kwargs.pop(key, None)
            logger.warning(
                "Mooncake rail %s: retrying setup without %s", device, unsupported
            )
    if ret_code != 0:
        raise RuntimeError(
            f"Mooncake rail setup failed for {device}: ret_code={ret_code}"
        )
    return store


def _build_rails(owner, storage_config, devices: list[str]):
    """Return ``(stores, devices)``; reuse the primary store when possible."""
    primary_device = _primary_device(owner)
    stores = []
    used = []
    if primary_device in devices:
        stores.append(owner.store)
        used.append(primary_device)
        devices = [device for device in devices if device != primary_device]
    for device in devices:
        stores.append(_create_rail_store(owner, storage_config, device))
        used.append(device)
    return stores, used


def _is_mixed_int8_mla_host_pool(host_pool) -> bool:
    """Whether ``host_pool`` uses Kunlun's packed mixed-INT8 MLA layout.

    Mirrors ``common.py:calculate_mla_kv_cache_dim_kunlun`` and
    ``kunlun_pools.py:KunlunNSATokenToKVPool.mixed_int8_kv``: ``--kv-cache-dtype
    int8`` builds ``MLATokenToKVPoolHost`` with ``dtype == torch.int8``,
    ``dsa_kv_cache_store_fp8 == False``, and ``kv_cache_dim`` strictly wider
    than ``kv_lora_rank + qk_rope_head_dim`` (e.g. 656 vs 576 B/token to carry
    per-tile fp32 scales and bf16 rope bytes).
    """
    if host_pool is None:
        return False
    if getattr(host_pool, "dtype", None) != torch.int8:
        return False
    if getattr(host_pool, "dsa_kv_cache_store_fp8", False):
        return False
    kv_cache_dim = getattr(host_pool, "kv_cache_dim", None)
    kv_lora_rank = getattr(host_pool, "kv_lora_rank", None)
    qk_rope_head_dim = getattr(host_pool, "qk_rope_head_dim", None)
    if kv_cache_dim is None or kv_lora_rank is None or qk_rope_head_dim is None:
        return False
    return int(kv_cache_dim) > int(kv_lora_rank) + int(qk_rope_head_dim)


@plugin_hook(
    "sglang.srt.mem_cache.pool_host.mla.MLATokenToKVPoolHost.__init__",
    type=HookType.AFTER,
)
def tag_mixed_int8_mla_host_pool(result, self, *args, **kwargs):
    """Inject ``storage_format_tag="kunlun-mixed-int8"`` for mixed-INT8 MLA pools.

    In 0.5.23, ``HiCacheController._generate_storage_config`` calls
    ``storage_model_name(model_name, self.storage_host_pool)``, which reads
    ``host_pool.storage_format_tag`` and appends it to ``HiCacheStorageConfig``'s
    ``model_name`` (folded into ``MooncakeStore.config_prefix``). Tagging packed
    mixed-INT8 (656 B/token) prevents L3 key collisions with fp16/bf16
    (1152 B/token) deployments sharing the same Mooncake cluster.
    """
    if _is_mixed_int8_mla_host_pool(self):
        existing = getattr(self, "storage_format_tag", None)
        if existing is None:
            self.storage_format_tag = MIXED_INT8_STORAGE_FORMAT_TAG
        elif MIXED_INT8_STORAGE_FORMAT_TAG not in str(existing):
            self.storage_format_tag = f"{existing}-{MIXED_INT8_STORAGE_FORMAT_TAG}"
        logger.info(
            "MLATokenToKVPoolHost: set storage_format_tag=%r for Kunlun "
            "mixed-INT8 KV (kv_cache_dim=%s, kv_lora_rank=%s, qk_rope_head_dim=%s)",
            self.storage_format_tag,
            getattr(self, "kv_cache_dim", None),
            getattr(self, "kv_lora_rank", None),
            getattr(self, "qk_rope_head_dim", None),
        )
    return result


@plugin_hook(
    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store."
    "MooncakeStore.__init__",
    type=HookType.AFTER,
)
def setup_multi_rail(result, self, *args, **kwargs):
    """Open one Mooncake store per RDMA NIC on the shared-host-KV L3 leader."""
    if not is_enabled():
        return result
    if not (shared_host_kv.active() and shared_host_kv.is_leader()):
        logger.debug(
            "Mooncake multi-rail is enabled but this rank is not the shared-host-KV "
            "L3 leader; keeping a single rail"
        )
        return result
    if getattr(getattr(self, "config", None), "standalone_storage", False):
        logger.warning(
            "Mooncake multi-rail is disabled with standalone_storage; keeping a single rail"
        )
        return result

    devices = _discover_devices()
    if len(devices) < 2:
        logger.warning(
            "Mooncake multi-rail needs at least two RDMA devices, got %s; "
            "keeping a single rail",
            devices,
        )
        return result

    storage_config = kwargs.get("storage_config")
    if storage_config is None and args:
        storage_config = args[0]
    try:
        stores, used = _build_rails(self, storage_config, devices)
    except Exception:
        logger.exception("Failed to create Mooncake multi-rail stores")
        return result

    self._multi_rail_stores = stores
    self._multi_rail_devices = used
    logger.info("Mooncake multi-rail enabled: %d rails on %s", len(stores), used)
    return result


@plugin_hook(
    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store."
    "MooncakeBaseStore.register_buffer",
    type=HookType.AROUND,
)
def register_buffer_on_rails(original_fn, self, tensor):
    """Register every host buffer on all rails (an MR cannot cross PDs)."""
    result = original_fn(self, tensor)
    rails = getattr(self, "_multi_rail_stores", None)
    if not rails:
        return result
    # Same 2 MiB-aligned span the primary store registers; see
    # ``shared_host_kv.registration_tensor``.
    reg_tensor_fn = getattr(shared_host_kv, "registration_tensor", None)
    padded = reg_tensor_fn(tensor) if reg_tensor_fn is not None else None
    source = tensor if padded is None else padded
    size = source.numel() * source.element_size()
    if size == 0:
        return result
    ptr = source.data_ptr()
    registered_spans = None
    if padded is not None:
        registered_spans = getattr(self, "_multi_rail_registered_spans", None)
        if registered_spans is None:
            registered_spans = {}
            self._multi_rail_registered_spans = registered_spans
    alive = []
    # The NoF replica hooks may have wrapped the primary store in a proxy, so
    # compare against both the wrapper and the object it delegates to.
    primary = getattr(self, "store", None)
    primary_raw = getattr(primary, "_store", primary)
    for store in rails:
        if store is primary or store is primary_raw:
            # The primary store was already registered by original_fn.
            alive.append(store)
            continue
        if registered_spans is not None:
            store_spans = registered_spans.setdefault(id(store), set())
            if ptr in store_spans:
                alive.append(store)
                continue
        ret_code = store.register_buffer(ptr, size)
        if ret_code != 0:
            logger.warning(
                "Mooncake rail buffer registration failed rc=%d; dropping this rail",
                ret_code,
            )
            continue
        if registered_spans is not None:
            store_spans.add(ptr)
        alive.append(store)
    self._multi_rail_stores = alive
    return result


def _rail_get_many(store, multi_buffer: bool, key_strs, ptrs, sizes):
    if multi_buffer:
        return store.batch_get_into_multi_buffers(key_strs, ptrs, sizes)
    return store.batch_get_into(key_strs, ptrs, sizes)


def _fan_out(submitters, key_strs, buffer_ptrs, buffer_sizes, slices):
    """Run one contiguous shard per submitter and concatenate in key order."""
    executor = _rail_executor(len(submitters))
    futures = [
        executor.submit(
            submit,
            key_strs[start:end],
            buffer_ptrs[start:end],
            buffer_sizes[start:end],
        )
        for submit, (start, end) in zip(submitters, slices)
    ]
    results = []
    for future in futures:
        results.extend(future.result())
    return results


@plugin_hook(
    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store."
    "MooncakeStore._get_batch_zero_copy_impl",
    type=HookType.AROUND,
)
def parallel_batch_get_into(
    original_fn, self, key_strs, buffer_ptrs, buffer_sizes, *args, **kwargs
):
    """Fan one zero-copy read batch out over rails, or over threads on one store.

    Every read path funnels through here -- ``batch_get_v1``, the generic
    ``batch_get`` and the v2 pool transfers -- so hooking this one function
    covers every model. That covers both GLM-5.3's MLA + DSA indexer v2 pools
    and DeepSeek V4's logical-anchor v2 transfers.

    Rails win when they exist. One shard per rail store means one NIC per
    shard: a rail's transfer engine discovers exactly one HCA, so its topology
    offers exactly one choice and the card is decided by construction. The
    alternative -- one store holding every HCA -- picks per transfer from the
    HCA list of the buffer's location, and that location is derived from the
    span's *first page* alone (``rdma_transport.cpp``
    ``registerLocalMemory``/``getMemoryLocation(only_first_page=true)``). A host
    KV span interleaved across sockets therefore gets labelled by wherever the
    faulting thread happened to run, which pins every read to one node's cards
    on one host and spreads over all of them on the next.

    Without rails the shards go to ``original_fn`` on the primary store, which
    still buys read concurrency but leaves card selection to that label.

    Shards are contiguous slices, so the multi-buffer dispatch and the result
    order stay exactly as upstream defines them. A failing fan-out falls back
    to one serial call for the whole batch: reading the same pages again is
    idempotent.
    """
    rails = getattr(self, "_multi_rail_stores", None)
    if rails and len(key_strs) >= max(_min_pages(), len(rails)):
        slices = _shard_slices(len(key_strs), len(rails))
        if len(slices) > 1:
            multi_buffer = self._uses_multi_buffer(buffer_ptrs)
            submitters = [
                functools.partial(_rail_get_many, store, multi_buffer)
                for store in rails
            ]
            try:
                return _fan_out(submitters, key_strs, buffer_ptrs, buffer_sizes, slices)
            except Exception:
                logger.exception(
                    "Multi-rail zero-copy read failed over %d rails; "
                    "retrying serially",
                    len(slices),
                )
                return original_fn(
                    self, key_strs, buffer_ptrs, buffer_sizes, *args, **kwargs
                )

    shards = _parallel_get_shards()
    if (
        shards <= 1
        or len(key_strs) < _parallel_get_min_keys()
        or len(key_strs) < shards
    ):
        return original_fn(self, key_strs, buffer_ptrs, buffer_sizes, *args, **kwargs)
    slices = _shard_slices(len(key_strs), shards)
    if len(slices) < 2:
        return original_fn(self, key_strs, buffer_ptrs, buffer_sizes, *args, **kwargs)

    serial = (
        functools.partial(original_fn, self)
        if not args and not kwargs
        else lambda ks, ps, ss: original_fn(self, ks, ps, ss, *args, **kwargs)
    )
    try:
        return _fan_out(
            [serial] * len(slices), key_strs, buffer_ptrs, buffer_sizes, slices
        )
    except Exception:
        logger.exception(
            "Parallel zero-copy read failed over %d shards; retrying serially",
            len(slices),
        )
        return original_fn(self, key_strs, buffer_ptrs, buffer_sizes, *args, **kwargs)
