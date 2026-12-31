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
"""NVMe-oF (SPDK) compatibility for HiCache L3 on Kunlun.

Two unrelated traps live in the NoF path, both of which fail quietly:

1. Block alignment. ``submitSpdkNofOperation`` (mooncake-store
   transfer_task.cpp) rejects a request unless the remote offset, the local
   pointer *and* the length are all multiples of the device block size (512 B),
   and it only logs an ERROR per request -- no exception. A host pool whose L3
   page is not a multiple of 512 therefore never writes back, which surfaces
   as a 0% L3 hit rate.

   In practice this hits both:
   * GLM-5.3's ``DSAIndexerPoolHost`` (0.5.23): single-layer page bytes are
     ``page_size * (index_head_dim + 4) == 64 * 132 == 8448 == 16.5 * 512``.
     Any odd layer count -- such as 21 full indexer layers without MTP
     (177,408 B, mod 512 == 256) or a 1-layer SIDECAR ``DRAFT_INDEXER``
     (8,448 B, mod 512 == 256) -- has misaligned page length and every odd
     page pointer misaligned. Padding the host buffer's trailing layer axis
     until ``layer_num * single_layer_page_bytes`` is block-aligned fixes
     pointer and length at once while recording
     ``host_pool._kunlun_logical_layer_num = orig_layer_num`` so L2 transfer
     hooks (``kunlun_hicache_dsa.py`` / ``l2_multi_rank.py``) only copy real
     logical layers and skip the trailing virtual padding layer(s).
   * ``DeepSeekV4PagedHostPool`` (c4 indexer): same 8448 B per-layer page;
     padding ``device_buffers`` with the last real layer aligns the L3 page
     while keeping D2H/H2D round trips idempotent.

2. CPU affinity and SPDK pre-init. A mooncake built with ``-DUSE_NOF=ON`` calls
   ``SpdkWrapper::InitializeEnv`` -> DPDK ``rte_eal_init()`` during store
   setup, which pins the *calling* thread to the DPDK main lcore (CPU 0). The
   caller is the scheduler thread that runs model forward, so every rank on
   the node ends up sharing one core and prefill collapses -- with no error
   anywhere. When no NoF replicas are requested (``SGLANG_MC_NOF_REPLICA_NUM``
   unset or ``<= 0``) we default ``MC_DISABLE_NOF_PREREGISTER=1`` before store
   setup to skip SPDK/DPDK altogether; whenever store setup runs we also save
   and restore the calling thread's CPU affinity.

It also carries the replica placement needed to reach a NoF pool at all:
upstream never sets ``ReplicateConfig.nof_replica_num``, so every object is
written with memory replicas only and a pure-NoF cluster has nothing to
allocate from. ``SGLANG_MC_NOF_REPLICA_NUM`` turns that on without touching
the sglang tree; see ``install_nof_replica_config``.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

ENV_BLOCK_SIZE = "SGLANG_HICACHE_L3_BLOCK_SIZE"
_DEFAULT_BLOCK_SIZE = 512
# Padding layers cost host memory, so refuse strides that would need more than
# this fraction of extra layers and report them instead. For tiny sidecar pools
# (e.g. 1-layer DRAFT_INDEXER needing 1 -> 2, or 3 -> 4), adding one virtual
# layer has negligible absolute host memory cost, so allow up to
# _SMALL_POOL_MAX_PAD_LAYERS extra layers when layer_num <= _SMALL_POOL_LAYER_LIMIT.
_MAX_PAD_RATIO = 0.25
_SMALL_POOL_LAYER_LIMIT = 4
_SMALL_POOL_MAX_PAD_LAYERS = 1

# Replica placement & read buffer controls (NoF + upstream sglang#37390 parity).
ENV_NOF_REPLICA_NUM = "SGLANG_MC_NOF_REPLICA_NUM"
ENV_MEMORY_REPLICA_NUM = "SGLANG_MC_MEMORY_REPLICA_NUM"
ENV_PREFERRED_NOF_SEGMENTS = "SGLANG_MC_PREFERRED_NOF_SEGMENTS"
ENV_LOCAL_BUFFER_SIZE = "MOONCAKE_LOCAL_BUFFER_SIZE"
ENV_CONFIG_PATH = "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH"
ENV_OFFLOAD_BACKEND_DESCRIPTOR = "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR"
_DEFAULT_LOCAL_BUFFER_SIZE = 16 * 1024 * 1024
_DEFAULT_TENANT_ID = "default"
_UNSET = -1

# Read by a mooncake built with -DUSE_NOF=ON to skip bringing up the SPDK/DPDK
# env during store setup; see _apply_nof_preregister_default.
ENV_DISABLE_NOF_PREREGISTER = "MC_DISABLE_NOF_PREREGISTER"

# ``DeepSeekV4PagedHostPool.__init__`` parameters (v0.5.23), in order, excluding ``self``.
_PAGED_POOL_PARAMS = (
    "pool_name",
    "device_buffers",
    "item_bytes",
    "num_host_pages",
    "slot_page_size",
    "layout",
    "device",
    "pin_memory",
    "allocator_type",
    "page_aligned_only",
)


def block_size() -> int:
    """Device block size every L3 transfer must be a multiple of; 0 disables."""
    return _env_int(ENV_BLOCK_SIZE, _DEFAULT_BLOCK_SIZE, minimum=0)


def _env_int(name: str, default: int, minimum: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Ignoring non-integer %s=%r", name, raw)
        return default
    return value if minimum is None else max(value, minimum)


def aligned_layer_num(layer_num: int, per_layer_bytes: int, block: int):
    """Smallest layer count >= ``layer_num`` whose page is ``block``-aligned.

    The page an L3 object covers is ``layer_num * per_layer_bytes``, so the
    rounding unit is ``block / gcd(per_layer_bytes, block)`` -- 2 for an
    indexer's 8448 B per-layer page at 512 B blocks, 1 whenever the per-layer
    bytes already divide the block.

    Returns ``None`` when the padding would cost more than ``_MAX_PAD_RATIO``
    of the pool (except tiny sidecars with ``layer_num <= _SMALL_POOL_LAYER_LIMIT``
    needing at most ``_SMALL_POOL_MAX_PAD_LAYERS`` virtual layers, such as a
    1-layer ``DRAFT_INDEXER`` padded 1 -> 2): an awkward stride (say 132 B,
    which needs 128 layers) is technically paddable but would multiply host
    memory, so the caller should report it rather than silently allocate.
    """
    if block <= 1 or per_layer_bytes <= 0 or layer_num <= 0:
        return layer_num
    unit = block // math.gcd(per_layer_bytes, block)
    padded = -(-layer_num // unit) * unit
    pad = padded - layer_num
    if padded > layer_num * (1 + _MAX_PAD_RATIO) and not (
        layer_num <= _SMALL_POOL_LAYER_LIMIT and pad <= _SMALL_POOL_MAX_PAD_LAYERS
    ):
        return None
    return padded


def _l3_enabled() -> bool:
    """Whether an L3 storage backend is configured for this run."""
    try:
        from sglang.srt.runtime_context import get_memory

        return bool(get_memory().hicache_storage_backend)
    except Exception:
        return False


def _l3_alignment_enabled() -> bool:
    """Whether L3 block alignment padding should apply (L3 backend or NoF active)."""
    return _l3_enabled() or nof_replica_num() > 0


def _target_class_available(module_name: str, class_name: str) -> bool:
    """Check whether ``module_name.class_name`` exists without eager imports.

    When ``sglang`` is installed, locates the target file via the top-level
    package spec (never executing submodule ``__init__.py``) or inspects an
    already-loaded module object so removing an optional class upstream skips
    hook registration cleanly instead of failing at
    ``HookRegistry.apply_hooks()``. When running under a fake hook registry
    without ``sglang`` installed, returns ``True`` so unit tests still observe
    the registration.
    """
    existing = sys.modules.get(module_name)
    if existing is not None:
        return hasattr(existing, class_name)
    top_name, *parts = module_name.split(".")
    top_mod = sys.modules.get(top_name)
    if (
        top_mod is not None
        and getattr(top_mod, "__file__", None) is None
        and not getattr(top_mod, "__path__", None)
    ):
        return True
    try:
        top_spec = importlib.util.find_spec(top_name)
    except (ModuleNotFoundError, ValueError):
        return True
    if top_spec is None or not top_spec.submodule_search_locations:
        return True
    rel_path = Path(*parts)
    for base in top_spec.submodule_search_locations:
        for candidate in (
            Path(base) / rel_path.with_suffix(".py"),
            Path(base) / rel_path / "__init__.py",
        ):
            if candidate.is_file():
                try:
                    source = candidate.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    return True
                return f"class {class_name}" in source
    return False


@plugin_hook(
    "sglang.srt.mem_cache.pool_host.dsa.DSAIndexerPoolHost.init_kv_buffer",
    type=HookType.AROUND,
)
def pad_dsa_indexer_pool_layers(original_fn, self, *args, **kwargs):
    """Pad trailing virtual layers on ``DSAIndexerPoolHost`` for 512 B NoF alignment.

    ``DSAIndexerPoolHost.__init__`` computes ``self.layer_num`` (live target
    layers + packed draft layers), ``self.indexer_page_stride_size`` (e.g.
    ``64 * 132 = 8448`` B), and ``self.indexer_layout_dim`` before calling
    ``self.init_kv_buffer()`` to allocate ``self.index_k_with_scale_buffer``
    and before calling ``self._init_write_back_staging_buffers()``.

    When L3/NoF alignment is active and ``layout == "page_first_direct"``, if
    ``page_bytes = layer_num * single_layer_page_bytes`` is not a multiple of
    ``block_size()``, we expand ``self.layer_num`` (and ``indexer_layout_dim``
    / ``size_per_token``) to the smallest aligned layer count before the buffer
    is allocated once with the padded shape, and record
    ``self._kunlun_logical_layer_num = orig_layer_num``.

    ``layout == "page_first"`` (upstream ``kernel`` backend) is intentionally
    NOT padded here: upstream ``DSAIndexerPoolHost.backup_from_device_all_layer``
    passes ``src_layers=self.index_k_device_ptrs`` (length ``orig_layer_num``)
    together with ``num_layers=self.layer_num``, which would read past the end
    of the device pointer table (and repeating the last device pointer would
    risk overwriting real layer ``orig_layer_num - 1`` on H2D). Instead we emit
    a clear WARNING directing Kunlun L3 NVMe-oF deployments to
    ``--hicache-io-backend direct --hicache-mem-layout page_first_direct``.

    Cross-module contract:
    * ``self.packed_device_index_buffers`` keeps exact length ``orig_layer_num``;
    * ``kunlun_hicache_dsa.py`` and ``l2_multi_rank.py`` read
      ``self._kunlun_logical_layer_num`` and only transfer the real logical
      layers ``0..orig_layer_num-1``, never the trailing virtual layer(s);
    * L3 Mooncake zero-copy I/O (``get_page_buffer_meta``, ``get_data_page``,
      ``get_hybrid_pool_buffer``) sees ``self.layer_num == padded`` so every
      page pointer and length is a multiple of ``block_size()``.
    """
    block = block_size()
    orig_layer_num = getattr(self, "layer_num", 0) or 0
    stride_elems = getattr(self, "indexer_page_stride_size", 0) or 0
    indexer_dtype = getattr(self, "indexer_dtype", torch.uint8)
    itemsize = (
        indexer_dtype.itemsize
        if hasattr(indexer_dtype, "itemsize")
        else torch.empty((), dtype=indexer_dtype).element_size()
    )
    single_layer_page_bytes = stride_elems * itemsize
    page_bytes = orig_layer_num * single_layer_page_bytes

    layout = getattr(self, "layout", None)
    if (
        not getattr(self, "_is_dummy", False)
        and block > 1
        and orig_layer_num > 0
        and single_layer_page_bytes > 0
        and _l3_alignment_enabled()
        and layout in ("page_first", "page_first_direct")
        and page_bytes % block
    ):
        decl = getattr(self, "decl", None)
        pool_name = getattr(decl, "pool_name", None) or type(self).__name__
        if layout != "page_first_direct":
            logger.warning(
                "DSAIndexerPoolHost %s: skipping %d B L3 alignment padding for "
                "layout=%r (layer_num=%d, single_layer_page_bytes=%d, "
                "page_bytes=%d) because upstream kernel/page_first backup "
                "indexes index_k_device_ptrs up to layer_num. On Kunlun with "
                "L3 NVMe-oF, launch with --hicache-io-backend direct "
                "--hicache-mem-layout page_first_direct so trailing virtual "
                "layers are safely excluded by kunlun_hicache_dsa.",
                pool_name,
                block,
                layout,
                orig_layer_num,
                single_layer_page_bytes,
                page_bytes,
            )
            return original_fn(self, *args, **kwargs)
        padded = aligned_layer_num(orig_layer_num, single_layer_page_bytes, block)
        if padded is None:
            logger.warning(
                "DSAIndexerPoolHost %s: aligning its L3 page to %d B would "
                "exceed the layer padding limit (layer_num=%d, "
                "single_layer_page_bytes=%d); left unpadded, so NoF "
                "write-back will reject every page of this pool",
                pool_name,
                block,
                orig_layer_num,
                single_layer_page_bytes,
            )
        elif padded > orig_layer_num:
            pad = padded - orig_layer_num
            self._kunlun_logical_layer_num = orig_layer_num
            self.layer_num = padded
            self.indexer_layout_dim = stride_elems * padded
            storage_info = getattr(decl, "storage_info", None)
            bytes_per_tok_per_layer = getattr(
                storage_info, "bytes_per_token_per_layer", None
            )
            if bytes_per_tok_per_layer is not None:
                self.size_per_token = bytes_per_tok_per_layer * padded
            elif getattr(self, "page_size", 0):
                self.size_per_token = (
                    padded * single_layer_page_bytes
                ) // self.page_size
            num_pages = (
                getattr(self, "indexer_page_num", None)
                or getattr(self, "page_num", 0)
                or 0
            )
            logger.info(
                "DSAIndexerPoolHost %s: padded layers %d -> %d (logical=%d) "
                "so the L3 page is %d B (a multiple of %d); +%.2f GB host memory",
                pool_name,
                orig_layer_num,
                padded,
                orig_layer_num,
                padded * single_layer_page_bytes,
                block,
                pad * single_layer_page_bytes * num_pages / 1e9,
            )
    return original_fn(self, *args, **kwargs)


def pad_dsv4_paged_pool_layers(original_fn, self, *args, **kwargs):
    """Pad the layer count so ``DeepSeekV4PagedHostPool``'s L3 page is aligned.

    ``layer_num`` is derived from ``len(device_buffers)`` and feeds both the
    host buffer shape and the page byte count in ``get_page_buffer_meta``, so
    appending entries here is enough to align the whole L3 path. The padding
    repeats the last real layer's tensor instead of allocating device memory:
    D2H writes those bytes twice and H2D writes them back into the same device
    tensor, so the round trip stays idempotent.

    Only ``page_first``/``page_first_direct`` can be fixed this way. Under
    ``layer_first`` each layer is its own allocation strided by ``item_bytes``,
    which padding cannot change.
    """
    bound = dict(zip(_PAGED_POOL_PARAMS, args))
    bound.update(kwargs)
    block = block_size()
    buffers = bound.get("device_buffers")
    item_bytes = bound.get("item_bytes")
    if (
        block > 1
        and buffers
        and item_bytes
        and _l3_alignment_enabled()
        and bound.get("layout") in ("page_first", "page_first_direct")
        and (len(buffers) * item_bytes) % block
    ):
        padded = aligned_layer_num(len(buffers), item_bytes, block)
        if padded is None:
            logger.warning(
                "Host pool %s: aligning its L3 page to %d B would need more "
                "than %d%% extra layers (item_bytes=%d); left unpadded, so NoF "
                "write-back will reject every page of this pool",
                bound.get("pool_name"),
                block,
                int(_MAX_PAD_RATIO * 100),
                item_bytes,
            )
        else:
            pad = padded - len(buffers)
            bound["device_buffers"] = list(buffers) + [buffers[-1]] * pad
            logger.info(
                "Host pool %s: padded layers %d -> %d so the L3 page is "
                "%d B (a multiple of %d); +%.2f GB host memory",
                bound.get("pool_name"),
                len(buffers),
                padded,
                padded * item_bytes,
                block,
                pad * item_bytes * (bound.get("num_host_pages") or 0) / 1e9,
            )
    return original_fn(self, **bound)


if _target_class_available(
    "sglang.srt.mem_cache.memory_pool_host", "DeepSeekV4PagedHostPool"
):
    pad_dsv4_paged_pool_layers = plugin_hook(
        "sglang.srt.mem_cache.memory_pool_host.DeepSeekV4PagedHostPool.__init__",
        type=HookType.AROUND,
    )(pad_dsv4_paged_pool_layers)
else:
    logger.debug(
        "DeepSeekV4PagedHostPool not present in sglang.srt.mem_cache.memory_pool_host; "
        "skipping pad_dsv4_paged_pool_layers hook registration"
    )


def _audit_pool(pool, name) -> None:
    """Warn when a registered host pool's L3 pages are not block-aligned.

    Asks the pool for the very metadata the backend will use, so this covers
    every pool type without duplicating their geometry. A misaligned pool only
    produces per-request ERROR logs deep in mooncake, so surfacing it once at
    registration is the difference between a visible problem and an
    unexplained 0% hit rate.
    """
    block = block_size()
    page_size = getattr(pool, "page_size", 0) or 0
    if block <= 1 or page_size <= 0:
        return
    try:
        meta = pool.get_page_buffer_meta(torch.arange(page_size, dtype=torch.int64))
    except Exception:
        logger.debug("Skipped L3 alignment audit for %s", name, exc_info=True)
        return
    if not meta or meta[0] is None:
        return
    ptrs, sizes = meta
    bad_sizes = sorted({int(size) for size in sizes if int(size) % block})
    misaligned_ptrs = sum(1 for ptr in ptrs if int(ptr) % block)
    if bad_sizes or misaligned_ptrs:
        logger.warning(
            "Host pool %s is not %d B-aligned for L3 (page sizes %s, %d/%d "
            "page pointers misaligned); the NoF backend rejects such requests "
            "with only a per-request ERROR log, so L3 will never hit for it",
            name,
            block,
            bad_sizes or "ok",
            misaligned_ptrs,
            len(ptrs),
        )


@plugin_hook(
    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store."
    "MooncakeStore.register_mem_pool_host",
    type=HookType.AFTER,
)
def audit_anchor_pool_alignment(result, self, mem_pool_host, *args, **kwargs):
    """Audit the KV anchor pool once it is registered with mooncake."""
    _audit_pool(mem_pool_host, type(mem_pool_host).__name__)
    return result


@plugin_hook(
    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store."
    "MooncakeStore.register_mem_host_pool_v2",
    type=HookType.AFTER,
)
def audit_hybrid_pool_alignment(
    result, self, host_pool, host_pool_name, *args, **kwargs
):
    """Audit each hybrid (GLM-5.3 DSA / sidecar / DSV4) pool once registered."""
    _audit_pool(host_pool, str(host_pool_name))
    return result


@plugin_hook(
    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store."
    "MooncakeStore.__init__",
    type=HookType.AROUND,
)
def keep_cpu_affinity_across_store_setup(original_fn, self, *args, **kwargs):
    """Restore the thread's CPU affinity after the mooncake store is built.

    With ``-DUSE_NOF=ON`` the store setup reaches DPDK's ``rte_eal_init()``,
    which pins the calling thread to the DPDK main lcore. The caller is the
    scheduler thread that runs model forward, so without this every rank on
    the node ends up on one core and prefill throughput collapses, with
    nothing in the logs to explain it.
    """
    _apply_nof_preregister_default()
    getaffinity = getattr(os, "sched_getaffinity", None)
    setaffinity = getattr(os, "sched_setaffinity", None)
    saved = getaffinity(0) if getaffinity and setaffinity else None
    try:
        return original_fn(self, *args, **kwargs)
    finally:
        if saved is not None:
            current = getaffinity(0)
            if current != saved:
                setaffinity(0, saved)
                logger.warning(
                    "Mooncake store setup narrowed this thread to %d cpu(s) %s; "
                    "restored the original %d cpu(s)",
                    len(current),
                    sorted(current),
                    len(saved),
                )


# ---------------------------------------------------------------------------
# Replica placement & client read buffer controls (NoF + sglang#37390 parity)
# ---------------------------------------------------------------------------


def _parse_gb_or_int_bytes(value) -> int:
    """Parse an integer byte count or an integer GB string such as ``'1gb'``."""
    if isinstance(value, str):
        s = value.strip().lower()
        if s.endswith("gb"):
            return int(s[:-2].strip()) * (1 << 30)
        return int(s)
    return int(value)


def _parse_local_buffer_size(value) -> int:
    """Validate and parse Mooncake ``local_buffer_size`` (bytes or GB string)."""
    message = (
        "Mooncake local_buffer_size must be a non-negative integer in bytes "
        "or a GB string"
    )
    if isinstance(value, bool):
        raise ValueError(message)
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(message)
        size = int(value)
    elif isinstance(value, (int, str)):
        try:
            size = _parse_gb_or_int_bytes(value)
        except ValueError as exc:
            raise ValueError(message) from exc
    else:
        raise ValueError(message)
    if size < 0:
        raise ValueError(message)
    return size


def _parse_replica_count(name: str, value) -> int:
    """Validate a strict integer replica count (rejects bool and non-int)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Mooncake {name} must be an integer")
    return value


def _env_memory_replica_override() -> int | None:
    """Parse ``SGLANG_MC_MEMORY_REPLICA_NUM`` preserving legacy NoF semantics.

    Historically this env var was only consulted when ``nof_replica_num() > 0``,
    negative values (e.g. ``-1``) meant "do not override", and non-integers
    logged a warning and fell back to unset.
    """
    raw = os.environ.get(ENV_MEMORY_REPLICA_NUM)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning("Ignoring non-integer %s=%r", ENV_MEMORY_REPLICA_NUM, raw)
        return None
    if value < 0:
        return None
    return value


def _load_local_buffer_size_from_file() -> tuple[bool, int | None]:
    """Read ``local_buffer_size`` from the Mooncake JSON config file if set."""
    file_path = os.environ.get(ENV_CONFIG_PATH)
    if not file_path:
        return False, None
    try:
        with open(file_path, encoding="utf-8") as fin:
            data = json.load(fin)
    except Exception as exc:
        logger.warning(
            "Failed to read local_buffer_size from %s=%r: %s",
            ENV_CONFIG_PATH,
            file_path,
            exc,
        )
        return False, None
    if isinstance(data, dict) and "local_buffer_size" in data:
        return True, _parse_local_buffer_size(data["local_buffer_size"])
    return False, None


def _resolve_local_buffer_size(extra_config: dict | None, config) -> int:
    """Resolve per-rank ``local_buffer_size`` with PR #37390 precedence.

    Mirrors ``MooncakeBaseStore._load_config``'s three configuration sources
    (``extra_config`` endpoints -> config file -> env vars), while always
    honoring an explicit ``extra_config["local_buffer_size"]`` override.
    """
    if extra_config and "local_buffer_size" in extra_config:
        return _parse_local_buffer_size(extra_config["local_buffer_size"])

    if hasattr(config, "local_buffer_size"):
        return _parse_local_buffer_size(getattr(config, "local_buffer_size"))

    used_extra_endpoints = bool(
        extra_config
        and (
            extra_config.get("master_server_address") is not None
            or extra_config.get("client_server_address") is not None
        )
    )
    if used_extra_endpoints:
        return _DEFAULT_LOCAL_BUFFER_SIZE

    if os.environ.get(ENV_CONFIG_PATH):
        found, file_val = _load_local_buffer_size_from_file()
        if found and file_val is not None:
            return file_val
        return _DEFAULT_LOCAL_BUFFER_SIZE

    env_raw = os.environ.get(ENV_LOCAL_BUFFER_SIZE)
    if env_raw is not None and env_raw.strip():
        return _parse_local_buffer_size(env_raw)

    return _DEFAULT_LOCAL_BUFFER_SIZE


@dataclass(frozen=True)
class _ReplicaPolicy:
    """Validated per-store replica placement policy."""

    memory_replica: int = 1
    dfs_replica: int = 0
    nof_replica: int = 0
    preferred_nof_segments: tuple[str, ...] = ()
    explicit_memory: bool = False

    @property
    def is_custom(self) -> bool:
        """Return whether any non-default memory, DFS, or NoF replica count is requested."""
        return self.memory_replica != 1 or self.dfs_replica != 0 or self.nof_replica > 0


def _validate_policy_capabilities(owner, policy: _ReplicaPolicy) -> None:
    """Verify the installed Mooncake ReplicateConfig supports the requested policy."""
    if not policy.is_custom:
        return
    config_cls = getattr(owner, "_replicate_config_cls", None)
    if config_cls is None:
        raise RuntimeError(
            "Custom Mooncake replica placement requested, but "
            "mooncake.store.ReplicateConfig is unavailable; upgrade mooncake "
            "to configure replica placement"
        )
    try:
        probe = config_cls()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to instantiate mooncake.store.ReplicateConfig: {exc}"
        ) from exc

    if policy.nof_replica > 0 and not hasattr(probe, "nof_replica_num"):
        raise RuntimeError(
            f"{ENV_NOF_REPLICA_NUM} requires a mooncake built with -DUSE_NOF=ON "
            "whose ReplicateConfig exposes nof_replica_num"
        )
    unsupported: list[str] = []
    if policy.memory_replica != 1 and not hasattr(probe, "replica_num"):
        unsupported.append("replica_num")
    if policy.dfs_replica != 0 and not hasattr(probe, "dfs_replica_num"):
        unsupported.append("dfs_replica_num")
    if unsupported:
        raise RuntimeError(
            "The installed Mooncake package does not support "
            f"ReplicateConfig.{', ReplicateConfig.'.join(unsupported)}. "
            "Please upgrade Mooncake to configure HiCache replicas."
        )


def _resolve_replica_policy(owner, config, extra_config: dict | None) -> _ReplicaPolicy:
    """Resolve and validate memory / DFS / NoF replica placement."""
    extra = extra_config if isinstance(extra_config, dict) else {}
    has_extra_mem = "replica_num" in extra
    extra_mem = (
        _parse_replica_count("replica_num", extra["replica_num"])
        if has_extra_mem
        else None
    )
    dfs = _parse_replica_count("dfs_replica_num", extra.get("dfs_replica_num", 0))
    nof = nof_replica_num()
    # Preserve legacy semantics: SGLANG_MC_MEMORY_REPLICA_NUM only applies when
    # NoF is enabled; non-NoF deployments control memory replicas via extra_config.
    env_mem = _env_memory_replica_override() if nof > 0 else None

    if extra_mem is not None and extra_mem < 0:
        raise ValueError("Mooncake replica_num must be non-negative")
    if dfs not in (0, 1):
        raise ValueError("Mooncake dfs_replica_num must be 0 or 1")
    if extra_mem is not None and env_mem is not None and extra_mem != env_mem:
        raise ValueError(
            f"Conflicting memory replica_num: extra_config.replica_num={extra_mem} "
            f"vs {ENV_MEMORY_REPLICA_NUM}={env_mem}"
        )

    explicit_mem = extra_mem is not None or env_mem is not None
    memory = (
        extra_mem if extra_mem is not None else (env_mem if env_mem is not None else 1)
    )

    if memory + dfs + nof == 0:
        raise ValueError("Mooncake requires at least one memory, NoF, or DFS replica")

    tenant_id = getattr(config, "tenant_id", _DEFAULT_TENANT_ID)
    standalone = bool(getattr(config, "standalone_storage", False))
    local_buf = getattr(config, "local_buffer_size", _DEFAULT_LOCAL_BUFFER_SIZE)
    enable_ssd = bool(getattr(config, "enable_ssd_offload", False))
    ssd_path = getattr(config, "ssd_offload_path", None)

    if dfs > 0:
        if tenant_id != _DEFAULT_TENANT_ID:
            raise ValueError(
                "Mooncake DFS replicas currently require tenant_id='default'"
            )
        if not standalone:
            if local_buf <= 0:
                raise ValueError(
                    "Mooncake DFS replicas in embedded mode require a "
                    "positive local_buffer_size"
                )
            if not enable_ssd:
                raise ValueError(
                    "Mooncake DFS replicas in embedded mode require "
                    "enable_ssd_offload=true"
                )
            if (
                os.getenv(ENV_OFFLOAD_BACKEND_DESCRIPTOR)
                != "distributed_storage_backend"
            ):
                raise ValueError(
                    "Mooncake DFS replicas in embedded mode require "
                    f"{ENV_OFFLOAD_BACKEND_DESCRIPTOR}=distributed_storage_backend"
                )
            if not isinstance(ssd_path, str) or not os.path.isabs(ssd_path):
                raise ValueError(
                    "Mooncake DFS replicas in embedded mode require an "
                    "absolute ssd_offload_path"
                )

    segments = tuple(_preferred_nof_segments()) if nof > 0 else ()
    policy = _ReplicaPolicy(
        memory_replica=memory,
        dfs_replica=dfs,
        nof_replica=nof,
        preferred_nof_segments=segments,
        explicit_memory=explicit_mem,
    )
    _validate_policy_capabilities(owner, policy)

    # Clear diagnostics when G3.5 mode is active.
    if os.environ.get("MC_G35_ONLY") == "1" and policy.is_custom:
        logger.warning(
            "MC_G35_ONLY=1 routes writes directly to G3.5 KVClient; "
            "replica_num=%d, dfs_replica_num=%d, nof_replica_num=%d will not "
            "control G3.5 SSD replicas",
            memory,
            dfs,
            nof,
        )
    if (
        os.environ.get("MC_G35_ENABLE") == "1" or os.environ.get("MC_G35_ONLY") == "1"
    ) and local_buf == 0:
        logger.warning(
            "G3.5 enabled with local_buffer_size=0: G3.5 get_buffer "
            "allocates value_size from client buffer and may fail on non-zero-copy reads"
        )

    if policy.is_custom:
        logger.info(
            "Mooncake replica placement: replica_num=%d, dfs_replica_num=%d, "
            "nof_replica_num=%d, preferred_nof_segments=%s",
            policy.memory_replica,
            policy.dfs_replica,
            policy.nof_replica,
            list(policy.preferred_nof_segments),
        )
    return policy


def nof_replica_num() -> int:
    """NoF SSD replicas per object; 0 keeps upstream memory-only behaviour."""
    return _env_int(ENV_NOF_REPLICA_NUM, 0, minimum=0)


def _apply_nof_preregister_default() -> None:
    """Default ``MC_DISABLE_NOF_PREREGISTER`` from the NoF replica setting.

    A mooncake built with ``-DUSE_NOF=ON`` brings up the SPDK/DPDK env during
    store setup (``SpdkWrapper::InitializeEnv`` plus the client buffer alloc),
    which pins the scheduler thread to CPU 0 and costs real startup time.
    ``MC_DISABLE_NOF_PREREGISTER`` skips that, but only a process that will not
    use NoF SSD replicas may set it, or its buffers stop being DMA-addressable.

    Resolution order, matching mooncake's getenv semantics (any non-empty value
    whose first character is not ``0`` means disabled):

    * If ``MC_DISABLE_NOF_PREREGISTER`` is already present, respect it verbatim:
      an explicit operator override wins and we change nothing.
    * Otherwise fall back to NoF usage. ``SGLANG_MC_NOF_REPLICA_NUM`` is often
      left unset, which ``nof_replica_num`` reads as 0 -- no NoF pool (G2.5 /
      non-G3.5) -- so set it to ``"1"`` to keep this process free of SPDK. With
      NoF replicas requested we leave it unset so SPDK comes up as before.

    Must run before ``MooncakeStore.__init__`` calls ``store.setup()``: mooncake
    caches the value on first read, which happens inside setup.
    """
    existing = os.environ.get(ENV_DISABLE_NOF_PREREGISTER)
    if existing is not None:
        logger.info(
            "%s=%r set explicitly; leaving the SPDK pre-init decision to it",
            ENV_DISABLE_NOF_PREREGISTER,
            existing,
        )
        return
    if nof_replica_num() > 0:
        return
    os.environ[ENV_DISABLE_NOF_PREREGISTER] = "1"
    logger.info(
        "%s unset and %s<=0 (no NoF pool); set %s=1 to skip SPDK pre-init",
        ENV_DISABLE_NOF_PREREGISTER,
        ENV_NOF_REPLICA_NUM,
        ENV_DISABLE_NOF_PREREGISTER,
    )


def _preferred_nof_segments() -> list[str]:
    raw = os.environ.get(ENV_PREFERRED_NOF_SEGMENTS, "")
    return [item.strip() for item in raw.split(",") if item.strip()]


def _build_policy_from_env(store) -> _ReplicaPolicy | None:
    """Fallback env-only policy builder for direct callers that bypass ``_load_config``."""
    nof = nof_replica_num()
    if nof <= 0:
        return None
    env_mem = _env_memory_replica_override()
    memory = env_mem if env_mem is not None else 1
    policy = _ReplicaPolicy(
        memory_replica=memory,
        dfs_replica=0,
        nof_replica=nof,
        preferred_nof_segments=tuple(_preferred_nof_segments()),
        explicit_memory=env_mem is not None,
    )
    _validate_policy_capabilities(store, policy)
    return policy


def _build_replicate_config(store):
    """Build a standalone ``ReplicateConfig`` from env vars (legacy helper)."""
    policy = _build_policy_from_env(store)
    if policy is None:
        return None
    return _instantiate_replicate_config(store._replicate_config_cls, policy)


_REPLICATE_CONFIG_COPY_ATTRS = (
    "group_ids",
    "session_ids",
    "data_type",
    "preferred_segment",
    "preferred_segments",
    "with_soft_pin",
    "with_hard_pin",
    "prefer_alloc_in_same_node",
    "replica_num",
    "dfs_replica_num",
    "nof_replica_num",
    "preferred_nof_segments",
)


def _instantiate_replicate_config(
    config_cls, policy: _ReplicaPolicy, caller_config=None
):
    """Create a fresh request-scoped ``ReplicateConfig`` merging caller fields and policy."""
    cfg = config_cls()
    if caller_config is not None:
        for attr in _REPLICATE_CONFIG_COPY_ATTRS:
            if hasattr(caller_config, attr) and (
                hasattr(cfg, attr) or type(caller_config) is type(cfg)
            ):
                val = getattr(caller_config, attr)
                if isinstance(val, list):
                    val = list(val)
                setattr(cfg, attr, val)

    # Apply policy without overwriting caller's explicit replica_num with default 1.
    if policy.memory_replica != 1 or policy.explicit_memory:
        cfg.replica_num = policy.memory_replica
    if policy.dfs_replica != 0:
        cfg.dfs_replica_num = policy.dfs_replica
    if policy.nof_replica > 0:
        cfg.nof_replica_num = policy.nof_replica
        if policy.preferred_nof_segments and hasattr(cfg, "preferred_nof_segments"):
            cfg.preferred_nof_segments = list(policy.preferred_nof_segments)
        # The master rejects NoF replicas combined with same-node preference
        # (master_service.cpp: nof_not_supported_with_prefer_same_node).
        if hasattr(cfg, "prefer_alloc_in_same_node"):
            cfg.prefer_alloc_in_same_node = False
    return cfg


class _StoreWithReplicaConfig:
    """Delegating proxy that controls ``local_buffer_size`` and request-scoped ``ReplicateConfig``.

    Wrapping the store with a single proxy level keeps ``mooncake_multi_rail``'s
    one-level ``_store`` unwrap intact while covering ``setup`` / ``setup_dummy``,
    ``warmup``, ``_put_batch_zero_copy_impl`` (all branches), and v2 pool puts.
    Everything else -- ``batch_get_into``, ``register_buffer``, ``batch_is_exist``
    -- is forwarded untouched.
    """

    __slots__ = ("_store", "_config", "_policy", "_config_cls", "_local_buffer_size")

    def __init__(
        self,
        store,
        config=None,
        *,
        policy: _ReplicaPolicy | None = None,
        config_cls=None,
        local_buffer_size: int | None = None,
    ):
        self._store = store
        self._config = config
        self._policy = policy
        self._config_cls = config_cls
        self._local_buffer_size = local_buffer_size

    def __getattr__(self, name):
        # Only reached for names that are not slots or methods of this class.
        return getattr(self._store, name)

    def setup(self, *args, **kwargs):
        """Override ``local_buffer_size`` (arg 3 / kwarg) when customized."""
        if self._local_buffer_size is not None:
            if "local_buffer_size" in kwargs:
                kwargs = dict(kwargs, local_buffer_size=self._local_buffer_size)
            elif len(args) >= 4:
                args = (*args[:3], self._local_buffer_size, *args[4:])
        return self._store.setup(*args, **kwargs)

    def setup_dummy(self, *args, **kwargs):
        """Override ``local_buffer_size`` (arg 1 / kwarg) when customized."""
        if self._local_buffer_size is not None:
            if "local_buffer_size" in kwargs:
                kwargs = dict(kwargs, local_buffer_size=self._local_buffer_size)
            elif len(args) >= 2:
                args = (args[0], self._local_buffer_size, *args[2:])
        return self._store.setup_dummy(*args, **kwargs)

    def _merge(self, caller_config):
        """Return request-scoped ``ReplicateConfig``, never mutating ``caller_config``."""
        if self._policy is not None and self._policy.is_custom:
            return _instantiate_replicate_config(
                self._config_cls, self._policy, caller_config
            )
        if self._config is not None:
            # Legacy path for direct _StoreWithReplicaConfig(store, config) callers.
            # Return a fresh request-scoped copy so caller_config is never mutated.
            own = self._config
            cfg_cls = type(caller_config) if caller_config is not None else type(own)
            merged = cfg_cls()
            source = caller_config if caller_config is not None else own
            for attr in _REPLICATE_CONFIG_COPY_ATTRS:
                if hasattr(source, attr) and (
                    hasattr(merged, attr) or type(source) is type(merged)
                ):
                    val = getattr(source, attr)
                    if isinstance(val, list):
                        val = list(val)
                    setattr(merged, attr, val)
            for field in (
                "nof_replica_num",
                "replica_num",
                "dfs_replica_num",
                "preferred_nof_segments",
                "prefer_alloc_in_same_node",
            ):
                if hasattr(own, field) and (
                    hasattr(merged, field) or type(own) is type(merged)
                ):
                    val = getattr(own, field)
                    if isinstance(val, list):
                        val = list(val)
                    setattr(merged, field, val)
            return merged
        return caller_config

    def put(self, key, value, config=None):
        """Put a value with request-scoped replica placement."""
        merged = self._merge(config)
        if merged is None:
            return self._store.put(key, value)
        return self._store.put(key, value, merged)

    def batch_put_from(self, keys, buffer_ptrs, buffer_sizes, config=None):
        """Batch-put buffers with request-scoped replica placement."""
        merged = self._merge(config)
        if merged is None:
            return self._store.batch_put_from(keys, buffer_ptrs, buffer_sizes)
        return self._store.batch_put_from(keys, buffer_ptrs, buffer_sizes, merged)

    def batch_put_from_multi_buffers(
        self, keys, buffer_ptrs, buffer_sizes, config=None
    ):
        """Batch-put multi-buffer values with request-scoped replica placement."""
        merged = self._merge(config)
        if merged is None:
            return self._store.batch_put_from_multi_buffers(
                keys, buffer_ptrs, buffer_sizes
            )
        return self._store.batch_put_from_multi_buffers(
            keys, buffer_ptrs, buffer_sizes, merged
        )


def _install_replica_proxy(
    store_wrapper,
    *,
    policy: _ReplicaPolicy | None = None,
    local_buffer_size: int | None = None,
) -> None:
    """Install or update the control proxy on ``store_wrapper.store``; idempotent."""
    store = getattr(store_wrapper, "store", None)
    if store is None:
        return
    if policy is None:
        policy = getattr(store_wrapper, "_kunlun_replica_policy", None)
    if policy is None:
        policy = _build_policy_from_env(store_wrapper)
    if local_buffer_size is None:
        local_buffer_size = getattr(store_wrapper, "_kunlun_local_buffer_size", None)

    need_buffer = (
        local_buffer_size is not None
        and local_buffer_size != _DEFAULT_LOCAL_BUFFER_SIZE
    )
    need_policy = policy is not None and policy.is_custom
    if not need_buffer and not need_policy:
        return

    if isinstance(store, _StoreWithReplicaConfig):
        # Update in place without nesting a second proxy layer.
        if need_policy:
            store._policy = policy
            store._config_cls = getattr(store_wrapper, "_replicate_config_cls", None)
        if need_buffer:
            store._local_buffer_size = local_buffer_size
        return

    store_wrapper.store = _StoreWithReplicaConfig(
        store,
        policy=policy if need_policy else None,
        config_cls=getattr(store_wrapper, "_replicate_config_cls", None),
        local_buffer_size=local_buffer_size if need_buffer else None,
    )


@plugin_hook(
    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store."
    "MooncakeStore._load_config",
    type=HookType.AFTER,
)
def configure_mooncake_placement_and_buffer(
    config, self, storage_config=None, *args, **kwargs
):
    """Port PR #37390 controls onto 0.5.23 right after ``_load_config`` returns.

    Registered on ``MooncakeStore._load_config`` (not ``MooncakeBaseStore``) so
    sibling subclasses such as ``MooncakeEmbeddingStore`` are untouched.
    Runs inside ``MooncakeStore.__init__`` after ``self.store`` and
    ``self._replicate_config_cls`` are set, and before ``check_server()``,
    ``store.setup()`` / ``setup_dummy()``, and ``warmup()`` run.
    """
    extra_config = (
        getattr(storage_config, "extra_config", None)
        if storage_config is not None
        else None
    )
    local_buf = _resolve_local_buffer_size(extra_config, config)
    setattr(config, "local_buffer_size", local_buf)
    self._kunlun_local_buffer_size = local_buf

    policy = _resolve_replica_policy(self, config, extra_config)
    self.replica_num = policy.memory_replica
    self.dfs_replica_num = policy.dfs_replica
    self._use_custom_replica_config = policy.is_custom
    self._kunlun_replica_policy = policy

    _install_replica_proxy(self, policy=policy, local_buffer_size=local_buf)
    return config


@plugin_hook(
    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store."
    "MooncakeStore.warmup",
    type=HookType.AROUND,
)
def control_warmup_for_buffer_and_replica(original_fn, self, *args, **kwargs):
    """Skip warmup when ``local_buffer_size=0`` and enrich custom-replica errors."""
    local_buf = getattr(self, "_kunlun_local_buffer_size", None)
    if local_buf is None:
        local_buf = getattr(
            getattr(self, "config", None),
            "local_buffer_size",
            _DEFAULT_LOCAL_BUFFER_SIZE,
        )
    if local_buf == 0:
        logger.info("Skipping Mooncake store warmup because local_buffer_size=0.")
        return None
    try:
        return original_fn(self, *args, **kwargs)
    except RuntimeError as exc:
        if getattr(self, "_use_custom_replica_config", False):
            policy = getattr(self, "_kunlun_replica_policy", None)
            nof = policy.nof_replica if policy is not None else nof_replica_num()
            raise RuntimeError(
                f"{exc} (replica_num={getattr(self, 'replica_num', 1)}, "
                f"dfs_replica_num={getattr(self, 'dfs_replica_num', 0)}, "
                f"nof_replica_num={nof}; required memory/NoF/DFS storage might not be ready)"
            ) from exc
        raise


@plugin_hook(
    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store."
    "MooncakeStore.warmup",
    type=HookType.BEFORE,
)
def install_nof_replica_config_before_warmup(self, *args, **kwargs):
    """Install the proxy before the first put, which happens inside ``__init__``."""
    _install_replica_proxy(self)
    return None


@plugin_hook(
    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store."
    "MooncakeStore.__init__",
    type=HookType.AFTER,
)
def install_nof_replica_config(result, self, *args, **kwargs):
    """Backstop for stores whose warmup was skipped (e.g. ``local_buffer_size=0``)."""
    _install_replica_proxy(self)
    return result
