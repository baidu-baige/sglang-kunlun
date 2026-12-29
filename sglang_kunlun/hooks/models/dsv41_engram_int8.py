"""W8A8-INT8 engram embedding table for DeepSeek-V4.1 on Kunlun/XPU."""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

import torch
from torch import nn

from sglang.srt.arg_groups.engram_config import (
    EngramConfig,
    EngramPlacement,
    EngramReplication,
    cols_per_rank,
)
from sglang.srt.distributed.parallel_state import get_tp_group
from sglang.srt.layers import engram as engram_mod
from sglang.srt.layers.engram import Engram, EngramEmbedding
from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.runtime_context import get_exec, get_model, get_parallel

from . import dsv41_engram_cp_rs as _engram_cp_rs


logger = logging.getLogger(__name__)
_INT8_CACHE: Optional[bool] = None
_PIN: dict = {"rows": None, "scales": None}
_GATHER_POOL = None
_ENGRAM_DEBUG = os.environ.get("SGLANG_KUNLUN_DEBUG_ENGRAM", "0") == "1"
_ENGRAM_DEBUG_ANNOUNCED = False


def _env_int(name: str, default: int) -> int:
    """Read an integer tuning option, using the default for malformed values."""
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _packed_enabled() -> bool:
    """Interleave each row as ``[dim int8 payload | one bf16 scale]``.

    Same total bytes as the two-region layout, but one random-access stream per
    looked-up row: the stage gather drops from two ``index_select`` calls to one
    and measures ~1.4x faster on the host side.  On by default; set
    ``SGLANG_KUNLUN_ENGRAM_PACKED=0`` to keep the two-region layout.
    """
    return os.environ.get("SGLANG_KUNLUN_ENGRAM_PACKED", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )


def _packed_views(raw: torch.Tensor, n: int, dim: int):
    """Carve interleaved rows out of one contiguous uint8 table region.

    Row ``r`` occupies ``raw[r * (dim + 2) : (r + 1) * (dim + 2)]``: ``dim``
    int8 payload bytes followed by the row's bf16 scale.  The weight and scale
    views alias the same storage, so callers keep writing both in place.
    """
    stride = dim + 2
    if dim % 2 or raw.numel() < n * stride:
        raise ValueError(
            f"packed engram table needs an even dim and {n * stride} bytes, "
            f"got dim={dim} bytes={raw.numel()}"
        )
    rows = raw.view(torch.int8).view(n, stride)
    scales = torch.as_strided(
        raw.view(torch.bfloat16),
        (n, 1),
        (stride // 2, 1),
        dim // 2,
    )
    return rows[:, :dim], scales, rows, stride


def _gather_pool(threads: int):
    """Return process-wide thread pool for chunked host gather."""
    global _GATHER_POOL
    if _GATHER_POOL is None or _GATHER_POOL._max_workers != threads:
        from concurrent.futures import ThreadPoolExecutor

        _GATHER_POOL = ThreadPoolExecutor(
            max_workers=threads, thread_name_prefix="engram-gather"
        )
    return _GATHER_POOL


def _pinned_staging(n: int, dim: int):
    """Return [n, dim] int8 + [n, 1] bf16 pinned buffers, grown on demand."""
    rows, scales = _PIN["rows"], _PIN["scales"]
    if rows is None or rows.shape[0] < n or rows.shape[1] != dim:
        rows = torch.empty(n, dim, dtype=torch.int8).pin_memory()
        scales = torch.empty(n, 1, dtype=torch.bfloat16).pin_memory()
        _PIN["rows"], _PIN["scales"] = rows, scales
    return rows[:n], scales[:n]


def _stage_lookup(embed, indices: torch.Tensor):
    """Serve lookup from pre-staged HBM buffer, or return None."""
    try:
        from sglang_kunlun.hooks.models.dsv41_engram_stage import get_stager
    except Exception:
        return None
    stager = get_stager()
    if stager is None:
        return None
    return stager.lookup(embed, indices)


def _prefetch_key(indices: torch.Tensor) -> tuple:
    """Identity of the id slice a lookup will consume.

    The model prefetches `hash_ids[:, idx]` and the layer forwards the same view,
    so the storage offset, shape and version all match; anything else (a fresh
    batch, a rewritten hash buffer) misses and the lookup reads back as usual.
    """
    return (
        indices.data_ptr(),
        tuple(indices.shape),
        tuple(indices.stride()),
        indices._version,
    )


def engram_prefetch_ids(embed, indices: torch.Tensor, forward_batch=None) -> None:
    """Read this layer's owned ids back while the device queue is still short.

    `_owned_only_gather` needs the owned ids on the host before it can touch the
    host table: `nonzero` makes the device report a data-dependent length, which
    drains every kernel queued behind it. Called from the model right after
    hashing (before layer 0), that drain costs almost nothing; called from the
    layer itself it waits for everything up to layer 1 / layer 14. The host
    gather and the lookup stay where they are.

    Pure opt-in path: it stores its result and never fails the forward -- any
    refusal leaves `_owned_only_gather` on its normal route.

    Scope: only the direct lookup consumes this. Under prefill CP the owned ids
    are computed from `cp_lookup`'s *all-gathered* ids, which do not exist until
    that collective runs, so the key never matches and the read stays in the
    layer; moving it there needs the collective itself pipelined ahead.
    """
    embed._id_prefetch = None
    if not getattr(embed, "_int8", False) or embed.host_table is None:
        return
    if embed.rows == 0 or indices.numel() == 0:
        return
    if os.environ.get(
        "SGLANG_KUNLUN_ENGRAM_PREFETCH_IDS", "1"
    ).strip().lower() in ("0", "false", "no"):
        return
    local = indices.reshape(-1) - int(embed.row_start)
    owned = (local >= 0) & (local < int(embed.rows))
    try:
        positions = torch.nonzero(owned, as_tuple=True)[0]
        owned_rows = local[positions].to("cpu", torch.int64)
    except Exception:  # noqa: BLE001 - prefetch is an optimization, never a dep
        embed._id_prefetch = None
        return
    embed._id_prefetch = (_prefetch_key(indices), positions, owned_rows)


def _take_prefetched_ids(embed, indices: torch.Tensor):
    """Consume the prefetched (positions, owned_rows) for exactly this slice."""
    prefetched = getattr(embed, "_id_prefetch", None)
    if prefetched is None:
        return None
    embed._id_prefetch = None
    key, positions, owned_rows = prefetched
    if key != _prefetch_key(indices):
        return None
    if positions.device != indices.device or positions.dtype != torch.int64:
        return None
    return positions, owned_rows


def _owned_only_gather(embed, indices: torch.Tensor, weight, scale, device):
    """Gather only the ids owned by this rank's shard and scatter into zero rows."""
    n = indices.numel()
    out = torch.zeros(n, embed.dim, dtype=torch.bfloat16, device=device)
    if n == 0:
        return out.view(*indices.shape, embed.dim)
    prefetched = _take_prefetched_ids(embed, indices)
    if prefetched is not None:
        positions, owned_rows = prefetched
        if _ENGRAM_DEBUG:
            from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
                is_in_breakable_cuda_graph,
            )
            if not is_in_breakable_cuda_graph():
                local = indices.reshape(-1) - int(embed.row_start)
                owned = (local >= 0) & (local < int(embed.rows))
                check_positions = torch.nonzero(owned, as_tuple=True)[0]
                check_rows = local[check_positions].to("cpu", torch.int64)
                pos_ok = torch.equal(positions, check_positions)
                rows_ok = torch.equal(owned_rows, check_rows)
                if not (pos_ok and rows_ok):
                    logger.error(
                        "[engram-debug] prefetch mismatch: positions_ok=%s owned_rows_ok=%s "
                        "prefetched_n=%s recomputed_n=%s",
                        pos_ok, rows_ok, int(positions.numel()), int(check_positions.numel()),
                    )
                    raise RuntimeError("Engram prefetch mismatch: falling back would change owned rows")
                global _ENGRAM_DEBUG_ANNOUNCED
                if not _ENGRAM_DEBUG_ANNOUNCED:
                    _ENGRAM_DEBUG_ANNOUNCED = True
                    logger.info(
                        "[engram-debug] prefetch positions/rows match: n=%d",
                        int(positions.numel()),
                    )
    else:
        local = indices.reshape(-1) - int(embed.row_start)
        owned = (local >= 0) & (local < int(embed.rows))
        positions = torch.nonzero(owned, as_tuple=True)[0]
        owned_rows = local[positions].to("cpu", torch.int64)
    k = owned_rows.numel()
    if k == 0:
        return out.view(*indices.shape, embed.dim)
    min_rows = _env_int("SGLANG_KUNLUN_ENGRAM_GATHER_MIN_ROWS", 8192)
    if k >= min_rows:
        rows, scales = _pipelined_host_gather(
            weight, scale, owned_rows, embed.dim, device
        )
    else:
        rows = weight[owned_rows].to(device, non_blocking=True)
        scales = scale[owned_rows].to(device, non_blocking=True)
    out.index_copy_(0, positions, _dequant_on_device(rows, scales, embed.dim))
    return out.view(*indices.shape, embed.dim)


def _host_gather_batched_sharded(embed, indices: torch.Tensor):
    """Batched host gather for per-rank sharded host tables."""
    if os.environ.get(
        "SGLANG_KUNLUN_ENGRAM_BATCH_GATHER_SHARDED", "1"
    ).strip().lower() in ("0", "false", "no"):
        return None
    weight = embed.weight.data
    scale = getattr(embed, "weight_scale", None)
    if scale is None:
        return None
    scale = scale.data
    if weight.device.type != "cpu" or scale.device.type != "cpu":
        return None
    if weight.dtype is not torch.int8 or scale.dtype is not torch.bfloat16:
        return None
    if weight.shape[0] != int(embed.rows):
        return None
    return _owned_only_gather(embed, indices, weight, scale, indices.device)


def _identity_ids(n: int, device) -> torch.Tensor:
    """Create positional dequant IDs [0, n) on device."""
    return torch.arange(n, dtype=torch.int32, device=device)


def _pipelined_host_gather(
    weight: torch.Tensor,
    scale: torch.Tensor,
    idx: torch.Tensor,
    dim: int,
    device,
):
    """Gather CPU rows in parallel chunks and overlap pinned H2D copies."""
    n = idx.numel()
    threads = max(1, _env_int("SGLANG_KUNLUN_ENGRAM_GATHER_THREADS", 4))
    chunk = max(1024, _env_int("SGLANG_KUNLUN_ENGRAM_GATHER_CHUNK", 32768))
    pin_rows, pin_scales = _pinned_staging(n, dim)
    dev_rows = torch.empty(n, dim, dtype=torch.int8, device=device)
    dev_scales = torch.empty(n, 1, dtype=torch.bfloat16, device=device)
    bounds = [(lo, min(lo + chunk, n)) for lo in range(0, n, chunk)]

    def gather(bound):
        lo, hi = bound
        part = idx[lo:hi]
        torch.index_select(weight, 0, part, out=pin_rows[lo:hi])
        torch.index_select(scale, 0, part, out=pin_scales[lo:hi])
        return lo, hi

    done = (
        _gather_pool(threads).map(gather, bounds)
        if threads > 1
        else map(gather, bounds)
    )
    for lo, hi in done:
        dev_rows[lo:hi].copy_(pin_rows[lo:hi], non_blocking=True)
        dev_scales[lo:hi].copy_(pin_scales[lo:hi], non_blocking=True)
    return dev_rows, dev_scales


def _dequant_on_device(rows: torch.Tensor, scale: torch.Tensor, dim: int):
    """Dequantize int8 rows * per-row bf16 scale -> bf16 on XPU."""
    n = rows.shape[0]
    try:
        return torch.ops.xspeedgate_ops.engram_gather(
            rows, scale, _identity_ids(n, rows.device), dim, dim, 0, n
        )
    except Exception:
        return rows.to(torch.bfloat16) * scale


def _host_gather_batched(embed, indices: torch.Tensor):
    """Batched host gather + XPU dequant for per-node shared host tables."""
    if os.environ.get("SGLANG_KUNLUN_ENGRAM_BATCH_GATHER", "1").strip().lower() in (
        "0",
        "false",
        "no",
    ):
        return None
    weight = embed.weight.data
    scale = getattr(embed, "weight_scale", None)
    if scale is None:
        return None
    scale = scale.data
    if weight.device.type != "cpu" or scale.device.type != "cpu":
        return None
    if weight.dtype is not torch.int8 or scale.dtype is not torch.bfloat16:
        return None
    idx = indices.reshape(-1).to("cpu", torch.int64).clamp_(0, weight.shape[0] - 1)
    device = indices.device
    min_rows = _env_int("SGLANG_KUNLUN_ENGRAM_GATHER_MIN_ROWS", 8192)
    if idx.numel() >= min_rows:
        rows, scales = _pipelined_host_gather(weight, scale, idx, embed.dim, device)
    else:
        rows = weight[idx].to(device, non_blocking=True)
        scales = scale[idx].to(device, non_blocking=True)
    values = _dequant_on_device(rows, scales, embed.dim)
    return values.view(*indices.shape, embed.dim)


@plugin_hook(
    "sglang.srt.layers.engram._HostTable._open_shared_fd",
    type=HookType.AROUND,
)
def engram_open_shared_fd_compat(original_fn, self, nbytes, name):
    """Preserve shared memfd/proc-fd lifetime when os.memfd_create is absent."""
    if hasattr(os, "memfd_create"):
        return original_fn(self, nbytes, name)
    from sglang_kunlun.compat import memfd_create

    fd = None
    try:
        owner = None
        if self.group.rank_in_group == 0:
            fd = memfd_create(name, 0)
            os.ftruncate(fd, nbytes)
            owner = (os.getpid(), fd)
        pid, owner_fd = self.group.broadcast_object(owner, src=0)
        if self.group.rank_in_group == 0:
            return fd
        try:
            return os.open(f"/proc/{pid}/fd/{owner_fd}", os.O_RDWR)
        except OSError as e:
            raise RuntimeError(
                "engram host table: cannot open rank 0's memfd through /proc"
            ) from e
    except BaseException:
        if fd is not None:
            os.close(fd)
        raise


_ENGRAM_GATE_MODE = os.environ.get("SGLANG_KUNLUN_ENGRAM_GATE", "fused")


@plugin_hook("sglang.srt.layers.engram._sorted_host_reads", type=HookType.REPLACE)
def sorted_host_reads_kunlun(device: int = 0) -> bool:
    """Return False on Kunlun without querying cuda.bindings.driver."""
    del device
    return False


@plugin_hook("sglang.srt.layers.engram._tp_in_one_nvlink_domain", type=HookType.REPLACE)
def tp_in_one_nvlink_domain_kunlun() -> bool:
    """Return False on Kunlun so Engram lookup auto stays off CUDA VMM peer_read."""
    return False


@plugin_hook("sglang.srt.layers.engram.engram_gate", type=HookType.AROUND)
def engram_gate_fp16(
    original_fn,
    x,
    kv,
    q_weight,
    k_weight,
    eps,
    clamp_value,
    input_ids=None,
    image_token_id=None,
):
    """Route the fp16 serving path to the fused XSpeedGate engram_gate op."""
    if x.dtype is not torch.float16 or _ENGRAM_GATE_MODE != "fused":
        return original_fn(
            x, kv, q_weight, k_weight, eps, clamp_value, input_ids, image_token_id
        )
    if kv.dtype is not x.dtype:
        kv = kv.to(x.dtype)
    from sglang_kunlun.kernels.dsv41_low_ratio import fused_engram_gate_kunlun

    return fused_engram_gate_kunlun(
        x, kv, q_weight, k_weight, eps, clamp_value, input_ids, image_token_id
    )


def _index_has_int8_engram(model_path: str) -> bool:
    """Return True if checkpoint index names engram.embed.weight_scale."""
    try:
        for fn in os.listdir(model_path):
            if not fn.endswith(".safetensors.index.json"):
                continue
            with open(os.path.join(model_path, fn)) as f:
                weight_map = json.load(f).get("weight_map", {})
            return any(k.endswith("engram.embed.weight_scale") for k in weight_map)
    except Exception:
        return False
    return False


def engram_embed_weight_is_int8() -> bool:
    """Return True when the checkpoint stores channel-wise int8 engram tables."""
    global _INT8_CACHE
    if _INT8_CACHE is not None:
        return _INT8_CACHE

    override = os.environ.get("DSV4_ENGRAM_INT8")
    if override is not None and override.strip() != "":
        _INT8_CACHE = override.strip().lower() not in ("0", "false", "no")
        return _INT8_CACHE

    model_path = os.environ.get("MODEL_PATH") or os.environ.get("DSV4_MODEL_PATH") or ""
    if not model_path:
        try:
            from sglang.srt.runtime_context import get_server_args

            model_path = str(get_server_args().model_path or "")
        except Exception:
            model_path = ""
    if model_path and _index_has_int8_engram(model_path):
        _INT8_CACHE = True
        return True

    try:
        hf = get_model().model_config.hf_config
        qc = getattr(hf, "quantization_config", None)
        if qc is None:
            _INT8_CACHE = False
            return False
        if not isinstance(qc, dict):
            qc = qc.to_dict() if hasattr(qc, "to_dict") else dict(qc)
        for group in (qc.get("config_groups") or {}).values():
            targets = group.get("targets") or []
            if not any("engram" in t and "embed" in t for t in targets):
                continue
            weights = group.get("weights") or {}
            _INT8_CACHE = weights.get("type") == "int" and weights.get("num_bits") == 8
            return _INT8_CACHE
    except Exception:
        pass
    _INT8_CACHE = False
    return False


@plugin_hook(
    "sglang.srt.layers.engram.drop_checkpoint_page_cache",
    type=HookType.AROUND,
)
def drop_checkpoint_page_cache_kunlun(original_fn):
    """Honor launcher opt-out from checkpoint page-cache eviction."""
    if os.environ.get("SGLANG_ENABLE_DSV41_ENGRAM_DROP_PAGE_CACHE", "").lower() in (
        "0",
        "false",
    ):
        return 0, 0
    return original_fn()


@plugin_hook("sglang.srt.layers.engram.EngramEmbedding", type=HookType.REPLACE)
class EngramEmbeddingKunlun(EngramEmbedding):
    """EngramEmbedding subclass supporting W8A8-INT8 channel-wise tables on 1.0."""

    def __init__(
        self,
        num_embeddings: int,
        dim: int,
        layer_id: int,
        column_bounds: "tuple[int, ...] | None" = None,
        *,
        mxfp4: bool = False,
    ):
        """Build FP8/MXFP4 or channel-wise INT8 Engram embedding storage."""
        self._int8 = engram_embed_weight_is_int8() and not mxfp4
        # Filled by `prefetch_ids` before the layer loop, consumed (once) by the
        # first `_owned_rows` of this layer in the same forward.
        self._id_prefetch: Optional[tuple] = None
        if not self._int8:
            super().__init__(
                num_embeddings, dim, layer_id, column_bounds, mxfp4=mxfp4
            )
            return
        nn.Module.__init__(self)
        self.dim = dim
        self.mxfp4 = False
        self.row_bytes = dim
        self.tp_size = get_parallel().tp_size
        tp_rank = get_parallel().tp_rank
        num_cols = (len(column_bounds) - 1) if column_bounds is not None else 0
        if column_bounds is not None:
            self.row_start, row_end = engram_mod.shard_range(
                num_embeddings, column_bounds, tp_rank, self.tp_size
            )
        else:
            self.row_start = num_embeddings * tp_rank // self.tp_size
            row_end = num_embeddings * (tp_rank + 1) // self.tp_size
        self.rows = row_end - self.row_start
        self.host_table: Optional[object] = None
        self._packed_stride = 0
        self._packed_rows = None
        self._sort_host_reads = False
        self.staged_by_scheduler = False
        self.peer = None
        self._derived_weight_cache_error = None
        config = (
            engram_mod.resolve_engram_config(num_cols)
            if num_cols > 0
            else (get_exec().offload.engram_config or EngramConfig())
        )
        self.lookup = config.lookup
        self._cols_per_rank = (
            cols_per_rank(num_cols, self.tp_size) if num_cols > 0 else None
        )
        if config.replication == EngramReplication.GROUP_SHARDS:
            raise NotImplementedError(
                "Engram group_shards is not supported for channel-wise INT8 tables"
            )
        if config.placement == EngramPlacement.CPU:
            self._init_host_table_int8(
                num_embeddings, dim, layer_id, config.replication
            )
        else:
            self.weight = nn.Parameter(
                torch.empty(self.rows, dim, dtype=torch.int8), requires_grad=False
            )
            self.weight_scale = nn.Parameter(
                torch.empty(self.rows, 1, dtype=torch.bfloat16), requires_grad=False
            )
        self.weight.weight_loader = self._load_rows
        self.weight_scale.weight_loader = self._load_rows

    def _init_host_table_int8(
        self, num_embeddings: int, dim: int, layer_id: int, replication: str
    ):
        """Map shared or per-rank INT8 payload and BF16 scales into host views."""
        per_node = replication == EngramReplication.PER_NODE
        n = num_embeddings if per_node else self.rows
        w_bytes = n * dim
        s_bytes = n * 2
        self.host_table = engram_mod._HostTable(
            replication,
            max(1, w_bytes + s_bytes),
            f"sglang_engram_{layer_id}",
            get_tp_group(),
        )
        raw = self.host_table.bytes[: w_bytes + s_bytes]
        self._packed_stride = 0
        if _packed_enabled():
            weight, scale, rows_view, stride = _packed_views(raw, n, dim)
            self._packed_rows = rows_view
            self._packed_stride = stride
        else:
            weight = raw[:w_bytes].view(torch.int8).view(n, dim)
            scale = raw[w_bytes : w_bytes + s_bytes].view(torch.bfloat16).view(n, 1)
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.weight_scale = nn.Parameter(scale, requires_grad=False)
        device_ptr = self.host_table.device_ptr
        self._host_table_ptrs = (device_ptr, device_ptr + w_bytes)

    def _stride_kwargs(self) -> dict:
        """Forward the packed row stride to the pointer-based gather, if any."""
        stride = int(getattr(self, "_packed_stride", 0))
        return {"row_stride": stride} if stride else {}

    def forward(
        self,
        indices: torch.Tensor,
        forward_batch=None,
        *,
        cp_all_tokens: bool = False,
    ) -> torch.Tensor:
        """Gather and dequantize rows, using HBM stage or CP ReduceScatter."""
        if not self._int8:
            fast = _engram_cp_rs.cp_lookup(self, indices, cp_all_tokens)
            if fast is not None:
                return fast
            return super().forward(
                indices, forward_batch, cp_all_tokens=cp_all_tokens
            )
        if os.environ.get("DSV4_KUNLUN_ZERO_ENGRAM") == "1":
            return self.new_rows(indices).zero_()
        staged = _stage_lookup(self, indices)
        if staged is not None:
            return staged
        if self._shared:
            if indices.shape[0] == 0:
                return self.new_rows(indices)
            batched = _host_gather_batched(self, indices)
            if batched is not None:
                return batched
            out = self.new_rows(indices)
            from sglang.kernels.ops.embeddings.engram_gather import engram_gather

            engram_gather(
                self.weight.data_ptr(),
                self.weight_scale.data_ptr(),
                indices.reshape(-1),
                out.view(-1, self.dim),
                self.dim,
                self.dim,
                0,
                self.weight.shape[0],
                **self._stride_kwargs(),
            )
            return out
        fast = _engram_cp_rs.cp_lookup(self, indices, cp_all_tokens)
        if fast is not None:
            return fast
        return super().forward(indices, forward_batch, cp_all_tokens=cp_all_tokens)

    def prefetch_ids(self, indices: torch.Tensor, forward_batch=None) -> None:
        """Read this layer's owned ids back before the layer loop needs them."""
        engram_prefetch_ids(self, indices, forward_batch)

    def _owned_rows(self, indices: torch.Tensor) -> torch.Tensor:
        """Gather this rank's rows and zero unowned IDs before TP reduction."""
        if not self._int8:
            return super()._owned_rows(indices)
        if self.rows == 0:
            return self.new_rows(indices).zero_()
        if self.host_table is None:
            local = (indices - self.row_start).to(torch.int64)
            owned = (local >= 0) & (local < self.rows)
            local = local.masked_fill(~owned, 0)
            values = self.weight[local].float() * self.weight_scale[local].float()
            return values.to(torch.bfloat16).masked_fill(~owned.unsqueeze(-1), 0)
        batched = _host_gather_batched_sharded(self, indices)
        if batched is not None:
            return batched
        from sglang.kernels.ops.embeddings.engram_gather import engram_gather

        out = self.new_rows(indices)
        engram_gather(
            self.weight.data_ptr(),
            self.weight_scale.data_ptr(),
            indices.reshape(-1),
            out.view(-1, self.dim),
            self.dim,
            self.dim,
            row_lo=self.row_start,
            row_hi=self.row_start + self.rows,
            **self._stride_kwargs(),
        )
        return out


def _engram_lookup_key(self, hash_ids: torch.Tensor) -> tuple:
    """Identity of the hash_ids slice a lookup will consume."""
    return (
        hash_ids.data_ptr(),
        tuple(hash_ids.shape),
        tuple(hash_ids.stride()),
        hash_ids._version,
    )


def _engram_prefetch_lookup(
    self, hash_ids: torch.Tensor, forward_batch=None, *, cp_all_tokens: bool = False
) -> None:
    """Resolve this layer's embedding rows ahead of the layer loop.

    The lookup depends only on the hash ids, not on any layer activation, so
    every Engram layer of a forward can run it before the first layer.  The
    host read-back inside the lookup then drains much less queued work than
    from inside the layer itself.  ``forward`` consumes the cached rows for the
    same slice and falls back to the inline lookup otherwise.
    """
    self._prefetched_lookup = None
    if forward_batch is not None and getattr(
        forward_batch, "engram_staged_rows", None
    ) is not None:
        return
    emb = self.embed_rows(hash_ids, forward_batch, cp_all_tokens)
    self._prefetched_lookup = (_engram_lookup_key(self, hash_ids), emb)


def _engram_take_prefetched_lookup(self, hash_ids: torch.Tensor):
    prefetched = getattr(self, "_prefetched_lookup", None)
    if prefetched is None:
        return None
    self._prefetched_lookup = None
    key, emb = prefetched
    if key != _engram_lookup_key(self, hash_ids):
        return None
    return emb


# Attach the prefetch seam to Engram (module-level, once). ``Engram.forward``
# below consumes the prefetched rows; ``_forward_layers_hc_pre_from_prev``
# (deepseek_v4_prefetch.py) calls ``prefetch_lookup`` before the layer loop.
Engram.prefetch_lookup = _engram_prefetch_lookup
Engram._lookup_key = _engram_lookup_key
Engram._take_prefetched_lookup = _engram_take_prefetched_lookup


@plugin_hook("sglang.srt.layers.engram.Engram.forward", type=HookType.REPLACE)
def engram_forward_kunlun(
    self,
    x: torch.Tensor,
    hash_ids: torch.Tensor,
    forward_batch=None,
    *,
    input_ids: torch.Tensor,
    cp_all_tokens: bool = False,
) -> torch.Tensor:
    """Engram.forward with host-table lookups broken out of the captured graph.

    Host-table lookups (including Kunlun's int8 sharded tables, which cannot use
    scheduler staging) read rows through the host; keep them out of the graph
    like the scheduler-staged path already is.
    """
    from sglang.srt.layers.engram import _bcg_engram_embed, engram_gate
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        is_in_breakable_cuda_graph,
    )

    if (
        forward_batch is not None
        and forward_batch.forward_mode.is_extend_without_speculative()
        and is_in_breakable_cuda_graph()
        and (
            self.embed.staged_by_scheduler
            or getattr(self.embed, "host_table", None) is not None
        )
    ):
        # Every replay resolves new rows, so the lookup runs between segments.
        emb = self.embed.new_rows(hash_ids)
        _bcg_engram_embed(self, hash_ids, cp_all_tokens, emb)
    else:
        emb = self._take_prefetched_lookup(hash_ids)
        if emb is None:
            emb = self.embed_rows(hash_ids, forward_batch, cp_all_tokens)
    if x.shape[0] == 0:
        # Nothing to gate, and the MXFP8 quantize behind wkv rejects an
        # empty M.
        return x
    kv, _ = self.wkv(emb.flatten(-2))
    image_ids = input_ids if self.image_token_id is not None else None
    return engram_gate(
        x,
        kv,
        self.q_weight,
        self.k_weight,
        self.eps,
        self.clamp_value,
        image_ids,
        self.image_token_id,
    )
