"""Kunlun memory-cache hooks."""

from __future__ import annotations

import logging
import os
from contextlib import nullcontext

import torch

from sglang.srt.mem_cache.utils import get_num_new_pages
from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.utils import next_power_of_2
from sglang_kunlun.kernels.dsv4_mixed_kv import (
    mixed_int8_bytes_per_token as dsv4_mixed_int8_bytes_per_token,
)

# 0.5.23 把 get_num_new_pages 从 sglang.srt.utils 挪到了 sglang.srt.mem_cache.utils；
# 老位置兜底，避免插件在不同 0.5.23 快照间漂移时 import 直接炸。
try:
    from sglang.srt.utils import get_num_new_pages
except ImportError:
    from sglang.srt.mem_cache.utils import get_num_new_pages


logger = logging.getLogger(__name__)


def _model_is_dsv41() -> bool | None:
    """Return whether the served checkpoint is DeepSeek-V4.1, or None if unreadable."""
    try:
        from sglang.srt.arg_groups.overrides import model_config_of
        from sglang.srt.runtime_context import get_server_args

        model_type = getattr(
            model_config_of(get_server_args()).hf_config, "model_type", None
        )
    except Exception:
        return None
    return (
        None
        if model_type is None
        else model_type in ("deepseek_v41", "deepseek_v41_text")
    )


def _index_k_int8_op_available() -> bool:
    """Probe the scatter op used by the 132 B int8 low-ratio index-K layout."""
    try:
        import xspeedgate_ops  # noqa: F401

        return hasattr(torch.ops.xspeedgate_ops, "set_k_and_s_paged_quant")
    except Exception:
        return False


def _resolve_index_k_int8() -> tuple[bool, bool]:
    """Resolve the low-ratio index-K layout as (int8?, settled?)."""
    requested = os.environ.get("DSV4_LOW_RATIO_INDEX_KCACHE", "").strip().lower()
    if requested and requested not in ("int8", "fp4"):
        logger.warning(
            "DSV4_LOW_RATIO_INDEX_KCACHE=%r is neither int8 nor fp4; ignoring",
            requested,
        )
        requested = ""
    if requested == "fp4":
        return False, True
    if requested != "int8":
        is_dsv41 = _model_is_dsv41()
        if is_dsv41 is None:
            return False, False
        if not is_dsv41:
            return False, True
    if not _index_k_int8_op_available():
        logger.warning(
            "int8 low-ratio index-K needs xspeedgate_ops.set_k_and_s_paged_quant; using fp4"
        )
        return False, True
    return True, True


def low_ratio_index_k_int8_enabled() -> bool:
    """Select the int8 low-ratio index cache consistently for sizing and IO."""
    cached = getattr(low_ratio_index_k_int8_enabled, "_resolved", None)
    if cached is not None:
        return cached
    value, settled = _resolve_index_k_int8()
    if settled:
        low_ratio_index_k_int8_enabled._resolved = value
    return value


def _freeze_index_k_int8() -> bool:
    """Pin the low-ratio index-K layout before pool allocation."""
    cached = getattr(low_ratio_index_k_int8_enabled, "_resolved", None)
    if cached is None:
        value, settled = _resolve_index_k_int8()
        if not settled:
            logger.warning(
                "low-ratio index-K layout frozen before model config readable; using fp4"
            )
        low_ratio_index_k_int8_enabled._resolved = value
        return value
    return cached


@plugin_hook(
    "sglang.srt.mem_cache.kv_cache_dtype.configure_kv_cache_dtype",
    type=HookType.AROUND,
)
def configure_kv_cache_dtype_kunlun(original_fn, **kwargs):
    """Map --kv-cache-dtype fp16 and int8 to Kunlun label and torch dtype."""
    requested = kwargs.get("server_args_kv_cache_dtype")
    draft_override = kwargs.get("speculative_draft_kv_cache_dtype")
    if kwargs.get("is_draft_worker") and draft_override is not None:
        requested = draft_override
    if requested == "fp16":
        return "fp16", torch.float16
    if requested == "int8":
        return "int8", torch.int8
    return original_fn(**kwargs)


@plugin_hook(
    "sglang.srt.mem_cache.kv_cache_configurator.calculate_mla_kv_cache_dim",
    type=HookType.AROUND,
)
def calculate_mla_kv_cache_dim_kunlun(original_fn, *, model_config, kv_cache_dtype):
    """Report the DSA int8 mixed row's per-token width to pool sizers."""
    from sglang.srt.configs.model_config import is_deepseek_dsa
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
    from sglang_kunlun.kernels.mixed_int8_kv import mixed_int8_bytes_per_token

    if kv_cache_dtype == torch.int8 and is_deepseek_dsa(model_config.hf_config):
        return mixed_int8_bytes_per_token(
            model_config.kv_lora_rank,
            model_config.qk_rope_head_dim,
            DSATokenToKVPool.quant_block_size,
        )
    return original_fn(
        model_config=model_config,
        kv_cache_dtype=kv_cache_dtype,
    )


@plugin_hook(
    "sglang.srt.mem_cache.allocator.paged.PagedTokenToKVPoolAllocator.alloc_decode",
    type=HookType.REPLACE,
)
def paged_alloc_decode_kunlun(self, seq_lens, seq_lens_cpu, last_loc):
    """Decode allocation with a CPU-side page-count gate and zero-page fast path."""
    if self.debug_mode:
        assert torch.all(
            (last_loc + 2) % self.page_size == seq_lens % self.page_size
        )
    bs = len(seq_lens)
    if self.need_sort and bs > len(self.free_pages):
        self.merge_and_sort_free()

    num_new_pages = get_num_new_pages(
        seq_lens=seq_lens_cpu,
        page_size=self.page_size,
        decode=True,
    )
    if num_new_pages > len(self.free_pages):
        self.merge_and_sort_free()
    if num_new_pages > len(self.free_pages):
        return None

    out_indices = torch.empty((bs,), dtype=torch.int64, device=self.device)
    if num_new_pages == 0:
        out_indices.copy_(last_loc.to(out_indices.dtype).contiguous() + 1)
        return out_indices

    torch.ops.xspeedgate_ops.alloc_decode_kernel(
        seq_lens,
        last_loc.to(torch.int32).contiguous(),
        self.free_pages,
        out_indices,
        next_power_of_2(bs),
        self.page_size,
        bs,
    )

    if self.debug_mode:
        assert len(torch.unique(out_indices)) == len(out_indices)

    self.free_pages = self.free_pages[num_new_pages:]
    return out_indices


@plugin_hook(
    "sglang.srt.mem_cache.deepseek_v4_memory_pool.DeepSeekV4SingleKVPool.get_bytes_per_token",
    type=HookType.AROUND,
)
def dsv4_get_bytes_per_token_kunlun(original_fn, self):
    """Return the Kunlun half-cache or 604 B mixed INT8 byte footprint per token."""
    if self.store_dtype == torch.int8:
        return dsv4_mixed_int8_bytes_per_token(
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.quantize_block_size,
        )
    if self.store_dtype in (torch.bfloat16, torch.float16):
        return (self.qk_nope_head_dim + self.qk_rope_head_dim) * self.store_dtype.itemsize
    return original_fn(self)


@plugin_hook(
    "sglang.srt.mem_cache.deepseek_v4_memory_pool.DeepSeekV4SingleKVPool.create_buffer",
    type=HookType.AROUND,
)
def dsv4_create_buffer_kunlun(original_fn, self, *, num_pages: int):
    """Allocate the Kunlun half-precision or 604 B mixed INT8 KV cache buffer."""
    if self.store_dtype == torch.int8:
        bytes_per_token = dsv4_mixed_int8_bytes_per_token(
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.quantize_block_size,
        )
        self.kv_cache_total_dim = bytes_per_token
        bytes_per_page = self.page_size * bytes_per_token
        self.bytes_per_page_padded = bytes_per_page
        return _alloc_2m_aligned(
            num_pages * bytes_per_page, torch.int8, self.device
        ).reshape(num_pages, bytes_per_page)

    if self.store_dtype not in (torch.bfloat16, torch.float16):
        return original_fn(self, num_pages=num_pages)

    dim_per_token = self.qk_nope_head_dim + self.qk_rope_head_dim
    self.kv_cache_total_dim = dim_per_token
    self.bytes_per_page_padded = (
        self.page_size * dim_per_token * self.store_dtype.itemsize
    )
    dim_per_page = self.page_size * dim_per_token
    total_bytes = num_pages * dim_per_page * self.store_dtype.itemsize
    return _alloc_2m_aligned(total_bytes, self.store_dtype, self.device).reshape(
        num_pages, dim_per_page
    )


_ALIGNMENT_2M = 2 * 1024 * 1024


def _alloc_2m_aligned(total_bytes: int, dtype: torch.dtype, device: str):
    """Allocate a tensor whose data_ptr() and backing range are 2MB-aligned."""
    element_size = torch.tensor([], dtype=dtype).element_size()
    assert total_bytes % element_size == 0
    aligned_bytes = (total_bytes + _ALIGNMENT_2M - 1) // _ALIGNMENT_2M * _ALIGNMENT_2M
    flat = torch.zeros(
        aligned_bytes + _ALIGNMENT_2M,
        dtype=torch.uint8,
        device=device,
    )
    offset = (_ALIGNMENT_2M - flat.data_ptr() % _ALIGNMENT_2M) % _ALIGNMENT_2M
    return flat[offset : offset + total_bytes].view(dtype)


def _kunlun_half_cache_applies(cfg) -> bool:
    """Whether this DSV4 pool uses Kunlun fp16/bf16 half-cache or 604 B mixed int8."""
    if cfg.kv_cache_dtype_str not in (
        "fp16",
        "float16",
        "bf16",
        "bfloat16",
        "int8",
    ):
        return False
    if getattr(cfg, "_unified", False):
        return False
    return True


def _kunlun_paged_kv_bytes_per_token(cfg) -> int:
    """One Kunlun DSV4 KV slot in bytes (604 B for int8, 1024 B for fp16/bf16)."""
    if cfg.kv_cache_dtype_str == "int8":
        return dsv4_mixed_int8_bytes_per_token(
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim
        )
    return (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) * 2


@plugin_hook(
    "sglang.srt.model_executor.pool_configurator.DSV4PoolConfigurator."
    "_get_paged_kv_bytes_per_token",
    type=HookType.AROUND,
)
def dsv4_paged_kv_bytes_per_token_kunlun(original_fn, self, compress_ratio: int = 0):
    """Price a paged DSV4 KV token at the Kunlun slot size."""
    if not _kunlun_half_cache_applies(self):
        return original_fn(self, compress_ratio)
    return _kunlun_paged_kv_bytes_per_token(self)


@plugin_hook(
    "sglang.srt.model_executor.pool_configurator.DSV4PoolConfigurator.__init__",
    type=HookType.AFTER,
)
def dsv4_pool_configurator_kv_bytes_kunlun(result, self, kvc):
    """Re-price the DSV4 pool coefficients at the Kunlun slot and index-K sizes."""
    from sglang.srt.utils import log_info_on_rank0

    del kvc
    if low_ratio_index_k_int8_enabled():
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            get_dsv4_indexer_bytes_per_token,
        )

        self.low_ratio_index_bytes = get_dsv4_indexer_bytes_per_token(
            self.indexer_head_dim, use_fp4_indexer=False
        )
    if not _kunlun_half_cache_applies(self):
        if low_ratio_index_k_int8_enabled():
            self.bytes_per_full_token = self._get_bytes_per_full_token() * self._spec_infl
        return result

    old_kv_bytes = self.kv_bytes
    self.kv_bytes = _kunlun_paged_kv_bytes_per_token(self)
    if getattr(self, "encoder_replay", False):
        logger.warning(
            "Kunlun DSV4 sizing: encoder_replay request_window_bytes still uses %d B.",
            old_kv_bytes,
        )
    self.bytes_per_swa_token = self._get_bytes_per_swa_token() * self._spec_infl
    self.bytes_per_full_token = self._get_bytes_per_full_token() * self._spec_infl

    log_info_on_rank0(
        logger,
        f"Kunlun DSV4 pool sizing: kv_bytes {old_kv_bytes} -> {self.kv_bytes}, "
        f"bytes_per_swa_token {self.bytes_per_swa_token:.2f}, "
        f"bytes_per_full_token {self.bytes_per_full_token:.2f}",
    )
    return result


@plugin_hook(
    "sglang.srt.mem_cache.deepseek_v4_memory_pool.DeepSeekV4IndexerPool.__init__",
    type=HookType.AROUND,
)
def dsv4_indexer_pool_init_kunlun(original_fn, self, *args, **kwargs):
    """Use 132-byte int8 rows for explicitly forced low-ratio pools on V4.1."""
    import inspect
    from sglang.srt.utils import log_info_on_rank0

    bound = inspect.signature(original_fn).bind(self, *args, **kwargs)
    self.index_k_int8 = (
        _freeze_index_k_int8()
        and bound.arguments.get("use_fp4_indexer") is True
    )
    if self.index_k_int8:
        bound.arguments["use_fp4_indexer"] = False
    result = original_fn(*bound.args, **bound.kwargs)
    if self.index_k_int8:
        log_info_on_rank0(
            logger,
            f"Low-ratio index-K cache: int8, {self.get_bytes_per_token()} B/token",
        )
    return result


@plugin_hook(
    "sglang.srt.mem_cache.deepseek_v4_memory_pool.DeepSeekV4IndexerPool.get_index_k_dequant",
    type=HookType.AROUND,
)
def dsv4_indexer_pool_index_k_dequant_kunlun(original_fn, self, layer_id, slots=None):
    """Read int8 payloads and fp32 scales without FP4 reinterpretation.

    The ratio-1 index-source layers 20 and 24/28/32/36 all read the same pool
    buffer and slots within one forward (layer 20 is the only writer and its
    write precedes its indexer). Cache the dequantized bf16 K per
    (per-forward generation, buffer, slots tensor) so those consumers share
    one dequant instead of five. The outer
    ``DeepSeekV4TokenToKVPool.get_low_ratio_index_k_dequant`` still performs
    ``wait_layer_transfer`` before calling in, so a hit cannot observe an
    unfinished layer transfer.
    """
    if not getattr(self, "index_k_int8", False):
        return original_fn(self, layer_id, slots)
    from sglang_kunlun.kernels.dsv41_low_ratio import load_index_k_cache_int8

    buf = self.index_k_with_scale_buffer[layer_id - self.start_layer]
    if slots is None:
        slots = torch.arange(self.size, device=buf.device)
    if os.environ.get("DSV4_INDEXER_K_DEQUANT_CACHE", "1") != "1":
        return load_index_k_cache_int8(
            buf, slots, page_size=self.page_size, dim=self.index_head_dim
        )

    try:
        from sglang_kunlun.hooks.layers.attention.dsv41_torch_indexer import (
            _ACTIVE_BACKEND,
        )

        backend = _ACTIVE_BACKEND.get()
    except Exception:  # noqa: BLE001 - cache is optional
        backend = None
    gen = (
        getattr(backend, "_kunlun_lri_forward_gen", None)
        if backend is not None
        else None
    )
    if backend is None or gen is None:
        return load_index_k_cache_int8(
            buf, slots, page_size=self.page_size, dim=self.index_head_dim
        )

    cache = getattr(backend, "_kunlun_lri_k_dequant_cache", None)
    if (
        cache is None
        or getattr(backend, "_kunlun_lri_k_dequant_cache_gen", None) != gen
    ):
        cache = {}
        setattr(backend, "_kunlun_lri_k_dequant_cache", cache)
        setattr(backend, "_kunlun_lri_k_dequant_cache_gen", gen)

    key = (id(buf), slots.device.index, slots.numel())
    entry = cache.get(key)
    if entry is not None:
        (
            slots_ref,
            slots_ver,
            slots_shape,
            slots_stride,
            slots_ptr,
            k_bf16,
            k_ver,
        ) = entry
        if k_bf16._version == k_ver and (
            slots is slots_ref
            or (
                slots.data_ptr() == slots_ptr
                and slots._version == slots_ver
                and tuple(slots.shape) == slots_shape
                and tuple(slots.stride()) == slots_stride
            )
        ):
            # Callers only read the shared bf16 K (logits/einsum); any in-place
            # mutation bumps _version and forces a fresh dequant on the next call.
            return k_bf16

    k = load_index_k_cache_int8(
        buf, slots, page_size=self.page_size, dim=self.index_head_dim
    )
    cache[key] = (
        slots,
        slots._version,
        tuple(slots.shape),
        tuple(slots.stride()),
        slots.data_ptr(),
        k,
        k._version,
    )
    return k


@plugin_hook(
    "sglang.srt.mem_cache.deepseek_v4_memory_pool.DeepSeekV4IndexerPool._create_buffer",
    type=HookType.AROUND,
)
def dsv4_indexer_pool_create_buffer_kunlun(original_fn, self):
    """Allocate the Kunlun indexer pool with RDMA-safe 2MB backing pages."""
    from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
        _num_dsv4_physical_kv_pages,
    )
    from sglang.srt.platforms import current_platform

    if getattr(current_platform, "device_name", None) != "kunlun":
        return original_fn(self)

    page_bytes = self.page_size * self.get_bytes_per_token()
    num_pages = _num_dsv4_physical_kv_pages(
        self.size, self.page_size, self.global_page_size
    )
    dtype = self.index_k_with_scale_buffer_dtype
    total_bytes = num_pages * page_bytes * torch.tensor([], dtype=dtype).element_size()
    with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
        with (
            torch.cuda.use_mem_pool(self.custom_mem_pool)
            if self.custom_mem_pool
            else nullcontext()
        ):
            self.index_k_with_scale_buffer = [
                _alloc_2m_aligned(total_bytes, dtype, self.device).reshape(
                    num_pages, page_bytes
                )
                for _ in range(self.layer_num)
            ]


@plugin_hook(
    "sglang.srt.mem_cache.deepseek_v4_compress_state.CompressStatePool."
    "_alloc_kv_score_buffer",
    type=HookType.AROUND,
)
def compress_state_alloc_kv_score_buffer_kunlun(
    original_fn, self, *, dtype, device, enable_memory_saver
):
    """Allocate the compress-state kv+score buffer with RDMA-safe 2MB pages."""
    from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
    from sglang.srt.mem_cache.deepseek_v4_compress_state import KVAndScore
    from sglang.srt.mem_cache.memory_pool import (
        TorchMemorySaverAdapter,
        maybe_init_custom_mem_pool,
    )
    from sglang.srt.platforms import current_platform

    if getattr(current_platform, "device_name", None) != "kunlun":
        return original_fn(
            self,
            dtype=dtype,
            device=device,
            enable_memory_saver=enable_memory_saver,
        )

    self.memory_saver_adapter = TorchMemorySaverAdapter.create(
        enable=enable_memory_saver
    )
    self.enable_custom_mem_pool, self.custom_mem_pool, _ = (
        maybe_init_custom_mem_pool(device=device)
    )
    total_bytes = (
        self._size * self.last_dim * torch.tensor([], dtype=dtype).element_size()
    )
    with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
        with (
            torch.cuda.use_mem_pool(self.custom_mem_pool)
            if self.custom_mem_pool
            else nullcontext()
        ):
            self.kv_score_buffer = KVAndScore(
                _alloc_2m_aligned(total_bytes, dtype, device).reshape(
                    self._size, self.last_dim
                )
            )
    self.kv_score_buffer.clear()


@plugin_hook(
    "sglang.srt.mem_cache.memory_pool.MambaPool._should_fuse_slot_ops",
    type=HookType.AROUND,
)
def disable_fused_mamba_slot_ops(original_fn, self) -> bool:
    """Disable fused slot operations on Kunlun so Torch clear/copy runs."""
    from sglang.srt.platforms import current_platform

    if getattr(current_platform, "device_name", None) == "kunlun":
        return False
    return original_fn(self)


@plugin_hook(
    "sglang.srt.speculative.base_spec_worker.BaseSpecWorker._build_hicache_draft_plan",
    type=HookType.AROUND,
)
def decline_packed_hicache_mtp_kunlun(original_fn, self, *args, **kwargs):
    """Switch PACKED hicache draft plan to SIDECAR when target/draft dtypes differ."""
    from sglang.srt.utils import log_info_on_rank0

    plan = original_fn(self, *args, **kwargs)

    from sglang.srt.speculative.base_spec_worker import (
        HiCacheDraftMode,
        HiCacheDraftPlan,
    )

    if plan.mode != HiCacheDraftMode.PACKED:
        return plan
    try:
        target_pool = self.target_worker.model_runner.token_to_kv_pool
        drafts = tuple(r.token_to_kv_pool for r in self._draft_model_runners())
    except Exception:
        return plan
    target_dtype = getattr(target_pool, "store_dtype", None)
    if not drafts or all(
        getattr(d, "store_dtype", None) == target_dtype for d in drafts
    ):
        return plan

    log_info_on_rank0(
        logger,
        f"Kunlun: declining packed hicache MTP (target {target_dtype}, "
        f"draft {[getattr(d, 'store_dtype', None) for d in drafts]}); using SIDECAR.",
    )
    target_model_runner = self.target_worker.model_runner
    target_model_runner.mtp_draft_device_pools = ()
    target_model_runner.mtp_draft_mamba_pools = ()
    return HiCacheDraftPlan(
        mode=HiCacheDraftMode.SIDECAR,
        device_pools=drafts[:1],
    )
