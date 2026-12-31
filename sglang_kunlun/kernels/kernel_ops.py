# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Fine-grained Kunlun replacements for SGLang Triton/JIT kernel symbols."""

from __future__ import annotations

import importlib
import inspect
import logging
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

import xspeedgate_ops
import kunlun_ops

def _debug_tensor_meta(name: str, value: object) -> str:
    if isinstance(value, torch.Tensor):
        return f"{name}: shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device}"
    return f"{name}: value={value!r}, type={type(value).__name__}"


KernelKey = Tuple[str, str]


@dataclass(frozen=True)
class KernelSpec:
    """Describe an upstream kernel symbol and its Kunlun replacement."""

    module_path: str
    kernel_name: str
    impl: Callable
    metadata: Mapping[str, object] = field(default_factory=dict)


class KernelLauncher:
    """Compatibility wrapper for Triton ``kernel[grid](*args)`` call sites."""

    def __init__(self, name: str, impl: Callable):
        """Initialize the launcher with an upstream name and replacement callable."""

        self.name = name
        self.impl = impl
        # 框架优化 r1(20261119):签名注册时已定,init 查一次缓存,run 不再每次反射
        # (GLM53 eager trace 实测每次 135-179µs,3252 次/115.8ms)
        try:
            self._has_grid = "grid" in inspect.signature(impl).parameters
        except (TypeError, ValueError):
            self._has_grid = False

    def __getitem__(self, grid):
        """Return a callable compatible with Triton ``kernel[grid]`` syntax."""

        def run(*args, **kwargs):
            """Invoke the Kunlun replacement implementation."""

            if self._has_grid:
                kwargs.setdefault("grid", grid)
            return self.impl(*args, **kwargs)

        return run

    def __call__(self, *args, **kwargs):
        """Invoke the replacement directly for non-indexed call sites."""

        return self.impl(*args, **kwargs)


_TRITON_OPS: Dict[KernelKey, KernelSpec] = {}
_JIT_OPS: Dict[KernelKey, KernelSpec] = {}


def register_triton_op(
    module_path: str,
    kernel_name: str,
    *,
    metadata: Mapping[str, object] | None = None,
) -> Callable:
    """Register a Kunlun replacement for an upstream Triton kernel symbol."""

    def decorator(fn: Callable) -> Callable:
        """Store the decorated function as the replacement implementation."""
        key = (module_path, kernel_name)
        if key in _TRITON_OPS:
            raise ValueError(f"triton op already registered: {key}")
        _TRITON_OPS[key] = KernelSpec(module_path, kernel_name, fn, metadata or {})
        return fn

    return decorator


def register_jit_op(
    module_path: str,
    kernel_name: str,
    *,
    metadata: Mapping[str, object] | None = None,
) -> Callable:
    """Register a Kunlun replacement for an upstream Python JIT helper."""

    def decorator(fn: Callable) -> Callable:
        """Store the decorated function as the replacement implementation."""
        key = (module_path, kernel_name)
        if key in _JIT_OPS:
            raise ValueError(f"jit op already registered: {key}")
        _JIT_OPS[key] = KernelSpec(module_path, kernel_name, fn, metadata or {})
        return fn

    return decorator


def registered_triton_ops() -> Dict[KernelKey, KernelSpec]:
    """Return registered Triton kernel replacement specifications."""

    return dict(_TRITON_OPS)


def registered_jit_ops() -> Dict[KernelKey, KernelSpec]:
    """Return registered Python JIT helper replacement specifications."""

    return dict(_JIT_OPS)


def _replace_imported_bindings(original: object, replacement: object) -> None:
    """Patch already-imported SGLang aliases that still point to the old symbol."""

    for module_name, module in list(sys.modules.items()):
        if module is None or not module_name.startswith("sglang."):
            continue
        namespace = getattr(module, "__dict__", None)
        if not namespace:
            continue
        for symbol_name, value in list(namespace.items()):
            if value is not original:
                continue
            setattr(module, symbol_name, replacement)
            logger.info("kernel_ops: patched imported binding %s.%s", module_name, symbol_name)


def _patch_symbol(spec: KernelSpec, replacement: object) -> None:
    """Replace one upstream module symbol with its Kunlun implementation."""

    from sglang_kunlun.bootstrap.module_alias import candidate_modules

    key = (spec.module_path, spec.kernel_name)
    module = None
    last_exc = None
    for module_path in candidate_modules(spec.module_path):
        try:
            candidate = importlib.import_module(module_path)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            continue
        if hasattr(candidate, spec.kernel_name):
            module = candidate
            break
    if module is None:
        if last_exc is not None:
            logger.warning("kernel_ops: failed to import %s.%s: %s", *key, last_exc)
        else:
            logger.warning("kernel_ops: %s.%s not found", *key)
        return
    original = getattr(module, spec.kernel_name)
    _replace_imported_bindings(original, replacement)
    setattr(module, spec.kernel_name, replacement)
    logger.info("kernel_ops: patched %s.%s", *key)


def install() -> None:
    """Install all registered Kunlun kernel replacements into upstream modules."""

    for spec in _TRITON_OPS.values():
        replacement = (
            spec.impl
            if spec.metadata.get("call_style") == "direct"
            else KernelLauncher(spec.kernel_name, spec.impl)
        )
        _patch_symbol(spec, replacement)
    for spec in _JIT_OPS.values():
        _patch_symbol(spec, spec.impl)

    # Patch CompressorDecodePlan/PrefillPlan.generate static methods (they call
    # the tvm_ffi CUDA c_plan.cuh kernel which can't build on Kunlun). These are
    # @staticmethod on NamedTuple subclasses, so register_jit_op can't reach them.
    try:
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_compress_plan_classes

        patch_compress_plan_classes()
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_mhc_kernels
        patch_mhc_kernels()
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_moe_kernels
        patch_moe_kernels()
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_gemm_kernels
        patch_gemm_kernels()
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_hashtopk_kernels
        patch_hashtopk_kernels()
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_hchead_kernels
        patch_hchead_kernels()
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_indexer_kernels
        patch_indexer_kernels()
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_indexer_fused_kernels
        patch_indexer_fused_kernels()
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_dsv4_bf16_kv
        patch_dsv4_bf16_kv()
        from sglang_kunlun.kernels.dsv4_torch_shim import (
            patch_mooncake_coalesce_register,
        )
        patch_mooncake_coalesce_register()
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_dsv4_swa_quant_pack
        patch_dsv4_swa_quant_pack()
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_dsv4_fused_store_cache
        patch_dsv4_fused_store_cache()
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_dsv4_mtp_verify_buffers
        patch_dsv4_mtp_verify_buffers()
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_dsv4_mask_topk_torch
        patch_dsv4_mask_topk_torch()
        from sglang_kunlun.kernels.dsv4_torch_shim import (
            patch_dsv4_c128_page_indices_init,
        )
        patch_dsv4_c128_page_indices_init()
        from sglang_kunlun.kernels.dsv4_torch_shim import (
            patch_deepseekv4_toolcall_detector,
        )
        patch_deepseekv4_toolcall_detector()
        from sglang_kunlun.kernels.dsv4_torch_shim import (
            patch_deepseekv4_reasoning_lazy_close,
        )
        patch_deepseekv4_reasoning_lazy_close()
        from sglang_kunlun.kernels.dsv4_torch_shim import (
            _install_c4a_indexer_forward_context,
        )
        _install_c4a_indexer_forward_context()
    except Exception as exc:  # noqa: BLE001
        logger.warning("kernel_ops: compress plan patch failed: %s", exc)


@register_triton_op("sglang.srt.mem_cache.common", "write_req_to_token_pool_triton")
def write_req_to_token_pool_triton(
    req_to_token_ptr: torch.Tensor,
    req_pool_indices: torch.Tensor,
    prefix_tensors: torch.Tensor,
    pre_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    extend_lens: torch.Tensor,
    out_cache_loc: torch.Tensor,
    req_to_token_ptr_stride: int,
) -> None:
    """Write request token mappings into the request-to-token pool."""

    torch.ops.xspeedgate_ops.write_req_to_token_pool(
        req_to_token_ptr,
        req_pool_indices.to(torch.int32),
        prefix_tensors,
        pre_lens,
        seq_lens,
        extend_lens,
        out_cache_loc.to(torch.int64),
    )


@register_triton_op("sglang.srt.mem_cache.common", "get_last_loc_kernel")
def get_last_loc_kernel(
    req_to_token: torch.Tensor,
    req_pool_indices_tensor: torch.Tensor,
    prefix_lens_tensor: torch.Tensor,
    result: torch.Tensor,
    num_tokens: int,
    req_to_token_stride: int,
    BLOCK_SIZE: int,
) -> None:
    """Return the last cache location for each request prefix."""

    if prefix_lens_tensor.dtype != torch.int64:
        prefix_lens_tensor = prefix_lens_tensor.to(torch.int64)
    loc = torch.ops.xspeedgate_ops.get_last_loc(
        req_to_token, req_pool_indices_tensor[:num_tokens], prefix_lens_tensor[:num_tokens]
    )
    result[:num_tokens].copy_(loc.to(result.dtype))


@register_triton_op(
    "sglang.srt.layers.attention.utils",
    "concat_and_cast_mha_k_kernel",
)
def concat_and_cast_mha_k_kernel(
    k: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    head_cnt: int,
    k_stride0: int,
    k_stride1: int,
    nope_stride0: int,
    nope_stride1: int,
    rope_stride0: int,
    nope_dim: int,
    rope_dim: int,
) -> None:
    """Concatenate and cast MHA key tensors into the destination buffer."""

    torch.ops.xspeedgate_ops.concat_and_cast_mha_k(k, k_nope, k_rope)


@register_triton_op(
    "sglang.srt.layers.attention.utils",
    "seqlens_expand_kernel",
)
def seqlens_expand_kernel(
    extend_seq_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    offsets: torch.Tensor,
    output: torch.Tensor,
    N: int,
    **kwargs,
) -> None:
    """Expand per-request sequence lengths into token positions."""

    extend_seq_lens = extend_seq_lens[:N]
    seq_lens = seq_lens[:N]
    offsets = offsets[:N]
    token_offsets = torch.arange(output.numel(), device=output.device, dtype=output.dtype)
    request_offsets = torch.repeat_interleave(offsets.to(output.dtype), extend_seq_lens)
    starts = (seq_lens - extend_seq_lens + 1).to(output.dtype)
    request_starts = torch.repeat_interleave(starts, extend_seq_lens)
    output.copy_(request_starts + token_offsets - request_offsets)


@register_triton_op(
    "sglang.srt.model_executor.forward_batch_deepseek_mha_mixin",
    "create_chunked_prefix_cache_kv_indices",
)
def create_chunked_prefix_cache_kv_indices(
    req_to_token_ptr: torch.Tensor,
    req_pool_indices_ptr: torch.Tensor,
    chunk_start_idx_ptr: torch.Tensor,
    chunk_seq_lens_ptr: torch.Tensor,
    chunk_cu_seq_lens_ptr: torch.Tensor,
    chunk_kv_indices_ptr: torch.Tensor,
    req_to_token_ptr_stride: int,
) -> None:
    """Create flattened KV indices for chunked prefix cache on Kunlun."""

    batch_size = req_pool_indices_ptr.numel()
    for batch_index in range(batch_size):
        req_pool_index = int(req_pool_indices_ptr[batch_index].item())
        chunk_start = int(chunk_start_idx_ptr[batch_index].item())
        chunk_seq_len = int(chunk_seq_lens_ptr[batch_index].item())
        if chunk_seq_len <= 0:
            continue
        chunk_kv_offset = int(chunk_cu_seq_lens_ptr[batch_index].item())
        chunk_kv_indices_ptr[
            chunk_kv_offset : chunk_kv_offset + chunk_seq_len
        ].copy_(
            req_to_token_ptr[
                req_pool_index, chunk_start : chunk_start + chunk_seq_len
            ].to(chunk_kv_indices_ptr.dtype)
        )


@register_triton_op(
    "sglang.srt.layers.dp_attention",
    "memcpy_triton_kernel",
)
def memcpy_triton_kernel(
    dst: torch.Tensor,
    src: torch.Tensor,
    offset: torch.Tensor,
    sz: torch.Tensor,
    offset_src: bool,
    chunk_size: int,
    BLOCK_SIZE: int,
) -> None:
    """Copy token ranges between tensors for data-parallel attention."""

    torch.ops.xspeedgate_ops.memcpy_token(dst, src, 0, offset, sz, offset_src)


# [Dropped for 0.5.14] ``overlap_utils._resolve_future_token_ids`` no longer
# exists; future-token-id resolution moved to ``FutureMap._resolve_spec_extras``
# (pure torch). This deployment also runs with --disable-overlap-schedule, so
# the path is not exercised. No Triton kernel to replace.


@register_jit_op(
    "sglang.srt.layers.attention.dsv4.metadata_kernel",
    "init_compression_metadata",
)
def init_compression_metadata(
    seq_lens: torch.Tensor,
    positions: torch.Tensor,
    raw_out_loc: torch.Tensor,
    page_table: Optional[torch.Tensor] = None,
    page_size: int = 0,
    compute_page_indices: bool = True,
):
    """Pure-torch replacement for the DSV4 compression-metadata Triton kernel.

    The upstream ``_init_compressed_attn_metadata_kernel`` is a ``triton.jit``
    kernel; the Kunlun triton backend cannot compile it (``PassManager::run
    failed``). This vectorized torch version reproduces the exact kernel logic
    (see ``sglang/srt/layers/attention/dsv4/metadata_kernel.py``).
    """
    device = seq_lens.device
    seq_lens_i64 = seq_lens.to(torch.int64)
    positions_i64 = positions.to(torch.int64)
    raw_out_loc_i64 = raw_out_loc.to(torch.int64)

    # --- c4 ---
    c4_should = (seq_lens_i64 % 4) == 0
    c4_out_loc = torch.where(
        c4_should, raw_out_loc_i64 // 4, torch.zeros_like(raw_out_loc_i64)
    ).to(torch.int64)
    c4_positions = (positions_i64 & (~3)).to(torch.int32)  # noqa: F841 (kernel discards)
    c4_seq_lens_raw = (seq_lens_i64 // 4).to(torch.int32)
    c4_seq_lens_clamp1 = torch.clamp(c4_seq_lens_raw, min=1).to(torch.int32)

    # --- c128 ---
    c128_should = (seq_lens_i64 % 128) == 0
    c128_out_loc = torch.where(
        c128_should, raw_out_loc_i64 // 128, torch.zeros_like(raw_out_loc_i64)
    ).to(torch.int64)
    c128_positions = (positions_i64 & (~127)).to(torch.int32)  # noqa: F841
    c128_seq_lens_raw = (seq_lens_i64 // 128).to(torch.int32)
    c128_seq_lens_clamp1 = torch.clamp(c128_seq_lens_raw, min=1).to(torch.int32)

    c128_page_indices = None
    if compute_page_indices:
        assert page_table is not None and page_size > 0
        bs = seq_lens_i64.shape[0]
        max_pages = page_table.shape[1]
        c128_page_size = page_size // 128
        c128_max_seq_len = c128_page_size * max_pages

        offsets = torch.arange(c128_max_seq_len, device=device, dtype=torch.int64)
        page_idx = offsets // c128_page_size  # [L]
        offset_in_page = offsets % c128_page_size  # [L]

        page_valid = page_idx < max_pages
        page_idx_clamped = torch.where(
            page_valid, page_idx, torch.zeros_like(page_idx)
        )
        # gather page_table[b, page_idx] -> [bs, L]
        pt = page_table.to(torch.int64)
        gathered = pt[:, page_idx_clamped]  # [bs, L]
        gathered = torch.where(
            page_valid.unsqueeze(0), gathered, torch.zeros_like(gathered)
        )
        c_page_indices = gathered * c128_page_size + offset_in_page.unsqueeze(0)

        valid = offsets.unsqueeze(0) < c128_seq_lens_raw.to(torch.int64).unsqueeze(1)
        c_page_indices = torch.where(
            valid, c_page_indices, torch.full_like(c_page_indices, -1)
        )
        c128_page_indices = c_page_indices.to(torch.int32).contiguous()

    return (
        c4_out_loc,
        c4_positions,
        c4_seq_lens_raw,
        c4_seq_lens_clamp1,
        c128_out_loc,
        c128_positions,
        c128_seq_lens_raw,
        c128_seq_lens_clamp1,
        c128_page_indices,
    )


# ---------------------------------------------------------------------------
# KDA (Kimi Delta Attention) linear-attention kernels.
#
# The upstream Triton kernels (fused_recurrent_kda_packed_decode_kernel /
# fused_sigmoid_gating_delta_rule_update_kernel) cannot compile on the Kunlun
# triton backend. Both entry points are replaced by the precompiled
# xspeedgate_ops 1.5.0+ kernels, which implement the same math (verified
# against the upstream Triton source and the XSpeedGate b1629e2 kernels):
#
#   - gate: g = -exp(A_log) * softplus(a + dt_bias)  (KDA: per-K vector),
#     or the safe-gate variant lower_bound * sigmoid(exp(A_log) * x).
#   - recurrence: h *= exp(g); v = (v - h^T k) * sigmoid(b); h += k (x) v;
#     o = h^T q, with q/k l2-normalized (+1e-6) and q scaled.
#
# Layout notes (upstream -> xspeedgate_ops):
#   packed decode state pool [num_slots, HV, V, K] -> initial_state (V-major,
#     same layout, in-place update via Tensor(a!)).
#   sigmoid-gating state pool [num_slots, HV, K, V] -> state with
#     is_h0_transposed=False (K-major, same layout, in-place update).
# Upstream returns (out, initial_state) / o; the XPU ops return only the
# output tensor and mutate the state in place, so the wrappers return the
# caller-visible tensors unchanged.


@register_jit_op(
    "sglang.srt.layers.attention.fla.fused_recurrent",
    "fused_recurrent_kda_packed_decode",
)
def fused_recurrent_kda_packed_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = False,
    lower_bound: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """KDA T=1 packed decode on the Kunlun XPU kernel.

    ``out`` is filled in place by the native op (it writes ``[1, B, HV, V]``),
    then copied into the caller's ``[B, 1, HV, V]`` buffer. Padding slots
    (``state_idx <= 0``) emit zeros and leave the state untouched — matching
    the upstream kernel's ``state_idx < 0`` skip since slot 0 is the pool's
    reserved dummy slot and is never a live request.
    """

    o = torch.ops.xspeedgate_ops.fused_recurrent_kda_packed_decode(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        lower_bound,
        initial_state,
        ssm_state_indices.to(torch.int32),
        scale,
        20.0,  # SOFTPLUS_THRESHOLD, fixed upstream
    )
    # [1, B, HV, V] -> caller-owned [B, 1, HV, V] buffer; return the same
    # (out, initial_state) pair the upstream Python wrapper returns.
    out.copy_(o.transpose(0, 1))
    return out, initial_state


@register_jit_op(
    "sglang.srt.layers.attention.fla.fused_sigmoid_gating_recurrent",
    "fused_sigmoid_gating_delta_rule_update",
)
def fused_sigmoid_gating_delta_rule_update(
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    softplus_beta: float,
    softplus_threshold: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    is_kda: bool = False,
    lower_bound: Optional[float] = None,
    disable_state_update: bool = False,
    intermediate_states_buffer: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
    cache_steps: Optional[int] = None,
    retrieve_parent_token: Optional[torch.Tensor] = None,
    cache_ring: bool = False,
    replayssm_rawv: Optional[torch.Tensor] = None,
    replayssm_rawk: Optional[torch.Tensor] = None,
    replayssm_g: Optional[torch.Tensor] = None,
    replayssm_beta: Optional[torch.Tensor] = None,
):
    """Fused sigmoid-gating delta-rule update (KDA decode + GDN) on the XPU kernel.

    Covers the decode call shape (kda_triton.py TritonKDAKernel.decode with
    ``is_kda=True`` and GDN's decode with ``is_kda=False``). The XPU kernel
    takes q/k/v as contiguous [B, T, H, K]/[B, T, HV, V] and a/b flattened to
    [B*T, ...], so non-contiguous / extra-dim inputs are normalized first.

    Not covered by the XPU kernel (upstream-only features): ``lower_bound``
    (safe gate), the target_verify extras (intermediate-state caching, EAGLE
    tree retrieve_parent_token, ReplaySSM ring write). Those raise rather than
    silently degrade.
    """

    if lower_bound is not None:
        raise NotImplementedError(
            "KDA safe gate (lower_bound) is not implemented in the Kunlun "
            "fused_sigmoid_gating_delta_rule_update kernel."
        )
    if (
        disable_state_update
        or intermediate_states_buffer is not None
        or retrieve_parent_token is not None
        or cache_ring
    ):
        raise NotImplementedError(
            "target-verify extras (intermediate states / EAGLE tree / "
            "ReplaySSM ring) are not implemented in the Kunlun kernel; the "
            "Triton target_verify path must stay on the upstream kernel."
        )

    # Normalize layouts the XPU wrapper accepts: q/k/v contiguous 4D,
    # a/b flattened to 2D over (B, T).
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    B, T = k.shape[0], k.shape[1]
    a_2d = a.reshape(B * T, -1).contiguous() if a.dim() != 2 else a.contiguous()
    b_2d = b.reshape(B * T, -1).contiguous() if b.dim() != 2 else b.contiguous()

    o = torch.ops.xspeedgate_ops.fused_sigmoid_gating_delta_rule_update(
        A_log,
        a_2d,
        dt_bias.reshape(-1).contiguous(),
        q,
        k,
        v,
        b_2d,
        softplus_beta,
        softplus_threshold,
        initial_state_source,
        initial_state_indices.to(torch.int32),
        scale,
        use_qk_l2norm_in_kernel,
        False,  # is_h0_transposed: upstream pool is [HV, K, V] (K-major)
        is_kda,
        cu_seqlens.contiguous() if cu_seqlens is not None else None,
    )
    return o


@register_jit_op("sglang.srt.model_executor.forward_batch_info", "clamp_position")
def clamp_position(seq_lens: torch.Tensor) -> torch.Tensor:
    """Compute non-negative last-token positions from sequence lengths."""

    return torch.clamp((seq_lens - 1), min=0).to(torch.int64)


@register_jit_op("sglang.jit_kernel.hadamard", "hadamard_transform")
def hadamard_transform(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Apply Kunlun Hadamard transform replacement.

    Build the Hadamard matrix via
    ``kunlun_ops.gen_hadamard_matrix`` and apply it with ``kunlun_ops.matmul``,
    instead of the fused ``xspeedgate_ops.hadamard_transform`` op.
    """
    import kunlun_ops

    hidden_size = x.size(-1)
    hm = torch.empty((hidden_size, hidden_size), dtype=x.dtype, device=x.device)
    kunlun_ops.gen_hadamard_matrix(hm, scale)

    original_shape = x.shape
    if len(original_shape) > 2:
        x = x.view(-1, hidden_size)

    out = torch.empty_like(x, dtype=x.dtype, device=x.device)
    kunlun_ops.matmul(x, hm, out, False, True, 1.0, 0.0)

    if len(original_shape) > 2:
        out = out.view(*original_shape)

    return out


@register_jit_op("sglang.jit_kernel.activation", "silu_and_mul")
def silu_and_mul(
    input: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    expert_ids: Optional[torch.Tensor] = None,
    expert_step: int = 1,
) -> torch.Tensor:
    """Kunlun SwiGLU replacement for 0.5.14's JIT silu_and_mul.

    0.5.14 routes ``activation.SiluAndMul.forward_cuda`` through the nvcc-JIT
    ``sglang.jit_kernel.activation.silu_and_mul`` (which fails on Kunlun: nvcc
    11.7 rejects ``-std=c++20``). Replace it with ``kunlun_ops.swiglu``.

    The 0.5.14 signature adds optional ``expert_ids`` / ``expert_step`` for
    filtered MoE activation; the Kunlun SwiGLU op does not support per-expert
    filtering, so assert it is unused on this path.
    """
    import kunlun_ops

    assert expert_ids is None, (
        "Kunlun silu_and_mul does not support expert_ids filtering"
    )
    if out is None:
        out = torch.empty(
            input.shape[:-1] + (input.shape[-1] // 2,),
            device=input.device,
            dtype=input.dtype,
        )
    kunlun_ops.swiglu(x=input, y=out)
    return out


@register_jit_op("sglang.srt.utils.common", "fast_topk")
def fast_topk(values: torch.Tensor, topk: int, dim: int):
    """Patch speculative fast_topk aliases onto a torch implementation on Kunlun."""

    if topk == 1:
        return torch.max(values, dim=dim, keepdim=True)
    return torch.topk(values, topk, dim=dim)


@register_jit_op("sglang.jit_kernel.grouped_topk", "grouped_topk")
def grouped_topk(
    scores: torch.Tensor,
    bias: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    topk: int,
    renormalize: bool,
    scaling_factor: float,
):
    """Kunlun fused sigmoid+grouped-topk+norm (replaces 0.5.14's nvcc-JIT kernel).

    0.5.14's ``select_experts`` routes the CUDA single-group path through
    ``sglang.jit_kernel.grouped_topk.grouped_topk`` which nvcc-JIT compiles
    ``moe/grouped_topk.cuh`` with ``-std=c++20`` (rejected by Kunlun nvcc 11.7).
    Replace it with ``kunlun_ops.moe_sigmoid_group_topk_norm``, returning the
    same ``(topk_values, topk_indices)`` tuple. The block-statistic tensor it
    also computes is discarded here and regenerated in the MoE method.
    """
    try:
        xsg = torch.ops.xspeedgate_ops.glm53_router_sigmoid_topk
    except Exception:
        xsg = None
    if xsg is not None:
        # GLM-5.3 noaux_tc 路由（sigmoid + correction_bias 选 topk + renorm + scaling），
        # 直进直出：跳过 block_statistic 生成与 host 侧输出预分配。
        return xsg(
            scores.float().contiguous(),
            bias.float().contiguous(),
            int(topk),
            bool(renormalize),
            float(scaling_factor),
            False,
        )
    import kunlun_ops

    m_, n_ = scores.shape
    block_statistic = torch.empty(12, n_, dtype=torch.int32, device=scores.device)
    topk_values = torch.empty(m_, topk, dtype=torch.float32, device=scores.device)
    topk_indices = torch.empty(m_, topk, dtype=torch.int32, device=scores.device)
    if m_ == 0:
        return topk_values, topk_indices
    kunlun_ops.moe_sigmoid_group_topk_norm(
        x=scores,
        topk_index=topk_indices,
        norm_score=topk_values,
        block_static=block_statistic,
        bias=bias.float(),
        scale=scaling_factor,
        n_group=num_expert_group,
        topk_group=topk_group,
    )
    return topk_values, topk_indices




@register_triton_op("sglang.srt.mem_cache.utils", "set_mla_kv_buffer_kernel")
def set_mla_kv_buffer_kernel(
    kv_buffer: torch.Tensor,
    cache_k_nope: torch.Tensor,
    cache_k_rope: torch.Tensor,
    loc: torch.Tensor,
    buffer_stride: int,
    nope_stride: int,
    rope_stride: int,
    nope_dim: int,
    rope_dim: int,
    *,
    BLOCK: int,
    **launch_kwargs,
) -> None:
    """Store MLA KV tensors into the paged KV buffer.

    ``**launch_kwargs`` swallows Triton constexprs the call site may add for this
    engine build (e.g. ``DCP_RANK``, used only when decode context-parallel is
    enabled).  They are compile-time constants of the CUDA kernel, not inputs to
    the copy, so ignoring them reproduces the kernel's numerics; the alternative
    was ``TypeError: set_mla_kv_buffer_kernel() got an unexpected keyword
    argument 'DCP_RANK'`` on the first warmup prefill.
    """

    from kunlun_ops import set_mla_kv_buffer_triton as impl

    impl(
        kv_buffer,
        loc,
        cache_k_nope.contiguous().view(cache_k_nope.shape[0], cache_k_nope.shape[-1]),
        cache_k_rope.contiguous().view(cache_k_rope.shape[0], cache_k_rope.shape[-1]),
    )


@register_triton_op("sglang.srt.mem_cache.utils", "get_mla_kv_buffer_kernel")
def get_mla_kv_buffer_kernel(
    kv_buffer: torch.Tensor,
    cache_k_nope: torch.Tensor,
    cache_k_rope: torch.Tensor,
    loc: torch.Tensor,
    buffer_stride: int,
    nope_stride: int,
    rope_stride: int,
    nope_dim: int,
    rope_dim: int,
    **launch_kwargs,
) -> None:
    """Load MLA KV tensors from the paged KV buffer (see the setter above)."""

    torch.ops.xspeedgate_ops.get_mla_kv_buffer(kv_buffer, loc, cache_k_nope, cache_k_rope)


@register_triton_op("sglang.srt.mem_cache.triton_ops.allocator", "alloc_extend_kernel")
def alloc_extend_kernel(
    prefix_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    last_loc: torch.Tensor,
    free_pages: torch.Tensor,
    out_indices: torch.Tensor,
    bs_upper: int,
    page_size: int,
) -> None:
    """Allocate KV cache pages for extend batches."""

    if prefix_lens.dtype != torch.int64:
        prefix_lens = prefix_lens.to(torch.int64)
    if seq_lens.dtype != torch.int64:
        seq_lens = seq_lens.to(torch.int64)
    if last_loc.dtype != torch.int64:
        last_loc = last_loc.to(torch.int64)

    # try:
    #     from sglang.srt.environ import envs

    #     use_fast_alloc_extend = (
    #         getattr(envs, "USE_FAST_ALLOC_EXTEND_KUNLUN", None)
    #         and envs.USE_FAST_ALLOC_EXTEND_KUNLUN.get()
    #     )
    # except Exception:
    #     use_fast_alloc_extend = False

    if 1:
        from torch_xmlir.nn.alloc_extend import Alloc_extend

        alloc_extend_op = Alloc_extend()
        xdnn_out_indices, _ = alloc_extend_op(
            prefix_lens,
            seq_lens,
            last_loc,
            free_pages,
            page_size,
            out_indices.shape[0],
        )
        out_indices.copy_(xdnn_out_indices.to(out_indices.dtype))
        return

    # ret_value = torch.zeros(1, dtype=torch.int64, device=out_indices.device)
    # torch.ops.xspeedgate_ops.alloc_extend(
    #     prefix_lens,
    #     seq_lens,
    #     last_loc,
    #     free_pages,
    #     prefix_lens.shape[0],
    #     page_size,
    #     out_indices.shape[0],
    #     out_indices,
    #     ret_value,
    # )


@register_triton_op("sglang.srt.mem_cache.triton_ops.allocator", "alloc_decode_kernel")
def alloc_decode_kernel(
    seq_lens: torch.Tensor,
    last_loc: torch.Tensor,
    free_pages: torch.Tensor,
    out_indices: torch.Tensor,
    bs_upper: int,
    page_size: int,
) -> None:
    """Allocate KV cache pages for decode batches."""

    # Per xspeedgate_ops _cache.pyi: seq_lens=int64, last_loc=int32,
    # free_page=int64, out_indices=int64. Only last_loc must be int32, and
    # XPU device-side int64->int32 cast is unreliable, so round-trip via CPU.
    def _to_i32(t):
        if t.dtype == torch.int32:
            return t.contiguous()
        return t.detach().cpu().to(torch.int32).to(t.device).contiguous()

    torch.ops.xspeedgate_ops.alloc_decode_kernel(
        seq_lens,
        _to_i32(last_loc),
        free_pages,
        out_indices,
        bs_upper,
        page_size,
        seq_lens.shape[0],
    )


@register_jit_op("sglang.jit_kernel.kvcache", "store_cache")
def store_cache(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    *,
    row_bytes: int = 0,
    num_split: int = 0,
) -> None:
    """Store key and value tensors into paged KV cache."""

    from kunlun_ops import reshape_and_cache

    reshape_and_cache(
        k.contiguous(), v.contiguous(), k_cache, v_cache, indices.to(torch.int32), None, None, 0
    )


def _copy_fused_metadata_fallback(
    cache_seqlens_src: torch.Tensor,
    cu_seqlens_k_src: torch.Tensor,
    page_indices_src: torch.Tensor,
    nsa_cache_seqlens_src: torch.Tensor,
    seqlens_expanded_src: torch.Tensor | None,
    nsa_cu_seqlens_k_src: torch.Tensor,
    real_page_table_src: torch.Tensor | None,
    flashmla_num_splits_src: torch.Tensor | None,
    flashmla_metadata_src: torch.Tensor | None,
    cache_seqlens_dst: torch.Tensor,
    cu_seqlens_k_dst: torch.Tensor,
    page_table_1_dst: torch.Tensor,
    nsa_cache_seqlens_dst: torch.Tensor,
    seqlens_expanded_dst: torch.Tensor | None,
    nsa_cu_seqlens_k_dst: torch.Tensor,
    real_page_table_dst: torch.Tensor | None,
    flashmla_num_splits_dst: torch.Tensor | None,
    flashmla_metadata_dst: torch.Tensor | None,
    forward_mode: int,
    max_len: int,
    max_seqlen_k: int,
    seqlens_expanded_size: int,
) -> None:
    """Copy NSA metadata without invoking CUDA JIT fused kernels."""

    cache_seqlens_dst.copy_(cache_seqlens_src)
    cu_seqlens_k_dst[1:].copy_(cu_seqlens_k_src[1:])

    if forward_mode == 0:
        page_table_1_dst[:, :max_len].copy_(page_indices_src)
        nsa_cache_seqlens_dst.copy_(nsa_cache_seqlens_src)
    elif forward_mode == 1:
        page_table_1_dst[:, :max_seqlen_k].copy_(page_indices_src)
        if seqlens_expanded_dst is not None and seqlens_expanded_src is not None:
            seqlens_expanded_dst.copy_(seqlens_expanded_src)
        nsa_cache_seqlens_dst.copy_(nsa_cache_seqlens_src)
    elif forward_mode == 2:
        rows = page_indices_src.shape[0]
        page_table_1_dst[:rows, :max_seqlen_k].copy_(page_indices_src)
        if seqlens_expanded_dst is not None and seqlens_expanded_src is not None:
            seqlens_expanded_dst[:seqlens_expanded_size].copy_(seqlens_expanded_src)
        nsa_cache_seqlens_dst[:seqlens_expanded_size].copy_(nsa_cache_seqlens_src)

    nsa_cu_seqlens_k_dst[1 : 1 + seqlens_expanded_size].copy_(
        nsa_cu_seqlens_k_src[1 : 1 + seqlens_expanded_size]
    )

    if real_page_table_src is not None and real_page_table_dst is not None:
        rows, cols = real_page_table_src.shape
        real_page_table_dst[:rows, :cols].copy_(real_page_table_src)

    if flashmla_metadata_src is not None and flashmla_metadata_dst is not None:
        flashmla_metadata_dst[: seqlens_expanded_size + 1].copy_(
            flashmla_metadata_src[: seqlens_expanded_size + 1]
        )
    if flashmla_num_splits_src is not None and flashmla_num_splits_dst is not None:
        flashmla_num_splits_dst[: seqlens_expanded_size + 1].copy_(
            flashmla_num_splits_src[: seqlens_expanded_size + 1]
        )


@register_jit_op("sglang.jit_kernel.fused_metadata_copy", "fused_metadata_copy_cuda")
def fused_metadata_copy_cuda(
    cache_seqlens_src: torch.Tensor,
    cu_seqlens_k_src: torch.Tensor,
    page_indices_src: torch.Tensor,
    nsa_cache_seqlens_src: torch.Tensor,
    seqlens_expanded_src: torch.Tensor | None,
    nsa_cu_seqlens_k_src: torch.Tensor,
    real_page_table_src: torch.Tensor | None,
    flashmla_num_splits_src: torch.Tensor | None,
    flashmla_metadata_src: torch.Tensor | None,
    cache_seqlens_dst: torch.Tensor,
    cu_seqlens_k_dst: torch.Tensor,
    page_table_1_dst: torch.Tensor,
    nsa_cache_seqlens_dst: torch.Tensor,
    seqlens_expanded_dst: torch.Tensor | None,
    nsa_cu_seqlens_k_dst: torch.Tensor,
    real_page_table_dst: torch.Tensor | None,
    flashmla_num_splits_dst: torch.Tensor | None,
    flashmla_metadata_dst: torch.Tensor | None,
    forward_mode: int,
    bs: int,
    max_len: int,
    max_seqlen_k: int,
    seqlens_expanded_size: int,
) -> None:
    """Silently fall back from CUDA fused metadata copy on Kunlun."""

    _copy_fused_metadata_fallback(
        cache_seqlens_src,
        cu_seqlens_k_src,
        page_indices_src,
        nsa_cache_seqlens_src,
        seqlens_expanded_src,
        nsa_cu_seqlens_k_src,
        real_page_table_src,
        flashmla_num_splits_src,
        flashmla_metadata_src,
        cache_seqlens_dst,
        cu_seqlens_k_dst,
        page_table_1_dst,
        nsa_cache_seqlens_dst,
        seqlens_expanded_dst,
        nsa_cu_seqlens_k_dst,
        real_page_table_dst,
        flashmla_num_splits_dst,
        flashmla_metadata_dst,
        forward_mode,
        max_len,
        max_seqlen_k,
        seqlens_expanded_size,
    )


@register_jit_op("sglang.jit_kernel.fused_metadata_copy", "fused_metadata_copy_multi_cuda")
def fused_metadata_copy_multi_cuda(
    cache_seqlens_src: torch.Tensor,
    cu_seqlens_k_src: torch.Tensor,
    page_indices_src: torch.Tensor,
    nsa_cache_seqlens_src: torch.Tensor,
    nsa_cu_seqlens_k_src: torch.Tensor,
    real_page_table_src: torch.Tensor | None,
    flashmla_num_splits_src: torch.Tensor | None,
    flashmla_metadata_src: torch.Tensor | None,
    cache_seqlens_dst0: torch.Tensor,
    cu_seqlens_k_dst0: torch.Tensor,
    page_table_1_dst0: torch.Tensor,
    nsa_cache_seqlens_dst0: torch.Tensor,
    nsa_cu_seqlens_k_dst0: torch.Tensor,
    real_page_table_dst0: torch.Tensor | None,
    flashmla_num_splits_dst0: torch.Tensor | None,
    flashmla_metadata_dst0: torch.Tensor | None,
    cache_seqlens_dst1: torch.Tensor,
    cu_seqlens_k_dst1: torch.Tensor,
    page_table_1_dst1: torch.Tensor,
    nsa_cache_seqlens_dst1: torch.Tensor,
    nsa_cu_seqlens_k_dst1: torch.Tensor,
    real_page_table_dst1: torch.Tensor | None,
    flashmla_num_splits_dst1: torch.Tensor | None,
    flashmla_metadata_dst1: torch.Tensor | None,
    cache_seqlens_dst2: torch.Tensor,
    cu_seqlens_k_dst2: torch.Tensor,
    page_table_1_dst2: torch.Tensor,
    nsa_cache_seqlens_dst2: torch.Tensor,
    nsa_cu_seqlens_k_dst2: torch.Tensor,
    real_page_table_dst2: torch.Tensor | None,
    flashmla_num_splits_dst2: torch.Tensor | None,
    flashmla_metadata_dst2: torch.Tensor | None,
    bs: int,
    max_len: int,
    seqlens_expanded_size: int,
) -> None:
    """Silently copy multi-backend NSA metadata without CUDA JIT."""

    for dst in (
        (
            cache_seqlens_dst0,
            cu_seqlens_k_dst0,
            page_table_1_dst0,
            nsa_cache_seqlens_dst0,
            nsa_cu_seqlens_k_dst0,
            real_page_table_dst0,
            flashmla_num_splits_dst0,
            flashmla_metadata_dst0,
        ),
        (
            cache_seqlens_dst1,
            cu_seqlens_k_dst1,
            page_table_1_dst1,
            nsa_cache_seqlens_dst1,
            nsa_cu_seqlens_k_dst1,
            real_page_table_dst1,
            flashmla_num_splits_dst1,
            flashmla_metadata_dst1,
        ),
        (
            cache_seqlens_dst2,
            cu_seqlens_k_dst2,
            page_table_1_dst2,
            nsa_cache_seqlens_dst2,
            nsa_cu_seqlens_k_dst2,
            real_page_table_dst2,
            flashmla_num_splits_dst2,
            flashmla_metadata_dst2,
        ),
    ):
        _copy_fused_metadata_fallback(
            cache_seqlens_src,
            cu_seqlens_k_src,
            page_indices_src,
            nsa_cache_seqlens_src,
            None,
            nsa_cu_seqlens_k_src,
            real_page_table_src,
            flashmla_num_splits_src,
            flashmla_metadata_src,
            dst[0],
            dst[1],
            dst[2],
            dst[3],
            None,
            dst[4],
            dst[5],
            dst[6],
            dst[7],
            0,
            max_len,
            max_len,
            seqlens_expanded_size,
        )


@register_triton_op(
    "sglang.srt.speculative.multi_layer_eagle_utils",
    "rotate_input_ids_kernel",
)
def rotate_input_ids_kernel(
    input_ids: torch.Tensor,
    extend_start_loc: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    topk_index: torch.Tensor,
    select_index: torch.Tensor | None,
    *,
    BLOCK_SIZE: int,
) -> None:
    """Rotate Eagle draft input ids according to selected top-k indices."""

    if input_ids.dtype != torch.int64:
        input_ids = input_ids.to(torch.int64)
    if extend_seq_lens.dtype != torch.int64:
        extend_seq_lens = extend_seq_lens.to(torch.int64)
    if topk_index.dtype != torch.int64:
        topk_index = topk_index.to(torch.int64)
    torch.ops.xspeedgate_ops.rotate_input_ids_triton(
        input_ids,
        extend_start_loc,
        extend_seq_lens,
        topk_index,
        select_index=select_index,
    )


@register_triton_op(
    "sglang.srt.speculative.triton_ops.multi_layer_eagle",
    "assign_hidden_states_pool_triton",
    metadata={"call_style": "direct"},
)
@register_jit_op(
    "sglang.srt.speculative.multi_layer_eagle_utils",
    "assign_hidden_states_pool_triton",
)
def assign_hidden_states_pool_triton(
    hidden_states: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_hidden_states_pool: torch.Tensor,
    pool_size: int,
    num_seqs: int,
    extend_seq_lens: torch.Tensor,
    extend_start_loc: torch.Tensor,
) -> None:
    """Assign draft hidden states into the request hidden-state pool."""

    # pool_capacity = req_to_hidden_states_pool.shape[0]
    # for req in range(num_seqs):
    #     pool_idx = req_pool_indices[req]
    #     if pool_idx < 0 or pool_idx >= pool_capacity:
    #         continue
    #     extend_len = extend_seq_lens[req]
    #     start_loc = extend_start_loc[req]
    #     end_loc = start_loc + extend_len
    #     req_to_hidden_states_pool[pool_idx, :pool_size, :].copy_(
    #         hidden_states[end_loc - pool_size : end_loc, :]
    #     )

    pool_capacity = req_to_hidden_states_pool.shape[0]
    active_req_pool_indices = req_pool_indices[:num_seqs].to(torch.int64)
    write_req_pool_indices = active_req_pool_indices + 1
    valid_mask = (write_req_pool_indices >= 0) & (write_req_pool_indices < pool_capacity)
    if not bool(valid_mask.all().item()):
        valid_req_indices = torch.nonzero(valid_mask, as_tuple=False).flatten()
        logger.debug(
            "assign_hidden_states_pool filters out-of-range req_pool_indices: "
            "pool_capacity=%s, num_seqs=%s, "
            "invalid_req_indices=%s, invalid_pool_indices=%s",
            pool_capacity,
            num_seqs,
            torch.nonzero(~valid_mask, as_tuple=False).flatten().detach().cpu().tolist(),
            active_req_pool_indices[~valid_mask].detach().cpu().tolist(),
        )
        active_req_pool_indices = active_req_pool_indices[valid_req_indices].contiguous()
        write_req_pool_indices = write_req_pool_indices[valid_req_indices].contiguous()
        extend_seq_lens = extend_seq_lens[:num_seqs][valid_req_indices].contiguous()
        extend_start_loc = extend_start_loc[:num_seqs][valid_req_indices].contiguous()
        num_seqs = active_req_pool_indices.numel()

    if num_seqs == 0:
        return

    for req in range(num_seqs):
        pool_idx = write_req_pool_indices[req]
        extend_len = extend_seq_lens[req]
        start_loc = extend_start_loc[req]
        end_loc = start_loc + extend_len
        req_to_hidden_states_pool[pool_idx, :pool_size, :].copy_(
            hidden_states[end_loc - pool_size : end_loc, :]
        )


@register_triton_op(
    "sglang.srt.speculative.triton_ops.multi_layer_eagle",
    "rotate_input_ids_triton",
    metadata={"call_style": "direct"},
)
def rotate_input_ids_triton(
    input_ids: torch.Tensor,
    extend_start_loc: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    topk_index: torch.Tensor,
    select_index: torch.Tensor | None = None,
):
    """Rotate draft input ids without launching the upstream Triton kernel."""

    batch_size = extend_seq_lens.shape[0]
    token_ids = topk_index.reshape(-1)[:batch_size]
    for pid in range(batch_size):
        start = int(extend_start_loc[pid].item())
        seq_len = int(extend_seq_lens[pid].item())
        if seq_len <= 0:
            continue
        if seq_len > 1:
            input_ids[start : start + seq_len - 1].copy_(
                input_ids[start + 1 : start + seq_len].clone()
            )
        if select_index is not None:
            last_pos = int(select_index[pid].item())
        else:
            last_pos = start + seq_len - 1
        input_ids[last_pos] = token_ids[pid].to(input_ids.dtype)
    return input_ids


@register_triton_op(
    "sglang.srt.speculative.multi_layer_eagle_utils",
    "assign_new_state_kernel",
)
def assign_new_state_kernel(
    old_input_ids: torch.Tensor,
    old_positions: torch.Tensor,
    old_hidden_states: torch.Tensor,
    old_out_cache_loc: torch.Tensor,
    old_extend_seq_lens: torch.Tensor,
    old_extend_start_loc: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    out_cache_loc: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    extend_start_loc: torch.Tensor,
    next_token_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    padding_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    req_to_hidden_states_pool: torch.Tensor,
    step: int,
    stride_hidden_seq: int,
    stride_hidden_dim: int,
    stride_pool_req: int,
    stride_pool_step: int,
    stride_pool_dim: int,
    stride_req_token_0: int,
    stride_req_token_1: int,
    *,
    HIDDEN_DIM: int,
    BLOCK_SEQ: int,
    BLOCK_HID: int,
    grid: tuple[int, ...] | None = None,
) -> None:
    """Build the next Eagle draft state tensors from the previous state."""

    num_seqs = grid[0] if grid is not None else old_extend_seq_lens.numel()
    num_seqs = int(num_seqs)
    max_num_seqs = old_extend_seq_lens.shape[0]
    old_extend_len = old_input_ids.shape[0] // max_num_seqs
    new_extend_len = old_extend_len + 1
    hidden_dim = old_hidden_states.shape[1]
    device = old_input_ids.device

    extend_seq_lens[:num_seqs].fill_(new_extend_len)
    extend_start_loc[:num_seqs].copy_(
        old_extend_start_loc[:num_seqs]
        + torch.arange(num_seqs, dtype=old_extend_start_loc.dtype, device=device)
    )

    old_ids = old_input_ids[: num_seqs * old_extend_len].view(num_seqs, old_extend_len)
    old_pos = old_positions[: num_seqs * old_extend_len].view(num_seqs, old_extend_len)
    old_cache = old_out_cache_loc[: num_seqs * old_extend_len].view(num_seqs, old_extend_len)
    old_hidden = old_hidden_states[: num_seqs * old_extend_len].view(
        num_seqs, old_extend_len, hidden_dim
    )

    new_ids = input_ids[: num_seqs * new_extend_len].view(num_seqs, new_extend_len)
    new_pos = positions[: num_seqs * new_extend_len].view(num_seqs, new_extend_len)
    new_cache = out_cache_loc[: num_seqs * new_extend_len].view(num_seqs, new_extend_len)
    new_hidden = hidden_states[: num_seqs * new_extend_len].view(
        num_seqs, new_extend_len, hidden_dim
    )

    new_ids[:, :old_extend_len].copy_(old_ids)
    token_ids = next_token_ids[:num_seqs, 0] if next_token_ids.dim() > 1 else next_token_ids[:num_seqs]
    insert_pos = (old_extend_len - padding_lens[:num_seqs]).long().unsqueeze(1)
    new_ids.scatter_(1, insert_pos, token_ids.unsqueeze(1).to(new_ids.dtype))

    new_pos[:, 1:].copy_(old_pos)
    new_pos[:, 0] = (old_pos[:, 0] - 1).clamp(min=0)

    new_cache[:, 1:].copy_(old_cache)
    req_indices = req_pool_indices[:num_seqs].long()
    token_cols = (seq_lens[:num_seqs] - old_extend_len - 1).long()
    valid = token_cols >= 0
    first_locs = req_to_token[req_indices, token_cols.clamp(min=0)]
    new_cache[:, 0] = torch.where(valid, first_locs, new_cache[:, 0])

    new_hidden[:, 1:, :].copy_(old_hidden)
    new_hidden[:, 0, :].copy_(req_to_hidden_states_pool[req_indices + 1, -(step + 1)])


@register_triton_op(
    "sglang.srt.speculative.triton_ops.multi_layer_eagle",
    "assign_new_state_triton",
    metadata={"call_style": "direct"},
)
def assign_new_state_triton(
    next_token_ids: torch.Tensor,
    old_input_ids: torch.Tensor,
    old_positions: torch.Tensor,
    old_hidden_states: torch.Tensor,
    old_out_cache_loc: torch.Tensor,
    old_extend_seq_lens: torch.Tensor,
    old_extend_start_loc: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    out_cache_loc: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    extend_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    padding_lens: torch.Tensor,
    num_seqs: int,
    step: int,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    req_to_hidden_states_pool: torch.Tensor,
) -> None:
    """Direct replacement for the v0.5.14 draft-extend graph state updater."""

    assign_new_state_kernel(
        old_input_ids,
        old_positions,
        old_hidden_states,
        old_out_cache_loc,
        old_extend_seq_lens,
        old_extend_start_loc,
        input_ids,
        positions,
        hidden_states,
        out_cache_loc,
        extend_seq_lens,
        extend_start_loc,
        next_token_ids,
        seq_lens,
        padding_lens,
        req_pool_indices,
        req_to_token,
        req_to_hidden_states_pool,
        step,
        old_hidden_states.stride(0),
        old_hidden_states.stride(1),
        req_to_hidden_states_pool.stride(0),
        req_to_hidden_states_pool.stride(1),
        req_to_hidden_states_pool.stride(2),
        req_to_token.stride(0),
        req_to_token.stride(1),
        HIDDEN_DIM=hidden_states.shape[1],
        BLOCK_SEQ=8,
        BLOCK_HID=64,
        grid=(num_seqs,),
    )


@register_triton_op(
    "sglang.srt.speculative.triton_ops.cache_locs",
    "assign_draft_cache_locs_contiguous",
)
def assign_draft_cache_locs_page_size_1(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    seq_lens: torch.Tensor,
    out_cache_loc: torch.Tensor,
    pool_len: int,
    topk: int,
    speculative_num_steps: int,
    *,
    grid=None,
) -> None:
    """Use the same cache-slot implementation for the legacy import path."""
    from sglang_kunlun.kernels.mtp_hook import assign_draft_cache_locs_contiguous

    assign_draft_cache_locs_contiguous(
        req_pool_indices,
        req_to_token,
        seq_lens,
        out_cache_loc,
        pool_len,
        topk,
        speculative_num_steps,
        grid=grid,
    )


# [Dropped for 0.5.14] ``fill_new_verified_id`` no longer exists upstream; the
# verified-id flow moved to ``FutureMap._resolve_spec_extras`` (pure torch) in
# ``sglang.srt.managers.overlap_utils`` and is not a Triton kernel. No XPU
# replacement needed.


@register_triton_op("sglang.srt.speculative.triton_ops.eagle", "fill_bonus_tokens")
def fill_bonus_tokens(
    accept_tokens: torch.Tensor,
    accept_lens: torch.Tensor,
    bonus_tokens: torch.Tensor,
    accept_stride: int,
) -> None:
    """Fill speculative bonus tokens without launching the upstream Triton kernel."""

    num_tokens = accept_lens.numel()
    if num_tokens == 0:
        return
    row_ids = torch.arange(num_tokens, device=accept_tokens.device, dtype=torch.int64)
    col_ids = accept_lens.to(torch.int64) - 1
    bonus_tokens[:num_tokens].copy_(
        accept_tokens[row_ids, col_ids].to(bonus_tokens.dtype)
    )


@register_triton_op("sglang.srt.speculative.triton_ops.eagle", "fill_accept_out_cache_loc")
def fill_accepted_out_cache_loc(
    accept_index: torch.Tensor,
    out_cache_loc: torch.Tensor,
    accepted_out_cache_loc: torch.Tensor,
    size_upper: int,
) -> None:
    """Collect accepted output cache locations from draft indices.

    0.5.14 renamed the upstream Triton kernel to ``fill_accept_out_cache_loc``
    (in ``sglang.srt.speculative.triton_ops.eagle``).
    """

    valid_indices = accept_index[accept_index != -1]
    if valid_indices.numel() > 0:
        accepted_out_cache_loc[: valid_indices.shape[0]] = out_cache_loc[valid_indices]


@register_triton_op(
    "sglang.srt.speculative.triton_ops.cache_locs",
    "generate_draft_decode_kv_indices",
)
def generate_draft_decode_kv_indices(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    paged_kernel_lens: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    positions: torch.Tensor,
    pool_len: int,
    kv_indices_stride: int,
    kv_indptr_stride: int,
    bs_upper: int,
    iter_upper: int,
    num_tokens_upper: int,
    page_size: int,
    *,
    grid: tuple[int, ...] | None = None,
) -> None:
    """Build draft-decode KV indices for the split v0.5.14 cache-locs op."""

    if grid is None:
        raise ValueError("generate_draft_decode_kv_indices requires Triton-style grid")
    num_steps, num_seqs, topk = int(grid[0]), int(grid[1]), int(grid[2])
    req_indices = req_pool_indices[:num_seqs].long()
    seq_lens = paged_kernel_lens[:num_seqs].long()
    pos = positions[: num_seqs * topk].long()

    for iters0 in range(num_steps):
        iters = iters0 + 1
        kv_indices_row = kv_indices[iters0]
        kv_indptr_row = kv_indptr[iters0]
        cum_seq_len = 0
        for bid in range(num_seqs):
            seq_len = int(seq_lens[bid].item())
            token_pool = req_to_token[req_indices[bid]]
            for topk_id in range(topk):
                kv_offset = cum_seq_len * topk + bid * iters * topk + topk_id * (
                    seq_len + iters
                )
                if seq_len > 0:
                    kv_indices_row[kv_offset : kv_offset + seq_len].copy_(
                        token_pool[:seq_len].to(kv_indices_row.dtype)
                    )
                extend_offset = torch.arange(iters, device=kv_indices.device)
                if page_size == 1 or topk == 1:
                    start = seq_len + topk_id * num_steps
                else:
                    last_page_len = seq_len % page_size
                    num_new_pages_per_topk = (
                        last_page_len + num_steps + page_size - 1
                    ) // page_size
                    prefix_base = seq_len // page_size * page_size
                    start = (
                        prefix_base
                        + topk_id * num_new_pages_per_topk * page_size
                        + last_page_len
                    )
                kv_indices_row[
                    kv_offset + seq_len : kv_offset + seq_len + iters
                ].copy_(token_pool[start + extend_offset].to(kv_indices_row.dtype))
            cum_seq_len += seq_len

        kv_indptr_row[0] = 0
        for zid in range(1, num_seqs * topk + 1):
            base = int(pos[:zid].sum().item())
            kv_indptr_row[zid] = base + zid * iters


@register_triton_op("sglang.srt.speculative.triton_ops.cache_locs", "assign_extend_cache_locs")
def assign_extend_cache_locs(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    start_offset: torch.Tensor,
    end_offset: torch.Tensor,
    out_cache_loc: torch.Tensor,
    pool_len: int,
    bs_upper: int,
) -> None:
    """Assign cache locations for accepted extended tokens.

    0.5.14 moved this Triton kernel to
    ``sglang.srt.speculative.triton_ops.cache_locs`` (wrapped by
    ``assign_extend_cache_locs_func``).
    """

    batch_size = req_pool_indices.shape[0]
    draft_token_num = out_cache_loc.numel() // batch_size if batch_size > 0 else 0
    result = torch.ops.xspeedgate_ops.assign_extend_cache_locs(
        req_pool_indices,
        req_to_token,
        start_offset,
        end_offset,
        batch_size,
        draft_token_num,
    )
    out_cache_loc.copy_(result.to(out_cache_loc.dtype))


# [Dropped for 0.5.14] ``spec_utils.create_extend_after_decode_spec_info`` was
# removed upstream; the extend-after-decode setup is inlined with torch ops in
# the modern EAGLE v2 pipeline. No Triton kernel to replace.


@register_triton_op("sglang.srt.speculative.triton_ops.cache_locs", "assign_req_to_token_pool")
@register_triton_op("sglang.srt.speculative.spec_utils", "assign_req_to_token_pool")
def assign_req_to_token_pool(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    start_offset: torch.Tensor,
    end_offset: torch.Tensor,
    out_cache_loc: torch.Tensor,
    pool_len: int,
    bs_upper: int,
) -> None:
    """Write accepted cache locations into the request token pool."""

    batch_size = req_pool_indices.shape[0]
    if out_cache_loc.dtype != req_to_token.dtype:
        out_cache_loc = out_cache_loc.to(req_to_token.dtype)
    torch.ops.xspeedgate_ops.assign_req_to_token_pool(
        req_pool_indices.to(torch.int32),
        req_to_token,
        start_offset.to(torch.int32),
        end_offset.to(torch.int32),
        out_cache_loc,
        pool_len,
        batch_size,
    )


@register_triton_op("sglang.srt.speculative.spec_utils", "align_evict_mask_to_page_size")
def align_evict_mask_to_page_size(
    seq_lens: torch.Tensor,
    evict_mask: torch.Tensor,
    page_size: int,
    num_draft_tokens: int,
    BLOCK_SIZE: int,
) -> None:
    """Keep partial pages from being evicted in Eagle verification."""

    torch.ops.xspeedgate_ops.align_evict_mask_to_page_size(
        seq_lens,
        evict_mask,
        page_size,
        num_draft_tokens,
        BLOCK_SIZE,
    )


@register_jit_op("sglang.srt.speculative.triton_ops.gather_spec_extras", "gather_spec_extras")
def gather_spec_extras(
    indices: torch.Tensor,
    topk_p_buf: torch.Tensor,
    topk_index_buf: torch.Tensor,
    output_tokens_buf: torch.Tensor,
    hidden_states_buf: torch.Tensor | None,
):
    """Torch row-gather replacement for speculative extras on Kunlun."""

    indices = indices.to(torch.long).contiguous()
    topk_p = topk_p_buf[indices].contiguous()
    topk_index = topk_index_buf[indices].contiguous()
    bonus_tokens = output_tokens_buf[indices].contiguous()
    hidden_states = (
        hidden_states_buf[indices].contiguous()
        if hidden_states_buf is not None
        else None
    )
    return topk_p, topk_index, bonus_tokens, hidden_states


@register_jit_op("sglang.srt.speculative.reject_sampling", "chain_speculative_sampling_triton")
def chain_speculative_sampling_triton(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    threshold_single: float,
    threshold_acc: float,
    deterministic: bool,
) -> None:
    """Torch replacement for chain speculative rejection sampling on Kunlun."""

    batch_size, num_slots = candidates.shape
    vocab_size = target_probs.shape[-1]
    for bid in range(batch_size):
        root_global_idx = int(retrive_index[bid, 0].item())
        accept_index[bid, 0] = root_global_idx
        last_accepted_global_idx = root_global_idx
        num_accept = 0
        cur_prob_row = 0
        continue_verifying = True

        step = 1
        while step < num_slots and continue_verifying:
            draft_token = int(candidates[bid, step].item())
            p = target_probs[bid, cur_prob_row, draft_token]
            q = draft_probs[bid, cur_prob_row, draft_token]
            coin = uniform_samples[bid, step - 1]
            if bool((coin * q < p).item()):
                num_accept += 1
                cur_prob_row = step
                predicts[last_accepted_global_idx] = draft_token
                curr_global_idx = int(retrive_index[bid, step].item())
                accept_index[bid, num_accept] = curr_global_idx
                last_accepted_global_idx = curr_global_idx
                step += 1
            else:
                continue_verifying = False

        accept_token_num[bid] = num_accept

        target_row = target_probs[bid, cur_prob_row]
        if continue_verifying:
            residual = target_row
        else:
            residual = torch.clamp(target_row - draft_probs[bid, cur_prob_row], min=0)

        norm_sum = residual.sum()
        if bool((norm_sum <= 0).item()):
            final_token = vocab_size - 1
        else:
            threshold = uniform_samples_for_final_sampling[bid] * norm_sum
            above = torch.cumsum(residual, dim=0) > threshold
            if bool(above.any().item()):
                final_token = int(torch.argmax(above.to(torch.int32)).item())
            else:
                final_token = vocab_size - 1
        predicts[last_accepted_global_idx] = final_token


@register_triton_op(
    "sglang.srt.model_executor.triton_ops.position",
    "compute_position_kernel",
)
def compute_position_kernel(
    positions: torch.Tensor,
    extend_start_loc: torch.Tensor,
    extend_prefix_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    has_prefix: bool,
) -> None:
    """Compute token positions and extend start locations for a batch."""

    prefix_lens = extend_prefix_lens if has_prefix else torch.empty(0, device=extend_seq_lens.device, \
            dtype=extend_seq_lens.dtype)
    out_positions, out_start_loc = torch.ops.xspeedgate_ops.compute_position_kernel(
        prefix_lens, extend_seq_lens, positions.numel()
    )
    positions.copy_(out_positions.to(positions.dtype))
    extend_start_loc.copy_(out_start_loc.to(extend_start_loc.dtype))


@register_jit_op("sglang.jit_kernel.rope", "apply_rope_with_cos_sin_cache_inplace")
def apply_rope_with_cos_sin_cache_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    is_neox: bool,
    rope_dim: int = 0,
    fused_args: object | None = None,
) -> None:
    """Apply RoPE in-place using Kunlun's flashinfer-compatible op."""

    if fused_args is not None:
        raise NotImplementedError("fused_args is not supported on Kunlun RoPE")

    rope_dim = rope_dim or cos_sin_cache.shape[-1]
    head_size = q.shape[-1]
    q_rot, k_rot = torch.ops.xspeedgate_ops.flashinfer_rotary_embedding(
        positions=positions.flatten(),
        rotary_dim=rope_dim,
        head_size=head_size,
        cos_sin_cache=cos_sin_cache.to(q.dtype),
        is_neox_style=is_neox,
        query=q,
        key=k,
        offsets=None,
    )
    q.copy_(q_rot.reshape_as(q))
    k.copy_(k_rot.reshape_as(k))


@register_triton_op(
    "sglang.srt.layers.attention.dsa.index_buf_accessor",
    "_get_k_triton_kernel",
)
def _get_k_triton_kernel(
    buf: torch.Tensor,
    page_indices: torch.Tensor,
    out: torch.Tensor,
    seq_len: int,
    page_size: int,
    buf_numel_per_page: int,
    index_head_dim: int,
    *,
    BLOCK_SIZE: int,
) -> None:
    """_get_k_triton_kernel"""
    result = torch.ops.xspeedgate_ops.get_k_kernel(
        buf, page_indices, seq_len, page_size, buf_numel_per_page, index_head_dim
    )
    out.copy_(result.to(out.dtype))


@register_triton_op(
    "sglang.srt.layers.attention.dsa.index_buf_accessor",
    "_get_s_triton_kernel",
)
def _get_s_triton_kernel(
    buf: torch.Tensor,
    page_indices: torch.Tensor,
    out: torch.Tensor,
    seq_len: int,
    page_size: int,
    buf_numel_per_page: int,
    s_offset_in_page: int,
) -> None:
    """_get_s_triton_kernel"""
    result = torch.ops.xspeedgate_ops.get_s_kernel(
        buf, page_indices, seq_len, page_size, buf_numel_per_page, s_offset_in_page
    )
    out.copy_(result.to(out.dtype))


@register_triton_op(
    "sglang.srt.layers.attention.dsa.index_buf_accessor",
    "_set_k_and_s_triton_kernel",
)
def _set_k_and_s_triton_kernel(
    buf_fp8: torch.Tensor,
    buf_fp32: torch.Tensor,
    loc: torch.Tensor,
    index_k: torch.Tensor,
    index_k_scale: torch.Tensor,
    index_k_ptr_stride_0: int,
    *,
    PAGE_SIZE: int,
    BUF_NUMEL_PER_PAGE: int,
    NUM_K_ELEMS_PER_TOKEN: int,
    S_OFFSET_NBYTES_IN_PAGE: int,
) -> None:
    """_set_k_and_s_triton_kernel"""
    from kunlun_ops import set_k_and_s_triton

    set_k_and_s_triton(
        buf=buf_fp8.view(torch.uint8).contiguous(),
        loc=loc.to(torch.int64),
        index_k=index_k.contiguous(),
        index_k_scale=index_k_scale.contiguous(),
        page_size=PAGE_SIZE,
    )


@register_triton_op(
    "sglang.srt.layers.attention.dsa.triton_kernel",
    "_act_quant_kernel",
)
def _act_quant_kernel(
    x: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    M: int,
    N: int,
    *,
    group_size: int,
    round_scale: bool,
    BLOCK_M: int,
    BLOCK_N: int,
    **kwargs,
) -> None:
    """act_quant kernel replacement."""

    x_blocks = x.view(-1, group_size)
    scale = x_blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-10)
    y.copy_((x_blocks / scale * 448.0).to(y.dtype).view_as(y))
    s.copy_(scale.view_as(s).to(s.dtype))


@register_triton_op(
    "sglang.srt.layers.quantization.int8_kernel",
    "_per_token_quant_int8",
)
def _per_token_quant_int8(
    x: torch.Tensor,
    x_q: torch.Tensor,
    scales: torch.Tensor,
    x_sum: torch.Tensor | None,
    *,
    stride_x: int,
    stride_xq: int,
    N: int,
    CAL_SUM: bool,
    BLOCK: int,
    **kwargs,
) -> None:
    """per-token int8 quantization kernel replacement."""

    assert not CAL_SUM, "per_token_quant_int8: cal_sum is not supported on Kunlun."
    # 算子接入 r2(20261119, wheel 4e83327):per-token 版本只在小 M 占优
    # (M≤8 端到端 3.3-3.4×;M≥32 quant2d 更快)——M≤8 走 fused,否则原 quant2d 链。
    # fused 参数顺序 (out=x_q, input=x, scales),结果原地写入,无 tmp_scales/copy_;
    # scales 须 fp32;语义=absmax(非 absmax/127,与 kunlun_ops 一致)。
    try:
        m = int(x.shape[0])
        if (m <= 8 and x.is_contiguous() and x_q.is_contiguous()
                and scales.dtype == torch.float32):
            x2d = x.reshape(-1, x.shape[-1])
            q2d = x_q.reshape(-1, x_q.shape[-1])
            s1d = scales.reshape(-1)
            torch.ops.xspeedgate_ops.fused_per_token_quant_int8(q2d, x2d, s1d)
            if scales.data_ptr() != s1d.data_ptr():
                scales.copy_(s1d.view_as(scales))
            if x_sum is not None:
                raise NotImplementedError(
                    "per_token_quant_int8: cal_sum is not supported on Kunlun.")
            return
    except Exception:
        pass
    import kunlun_ops

    # quant2d accepts the caller's FP32 [M, 1] scale buffer as a flat view.
    if (
        x.ndim == 2
        and int(x.shape[0]) > 8
        and scales.dtype == torch.float32
        and scales.device == x.device
        and scales.is_contiguous()
        and scales.numel() == x.shape[0]
    ):
        kunlun_ops.quant2d(x, x_q, scales.view(-1), force_sdnn=True)
    else:
        tmp_scales = torch.empty(x.shape[:-1], dtype=scales.dtype, device=x.device)
        kunlun_ops.quant2d(x, x_q, tmp_scales, force_sdnn=True)
        scales.copy_(tmp_scales.view_as(scales))
    if x_sum is not None:
        raise NotImplementedError("per_token_quant_int8: cal_sum is not supported on Kunlun.")


@register_triton_op(
    "sglang.srt.layers.quantization.int8_kernel",
    "_per_token_group_quant_int8",
)
def _per_token_group_quant_int8(
    y: torch.Tensor,
    y_q: torch.Tensor,
    y_s: torch.Tensor,
    y_stride: int,
    N: int,
    eps: float,
    *,
    int8_min: int,
    int8_max: int,
    BLOCK: int,
    **kwargs,
) -> None:
    """per-token-group int8 quantization kernel replacement."""

    raise NotImplementedError("per_token_group_quant_int8 is not supported on Kunlun.")


@register_jit_op(
    "sglang.srt.layers.quantization.int8_kernel",
    "sglang_per_token_group_quant_int8",
)
def sglang_per_token_group_quant_int8(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    dtype: torch.dtype = torch.int8,
    enable_v2: Optional[bool] = None,
):
    """sglang_per_token_group_quant_int8"""
    raise NotImplementedError("sglang_per_token_group_quant_int8 is not supported on Kunlun.")


@register_triton_op(
    "sglang.srt.layers.quantization.int8_kernel",
    "_w8a8_block_int8_matmul",
)
def _w8a8_block_int8_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    M: int,
    N: int,
    K: int,
    group_n: int,
    group_k: int,
    stride_am: int,
    stride_ak: int,
    stride_bk: int,
    stride_bn: int,
    stride_cm: int,
    stride_cn: int,
    stride_As_m: int,
    stride_As_k: int,
    stride_Bs_k: int,
    stride_Bs_n: int,
    *,
    BLOCK_SIZE_M: int,
    BLOCK_SIZE_N: int,
    BLOCK_SIZE_K: int,
    GROUP_SIZE_M: int,
    **kwargs,
) -> None:
    """w8a8 block int8 matmul kernel replacement."""

    raise NotImplementedError("w8a8_block_int8_matmul is not supported on Kunlun.")


# ============================================================================
# DSV4 tvm_ffi JIT kernel replacements (pure PyTorch)
# All shim implementations live in dsv4_torch_shim.py; registered here so
# they are patched into the upstream sglang.jit_kernel.dsv4.* modules at
# kernel_ops.install() time.
# ============================================================================

from sglang_kunlun.kernels.dsv4_torch_shim import (  # noqa: E402
    _fused_q_norm_rope_torch,
    _fused_k_norm_rope_flashmla_torch,
    _fused_k_norm_rope_flashmla_kunlun,
    _fused_rope_inplace_torch,
    _fused_rope_inplace_kunlun,
    _fused_norm_rope_inplace_torch,
    _fused_norm_rope_inplace_kunlun,
    _fused_q_indexer_rope_hadamard_quant_torch,
    _fused_q_indexer_rope_hadamard_quant_kunlun,
    _compress_forward_torch,
    _compress_norm_rope_store_torch,
    _compress_norm_rope_store_kunlun,
    _create_paged_compress_data_kunlun,
)


@register_jit_op("sglang.jit_kernel.dsv4.elementwise", "fused_q_norm_rope")
def fused_q_norm_rope(
    q_input: torch.Tensor,
    q_output: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """Pure-torch replacement: rmsnorm-self (no weight) + RoPE on Q."""
    _fused_q_norm_rope_torch(q_input, q_output, eps, freqs_cis, positions)


@register_jit_op("sglang.jit_kernel.dsv4.elementwise", "fused_k_norm_rope_flashmla")
def fused_k_norm_rope_flashmla(
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    page_size: int,
) -> None:
    """Kunlun-native fused K norm + RoPE + paged cache store.

    Step 1: ``kunlun_ops.rmsnorm`` (with weight)
    Step 2: ``xspeedgate_ops.flashinfer_rotary_embedding`` on rope part
    Step 3: ``xspeedgate_ops.set_k_and_s_v4`` (bf16) or torch FP8 quant+write
    """
    _fused_k_norm_rope_flashmla_kunlun(kv, kv_weight, eps, freqs_cis, positions, out_loc, kvcache, page_size)


@register_jit_op("sglang.jit_kernel.dsv4.elementwise", "fused_rope_inplace")
def fused_rope_inplace(
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    inverse: bool = False,
) -> None:
    """Kunlun-native GPT-J RoPE via ``xspeedgate_ops.flashinfer_rotary_embedding``.

    The pure-torch ``_fused_rope_inplace_torch`` is retained as reference.
    """
    _fused_rope_inplace_kunlun(q, k, freqs_cis, positions, inverse)


@register_jit_op("sglang.jit_kernel.dsv4.compress_old", "fused_norm_rope_inplace")
def fused_norm_rope_inplace(
    kv: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    freq_cis: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """Kunlun-native fused RMSNorm + GPT-J RoPE (DSA CP path).

    Routes to ``kunlun_ops.dpsk_v4_norm_rope_gptj`` (mode=2 DefaultForward).
    The pure-torch ``_fused_norm_rope_inplace_torch`` is retained as reference
    and remains callable directly for debugging/testing.
    """
    _fused_norm_rope_inplace_kunlun(kv, weight, eps, freq_cis, positions)


@register_jit_op("sglang.jit_kernel.dsv4.elementwise", "fused_q_indexer_rope_hadamard_quant")
def fused_q_indexer_rope_hadamard_quant(
    q_input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
):
    """Kunlun-native: RoPE + 128-pt Hadamard + INT8 quant.

    The pure-torch ``_fused_q_indexer_rope_hadamard_quant_torch`` is retained as reference.
    """
    return _fused_q_indexer_rope_hadamard_quant_kunlun(q_input, weight, weight_scale, freqs_cis, positions)


@register_jit_op("sglang.jit_kernel.dsv4.compress", "compress_forward")
def compress_forward(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    plan,
    *,
    head_dim: int,
    compress_ratio,
    out=None,
    is_online: bool = False,
) -> torch.Tensor:
    """Pure-torch replacement: softmax-pool compress_forward."""
    return _compress_forward_torch(
        kv_score_buffer, kv_score_input, ape, plan,
        head_dim=head_dim, compress_ratio=compress_ratio, out=out, is_online=is_online,
    )


@register_jit_op("sglang.jit_kernel.dsv4.compress", "compress_norm_rope_store")
def compress_norm_rope_store(
    kv: torch.Tensor,
    plan,
    *,
    norm_weight: torch.Tensor,
    norm_eps: float,
    freq_cis: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    page_size: int,
    use_fp4: bool = False,
    bf16_store: bool = False,
) -> None:
    """Kunlun-native: fused norm+rope via dpsk_v4_norm_rope_gptj + store."""
    _compress_norm_rope_store_kunlun(
        kv, plan,
        norm_weight=norm_weight, norm_eps=norm_eps, freq_cis=freq_cis,
        out_loc=out_loc, kvcache=kvcache, page_size=page_size,
        use_fp4=use_fp4, bf16_store=bf16_store,
    )


@register_jit_op("sglang.jit_kernel.dsv4.attn", "triton_create_paged_compress_data")
def triton_create_paged_compress_data(
    *,
    compress_ratio: int,
    is_overlap: bool,
    swa_page_size: int,
    ring_size: int,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    full_to_swa_index_mapping: torch.Tensor,
    block: int = 128,
):
    """Kunlun-native replacement for the v1 legacy compressor's Triton
    write_loc/extra_data builder. Routes to
    ``xspeedgate_ops.create_paged_compress_data``
    instead of the unsupported Triton kernel.
    """
    return _create_paged_compress_data_kunlun(
        compress_ratio=compress_ratio,
        is_overlap=is_overlap,
        swa_page_size=swa_page_size,
        ring_size=ring_size,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        extend_seq_lens=extend_seq_lens,
        req_to_token=req_to_token,
        full_to_swa_index_mapping=full_to_swa_index_mapping,
        block=block,
    )


# ---------------------------------------------------------------------------
# TopK transform (dsv4 c4 indexer).  ``xspeedgate_ops.topk_transform`` provides
# a Kunlun-native fused topk kernel.  It does NOT output ``raw_indices`` (the
# hisparse index-recording tensor), so when the caller requests raw_indices we
# fall back to the pure-torch vectorized implementation.
# ---------------------------------------------------------------------------

@register_jit_op("sglang.jit_kernel.dsv4.topk", "topk_transform_512")
def topk_transform_512(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices=None,
) -> None:
    """Kunlun-native ``xspeedgate_ops.topk_transform`` (topk=512).

    ``xspeedgate_ops.topk_transform`` does NOT populate ``raw_indices``.
    Upstream sglang sets ``raw_indices`` in three cases:
      1. indexer capture is enabled (via ``get_global_indexer_capturer``)
      2. hisparse decode is active
      3. ``core_metadata.c4_sparse_raw_indices`` is pre-allocated (prefill)

    Cases 1 and 2 truly consume ``raw_indices`` downstream, so we fall back
    to the pure-torch vectorized path.  Case 3 is a passive prefill buffer
    that upstream downstream never reads on Kunlun (verified: no reader
    inside ``forward_c4_indexer`` past this call, and no other consumer of
    ``core_metadata.c4_sparse_raw_indices``), so we can safely ignore it and
    stay on the fast xspeedgate path.
    """
    import xspeedgate_ops  # noqa: F401

    # Detect the "real consumer" cases and fallback for them only.
    from sglang.srt.layers.attention.dsv4.indexer import get_global_indexer_capturer
    _capturer = get_global_indexer_capturer()
    _needs_raw = (out_raw_indices is not None) and (_capturer is not None)
    if _needs_raw:
        from sglang.srt.layers.attention.dsv4.indexer import (
            topk_transform_512_pytorch_vectorized,
        )
        topk_transform_512_pytorch_vectorized(
            scores, seq_lens, page_tables, out_page_indices,
            page_size, out_raw_indices,
        )
        return
    torch.ops.xspeedgate_ops.topk_transform(
        scores, seq_lens, page_tables, out_page_indices,
        512, None, page_size, True,
    )


@register_jit_op("sglang.jit_kernel.dsv4.topk", "topk_transform_512_v2")
def topk_transform_512_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    metadata: torch.Tensor,
) -> None:
    """Kunlun-native topk (v2 signature drops raw_indices, keeps metadata for
    upstream compat; we ignore metadata since xspeedgate handles planning
    internally)."""
    import xspeedgate_ops  # noqa: F401

    torch.ops.xspeedgate_ops.topk_transform(
        scores, seq_lens, page_tables, out_page_indices,
        512, None, page_size, True,
    )


@register_jit_op(
    "sglang.kernels.ops.embeddings.vocab_parallel_embedding",
    "vocab_parallel_embedding",
    metadata={"call_style": "direct"},
)
def vocab_parallel_embedding(
    input_: torch.Tensor,
    weight: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> torch.Tensor:
    """Gather local vocabulary rows, returning zeros for out-of-shard IDs."""
    # The caller allows row-strided weights; the native kernel needs a dense table.
    if weight.is_contiguous():
        return torch.ops.xspeedgate_ops.vocab_parallel_embedding(
            input_, weight, org_vocab_start_index, org_vocab_end_index,
            num_org_vocab_padding, added_vocab_start_index, added_vocab_end_index,
        )

    org_mask = (input_ >= org_vocab_start_index) & (input_ < org_vocab_end_index)
    added_mask = (input_ >= added_vocab_start_index) & (input_ < added_vocab_end_index)
    valid = org_mask | added_mask

    added_offset = (
        added_vocab_start_index
        - (org_vocab_end_index - org_vocab_start_index)
        - num_org_vocab_padding
    )
    local_ids = torch.where(
        org_mask, input_ - org_vocab_start_index, input_ - added_offset
    )
    local_ids = torch.where(valid, local_ids, torch.zeros_like(local_ids)).long()

    output = torch.nn.functional.embedding(local_ids, weight)
    return output.masked_fill(~valid.unsqueeze(-1), 0)


@register_jit_op(
    "sglang.kernels.ops.attention.dsv4.c128_cleanup",
    "clear_unaccepted_c128_draft_states",
    metadata={"call_style": "direct"},
)
def clear_unaccepted_c128_draft_states(
    state: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    accept_lens: torch.Tensor,
    *,
    ring_size: int,
    num_draft_tokens: int,
) -> None:
    """Reset the C128 ring slots written for rejected speculative tokens.

    Torch form of the upstream triton kernel (no Kunlun triton backend): rows at
    or beyond each request's accept length get score 0 and logit -inf.
    """

    native = getattr(
        torch.ops.xspeedgate_ops, "clear_unaccepted_c128_draft_states", None
    )
    if native is not None:
        native(
            state,
            req_pool_indices,
            seq_lens,
            accept_lens,
            int(ring_size),
            int(num_draft_tokens),
        )
        return

    half = state.shape[-1] // 2
    draft_offsets = torch.arange(num_draft_tokens, device=state.device)
    unaccepted = draft_offsets.unsqueeze(0) >= accept_lens.unsqueeze(1).to(
        draft_offsets.dtype
    )
    slots = (
        seq_lens.unsqueeze(1).to(torch.int64) + draft_offsets.unsqueeze(0)
    ) % ring_size
    rows = req_pool_indices.unsqueeze(1).to(torch.int64) * ring_size + slots
    rows = rows[unaccepted]
    if rows.numel() == 0:
        return
    state[rows, :half] = 0.0
    state[rows, half:] = float("-inf")


# ===========================================================================
# Kimi-K3 KDA linear-attention prefill/decode kernels (batch 2).
#
# Upstream Triton/tvm_ffi kernels that cannot compile on the Kunlun triton
# backend, replaced with precompiled XPU ops from kunlun_ops 0.1.226+c1257efa
# and xspeedgate_ops 1.5.0+b1629e2. Call sites:
#   causal_conv1d_fn/update  - kda_backend.py:615/626/637 (extend) and
#                              :501 (decode) / :790 (target-verify); also
#                              gdn_backend.py:399/532/556.
#   l2norm_fwd               - fla/kda.py:1219-1220 (chunk_kda q/k).
#   kda_gate_chunk_cumsum    - fla/kda.py:1111 (chunk_kda_fwd).
#   recompute_w_u_fwd        - fla/chunk_intra.py:1030 (chunk_kda_fwd_intra).
#   chunk_gla_fwd_o_gk       - fla/kda.py:1175 (chunk_kda_fwd, o=v in-place).
#   layer_norm_gated_fwd     - fla/fused_norm_gate.py (FusedRMSNormGated,
#                              kimi_k3.py o_norm, activation="sigmoid").
#   situ_and_mul             - kernels/ops/kimi_k3/activation.py:47 (SiTU).
# ===========================================================================


def _chunk_indices_from_cu_seqlens(cu_seqlens: torch.Tensor, chunk_size: int):
    """Reproduce fla prepare_chunk_indices: [NT, 2] int32 (seq_idx, chunk_idx)."""

    seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    indices = torch.cat(
        [torch.arange((n + chunk_size - 1) // chunk_size) for n in seq_lens]
    )
    return (
        torch.stack([indices.eq(0).cumsum(0) - 1, indices], 1)
        .to(torch.int32)
        .to(cu_seqlens.device)
    )


@register_jit_op(
    "sglang.kernels.ops.mamba.causal_conv1d_triton",
    "causal_conv1d_fn",
)
def causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens_cpu,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    pad_slot_id: int = -1,
    validate_data=False,
    **kwargs,
):
    """Varlen causal conv1d prefill on the Kunlun XPU kernel (NWC layout).

    Upstream x is ``(dim, cu_seqlen)`` channel-first and conv_states
    ``(num_slots, dim, width-1)``; the XPU ``causal_conv1d_fwd`` is verified
    working in its NWC mode (x ``(cu_seqlen, dim)``, states
    ``(lines, state_width, dim)``) -- the NCW mode hangs on this wheel
    (0.1.226+c1257efa). The wrapper transposes in/out so the caller keeps the
    upstream channel-first contract, and returns a fresh output tensor while
    updating conv_states in place, matching upstream semantics.
    """

    # The XPU kernel requires x / weight / conv_states to share a dtype.
    # Kimi-K3 keeps fp32 short-conv weights while activations arrive in bf16;
    # upcast the working buffers so the conv computes in fp32 (matching the
    # checkpoint's intent) and cast the result back to the caller's dtype.
    orig_dtype = x.dtype
    work_dtype = weight.dtype
    x_work = x.to(work_dtype) if x.dtype != work_dtype else x
    out_ncw = x_work.clone()
    out = out_ncw.t().contiguous()  # (cu_seqlen, dim) NWC working buffer
    states_nwc = conv_states.transpose(-1, -2).contiguous()
    if states_nwc.dtype != work_dtype:
        states_nwc = states_nwc.to(work_dtype)
    qsl_cpu = query_start_loc.detach().to("cpu", torch.int32).tolist()
    qsl_xpu = query_start_loc.to(torch.int32)
    cache_indices_xpu = (
        cache_indices.to(torch.int32) if cache_indices is not None else None
    )
    # XPU op requires has_initial_state; default to "no prefix state" (zeros)
    # which reproduces upstream's None semantics (zero left-padding).
    if has_initial_state is not None:
        # GPU bool tensor (the layout the XPU kernel expects; a CPU tensor
        # or int64 here hangs the kernel launch).
        has_init = has_initial_state.to(x.device).bool()
    else:
        has_init = torch.zeros(
            len(qsl_cpu) - 1, dtype=torch.bool, device=x.device
        )
    ret = kunlun_ops.causal_conv1d_fwd(
        out,
        weight,
        bias if bias is not None else None,
        states_nwc,
        qsl_xpu,
        cache_indices_xpu,
        has_init,
        silu_activation=activation in ("silu", "swish"),
        is_ncw=False,
        query_start_loc_cpu=[int(v) for v in qsl_cpu],
        pad_slot_id=int(pad_slot_id),
    )
    if ret != 0:
        raise RuntimeError(f"causal_conv1d_fwd failed with ret={ret}")
    # The XPU kernel skips padded sequences (cache_indices == pad_slot_id)
    # but leaves their input values in place; upstream Triton writes zeros
    # there. Zero them explicitly to preserve the upstream contract.
    if cache_indices is not None and int(pad_slot_id) in (
        int(v) for v in cache_indices.detach().to("cpu").tolist()
    ):
        pad_mask = cache_indices == int(pad_slot_id)
        pad_slots = pad_mask.nonzero(as_tuple=True)[0].tolist()
        for si in pad_slots:
            lo = int(qsl_cpu[si])
            hi = int(qsl_cpu[si + 1])
            if hi > lo:
                out[lo:hi] = 0
    # Write the updated states back into the caller's (slots, dim, W-1) buffer.
    conv_states.copy_(states_nwc.transpose(-1, -2))
    result = out.t().contiguous()
    return result.to(orig_dtype) if result.dtype != orig_dtype else result


@register_jit_op(
    "sglang.kernels.ops.mamba.causal_conv1d_triton",
    "causal_conv1d_update",
)
def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation=None,
    cache_seqlens: Optional[torch.Tensor] = None,
    conv_state_indices: Optional[torch.Tensor] = None,
    num_accept_tokens: Optional[torch.Tensor] = None,
    intermediate_conv_window: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
    retrieve_next_token: Optional[torch.Tensor] = None,
    retrieve_next_sibling: Optional[torch.Tensor] = None,
    retrieve_parent_token: Optional[torch.Tensor] = None,
    pad_slot_id: int = -1,
    metadata=None,
    validate_data=False,
):
    """Decode/verify causal conv1d update on the XPU kernel (NWC layout).

    Upstream x is ``(batch, dim)`` or ``(batch, dim, seqlen)`` channel-first
    with conv_state ``(slots, dim, state_len)``; the XPU op's working NWC mode
    takes x ``(batch, seqlen, dim)`` and state ``(slots, state_len, dim)``
    (the NCW mode fails on this wheel). The wrapper transposes in/out and
    returns a fresh output tensor while updating conv_state in place.

    EAGLE-tree retrieve_* pointers and the circular-buffer cache_seqlens path
    are upstream-only and raise loudly (KDA does not exercise them).
    """

    if retrieve_next_token is not None or retrieve_next_sibling is not None:
        raise NotImplementedError(
            "EAGLE-tree retrieve_next_token/sibling are not implemented in the "
            "Kunlun causal_conv1d_update kernel."
        )
    if cache_seqlens is not None:
        raise NotImplementedError(
            "circular-buffer cache_seqlens is not implemented in the Kunlun "
            "causal_conv1d_update kernel."
        )

    if isinstance(activation, bool) and activation:
        activation = "silu"
    # Same dtype contract as causal_conv1d_fn: upcast to the weight dtype
    # (Kimi-K3 fp32 conv weights + bf16 activations), restore on return.
    orig_dtype = x.dtype
    work_dtype = weight.dtype
    x_cast = x.to(work_dtype) if x.dtype != work_dtype else x
    # -> NWC (batch, seqlen, dim)
    if x_cast.dim() == 2:
        x_nwc = x_cast.unsqueeze(1)  # (batch, 1, dim)
    else:
        x_nwc = x_cast.transpose(1, 2).contiguous()  # (batch, seqlen, dim)
    state_nwc = conv_state.transpose(-1, -2).contiguous()
    if state_nwc.dtype != work_dtype:
        state_nwc = state_nwc.to(work_dtype)
    indices_xpu = (
        conv_state_indices.to(torch.int32)
        if conv_state_indices is not None
        else None
    )
    ret = kunlun_ops.causal_conv1d_update(
        x_nwc,
        state_nwc,
        weight,
        bias if bias is not None else None,
        silu_activation=activation in ("silu", "swish"),
        cache_seqlens=None,
        conv_state_indices=indices_xpu,
        intermediate_conv_window=None,
        is_ncw=False,
        pad_slot_id=int(pad_slot_id),
        num_accepted_tokens=(
            num_accept_tokens.to(torch.int32)
            if num_accept_tokens is not None
            else None
        ),
    )
    if ret != 0:
        raise RuntimeError(f"causal_conv1d_update failed with ret={ret}")
    conv_state.copy_(state_nwc.transpose(-1, -2))
    if x.dim() == 2:
        result = x_nwc.squeeze(1).contiguous()
    else:
        result = x_nwc.transpose(1, 2).contiguous()
    return result.to(orig_dtype) if result.dtype != orig_dtype else result


@register_jit_op(
    "sglang.kernels.ops.attention.fla.l2norm",
    "l2norm_fwd",
)
def l2norm_fwd(
    x: torch.Tensor,
    eps: float = 1e-6,
    output_dtype: Optional[torch.dtype] = None,
):
    """L2-normalize along the last dim on the XPU kernel.

    The XPU op takes a 4D fp32 tensor, normalizes over the last dim with a
    hardcoded eps=1e-6 (same value as the upstream default), and returns fp32.
    Non-4D / non-fp32 inputs are promoted: the upstream kernel computes in
    fp32 internally and casts back on store, so the wrapper round-trips
    through fp32 and casts to output_dtype (default: input dtype).
    """

    shape_og = x.shape
    x4d = x.reshape(1, 1, -1, x.shape[-1]).to(torch.float32)
    if x4d.shape[-1] == 0 or x4d.numel() == 0:
        return x.view(shape_og)
    y = torch.ops.xspeedgate_ops.l2norm_fwd(x4d.contiguous())
    out_dtype = output_dtype if output_dtype is not None else x.dtype
    return y.view(shape_og).to(out_dtype)


@register_jit_op(
    "sglang.kernels.ops.attention.fla.kda",
    "kda_gate_chunk_cumsum",
)
def kda_gate_chunk_cumsum(
    g: torch.Tensor,
    A_log: torch.Tensor,
    chunk_size: int,
    scale: float = None,
    dt_bias: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    output_dtype: Optional[torch.dtype] = torch.float,
    chunk_indices: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = None,
):
    """KDA gate activation + chunk-local cumsum on the fused XPU kernel.

    Upstream computes g' = cumsum_within_chunk(-exp(A_log) *
    softplus(g + dt_bias)) * scale; the caller (chunk_kda_fwd) always passes
    scale=RCP_LN2 so downstream kernels can use exp2. The XPU
    ``fused_kda_gate_chunk_cumsum`` returns (gate_cumsum * RCP_LN2,
    sigmoid(raw_beta)) -- the log2 conversion is baked in, so the wrapper only
    forwards it when the caller's scale differs (it never does in practice).

    The XPU op additionally requires raw_beta [B, T, H] (it fuses the beta
    sigmoid). Upstream does not pass beta here -- it is applied inside
    chunk_kda_fwd_intra. The wrapper therefore feeds a zeros tensor and
    discards the sigmoid output, preserving the upstream contract exactly.
    """

    if scale is not None and abs(scale - 1.4426950216293335) > 1e-9:
        raise NotImplementedError(
            "Kunlun fused_kda_gate_chunk_cumsum bakes in the RCP_LN2 log2 "
            f"conversion; custom scale={scale} is not supported."
        )
    if cu_seqlens is not None and g.shape[0] != 1:
        raise ValueError("varlen requires batch size 1")
    B, T, H, S = g.shape
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = _chunk_indices_from_cu_seqlens(cu_seqlens, chunk_size)
    elif cu_seqlens is None:
        chunk_indices = None
    beta_dummy = torch.zeros(
        B, T, H, dtype=torch.float32, device=g.device
    )
    g_cumsum, _beta_sigmoid = torch.ops.xspeedgate_ops.fused_kda_gate_chunk_cumsum(
        g.contiguous(),
        beta_dummy,
        A_log,
        g_bias=dt_bias.reshape(H, S) if dt_bias is not None else None,
        beta=1.0,
        threshold=20.0,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens.to(torch.int32) if cu_seqlens is not None else None,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        output_dtype=output_dtype if output_dtype is not None else torch.float32,
    )
    return g_cumsum


@register_jit_op(
    "sglang.kernels.ops.attention.fla.kda",
    "recompute_w_u_fwd",
)
def recompute_w_u_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    gk: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
):
    """KDA recompute w/u/kg (fp32 torch; replaces the kunlun_ops k3 variant).

    Matches the upstream K3 triton kernel ``_recompute_w_u_fwd_kernel``
    (fla/kda.py) exactly, per (chunk, head) with row-packed A = Akk:

      u[t]  = sum_j    Akk[t,j] * beta_j * v_j
      w[t]  = sum_j    Akk[t,j] * beta_j * k_j * exp2(gk_j)     (decay on the
              j side, INSIDE the contraction -- NOT on the output row)
      kg[t] = k_t * exp2(gk_last - gk_t)

    The precompiled ``recompute_w_u_fwd_k3`` op was verified to return wrong
    w (u/kg correct) on real Kimi-K3 prefill data, silently corrupting every
    downstream stage (fwd_h state, outputs); w must follow the upstream
    formula, so the whole stage runs in fp32 torch (verified against the
    token-level recurrence ground truth).
    """
    if gk is None:
        raise NotImplementedError(
            "Kunlun recompute_w_u_fwd requires gk (the upstream no-gk path "
            "is only used by non-KDA callers)."
        )
    B, T, H, K = k.shape
    V = v.shape[-1]
    BT = A.shape[-1]
    device = k.device
    kf = k.float()
    vf = v.float()
    bf = beta.float() if beta.dim() == 3 else beta.float()  # [B,T,H]
    gf = gk.float()
    Af = A.float()
    w = torch.empty_like(kf)
    u = torch.empty(B, T, H, V, device=device, dtype=torch.float32)
    kg = torch.empty_like(kf)
    cu_list = (
        cu_seqlens.detach().to("cpu", torch.int32).tolist()
        if cu_seqlens is not None
        else [0, T]
    )
    seqs = [
        (b, cu_list[i], cu_list[i + 1])
        for b in range(B)
        for i in range(len(cu_list) - 1)
    ]
    for b, bos, eos in seqs:
        for c0 in range(bos, eos, BT):
            c1 = min(c0 + BT, eos)
            R = c1 - c0
            gk_last = gf[b, c1 - 1]                        # [H,K]
            kg[b, c0:c1] = kf[b, c0:c1] * torch.exp2(gk_last[None] - gf[b, c0:c1])
            kj_dec = kf[b, c0:c1] * torch.exp2(gf[b, c0:c1]) * bf[b, c0:c1][:, :, None]
            vj_b = vf[b, c0:c1] * bf[b, c0:c1][:, :, None]
            for h in range(H):
                Ak = Af[b, c0:c1, h, :R]                   # [R,R]
                u[b, c0:c1, h] = Ak @ vj_b[:, h]
                w[b, c0:c1, h] = Ak @ kj_dec[:, h]
    return w.to(k.dtype), u.to(v.dtype), kg.to(k.dtype)


@register_jit_op(
    "sglang.kernels.ops.attention.fla.kda",
    "chunk_gated_delta_rule_fwd_h",
)
def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    gk: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    save_new_value: bool = True,
    cu_seqlens: Optional[torch.LongTensor] = None,
    chunk_indices: Optional[torch.LongTensor] = None,
    use_exp2: bool = False,
):
    """KDA chunk gated delta-rule H stage, fp32 torch implementation.

    Replaces the precompiled XPU ``kda_chunk_gated_delta_rule_fwd_h`` which
    (verified on real Kimi-K3 prefill) returns an all-zero ``h`` per-chunk
    state tensor, silently dropping every cross-chunk contribution. This
    reproduces the upstream triton semantics (fla/chunk_delta_h.py) per
    (sequence, chunk, head) with S in [K, V] orientation:

        v_new = u - w @ S_cs
        S_ce  = Diag_rows(exp2(gk_last)) @ S_cs + kg^T @ v_new
        h[chunk] = S_cs                      # per-chunk-start states for o_gk

    ``k`` is the chunk-end-rescaled kg produced by ``recompute_w_u_fwd``.
    The final state is written back into the fp32 pool slot selected by
    ``initial_state_indices`` (the pool layout is [slots, H, V, K], so the
    write transposes each head).
    """

    CHUNK_SIZE = 64
    assert g is None and gk is not None, (
        "Kunlun fwd_h only supports the KDA per-channel gk path"
    )
    assert use_exp2, "KDA gk is log2-domain"
    assert save_new_value, "KDA path requires v_new"
    if initial_state is None or initial_state_indices is None:
        raise NotImplementedError(
            "KDA chunk_gated_delta_rule_fwd_h requires a state pool "
            "(initial_state + initial_state_indices)."
        )

    k_dtype, u_dtype = k.dtype, u.dtype
    kf = k.float()
    wf = w.float()
    uf = u.float()
    gf = gk.float()
    B, T, H, K = kf.shape
    V = uf.shape[-1]
    device = kf.device
    cu_list = cu_seqlens.detach().to("cpu", torch.int32).tolist()
    idx_list = initial_state_indices.detach().to("cpu", torch.int32).tolist()
    seqs = [
        (b, cu_list[i], cu_list[i + 1], idx_list[i])
        for b in range(B)
        for i in range(len(cu_list) - 1)
    ]
    # pool layout: [slots, H, V, K] (V-first); work in [H, K, V]
    v_new = torch.empty(B, T, H, V, device=device, dtype=torch.float32)
    h_rows = []
    for b, bos, eos, slot in seqs:
        S = initial_state[slot].to(torch.float32).transpose(-1, -2).contiguous()  # [H,K,V]
        for c0 in range(bos, eos, CHUNK_SIZE):
            c1 = min(c0 + CHUNK_SIZE, eos)
            gk_last = gf[b, c1 - 1]                                  # [H,K]
            h_rows.append(S.clone())
            for hh in range(H):
                v_new[b, c0:c1, hh] = uf[b, c0:c1, hh] - wf[b, c0:c1, hh] @ S[hh]
                S[hh] = S[hh] * torch.exp2(gk_last[hh])[:, None] + kf[b, c0:c1, hh].t() @ v_new[b, c0:c1, hh]
        initial_state[slot] = S.transpose(-1, -2).to(initial_state.dtype)
    h = (
        torch.stack(h_rows, dim=0).unsqueeze(0)
        if h_rows
        else torch.zeros(B, 1, H, K, V, device=device)
    )
    return h.to(k_dtype), v_new.to(u_dtype)


@register_jit_op(
    "sglang.kernels.ops.attention.fla.kda",
    "chunk_gla_fwd_o_gk",
)
def chunk_gla_fwd_o_gk(
    q: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    o: torch.Tensor,
    scale: float,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    chunk_indices: Optional[torch.Tensor] = None,
):
    """Chunked GLA output stage (KDA per-K gate), fp32 torch implementation.

    Paired with the torch ``chunk_gated_delta_rule_fwd_h`` above: that one
    emits per-chunk-start states as [B, NT, H, K, V], while the precompiled
    XPU ``chunk_gla_fwd_o_gk`` consumes the upstream [B, NT, H, V, K] layout
    (the layout the in-tree oracle feeds it). So as long as fwd_h is
    replaced, this stage has to be replaced with it. Reproduces upstream
    ``chunk_gla_fwd_kernel_o`` semantics per (sequence, chunk, head)::

        o_t = Aqk_t @ v_new + (q_t * scale * exp2(gk_t)) @ S_chunk_start

    ``scale`` belongs to the state term only. Upstream applies it to ``q``
    (fla/kda.py:831 ``b_q = (b_q * scale)``) and adds the intra term bare
    (:866 ``b_o += tl.dot(b_A, b_v)``), because ``Aqk`` already carries
    ``scale`` from the intra stage -- here ``_k3_intra_a_torch`` below
    (``a_qk = qk * scale * m_causal``). Scaling the SUM instead applies
    ``scale`` twice to the intra term and, with
    ``scale = head_dim ** -0.5 = 128 ** -0.5``, shrinks it by 11.3137x.
    The in-tree oracle encodes the same split (test/test_k3_kda_ops.py:173
    ``qq = q * scale``, :180 bare ``tril(a) @ v``).

    Aqk is re-masked to the chunk-local causal triangle before use, matching
    upstream (:865 ``b_A = tl.where(m_s, b_A, 0.0)``). Redundant for the
    in-tree producer, which already masks into a zero-init buffer, but it
    keeps this stage's contract self-contained.

    ``v`` here IS ``v_new`` (the upstream caller passes it) and gk is the
    log2-domain chunk-local cumsum: exp2(gk_t) is the decay from the chunk
    start up to and including token t, consistent with the causal decay
    baked into Aqk.
    """

    if chunk_size != 64:
        raise ValueError("Kunlun chunk_gla_fwd_o_gk only supports chunk_size=64")
    if o.dtype != q.dtype:
        o_run = o.to(q.dtype)
    else:
        o_run = o
    B, T, H, K = q.shape
    V = v.shape[-1]
    qf = q.float()
    vf = v.float()  # v_new per the upstream call contract
    Af = A.float()
    gf = g.float()
    cu_list = (
        cu_seqlens.detach().to("cpu", torch.int32).tolist()
        if cu_seqlens is not None
        else [0, T]
    )
    seqs = [
        (b, cu_list[i], cu_list[i + 1])
        for b in range(B)
        for i in range(len(cu_list) - 1)
    ]
    hf = h.float() if h is not None else None
    out = o_run.float()
    for b, bos, eos in seqs:
        ic = 0
        for c0 in range(bos, eos, chunk_size):
            c1 = min(c0 + chunk_size, eos)
            R = c1 - c0
            Aqc = Af[b, c0:c1, :, :R]                       # [R,H,R]
            m_causal = torch.ones(R, R, device=Aqc.device).tril()
            Aqc = Aqc * m_causal.unsqueeze(1)               # upstream m_s
            qd = qf[b, c0:c1] * scale * torch.exp2(gf[b, c0:c1])  # [R,H,K]
            S_cs = (
                hf[b, ic]
                if hf is not None
                else torch.zeros(H, K, V, device=q.device)
            )
            for hh in range(H):
                o_intra = Aqc[:, hh, :] @ vf[b, c0:c1, hh]  # [R,V]
                o_state = qd[:, hh] @ S_cs[hh]              # [K,V] -> [R,V]
                out[b, c0:c1, hh] = o_intra + o_state
            ic += 1
    o_run.copy_(out.to(o_run.dtype))
    if o_run is not o:
        o.copy_(o_run.to(o.dtype))
    return o


@register_jit_op(
    "sglang.kernels.ops.attention.fla.fused_norm_gate",
    "layer_norm_gated_fwd",
)
def layer_norm_gated_fwd(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    activation: str = "swish",
    eps: float = 1e-5,
    residual: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    residual_dtype: Optional[torch.dtype] = None,
    is_rms_norm: bool = False,
):
    """Gated (RMS)LayerNorm on the XPU kernel (FusedRMSNormGated / K3 o_norm).

    Upstream returns (y, mean, rstd, residual_out) where residual_out is x's
    alias when no residual was requested; the XPU op always returns a
    residual_out tensor (a copy of x when residual is None). The wrapper
    returns x itself in that case to preserve upstream aliasing semantics --
    callers only read it, never write it.
    """

    x2d = x.reshape(-1, x.shape[-1])
    g2d = g.reshape(-1, g.shape[-1])
    y, mean, rstd, residual_out = torch.ops.xspeedgate_ops.layer_norm_gated_fwd(
        x2d.contiguous(),
        g2d.contiguous(),
        weight,
        bias,
        activation,
        eps,
        residual,
        out_dtype,
        residual_dtype,
        is_rms_norm,
        1,  # H: per-token gate (upstream kernel has no grouping)
        x2d.shape[-1],  # g_stride_n = D
    )
    return (
        y.reshape(x.shape),
        mean,
        rstd,
        residual_out if residual is not None else x,
    )


@register_jit_op(
    "sglang.kernels.ops.kimi_k3.activation",
    "situ_and_mul",
)
def situ_and_mul(
    input: torch.Tensor,
    out: Optional[torch.Tensor],
    beta: float,
    linear_beta: Optional[float],
) -> torch.Tensor:
    """SiTU (sigmoid-tanh-unit) gated activation on the XPU kernel.

    gate_out = beta * tanh(gate/beta) * sigmoid(gate); up_out =
    linear_beta * tanh(up/linear_beta) when linear_beta > 0 else up. The XPU
    op matches the upstream formula exactly (including the linear_beta<=0
    pass-through); upstream's ``linear_beta=None`` maps to 0.0 (no tanh on
    the up half).
    """

    res = torch.ops.xspeedgate_ops.situ_and_mul(
        input.contiguous(), float(beta), 0.0 if linear_beta is None else float(linear_beta)
    )
    if out is None:
        return res
    out.copy_(res)
    return out


# ===========================================================================
# Kimi-K3 KDA chunk-intra prefill (batch 3) + attention-residual aggregation.
#
# Upstream Triton kernels that cannot compile on the Kunlun triton backend,
# replaced with precompiled XPU ops from xspeedgate_ops 1.5.0+b1629e2:
#   chunk_kda_fwd_intra          - fla/chunk_intra.py:910, called by
#                                  fla/kda.py:1148 (chunk_kda_fwd). Internally
#                                  launches chunk_kda_fwd_intra_token_parallel
#                                  (:964) and chunk_kda_fwd_kernel_inter_solve_
#                                  fused (:984/:1013) -- both replaced at once
#                                  by replacing the enclosing python wrapper.
#   _aggregate/_aggregate_fused_add - srt/layers/attn_residual.py:446/458
#                                  (AttnResidual.forward fast/fused dispatch).
# ===========================================================================


def _k3_chunk_meta(
    cu_seqlens: Optional[torch.Tensor],
    chunk_indices: Optional[torch.Tensor],
    T: int,
    chunk_size: int,
):
    """Normalize varlen metadata for the XPU chunk ops (int32 [N+1]/[NT,2])."""

    if cu_seqlens is None:
        return None, None
    cu = cu_seqlens.to(torch.int32)
    if chunk_indices is None:
        chunk_indices = _chunk_indices_from_cu_seqlens(cu, chunk_size)
    return cu, chunk_indices.to(torch.int32)


def _k3_intra_a_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    cu: Optional[torch.Tensor],
    chunk_size: int,
):
    """Torch fallback for the KDA chunk-intra A matrices (see
    ``chunk_kda_fwd_intra`` for why the XPU op is unusable on real K3 gates).

    Computes, per (sequence, chunk, head) in fp32:
      Aqk[i,j] = scale * sum_c q[i,c] * k[j,c] * exp2(g[i,c] - g[j,c])
                 for j <= i (causal, diagonal included)
      L[i,j]   = beta[i] * sum_c k[i,c] * k[j,c] * exp2(g[i,c] - g[j,c])
                 for j <  i (strict lower)
      Akk      = (I + L)^{-1}
    and packs both row-wise into [B, T, H, BT] exactly like the XPU /
    upstream kernels (row t holds its chunk's BT columns, zeros above the
    triangle / beyond the chunk).
    """
    B, T, H, K = k.shape
    BT = chunk_size
    device = k.device
    Aqk = torch.zeros(B, T, H, BT, device=device, dtype=torch.float32)
    Akk = torch.zeros(B, T, H, BT, device=device, dtype=torch.float32)
    if cu is not None:
        cu_list = cu.detach().to("cpu", torch.int32).tolist()
        seqs = [
            (b, cu_list[i], cu_list[i + 1])
            for b in range(B)
            for i in range(len(cu_list) - 1)
        ]
    else:
        seqs = [(b, 0, T) for b in range(B)]
    for b, bos, eos in seqs:
        for c0 in range(bos, eos, BT):
            c1 = min(c0 + BT, eos)
            R = c1 - c0
            qc = q[b, c0:c1].float()  # [R, H, K]
            kc = k[b, c0:c1].float()
            gc = g[b, c0:c1]  # [R, H, K] fp32 log2-domain cumsum
            bc = beta[b, c0:c1].float()  # [R, H]
            diff = gc[:, None] - gc[None, :]  # [R, R, H, K]
            # Zero the acausal side BEFORE exp2: the cumsum is non-increasing
            # within a chunk, so every causal exponent is <= 0 and exp2 is
            # bounded by 1; evaluating the positive acausal side would
            # overflow for large gate spans.
            causal = torch.ones(R, R, device=device, dtype=torch.bool).tril(0)
            dec = torch.exp2(diff.masked_fill(~causal[:, :, None, None], -127.0))
            qk = (qc[:, None] * dec * kc[None, :]).sum(-1).permute(2, 0, 1)
            kk = (kc[:, None] * dec * kc[None, :]).sum(-1).permute(2, 0, 1)
            m_causal = causal.to(torch.float32)  # j <= i
            m_strict = causal.to(torch.float32).tril(-1)  # j < i
            a_qk = qk * scale * m_causal  # [H, R, R]
            l_str = kk * bc.t().unsqueeze(-1) * m_strict
            eye = torch.eye(R, device=device)
            inv = torch.linalg.solve_triangular(eye + l_str, eye, upper=False)
            Aqk[b, c0:c1, :, :R] = a_qk.permute(1, 0, 2)
            Akk[b, c0:c1, :, :R] = inv.permute(1, 0, 2)
    return Aqk, Akk


@register_jit_op(
    "sglang.kernels.ops.attention.fla.chunk_intra",
    "chunk_kda_fwd_intra",
)
def chunk_kda_fwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gk: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    chunk_indices: Optional[torch.Tensor] = None,
    safe_gate: bool = False,
    fuse_recompute: bool = False,
    fuse_diagonal: bool = False,
):
    """KDA chunk-intra A matrices on the fused XPU kernels.

    Replaces the whole upstream ``chunk_kda_fwd_intra`` python wrapper, whose
    two Triton launches (token_parallel diagonal pass + inter_solve_fused
    off-diagonal/solve pass) cannot compile on Kunlun. Mapping:

    * The A matrices (Aqk causal-incl-diagonal and Akk = (I + L)^{-1},
      both row-packed [B, T, H, BT]) are computed by the fp32 torch helper
      ``_k3_intra_a_torch``. The precompiled XPU pair
      (``kda_chunk_intra_A_fwd`` + ``solve_tril_ns``) overflows on real
      Kimi-K3 gates: it factors the per-channel decay through each chunk's
      midpoint gate row, and the observed in-chunk log2-domain cumsum span
      (>400) far exceeds the exp2 exponent range, producing NaN/garbage
      rows. The torch helper evaluates exp2(g_i - g_j) directly on the
      causal side, where the non-increasing cumsum keeps every exponent
      <= 0 (Aqk verified elementwise-equal to the XPU op on benign gates).
    * ``fuse_recompute=True`` routes through the already-registered
      ``recompute_w_u_fwd`` (kunlun_ops k3 variant), matching the upstream
      contract of returning (w, u, None, kg, Aqk, Akk).

    XPU constraints (wheel 1.5.0+b1629e2, verified on device): varlen only
    (cu_seqlens/chunk_indices mandatory, B==1), q/k fp16, g/beta fp32,
    K % 64 == 0, chunk_size <= 64. bf16 q/k are promoted to fp16 (the op
    computes accumulations in fp32 internally; promotion matches the
    upstream kernel's fp32 accumulation).
    """

    if cu_seqlens is None:
        raise NotImplementedError(
            "Kunlun chunk_kda_fwd_intra only supports varlen (cu_seqlens) mode; "
            "upstream K3 extend always provides query_start_loc."
        )
    if safe_gate:
        raise NotImplementedError(
            "Kunlun chunk_kda_fwd_intra does not implement the safe_gate "
            "sub-chunk diagonal kernel; K3 checkpoints use the standard gate."
        )
    if chunk_size != 64:
        raise ValueError(f"chunk_size must be 64, got {chunk_size}")

    q_in, k_in = q, k
    if q.dtype != torch.float16:
        q_in = q.to(torch.float16)
    if k.dtype != torch.float16:
        k_in = k.to(torch.float16)
    g_in = gk if gk.dtype == torch.float32 else gk.to(torch.float32)
    beta_in = beta if beta.dtype == torch.float32 else beta.to(torch.float32)
    cu, ci = _k3_chunk_meta(cu_seqlens, chunk_indices, q.shape[1], chunk_size)

    # Numerically-safe torch replacement for the XPU ``kda_chunk_intra_A_fwd``
    # + ``solve_tril_ns`` pair. The native op references each chunk's midpoint
    # gate row and splits the decay into two exp2 factors; with Kimi-K3's real
    # gates (per-token lower bound -5 nats -> up to -7.21 log2 per token, so
    # in-chunk cumsum spans can exceed 400 log2) the midpoint half-range
    # overflows the exp2 exponent range and the op returns NaN/garbage (rows
    # verified non-finite on a real 8-layer prefill). Computing the decay
    # directly as exp2(g_i - g_j) on the causal side is unconditionally
    # stable: the gate cumsum is non-increasing within a chunk, so every
    # causal exponent is <= 0.
    Aqk_f, Akk_f = _k3_intra_a_torch(
        q_in.float(), k_in.float(), g_in, beta_in, scale, cu, chunk_size
    )
    Aqk = Aqk_f.to(q.dtype)
    Akk = Akk_f.to(q.dtype)

    # Both upstream branches materialize w/u/kg; fuse_recompute=True folds the
    # recompute into the (Triton) solve kernel, the non-fused branch calls
    # kda.recompute_w_u_fwd after it. The Kunlun path always uses the separate
    # recompute op (kunlun_ops k3 variant) -- same math, one extra launch.
    w, u, kg = recompute_w_u_fwd(
        k,
        v,
        beta,
        Akk,
        gk=gk,
        cu_seqlens=cu,
        chunk_indices=chunk_indices,
    )
    if fuse_recompute:
        return w, u, None, kg, Aqk, None
    return w, u, None, kg, Aqk, Akk


@register_jit_op(
    "sglang.srt.layers.attn_residual",
    "_aggregate",
)
def _aggregate(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    score_proj,
    score_norm,
    out_norm,
    write_bank_row: bool = False,
) -> torch.Tensor:
    """K3 attention-residual aggregation on the fused XPU kernel.

    Upstream computes score rows (bank[:, :nvb] + prefix) -> RMSNorm(score_w)
    -> scalar logits -> softmax -> weighted sum -> out_norm. The XPU
    ``attn_res`` fuses the whole chain (plus the optional bank-row snapshot)
    in one persistent kernel; online-softmax over sources matches the eager
    reference to fp32 accumulation order.

    delta stays None: upstream _aggregate never mutates prefix_sum.
    write_bank_row=True maps to block_write_idx=nvb (the kernel snapshots the
    prefix row while it streams through the score pass, exactly upstream's
    fused fast-path behavior).
    """

    proj_w = _attn_res_proj_weight(score_proj, prefix_sum.dtype)
    return torch.ops.xspeedgate_ops.attn_res(
        prefix_sum,
        None,
        bank,
        score_norm.weight,
        proj_w,
        out_norm.weight,
        nvb,
        nvb if write_bank_row else -1,
        score_norm.variance_epsilon,
        out_norm.variance_epsilon,
    )


@register_jit_op(
    "sglang.srt.layers.attn_residual",
    "_aggregate_fused_add",
)
def _aggregate_fused_add(
    prefix_a: torch.Tensor,
    prefix_b: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    score_proj,
    score_norm,
    out_norm,
    write_bank_row: bool = False,
):
    """Aggregation with a pending residual add on the fused XPU kernel.

    Upstream materializes prefix = prefix_a + prefix_b, aggregates, and
    returns (normed, prefix). The XPU op's ``delta`` path is equivalent:
    it adds delta into prefix IN PLACE (rounding to the input dtype first,
    same as torch add on same-dtype tensors) and uses the sum as the first
    softmax source. We let it write prefix_a and return that same tensor as
    the materialized prefix -- callers only read it (banked via write() or
    summed downstream), matching upstream's fresh-tensor contract closely
    enough because upstream never aliases prefix_a afterwards either.
    """

    proj_w = _attn_res_proj_weight(score_proj, prefix_a.dtype)
    normed = torch.ops.xspeedgate_ops.attn_res(
        prefix_a,
        prefix_b,
        bank,
        score_norm.weight,
        proj_w,
        out_norm.weight,
        nvb,
        nvb if write_bank_row else -1,
        score_norm.variance_epsilon,
        out_norm.variance_epsilon,
    )
    return normed, prefix_a


def _attn_res_proj_weight(proj, dtype: torch.dtype) -> torch.Tensor:
    """proj.weight squeezed to [H] and cast, cached per (proj, dtype).

    The XPU kernel multiplies norm_weight * qk_weight internally, so unlike
    the upstream triton path (which pre-fuses via get_cw) the projection
    weight must be passed RAW -- pre-fusing here would apply score_norm twice.
    """

    cache = getattr(proj, "_attn_res_cw_cache", None)
    if cache is None:
        cache = {}
        proj._attn_res_cw_cache = cache
    w = cache.get(("proj", dtype))
    if w is None:
        w = proj.weight.squeeze().contiguous()
        w = cache[("proj", dtype)] = w.to(dtype)
    return w


# ---------------------------------------------------------------------------
# Kimi-K3 MoE 路由（route_radix）。
#
# 上游 moe_fused_gate（sglang.kernels.ops.moe.moe_fused_gate）在
# scoring_func=sigmoid 且 num_fused_shared_experts=0 / num_expert_group<=1 /
# moe_softcapping=0 时进入 radix 快路径，先 moe_route_radix.covered() 守卫
# （topk==16、scores.size(1)==896、bf16/fp32、row-contiguous 8B/16B 对齐、
# fp32 contiguous bias），命中后调 moe_route_radix.route_radix(..., sorted=False)。
#
# route_radix 的语义：sigmoid(scores)+bias 作排序键，取 top-16（最低专家 id
# 决胜并列），权重为无偏 sigmoid，renormalize 时按 routed_sum 归一、apply_scale
# 时乘 routed_scaling_factor。sorted=False 输出专家 id 升序（下游 MoE 对顺序不
# 敏感），winner 集合与 Triton 逐位一致。
#
# 该符号在 XPU 上替换为 xspeedgate_ops.moe_route_radix（预编译），签名逐参数
# 对齐；wrapper 只做 dtype/布局归一（算子要求 scores 2D contiguous + bias
# contiguous fp32）。替换这一个符号即可让 moe_fused_gate 的 dispatch 自动走
# XPU 算子，无需改 hooks/models 层（covered() 已在入口处把不支持的输入挡掉）。
# ---------------------------------------------------------------------------


@register_jit_op(
    "sglang.kernels.ops.moe.moe_route_radix",
    "route_radix",
)
def route_radix(
    scores: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    apply_scale: bool,
    sorted: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """K3 MoE radix-select router on the XPU kernel (xspeedgate_ops).

    Caller (moe_fused_gate) has already passed ``covered()``, so inputs satisfy
    the XPU kernel's constraints: [M, 896] bf16/fp32 row-contiguous scores,
    fp32 contiguous bias, topk=16. The XPU op returns (weights [M,16] fp32,
    ids [M,16] int32); sorted=False gives expert-id-ascending order matching
    upstream. The signature mirrors upstream ``route_radix`` exactly.
    """

    return torch.ops.xspeedgate_ops.moe_route_radix(
        scores.contiguous(),
        bias.contiguous(),
        int(topk),
        bool(renormalize),
        float(routed_scaling_factor),
        bool(apply_scale),
        sorted,
    )
