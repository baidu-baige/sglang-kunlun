# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Binary-only cocopod MegaMoE integration for Kunlun P800 EP-MoE layers.

Uses the CocoPod extension bundled with XSpeedGate, registered under
``torch.ops.xspeedgate_ops`` alongside the sparse MLA kernels.

Supports both:
  * GLM-5.3 W4A8 packed-INT4 MoE via ``int8_int4_mega_moe`` (KL3 ``MAC_INT8_D8W4``);
  * GLM-5.3-Flash / GLM-5.2 / DS-V4.1 W8A8 MoE via ``int8_int8_mega_moe``.

Strictly opt-in via environment variables (default OFF, zero impact on the
existing DeepEP / ``kunlun_ops`` path):
  * ``SGLANG_OPT_USE_INT4_MEGA_MOE=1`` or ``SGLANG_KUNLUN_USE_MEGA_MOE=1``
    enables W4A8 MegaMoE for ``KunlunCompressedTensorsW4A8Int8MoE`` layers.
  * ``SGLANG_OPT_USE_INT8_MEGA_MOE=1`` or ``SGLANG_KUNLUN_USE_MEGA_MOE=1``
    enables W8A8 MegaMoE for per-channel ``W8A8Int8Config`` layers.
  * ``SGLANG_OPT_MEGA_MOE_BACKEND=cocopod`` (default ``cocopod`` when unset).
  * ``SGLANG_OPT_MEGA_MOE_MAX_TOKENS`` (default ``1024``) sets the target
    ``SymmBuffer`` token capacity per rank (auto-capped to fit XSHMEM budget).
  * ``SGLANG_KUNLUN_MEGA_MOE_IN_PREFILL`` (default ``1``).
  * ``SGLANG_OPT_MEGA_MOE_PER_LAYER_CHUNK_SYNC=1`` forces the legacy per-layer
    EP synchronization instead of using eligible eager batches' CPU token counts.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Optional, Tuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

# Shared SymmBuffer cache across all MoE layers matching the same shape, device & EP group.
_SYMM_BUFFERS: Dict[Tuple[int, int, int, int, int, int, int], object] = {}
_LOGGED_ONCE = False
_CAP_LOGGED_ONCE = False
_SKIP_LOGGED: set = set()
_COCOPOD_OPS: Optional[Any] = None
_COCOPOD_OPS_INFO: str = ""
_COCOPOD_AVAILABLE: Optional[bool] = None
_MAX_SYMM_HEAP_BYTES = int(3.5 * 1024 * 1024 * 1024)

# (Full TP/EP device group, maximum padded token count for this eager forward.)
_EAGER_CHUNK_PLAN: ContextVar[Optional[Tuple[dist.ProcessGroup, int]]] = ContextVar(
    "megamoe_eager_chunk_plan", default=None
)


@contextmanager
def eager_chunk_plan(ep_group: Optional[dist.ProcessGroup], max_tokens: Optional[int]):
    """Publish a batch-wide token maximum only while its eager forward runs."""
    token = _EAGER_CHUNK_PLAN.set(
        (ep_group, max_tokens) if max_tokens is not None else None
    )
    try:
        yield
    finally:
        _EAGER_CHUNK_PLAN.reset(token)


def _log_skip_once(reason: str) -> None:
    """Log each MegaMoE fallback reason at most once per process."""
    if reason not in _SKIP_LOGGED:
        _SKIP_LOGGED.add(reason)
        logger.info("sglang-kunlun megamoe_cocopod: fallback to DeepEP (%s)", reason)


def _env_truthy(name: str, default: str = "0") -> bool:
    """Return True if environment variable ``name`` is set to a truthy value."""
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def is_megamoe_enabled_for_w4a8() -> bool:
    """Return True if cocopod W4A8 MegaMoE is enabled by environment flags."""
    backend = os.environ.get("SGLANG_OPT_MEGA_MOE_BACKEND", "cocopod").strip().lower()
    if backend not in ("", "cocopod"):
        return False
    return _env_truthy("SGLANG_OPT_USE_INT4_MEGA_MOE") or _env_truthy(
        "SGLANG_KUNLUN_USE_MEGA_MOE"
    )


def is_megamoe_enabled_for_w8a8() -> bool:
    """Return True if cocopod W8A8 MegaMoE is enabled by environment flags."""
    backend = os.environ.get("SGLANG_OPT_MEGA_MOE_BACKEND", "cocopod").strip().lower()
    if backend not in ("", "cocopod"):
        return False
    return _env_truthy("SGLANG_OPT_USE_INT8_MEGA_MOE") or _env_truthy(
        "SGLANG_KUNLUN_USE_MEGA_MOE"
    )


def _ensure_cocopod_loaded() -> bool:
    """Load the CocoPod extension shipped with XSpeedGate once."""
    global _COCOPOD_AVAILABLE, _COCOPOD_OPS, _COCOPOD_OPS_INFO
    if _COCOPOD_AVAILABLE is not None:
        return _COCOPOD_AVAILABLE

    # Guard against DEEPEP_DISABLE_XLINK=1 (verified to corrupt cocopod MegaMoE
    # XSHMEM/RDMA outputs to NaN/overflow on P800). Fail fast instead of emitting
    # silent NaN garbage.
    if _env_truthy("DEEPEP_DISABLE_XLINK", "0"):
        raise RuntimeError(
            "cocopod MegaMoE is incompatible with DEEPEP_DISABLE_XLINK=1 "
            "(causes NaN/overflow in MegaMoE output). Please `unset DEEPEP_DISABLE_XLINK` "
            "in the launch script or remove it from the Pod env."
        )

    try:
        try:
            import torch_xmlir

            lib_path = os.path.join(
                os.path.dirname(torch_xmlir.__file__), "libxpuapi.so"
            )
            if os.path.exists(lib_path):
                ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
        except Exception:  # noqa: BLE001
            pass

        # The pinned XSpeedGate wheel imports its bundled CocoPod on startup.
        import xspeedgate_ops

        ns = torch.ops.xspeedgate_ops
        _COCOPOD_OPS_INFO = f"xspeedgate_ops ({xspeedgate_ops.__file__})"

        _COCOPOD_AVAILABLE = all(
            hasattr(ns, name)
            for name in ("get_symm_buffer", "int8_int4_mega_moe", "int8_int8_mega_moe")
        )
        _COCOPOD_OPS = ns if _COCOPOD_AVAILABLE else None
        if _COCOPOD_AVAILABLE:
            max_conn = int(os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "8") or "8")
            if (
                "MEGAMOE_SINGLE_STREAM" not in os.environ
                and not _env_truthy("MEGAMOE_LEGACY_RAW_DUAL_STREAM")
                and not (_env_truthy("XPU_DUAL_LAUNCH_RESERVE_HWQ") and max_conn >= 8)
            ):
                os.environ.setdefault("MEGAMOE_SINGLE_STREAM", "1")
                logger.info(
                    "sglang-kunlun megamoe_cocopod: dual-launch preconditions "
                    "not met; selecting 3-Stage single-stream safe mode."
                )
            logger.info(
                "sglang-kunlun megamoe_cocopod: ops ready (%s)", _COCOPOD_OPS_INFO
            )
        else:
            logger.warning(
                "sglang-kunlun megamoe_cocopod: MegaMoE ops missing (%s); "
                "falling back to DeepEP.",
                _COCOPOD_OPS_INFO,
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "sglang-kunlun megamoe_cocopod: failed to load cocopod (%s: %s); "
            "falling back to DeepEP.",
            type(exc).__name__,
            exc,
        )
        _COCOPOD_OPS = None
        _COCOPOD_AVAILABLE = False
    return _COCOPOD_AVAILABLE


def _get_bkcl_ctx_tensor(ep_group: dist.ProcessGroup) -> torch.Tensor:
    """Return CPU ``int64[1]`` BKCL context pointer with lazy-init barrier fallback."""
    dev = torch.device("cuda", torch.cuda.current_device())
    backend = ep_group._get_backend(dev)
    if hasattr(backend, "_comm_ptr"):
        ptr_fn = lambda: int(backend._comm_ptr())
    elif hasattr(backend, "get_bkcl_context"):
        ptr_fn = lambda: int(backend.get_bkcl_context())
    else:
        raise RuntimeError(
            f"EP group backend {type(backend).__name__} does not expose a BKCL context pointer"
        )
    ptr = ptr_fn()
    if ptr == 0:
        dist.barrier(group=ep_group)
        ptr = ptr_fn()
    if ptr == 0:
        raise RuntimeError("BKCL context pointer is still 0 after ep_group barrier")
    return torch.tensor([ptr], dtype=torch.int64, device="cpu")


def _get_or_create_symm_buffer(
    ep_group: dist.ProcessGroup,
    num_experts: int,
    max_tokens_per_rank: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
):
    """Return a shared cocopod symmetric buffer handle for the given shape."""
    dev_idx = int(torch.cuda.current_device())
    key = (
        id(ep_group),
        dev_idx,
        int(num_experts),
        int(max_tokens_per_rank),
        int(top_k),
        int(hidden_size),
        int(intermediate_size),
    )
    buf = _SYMM_BUFFERS.get(key)
    if buf is not None:
        return buf

    os.environ.setdefault("XSHMEM_SYMMETRIC_SIZE", "2147483648")
    ops = _COCOPOD_OPS
    assert ops is not None
    ctx = _get_bkcl_ctx_tensor(ep_group)
    buf = ops.get_symm_buffer(
        ctx,
        int(num_experts),
        int(max_tokens_per_rank),
        int(top_k),
        int(hidden_size),
        int(intermediate_size),
        1,
        True,
    )
    _SYMM_BUFFERS[key] = buf
    if hasattr(ops, "free_symm_buffer"):
        atexit.register(
            lambda b=buf, o=ops: o.free_symm_buffer(b) if int(b[0].item()) != 0 else None
        )
    return buf


def _cached_fp16_scale(
    layer: torch.nn.Module, attr_name: str, src: torch.Tensor
) -> torch.Tensor:
    """Cache contiguous FP16 2-D ``[E_local, O]`` weight scale on ``layer``."""
    cache_attr = f"_cocopod_megamoe_{attr_name}_fp16"
    ver = getattr(src, "_version", None)
    src_sig = (src.device, src.data_ptr(), ver)
    cached = getattr(layer, cache_attr, None)
    if cached is not None and cached[0] == src_sig:
        return cached[1]
    scale_2d = src.detach()
    if scale_2d.dim() == 3 and scale_2d.shape[-1] == 1:
        scale_2d = scale_2d.squeeze(-1)
    scale_fp16 = scale_2d.to(torch.float16).contiguous()
    setattr(layer, cache_attr, (src_sig, scale_fp16))
    return scale_fp16


def _run_dispatcher_hooks(dispatcher, hook_attr: str, arg) -> None:
    """Invoke any one-shot SBO pre/post-combine hooks registered on ``dispatcher``."""
    hooks = getattr(dispatcher, hook_attr, None)
    if hooks is None:
        return
    if callable(hooks):
        hooks(dispatcher, arg)
    elif isinstance(hooks, (list, tuple)):
        for fn in list(hooks):
            fn(dispatcher, arg)


def _safe_max_tokens_per_rank(
    world_size: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
) -> int:
    """Return max tokens/rank keeping the MegaMoE symmetric heap within XSHMEM budget."""
    _ = intermediate_size
    raw_xshmem = os.environ.get("XSHMEM_SYMMETRIC_SIZE", "").strip()
    try:
        xshmem_bytes = int(raw_xshmem) if raw_xshmem else 2147483648
    except ValueError:
        xshmem_bytes = 2147483648
    if xshmem_bytes < 64 * 1024 * 1024:
        xshmem_bytes = 2147483648
    budget = min(_MAX_SYMM_HEAP_BYTES, (xshmem_bytes * 85) // 100)
    worst_m_per_tok = world_size * top_k
    comm_bytes = world_size * (hidden_size + 4 + top_k * 8)
    symm_pool_bytes = worst_m_per_tok * (hidden_size * 2 + 40)
    compact_relay = _env_truthy("BKCL_ENABLE_IBGDA") and world_size == 8 and top_k >= 2
    if compact_relay:
        combine_bytes = (top_k + 8) * hidden_size * 2
    else:
        relay_mult = 5 if world_size == 8 else 1
        combine_bytes = top_k * hidden_size * 2 * relay_mult
    per_tok = max(1, comm_bytes + symm_pool_bytes + combine_bytes)
    safe = budget // per_tok
    return max(64, (safe // 64) * 64)


def _resolve_num_chunks(
    ep_group: dist.ProcessGroup,
    world_size: int,
    device: torch.device,
    num_tokens: int,
    max_tokens_per_rank: int,
) -> int:
    local_chunks = max(1, (num_tokens + max_tokens_per_rank - 1) // max_tokens_per_rank)
    if world_size <= 1:
        return local_chunks

    plan = _EAGER_CHUNK_PLAN.get()
    if plan is not None and plan[0] is ep_group:
        # Never fall back to a collective based on this rank's shape: other
        # ranks may already be using the same CPU plan without a collective.
        max_tokens = plan[1]
        num_chunks = max(
            1, (max_tokens + max_tokens_per_rank - 1) // max_tokens_per_rank
        )
        if local_chunks > num_chunks:
            raise RuntimeError(
                f"MegaMoE CPU chunk plan covers {num_chunks} chunks, but this rank "
                f"needs {local_chunks} for {num_tokens} tokens. Set "
                "SGLANG_OPT_MEGA_MOE_PER_LAYER_CHUNK_SYNC=1 on all ranks."
            )
        return num_chunks

    chunks_t = torch.tensor([local_chunks], dtype=torch.int64, device=device)
    dist.all_reduce(chunks_t, op=dist.ReduceOp.MAX, group=ep_group)
    return int(chunks_t.item())


def _run_cocopod_chunk(
    layer: torch.nn.Module,
    cfg,
    sym,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    is_w4: bool,
    activation_clamp: Optional[float],
    y_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute one bounded chunk (<= max_tokens_per_rank) of cocopod MegaMoE."""
    device = hidden_states.device
    num_tokens = int(hidden_states.shape[0])
    hidden_size = int(hidden_states.shape[1])
    top_k = int(cfg.top_k)

    # Always write intermediate output in bfloat16 so DeepEPMoE.forward_impl's
    # downstream clamp(-10, 10).to(float16) never sees pre-clamp fp16 inf on
    # sink tokens.
    out_dtype = torch.bfloat16

    # Handle empty DP rank or trailing empty chunk via 1-token -1 sentinel pad.
    empty_rank = num_tokens == 0
    if empty_rank:
        x_q = torch.zeros((1, hidden_size), dtype=torch.int8, device=device)
        x_sf = torch.ones((1,), dtype=torch.float32, device=device)
        ids_in = torch.full((1, top_k), -1, dtype=torch.int32, device=device)
        weights_in = torch.zeros((1, top_k), dtype=torch.float32, device=device)
        out_tokens = 1
        y = torch.empty((out_tokens, hidden_size), dtype=out_dtype, device=device)
    else:
        import kunlun_ops

        x_in = (
            hidden_states
            if hidden_states.is_contiguous()
            else hidden_states.contiguous()
        )
        x_q = torch.empty((num_tokens, hidden_size), dtype=torch.int8, device=device)
        x_sf = torch.empty((num_tokens,), dtype=torch.float32, device=device)
        kunlun_ops.quant2d(x_in, x_q, x_sf, force_sdnn=False)
        ids_in = (
            topk_ids
            if topk_ids.dtype in (torch.int32, torch.int64) and topk_ids.is_contiguous()
            else topk_ids.to(torch.int32).contiguous()
        )
        weights_in = (
            topk_weights
            if topk_weights.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and topk_weights.is_contiguous()
            else topk_weights.to(torch.float32).contiguous()
        )
        if not getattr(layer, "should_fuse_routed_scaling_factor_in_topk", True):
            rsf = getattr(cfg, "routed_scaling_factor", None)
            if rsf is not None and float(rsf) != 1.0:
                weights_in = (weights_in.float() * float(rsf)).contiguous()
        out_tokens = num_tokens
        y = (
            y_out
            if y_out is not None
            else torch.empty(
                (out_tokens, hidden_size), dtype=out_dtype, device=device
            )
        )

    ops = _COCOPOD_OPS
    assert ops is not None
    op = ops.int8_int4_mega_moe if is_w4 else ops.int8_int8_mega_moe
    op(
        y,
        x_q,
        x_sf,
        ids_in,
        weights_in,
        w13,
        w2,
        sym,
        None,
        activation_clamp,
        True,
        w13_sf,
        w2_sf,
    )
    return y[:0] if empty_rank else y


def try_cocopod_megamoe_forward(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    topk_output,
) -> Optional[torch.Tensor]:
    """Execute fused ``cocopod`` W4A8/W8A8 MegaMoE if eligible, else return ``None``."""
    global _LOGGED_ONCE, _CAP_LOGGED_ONCE

    is_w4 = bool(
        hasattr(layer, "_is_kunlun_glm53_w4a8") and layer._is_kunlun_glm53_w4a8()
    )
    is_w8 = bool(
        not is_w4
        and getattr(layer, "use_fp8_w8a8", False)
        and getattr(layer, "fp8_dtype", None) == torch.int8
        and not getattr(layer, "use_block_quant", False)
        and hasattr(layer, "w13_weight")
        and hasattr(layer, "w2_weight")
    )
    if is_w4:
        if not is_megamoe_enabled_for_w4a8():
            return None
    elif is_w8:
        if not is_megamoe_enabled_for_w8a8():
            return None
    else:
        return None

    dispatcher = getattr(layer, "dispatcher", None)
    if dispatcher is None:
        _log_skip_once("dispatcher is None")
        return None
    inner = dispatcher
    if hasattr(dispatcher, "_inners") and dispatcher._inners:
        inner = dispatcher._inners[0]
    if not hasattr(inner, "_get_impl"):
        _log_skip_once(f"dispatcher {type(inner).__name__} missing _get_impl")
        return None
    impl = inner._get_impl()
    if type(impl).__name__ not in (
        "_DeepEPDispatcherImplLowLatency",
        "_DeepEPDispatcherImplNormal",
    ):
        _log_skip_once(f"dispatcher impl={type(impl).__name__}")
        return None

    if not _env_truthy("SGLANG_KUNLUN_MEGA_MOE_IN_PREFILL", "1"):
        try:
            from sglang.srt.layers.moe.token_dispatcher.deepep import (
                get_is_extend_in_batch,
            )

            if bool(get_is_extend_in_batch()):
                return None
        except Exception:  # noqa: BLE001
            pass

    ep_group = getattr(impl, "group", None)
    if ep_group is None:
        _log_skip_once("ep_group is None")
        return None
    world_size = dist.get_world_size(ep_group)
    if world_size not in (1, 2, 4, 8):
        _log_skip_once(f"unsupported world_size={world_size}")
        return None

    cfg = getattr(layer, "moe_runner_config", None)
    if cfg is None or getattr(cfg, "activation", "silu") not in ("silu", "swiglu"):
        _log_skip_once(f"unsupported activation={getattr(cfg, 'activation', None)}")
        return None
    top_k = int(cfg.top_k)
    num_experts = int(cfg.num_experts)
    if top_k <= 0 or top_k > 8 or num_experts % world_size != 0:
        _log_skip_once(
            f"unsupported top_k={top_k} num_experts={num_experts} world={world_size}"
        )
        return None

    if not _ensure_cocopod_loaded():
        return None

    if is_w4:
        w13 = layer.w13_weight_packed
        w2 = layer.w2_weight_packed
        hidden_size = int(w2.shape[1])
        intermediate_size = int(w13.shape[1] // 2)
        if w13.shape[2] * 2 != hidden_size or w2.shape[2] * 2 != intermediate_size:
            return None
        w13_sf = _cached_fp16_scale(layer, "w13", layer.w13_weight_scale)
        w2_sf = _cached_fp16_scale(layer, "w2", layer.w2_weight_scale)
    else:
        w13 = layer.w13_weight
        w2 = layer.w2_weight
        hidden_size = int(w2.shape[1])
        intermediate_size = int(w13.shape[1] // 2)
        if w13.shape[2] != hidden_size or w2.shape[2] != intermediate_size:
            return None
        w13_sf = _cached_fp16_scale(layer, "w13", layer.w13_weight_scale)
        w2_sf = _cached_fp16_scale(layer, "w2", layer.w2_weight_scale)

    raw_env_max = (
        os.environ.get("SGLANG_OPT_MEGA_MOE_MAX_TOKENS", "").strip()
        or os.environ.get("SGLANG_OPT_INT8_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK", "").strip()
    )
    ll_max_tok = int(getattr(impl, "num_max_dispatch_tokens_per_rank", 1024))
    requested_max = int(raw_env_max) if raw_env_max else max(1024, ll_max_tok)
    safe_cap = _safe_max_tokens_per_rank(
        world_size, top_k, hidden_size, intermediate_size
    )
    max_tokens_per_rank = max(1, min(requested_max, safe_cap))
    if not _CAP_LOGGED_ONCE and max_tokens_per_rank < max(requested_max, ll_max_tok):
        _CAP_LOGGED_ONCE = True
        logger.info(
            "sglang-kunlun megamoe_cocopod: capping SymmBuffer to "
            "max_tokens=%d (safe_cap=%d, ll_max=%d); larger eager prefill "
            "steps will run in lockstep chunks.",
            max_tokens_per_rank,
            safe_cap,
            ll_max_tok,
        )

    num_tokens = int(hidden_states.shape[0])
    sym = _get_or_create_symm_buffer(
        ep_group,
        num_experts,
        max_tokens_per_rank,
        top_k,
        hidden_size,
        intermediate_size,
    )

    if hasattr(topk_output, "to_standard"):
        topk_output = topk_output.to_standard(layer_id=layer.layer_id)

    device = hidden_states.device
    topk_ids = topk_output.topk_ids
    topk_weights = topk_output.topk_weights
    clamp_val = getattr(cfg, "swiglu_limit", None)
    activation_clamp = float(clamp_val) if clamp_val is not None else None

    capturing = bool(
        hasattr(torch.cuda, "is_current_stream_capturing")
        and torch.cuda.is_current_stream_capturing()
    )
    if capturing:
        if num_tokens > max_tokens_per_rank:
            raise RuntimeError(
                f"cocopod MegaMoE received num_tokens={num_tokens} > "
                f"max_tokens_per_rank={max_tokens_per_rank} during graph capture."
            )
        y = _run_cocopod_chunk(
            layer,
            cfg,
            sym,
            hidden_states,
            topk_ids,
            topk_weights,
            w13,
            w13_sf,
            w2,
            w2_sf,
            is_w4,
            activation_clamp,
        )
    else:
        num_chunks = _resolve_num_chunks(
            ep_group, world_size, device, num_tokens, max_tokens_per_rank
        )

        if num_chunks == 1:
            y = _run_cocopod_chunk(
                layer,
                cfg,
                sym,
                hidden_states,
                topk_ids,
                topk_weights,
                w13,
                w13_sf,
                w2,
                w2_sf,
                is_w4,
                activation_clamp,
            )
        else:
            y = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
            for chunk_idx in range(num_chunks):
                start = chunk_idx * max_tokens_per_rank
                end = min(start + max_tokens_per_rank, num_tokens)
                h_slice = (
                    hidden_states[start:end]
                    if start < num_tokens
                    else hidden_states[:0]
                )
                ids_slice = topk_ids[start:end] if start < num_tokens else topk_ids[:0]
                w_slice = (
                    topk_weights[start:end] if start < num_tokens else topk_weights[:0]
                )
                y_slice = y[start:end] if start < num_tokens else None
                _run_cocopod_chunk(
                    layer,
                    cfg,
                    sym,
                    h_slice,
                    ids_slice,
                    w_slice,
                    w13,
                    w13_sf,
                    w2,
                    w2_sf,
                    is_w4,
                    activation_clamp,
                    y_out=y_slice,
                )

    _run_dispatcher_hooks(inner, "_pre_combine_hooks", None)
    if inner is not dispatcher:
        _run_dispatcher_hooks(dispatcher, "_pre_combine_hooks", None)
    _run_dispatcher_hooks(inner, "_post_combine_hooks", y)
    if inner is not dispatcher:
        _run_dispatcher_hooks(dispatcher, "_post_combine_hooks", y)

    if not _LOGGED_ONCE:
        _LOGGED_ONCE = True
        logger.info(
            "sglang-kunlun megamoe_cocopod: active (%s, E=%d, K=%d, H=%d, I=%d, "
            "world=%d, max_tokens=%d, clamp=%s, %s)",
            "W4A8 int8_int4_mega_moe" if is_w4 else "W8A8 int8_int8_mega_moe",
            num_experts,
            top_k,
            hidden_size,
            intermediate_size,
            world_size,
            max_tokens_per_rank,
            activation_clamp,
            _COCOPOD_OPS_INFO,
        )
    return y
