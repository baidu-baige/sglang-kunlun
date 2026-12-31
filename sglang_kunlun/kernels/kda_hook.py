# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun replacements for the KDA / Mamba causal depthwise conv helpers.

34 of GLM-5-Next's 45 layers are KDA linear attention, and every one of them
runs ``causal_conv1d_fn`` (extend) or ``causal_conv1d_update`` (decode) from
``sglang.kernels.ops.mamba.causal_conv1d_triton``. Both are Triton, which cannot
compile on P800, so they are routed to ``kunlun_ops`` instead - these two ops
exist there with matching semantics
(``Y = act(causal_conv1d(concat(conv_states, x)) + bias)``), including the
varlen / cache-line / ``pad_slot_id`` contract.

Layout note: the upstream contract is ``conv_states[..., dim, state_len]``, but
the KDA pool allocates ``[lines, state_len, dim]`` and hands over a transposed
view, so the buffer is really NWC. ``kunlun_ops`` takes the layout explicitly,
so the view is un-transposed here instead of being made contiguous.
"""

import math
import os
from typing import Callable, Dict, List, Optional, Tuple, Union

import importlib
import inspect
import logging

import time
import torch

import kunlun_ops
import xspeedgate_ops  # noqa: F401  -- registers torch.ops.xspeedgate_ops.*

from sglang_kunlun.kernels import kernel_ops as _kernel_ops
from sglang_kunlun.kernels.kernel_ops import register_jit_op  # noqa: F401

# Escape hatch for A/B-ing the xspeedgate op paths below against the torch
# ports that preceded them. Set to 1 to force every hook back to torch.
_FORCE_TORCH = os.environ.get("SGLANG_KUNLUN_KDA_TORCH", "0") == "1"

# Upstream passes exactly this as ``scale`` into ``kda_gate_chunk_cumsum``
# (kda.py:1114); the xspeedgate op folds the same 1/ln(2) in internally, so the
# op path is only valid when the caller asks for that scale.
_RCP_LN2 = 1.0 / math.log(2.0)

_CONV_MODULE = "sglang.kernels.ops.mamba.causal_conv1d_triton"
_L2NORM_MODULE = "sglang.kernels.ops.attention.fla.l2norm"
_KDA_MODULE = "sglang.kernels.ops.attention.fla.kda"
_RECURRENT_MODULE = "sglang.kernels.ops.attention.fla.fused_sigmoid_gating_recurrent"
_RECURRENT_MODULE_PACKED = "sglang.kernels.ops.attention.fla.fused_recurrent"
_NORM_GATE_MODULE = "sglang.kernels.ops.attention.fla.fused_norm_gate"



# ---------------------------------------------------------------------------
# A/B plumbing: per-op gate + fallback chain + shadow equivalence check.
#
# Every replacement registers through _kda_op instead of register_jit_op: it
# captures whatever was registered before it (the installed kernel_ops torch
# ports) -- or the pristine upstream symbol for keys kernel_ops does not cover
# -- so each op can be ablated or verified independently via env vars:
#   SGLANG_KUNLUN_KDA_OFF=chunk_kda_fwd,l2norm_fwd   those ops fall back per call
#   SGLANG_KUNLUN_KDA_DISABLE_ALL=1                  everything falls back
#   SGLANG_KUNLUN_KDA_SHADOW=kda_gate_chunk_cumsum   run new+old, log, return old
#   SGLANG_KUNLUN_KDA_DUMP_DIR=/abs/dir              save the first comparisons
# Shadow runs the new impl first, restores any in-place state it touched, then
# runs the fallback, logs cos/max-abs-diff per output, and returns the
# fallback result so a shadow serve is numerically identical to baseline.
# ---------------------------------------------------------------------------
logger = logging.getLogger("sglang_kunlun.kda_hook")

_FALLBACKS: Dict[str, Optional[Callable]] = {}
_ORIGINALS: Dict[str, Optional[Callable]] = {}

def _env_csv(env_key: str) -> set:
    """Parse a comma-separated environment variable into a set."""
    return {s for s in os.environ.get(env_key, "").split(",") if s}


_KDA_OFF = _env_csv("SGLANG_KUNLUN_KDA_OFF")
if "all" in _KDA_OFF or os.environ.get("SGLANG_KUNLUN_KDA_DISABLE_ALL") == "1":
    _KDA_OFF = None  # sentinel: every op falls back
_KDA_SHADOW = _env_csv("SGLANG_KUNLUN_KDA_SHADOW")
_KDA_EARLY_EXIT = _env_csv("SGLANG_KUNLUN_KDA_EARLY_EXIT")
_KDA_DUMP_DIR = os.environ.get("SGLANG_KUNLUN_KDA_DUMP_DIR")

# KDA 算子 dtype 覆盖："" = 跟随模型（默认）；"bf16" = 走 XFA 的 <bfloat16,float,...>
# 实例化（q/k/v/g/beta 转 bf16，state 用 fp32）；"fp16" = 显式 fp16。
# 背景：fp16 实例化在部分输入下会算出 NaN（见 KDA-fp16-crash-review），
# 在 fp16 路径修好之前发版走 bf16 绕行。不设该变量时本文件行为与改动前逐字一致。
_FORCE_DTYPE = os.environ.get("SGLANG_KUNLUN_KDA_FORCE_DTYPE", "").strip().lower()

# shape tracing for perf debugging: log the first N calls per op
_SHAPE_LOG_N = int(os.environ.get("SGLANG_KUNLUN_KDA_SHAPE_LOG") or 0)
_SHAPE_SEEN: dict = {}

# Whether the conv kernel applies the activation itself.  The binding only maps
# the literal "SWISH" (anything else, including the lower-case "silu" this file
# used to pass, silently lands on LINEAR), so the fused path needs that exact
# spelling.  "swish" (default) drops the standalone silu kernel and the
# out-of-place materialization it needs on the transposed buffer; "none" keeps
# the old "conv + torch silu" pair for A/B and debugging.
_CONV_ACT = os.environ.get("SGLANG_KUNLUN_KDA_CONV_ACT", "swish").strip().lower()
_CONV_ACT_ARG = "SWISH" if _CONV_ACT in ("swish", "silu") else None

# in-vivo wall-time accounting per op (includes any host sync inside calls);
# one WARNING summary line per op every _TIMING_EVERY calls
_TIMING: dict = {}
_TIMING_EVERY = 20
_TIMING_LOG = bool(os.environ.get("SGLANG_KUNLUN_KDA_TIMING"))


def _log_shapes(name: str, args: tuple, kwargs: dict):
    """Log native-op call signatures when shape tracing is enabled."""
    n = _SHAPE_SEEN.get(name, 0)
    if n >= _SHAPE_LOG_N:
        return
    _SHAPE_SEEN[name] = n + 1
    try:
        a = [f"{tuple(t.shape)}/{str(t.dtype).replace('torch.', '')}"
             f"/s{t.stride()}" if torch.is_tensor(t) else repr(t) for t in args]
        k = [f"{key}={tuple(v.shape)}/{str(v.dtype).replace('torch.', '')}"
             if torch.is_tensor(v) else f"{key}={v!r}" for key, v in kwargs.items()]
        logger.warning("kda_hook shapes[%s] #%d args=(%s) kwargs=(%s)",
                       name, n, ", ".join(a), ", ".join(k))
        dump_dir = os.environ.get("SGLANG_KUNLUN_KDA_DUMP_DIR", "")
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)
            cpu_args = tuple(t.cpu() if torch.is_tensor(t) else t for t in args)
            cpu_kw = {k: (v.cpu() if torch.is_tensor(v) else v)
                      for k, v in kwargs.items()}
            dev = next((str(t.device) for t in args if torch.is_tensor(t)), "cpu")
            torch.save({"name": name, "args": cpu_args, "kwargs": cpu_kw,
                        "device": dev},
                       os.path.join(dump_dir,
                                    f"in_{name}_{os.getpid()}_{n}.pt"))
    except Exception as exc:
        logger.warning("kda_hook shapes[%s] log failed: %s", name, exc)


# (state tensor kwarg, index kwarg) holding in-place updates that a shadow
# comparison must snapshot / restore; None index = clone the whole tensor.
_SHADOW_STATE: Dict[str, Tuple[Optional[str], Optional[str]]] = {
    "chunk_kda_fwd": ("initial_state", "initial_state_indices"),
    "fused_sigmoid_gating_delta_rule_update": ("initial_state_source", "initial_state_indices"),
    "causal_conv1d_fn": ("conv_states", "cache_indices"),
    "causal_conv1d_update": ("conv_state", "conv_state_indices"),
    "fused_recurrent_kda_fwd": ("initial_state", None),
    "fused_recurrent_kda_packed_decode": ("initial_state", "ssm_state_indices"),
}

_SHADOW_STATS: Dict[str, Dict[str, float]] = {}
_SHADOW_LOGGED: Dict[str, int] = {}


def _is_off(name: str) -> bool:
    """Whether the op is gated off to its fallback implementation."""
    return _KDA_OFF is None or name in _KDA_OFF


def _fallback_fn(name: str) -> Callable:
    """Resolve the fallback implementation registered for the op."""
    fb = _FALLBACKS.get(name)
    if fb is not None:
        return fb
    orig = _ORIGINALS.get(name)
    if orig is not None:
        return orig
    raise RuntimeError(f"kda_hook: no fallback registered for {name}")


def _kda_op(module_path: str, kernel_name: str):
    """Register impl with fallback capture and a gate/shadow dispatch wrapper."""

    def decorator(fn):
        """Register the implementation with fallback capture and dispatch."""
        prev = _kernel_ops.registered_jit_ops().get((module_path, kernel_name))
        if prev is None:
            # installed kernel_ops may register the same symbol under the
            # historical srt.layers.* spelling -- fall back to it by name
            for spec in _kernel_ops.registered_jit_ops().values():
                if spec.kernel_name == kernel_name:
                    prev = spec
                    break
        _FALLBACKS[kernel_name] = prev.impl if prev is not None else None
        try:
            orig = getattr(importlib.import_module(module_path), kernel_name)
        except Exception:
            orig = None
        _ORIGINALS[kernel_name] = None if orig is fn else orig
        if _FALLBACKS[kernel_name] is None and _ORIGINALS[kernel_name] is None:
            logger.error("kda_hook: %s has NO fallback -- gate-off will crash", kernel_name)
        _kernel_ops._JIT_OPS[(module_path, kernel_name)] = _kernel_ops.KernelSpec(
            module_path, kernel_name, _kda_dispatch(kernel_name, fn)
        )
        logger.info(
            "kda_hook: %-42s %s (fallback=%s)",
            kernel_name,
            "OFF->fallback" if _is_off(kernel_name) else "kunlun-op",
            "installed" if _FALLBACKS.get(kernel_name) is not None
            else ("upstream" if _ORIGINALS.get(kernel_name) is not None else "NONE"),
        )
        return fn

    return decorator


def _kda_dispatch(name: str, impl: Callable):
    """Build the gate/shadow/timing dispatch wrapper for one op."""
    def dispatch(*args, **kwargs):
        """Route one call per the off/shadow/early-exit mode, then run native."""
        t0 = time.perf_counter()
        try:
            return _dispatch_inner(name, impl, args, kwargs)
        finally:
            st = _TIMING.setdefault(name, [0, 0.0])
            st[0] += 1
            st[1] += time.perf_counter() - t0
            if _TIMING_LOG and st[0] % _TIMING_EVERY == 0:
                logger.warning(
                    "kda_hook timing[%s] n=%d avg=%.3fms tot=%.2fs",
                    name, st[0], st[1] / st[0] * 1e3, st[1])

    def _dispatch_inner(name, impl, args, kwargs):
        """Body of the dispatch: early-exit/off/shadow routing to native."""
        if _SHAPE_LOG_N:
            _log_shapes(name, args, kwargs)
        if name in _KDA_EARLY_EXIT:
            # perf probe: skip the computation entirely and return a finite
            # placeholder so the surrounding forward stays mechanically alive
            q = args[0] if len(args) > 0 else kwargs["q"]
            v = args[2] if len(args) > 2 else kwargs["v"]
            return torch.zeros(
                (q.shape[0], q.shape[1], q.shape[2], v.shape[-1]),
                dtype=v.dtype, device=q.device)
        if _is_off(name):
            return _fallback_fn(name)(*args, **kwargs)
        if name in _KDA_SHADOW:
            return _shadow_run(name, impl, args, kwargs)
        return impl(*args, **kwargs)

    dispatch.__name__ = impl.__name__
    dispatch.__doc__ = impl.__doc__
    return dispatch


def _out_tensors(out):
    """Flatten an op result into a list of tensors."""
    if torch.is_tensor(out):
        return [out]
    if isinstance(out, (tuple, list)):
        return [t for t in out if torch.is_tensor(t)]
    return []


def _cmp(new: torch.Tensor, old: torch.Tensor) -> Tuple[float, float]:
    """Cosine similarity and max abs diff between two tensors."""
    a = new.reshape(-1).float()
    b = old.reshape(-1).float()
    if a.numel() != b.numel() or a.numel() == 0:
        return float("nan"), float("nan")
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0, eps=1e-8).item()
    diff = (a - b).abs().max().item()
    return cos, diff


def _shadow_run(name: str, impl: Callable, args: tuple, kwargs: dict):
    """Run native and fallback on the same inputs, log deltas, return fallback."""
    bound = inspect.signature(impl).bind(*args, **kwargs)
    bound.apply_defaults()

    snap = None
    state_spec = _SHADOW_STATE.get(name)
    if state_spec is not None:
        state_kw, idx_kw = state_spec
        state = bound.arguments.get(state_kw)
        idx = bound.arguments.get(idx_kw) if idx_kw else None
        if torch.is_tensor(state):
            if idx_kw and torch.is_tensor(idx):
                rows = idx.reshape(-1).clamp_min(0).to(torch.long)
                snap = (state, state[rows].clone(), rows)
            elif state.numel() <= 64 * 1024 * 1024:
                snap = (state, state.clone(), None)
            else:
                logger.warning("kda_hook shadow %s: state too large to snapshot", name)

    new_out = impl(*bound.args, **bound.kwargs)
    new_list = _out_tensors(new_out)
    new_captures = [
        t.detach().clone() if t.numel() <= 32 * 1024 * 1024 else None for t in new_list
    ]
    new_shapes = [tuple(t.shape) for t in new_list]

    if snap is not None:
        state, data, rows = snap
        if rows is None:
            state.copy_(data)
        else:
            state[rows] = data.to(state.dtype)

    old_out = _fallback_fn(name)(*bound.args, **bound.kwargs)

    olds = _out_tensors(old_out)
    stats = _SHADOW_STATS.setdefault(name, {"n": 0, "min_cos": 1.0, "max_diff": 0.0})
    stats["n"] += 1
    parts = []
    for i, new_t in enumerate(new_captures):
        if new_t is None or i >= len(olds):
            continue
        cos, diff = _cmp(new_t, olds[i])
        stats["min_cos"] = min(stats["min_cos"], cos)
        stats["max_diff"] = max(stats["max_diff"], diff)
        parts.append(f"out{i}{list(new_shapes[i])} cos={cos:.6f} maxdiff={diff:.4g}")

    log_n = _SHADOW_LOGGED.get(name, 0)
    bad = stats["min_cos"] < 0.99
    if log_n < 5 or stats["n"] % 500 == 0 or (bad and log_n < 50):
        logger.log(
            logging.WARNING if bad else logging.INFO,
            "kda_hook shadow[%s] n=%d | %s | min_cos=%.6f max_diff=%.4g",
            name,
            stats["n"],
            " | ".join(parts),
            stats["min_cos"],
            stats["max_diff"],
        )
        _SHADOW_LOGGED[name] = log_n + 1

    if _KDA_DUMP_DIR and log_n < 3:
        try:
            os.makedirs(_KDA_DUMP_DIR, exist_ok=True)
            payload = {f"new_out{i}": t.cpu() for i, t in enumerate(new_captures) if t is not None}
            payload.update({f"old_out{i}": t.detach().cpu() for i, t in enumerate(olds)})
            if name == "chunk_kda_fwd":
                # real-input snapshot for offline contract bisection
                ba = bound.arguments
                for k in ("q", "k", "v", "g", "beta", "cu_seqlens", "A_log", "dt_bias"):
                    if torch.is_tensor(ba.get(k)):
                        payload[k] = ba[k].detach().cpu()
                payload["scale"] = float(ba.get("scale") or 0.0)
                payload["lower_bound"] = ba.get("lower_bound")
                st, ii = ba.get("initial_state"), ba.get("initial_state_indices")
                if torch.is_tensor(st) and torch.is_tensor(ii):
                    payload["pool_rows"] = st[ii.reshape(-1).clamp_min(0).to(torch.long)].detach().cpu()
                    payload["initial_state_indices"] = ii.detach().cpu()
            torch.save(payload, os.path.join(_KDA_DUMP_DIR, f"{name}_{stats['n']}.pt"))
        except Exception as exc:
            logger.warning("kda_hook shadow dump failed: %s", exc)

    return old_out


@_kda_op(_NORM_GATE_MODULE, "layer_norm_gated_fwd")
def layer_norm_gated_fwd_kunlun(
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
    """Fused (layer|rms)norm + output-gate forward.

    KDA's ``o_norm`` runs this per layer (34 layers per token). ``xspeedgate_ops``
    has this op with a signature that matches upstream argument for argument, so
    the fast path is a direct call; the torch port below is kept as the reference
    / fallback (``SGLANG_KUNLUN_KDA_TORCH=1``) and mirrors
    ``layer_norm_gated_fwd_kernel``: optional residual add first (and that sum,
    not ``x``, is what gets normalized and returned as ``residual_out``), fp32
    statistics, then the gate ``y * g * sigmoid(g)`` for swish/silu.
    """

    assert x.dim() == 2, f"expected 2D x, got {tuple(x.shape)}"

    if not _FORCE_TORCH:
        # The op requires x/g/weight/bias to share a dtype and to be contiguous.
        dtypes = {t.dtype for t in (x, g, weight, bias) if t is not None}
        if len(dtypes) == 1:
            return torch.ops.xspeedgate_ops.layer_norm_gated_fwd(
                x.contiguous(),
                g.contiguous(),
                None if weight is None else weight.contiguous(),
                None if bias is None else bias.contiguous(),
                activation,
                eps,
                None if residual is None else residual.contiguous(),
                out_dtype,
                residual_dtype,
                is_rms_norm,
            )

    if residual is not None:
        residual_dtype = residual.dtype

    xf = x.float()
    if residual is not None:
        xf = xf + residual.float()
    if residual is not None or (
        residual_dtype is not None and residual_dtype != x.dtype
    ):
        residual_out = xf.to(residual_dtype)
    else:
        residual_out = None

    if is_rms_norm:
        mean = None
        var = xf.pow(2).mean(-1, keepdim=True)
        centered = xf
    else:
        mean_keep = xf.mean(-1, keepdim=True)
        centered = xf - mean_keep
        var = centered.pow(2).mean(-1, keepdim=True)
        mean = mean_keep.squeeze(-1)
    rstd_keep = torch.rsqrt(var + eps)

    y = centered * rstd_keep
    if weight is not None:
        y = y * weight.float()
    if bias is not None:
        y = y + bias.float()

    gf = g.float()
    if activation in ("swish", "silu"):
        y = y * gf * torch.sigmoid(gf)
    elif activation == "sigmoid":
        y = y * torch.sigmoid(gf)
    else:
        raise NotImplementedError(f"kunlun layer_norm_gated: act {activation!r}")

    return y.to(out_dtype or x.dtype), mean, rstd_keep.squeeze(-1), residual_out


_CU_CPU_CACHE: dict = {}
_NATIVE_CALLS: dict = {}


def _cu_cpu(
    cu_seqlens: torch.Tensor, expect_total: Optional[int] = None
) -> torch.Tensor:
    """int32 CPU copy of cu_seqlens, cached within one forward step.

    ``kimi_delta_attention`` reads sequence lengths on the host, so the
    wrapper must produce a CPU copy.  ``.cpu()`` on a CUDA tensor is a full
    stream sync; in serving the queue holds the whole step's queued kernels,
    so syncing once per layer stalls the pipeline, hence the cache.

    ``(data_ptr, shape)`` alone is not a safe key.  kda_backend rebuilds the
    tensor per layer as ``query_start_loc.to(torch.int32)``, so the caching
    allocator hands the next step's cu_seqlens the address the previous step
    just freed; an extend with the same number of sequences then hits the stale
    entry and the op ran with the previous batch's lod (observed: a 451-token
    prefill picked up the preceding 1017-token prefill's cu_seqlens and tripped
    the kunlun length guard).  ``expect_total`` is the token count of the q this
    lod has to describe: constant across the layers of one step, different as
    soon as the batch changes.  It joins the key and is re-checked after every
    fresh copy, so a wrong lod fails here with a readable message instead of
    inside the kernel.
    """
    if cu_seqlens.is_cpu:
        return cu_seqlens.to(torch.int32)
    key = (cu_seqlens.data_ptr(), tuple(cu_seqlens.shape), expect_total)
    hit = _CU_CPU_CACHE.get(key)
    if hit is not None:
        return hit
    cpu = cu_seqlens.to(torch.int32).cpu()
    if expect_total is not None and int(cpu[-1]) != expect_total:
        raise RuntimeError(
            "kunlun chunk_kda_fwd: cu_seqlens total %d does not describe the %d "
            "q tokens of this forward" % (int(cpu[-1]), expect_total)
        )
    _CU_CPU_CACHE.clear()  # one step's tensor at a time
    _CU_CPU_CACHE[key] = cpu
    return cpu


def _kda_gate_activation(
    g: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: Optional[torch.Tensor],
    lower_bound: Optional[float],
) -> torch.Tensor:
    """Natural-log-space KDA gate: fp32, per token, no cumsum and no log2 scale.

    This is the activation half of ``kda_gate_chunk_cumsum_vector_kernel``.
    """

    H, K = g.shape[-2], g.shape[-1]
    x = g.float()
    if dt_bias is not None:
        x = x + dt_bias.reshape(1, 1, H, K).float()
    a = A_log.reshape(H).float().exp().reshape(1, 1, H, 1)
    if lower_bound is None:
        # softplus with the kernel's linear cutoff at 20.0
        sp = torch.where(x < 20.0, torch.log1p(x.exp()), x)
        return -a * sp
    return lower_bound * torch.sigmoid(a * x)


def _chunk_local_cumsum_(out: torch.Tensor, chunk_size: int) -> None:
    """In-place chunk-local cumsum along dim 0 of ``out`` ([T, H, K])."""

    total = out.shape[0]
    for start in range(0, total, chunk_size):
        stop = min(start + chunk_size, total)
        out[start:stop] = out[start:stop].cumsum(0)


@_kda_op(_KDA_MODULE, "kda_gate_chunk_cumsum")
def kda_gate_chunk_cumsum_kunlun(
    g: torch.Tensor,
    A_log: torch.Tensor,
    chunk_size: int,
    scale: float = None,
    dt_bias: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    output_dtype: Optional[torch.dtype] = torch.float,
    chunk_indices: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = None,
) -> torch.Tensor:
    """Fused KDA gate activation + chunk-local cumsum.

    ``xspeedgate_ops.fused_kda_gate_chunk_cumsum`` covers this, but it is the
    *wider* fusion: it also does ``sigmoid(raw_beta)`` and it folds the 1/ln(2)
    scale in unconditionally, so the op path only applies when the caller asked
    for that scale. beta is computed separately upstream, so a zero placeholder
    is passed and the second return value dropped.

    The torch reference below mirrors ``kda_gate_chunk_cumsum_vector_kernel``
    exactly: fp32 activation, then a cumsum that restarts at every ``chunk_size``
    boundary and never crosses a sequence boundary, then the ``scale``
    (log2(e)) multiply - in that order, since the downstream chunk kernels
    consume log2-space gates.
    """

    assert g.dim() == 4, f"expected [B, T, H, K] gate, got {tuple(g.shape)}"
    B, T, H, K = g.shape
    if cu_seqlens is not None:
        assert B == 1, "varlen KDA gate expects batch 1"

    if not _FORCE_TORCH and scale is not None and abs(scale - _RCP_LN2) < 1e-9:
        # dt_bias arrives flat ([H*K]); the op wants the [H, K] gate bias.
        g_bias = None if dt_bias is None else dt_bias.reshape(H, K).float().contiguous()
        raw_beta = g.new_zeros((B, T, H))
        gate, _beta = torch.ops.xspeedgate_ops.fused_kda_gate_chunk_cumsum(
            g.contiguous(),
            raw_beta,
            A_log.reshape(H).float().contiguous(),
            g_bias,
            1.0,  # softplus beta
            20.0,  # softplus linear-branch threshold, as in the torch port
            lower_bound,
            cu_seqlens,
            chunk_indices,
            chunk_size,
            output_dtype or torch.float32,
        )
        return gate

    out = _kda_gate_activation(g, A_log, dt_bias, lower_bound).contiguous()

    if cu_seqlens is None:
        for b in range(B):
            _chunk_local_cumsum_(out[b], chunk_size)
    else:
        bounds = cu_seqlens.tolist()
        for start, stop in zip(bounds[:-1], bounds[1:]):
            if stop > start:
                _chunk_local_cumsum_(out[0, start:stop], chunk_size)

    if scale is not None:
        out = out * scale
    return out.to(output_dtype or g.dtype)


# Upstream default; kept local so the import graph stays independent.
PAD_SLOT_ID = -1


@_kda_op(_RECURRENT_MODULE, "fused_sigmoid_gating_delta_rule_update")
def fused_sigmoid_gating_delta_rule_update_kunlun(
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
    **kwargs,
) -> torch.Tensor:
    """Torch port of the fused gating + recurrent delta-rule decode step.

    ``kunlun_ops.fused_sigmoid_gating_delta_rule_update`` exists but is the
    Qwen3-Next / GDN shape: a per-head *scalar* gate (``a`` is
    ``[B, T, HV]``, ``A_log`` / ``dt_bias`` are ``[HV]``). KDA gates per K
    channel, which that op cannot express, so the recurrence is done in torch.
    Decode runs one token per sequence, so this is a handful of elementwise ops
    per layer rather than a real loop.

    Follows ``fused_sigmoid_gating_delta_rule_update_kernel`` step by step: gate,
    ``beta = sigmoid(b)``, optional q/k l2norm, ``q *= scale``, ``h *= exp(g)``,
    ``v -= h @ k``, ``v *= beta``, ``h += outer(k, v)``, ``o = h @ q``, then the
    final state is written back to the pool rows named by
    ``initial_state_indices`` (negative index = padding, left untouched).
    """

    if not _FORCE_TORCH and intermediate_states_buffer is None and not disable_state_update:
        # Native fused decode (XSG fused_recurrent_kda_fwd): one kernel covers
        # gate + l2norm + recurrence + state write-back. The torch chain below
        # stays as the _FORCE_TORCH fallback; MTP verify and ReplaySSM paths
        # (intermediate_states_buffer / cache_ring) keep the torch port.
        from sglang_kunlun.kernels.k3_recurrent import (
            fused_recurrent_kda_decode as _k3_native_decode,
        )
        if cu_seqlens is None:
            nb, nt = q.shape[0], q.shape[1]
            cu_seqlens = torch.arange(nb + 1, device=q.device, dtype=torch.int64) * nt
        return _k3_native_decode(
            A_log=A_log, dt_bias=dt_bias, q=q, k=k, v=v, a=a, b=b,
            initial_state_source=initial_state_source,
            initial_state_indices=initial_state_indices,
            cu_seqlens=cu_seqlens, scale=scale, lower_bound=lower_bound,
        )

    if cache_ring:
        raise NotImplementedError(
            "kunlun fused_sigmoid_gating_delta_rule_update: the fused ReplaySSM "
            "ring-write is not wired up (needs --enable-linear-replayssm[-spec])"
        )
    if not is_kda:
        raise NotImplementedError(
            "kunlun fused_sigmoid_gating_delta_rule_update: only the KDA "
            "(per-channel gate) path is ported"
        )

    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[3]
    if scale is None:
        scale = K**-0.5

    n_seq = B if cu_seqlens is None else cu_seqlens.numel() - 1
    if cu_seqlens is None:
        steps = T
    else:
        # Derive the per-sequence step count from shapes rather than reading
        # cu_seqlens back to host: a .tolist() here is a device->host sync, and
        # this function runs inside the decode CUDA-graph capture where such a
        # readback is not valid. Decode packs an equal number of tokens per
        # sequence (T == n_seq * steps), which is what the recurrence below
        # assumes anyway.
        assert B == 1, "varlen decode expects batch 1"
        assert (
            T % n_seq == 0
        ), f"ragged decode step is not supported: T={T} n_seq={n_seq}"
        steps = T // n_seq

    # [n_seq, steps, ...] views over the packed token axis.
    def per_seq(x, heads, dim):
        """Yield (batch, start, end) triples for a ragged batch."""
        return x.reshape(n_seq, steps, heads, dim).float()

    q_s = per_seq(q, H, K)
    k_s = per_seq(k, H, K)
    v_s = per_seq(v, HV, V)
    a_s = per_seq(a, HV, K)
    # beta = sigmoid(b), matching `b_beta = 1.0 / (1.0 + tl.exp(-b_b))` in
    # fused_sigmoid_gating_delta_rule_update_kernel. The caller passes b raw
    # (the extend path sigmoids it inside chunk_kda), so skipping it here scales
    # the delta-rule write by the wrong factor -- and for b < 0 by the wrong
    # sign. Measured against a fp32 reference: with the sigmoid the output
    # matches the Triton kernel at cos 0.999993, without it at cos 0.4926.
    beta_s = torch.sigmoid(b.reshape(n_seq, steps, HV).float())


    if use_qk_l2norm_in_kernel:
        q_s = q_s * torch.rsqrt(q_s.pow(2).sum(-1, keepdim=True) + 1e-6)
        k_s = k_s * torch.rsqrt(k_s.pow(2).sum(-1, keepdim=True) + 1e-6)
    q_s = q_s * scale

    # GQA: every group of HV // H value heads shares one k/q head.
    if HV != H:
        repeat = HV // H
        q_s = q_s.repeat_interleave(repeat, dim=2)
        k_s = k_s.repeat_interleave(repeat, dim=2)

    x = a_s + dt_bias.reshape(1, 1, HV, K).float()
    a_coef = A_log.reshape(1, 1, HV, 1).float().exp()
    if lower_bound is not None:
        g = lower_bound * torch.sigmoid(a_coef * x)
    else:
        bx = softplus_beta * x
        sp = torch.where(
            bx <= softplus_threshold, torch.log1p(bx.exp()) / softplus_beta, x
        )
        g = -a_coef * sp

    slots = initial_state_indices.reshape(-1)[:n_seq]
    valid = slots >= 0
    valid4 = valid.reshape(-1, 1, 1, 1)
    # Everything from here on must be shape-static and free of device->host
    # syncs: this runs inside the decode CUDA-graph capture, where a reduction
    # (.min()/.item()) is only *recorded*, so reading it back yields the
    # unexecuted kernel's garbage output, and a data-dependent shape
    # (h[valid]) turns that garbage into an absurd allocation. Padding rows
    # (slot -1) are clamped onto row 0 and masked out instead of being sliced
    # away.
    gather = slots.clamp_min(0).to(torch.long)
    # Pool rows are [HV, V, K]; padding rows read as zero state.
    orig = initial_state_source.index_select(0, gather).float()
    h = torch.where(valid4, orig, torch.zeros_like(orig))

    o = q.new_empty(B, T, HV, V)
    o_s = o.reshape(n_seq, steps, HV, V)

    # MTP verify: every draft step's post-update state is cached, and under a
    # draft *tree* each step restarts from its parent's cached state instead of
    # the running one (chain verify == parent is the previous step, so no
    # reload). The cache is addressed exactly as the kernel does it, flat:
    # row = cache_idx * cache_steps + step, each row [HV, V, K].
    cache_flat = None
    parent = None
    if intermediate_states_buffer is not None:
        assert intermediate_state_indices is not None
        cache_stride_steps = (
            cache_steps if cache_steps is not None else intermediate_states_buffer.shape[1]
        )
        cache_flat = intermediate_states_buffer.reshape(-1, HV, V, K)
        # reshape() silently copies a non-contiguous buffer, which would drop
        # every cached step on the floor instead of failing.
        assert (
            cache_flat.data_ptr() == intermediate_states_buffer.data_ptr()
        ), "intermediate_states_buffer must be flattenable as a view"
        c_idx = intermediate_state_indices.reshape(-1)[:n_seq]
        c_valid = c_idx >= 0
        c_base = c_idx.clamp_min(0).to(torch.long) * cache_stride_steps
        c_valid4 = c_valid.reshape(-1, 1, 1, 1)
        parent = (
            None
            if retrieve_parent_token is None
            else retrieve_parent_token[:n_seq, :steps].long()
        )

    for t in range(steps):
        if cache_flat is not None and parent is not None and t > 0:
            from_parent = cache_flat.index_select(
                0, c_base + parent[:, t]
            ).float()
            h = torch.where(c_valid4, from_parent, h)
        h = h * g[:, t].unsqueeze(-2).exp()
        kt = k_s[:, t]  # [n_seq, HV, K]
        vt = v_s[:, t] - (h * kt.unsqueeze(-2)).sum(-1)
        vt = vt * beta_s[:, t].unsqueeze(-1)
        h = h + vt.unsqueeze(-1) * kt.unsqueeze(-2)
        o_s[:, t] = (h * q_s[:, t].unsqueeze(-2)).sum(-1).to(o.dtype)
        if cache_flat is not None:
            _masked_index_copy_(cache_flat, c_base + t, h, c_valid)

    if not disable_state_update:
        # index_copy_ leaves the write order undefined when indices repeat, and
        # every padding row clamps onto row 0 -- so if row 0 is also a real slot
        # in this batch, a padding write could clobber its update. Point the
        # padding rows at the first valid row *and* hand them that row's
        # payload, making the duplicates byte-identical and the order moot.
        first_valid = torch.argmax(valid.to(torch.uint8)).reshape(1)
        idx = torch.where(
            valid, gather, gather.index_select(0, first_valid).expand_as(gather)
        )
        val = torch.where(valid4, h, h.index_select(0, first_valid).expand_as(h))
        # An all-padding batch has no first valid row; rewrite what was read so
        # the pool is left untouched.
        val = torch.where(valid.any(), val, orig)
        initial_state_source.index_copy_(
            0, idx, val.to(initial_state_source.dtype)
        )
    return o


@_kda_op(_KDA_MODULE, "chunk_kda_fwd")
def chunk_kda_fwd_kunlun(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = None,
    output_intermediate_states: bool = False,
) -> torch.Tensor:
    """Whole-pipeline replacement for the KDA extend chunk kernels.

    Upstream ``chunk_kda_fwd`` is a chain of five Triton kernels (intra, delta
    solve, state recurrence, inter output), none of which can compile on P800.
    ``kunlun_ops.kimi_delta_attention`` implements the same gated delta rule
    end to end, so the replacement is done at this level instead of per kernel.

    Semantics were pinned empirically against a serial torch reference
    (see /tmp probes): ``alpha`` is the q scale, ``g`` is expected per token in
    *natural*-log space (not the log2 / chunk-cumsum form the Triton chain
    wants), ``h0`` / ``ht`` are ``[num_seqs, H, V, K]`` fp32 with ``ht`` written
    to a separate buffer, and ``o`` is ``[1, T, H, V]`` in the activation dtype.
    """

    if output_intermediate_states:
        raise NotImplementedError(
            "kunlun chunk_kda_fwd: kimi_delta_attention only returns the final "
            "state, so the mamba radix track path (per-chunk states) is not "
            "supported; run with --disable-radix-cache"
        )
    if cu_seqlens is None:
        raise NotImplementedError("kunlun chunk_kda_fwd requires varlen cu_seqlens")

    assert q.dim() == 4 and q.shape[0] == 1, f"expected [1, T, H, K] q, got {tuple(q.shape)}"

    # vendor binding dtype 规则（kimi_delta_attention wrapper）: bf16 qkv 时
    # aux 由 wrapper 自动转 fp32；fp16 qkv 无自动 cast，g/beta/h0/ht 必须同 q
    # dtype（fp16），否则 create_xops_tensor<T2> 报 left=float right T=float16。
    aux_dtype = torch.float32 if q.dtype == torch.bfloat16 else q.dtype
    if A_log is not None:
        g = _kda_gate_activation(g, A_log, dt_bias, lower_bound).to(aux_dtype)
    else:
        # Caller already applied the activation; it is in natural-log space
        # (upstream converts to log2 inside the cumsum), which is what the
        # kunlun op wants.
        g = g.to(aux_dtype)

    cu_xpu = cu_seqlens.to(torch.int32)
    cu_cpu = _cu_cpu(cu_seqlens, expect_total=q.shape[1])
    num_seqs = cu_cpu.numel() - 1

    # kimi_delta_attention takes states as a dense per-sequence stack, so the
    # pool rows selected by initial_state_indices are gathered in and the final
    # states scattered back (upstream updates the pool in place).
    slots = initial_state_indices.to(torch.long)[:num_seqs]
    h0 = initial_state.index_select(0, slots).to(aux_dtype).contiguous()
    ht = torch.empty_like(h0)
    o = torch.empty(
        q.shape[0], q.shape[1], q.shape[2], v.shape[-1], dtype=v.dtype, device=v.device
    )

    _n = _NATIVE_CALLS.get("chunk_kda_fwd", 0)
    _NATIVE_CALLS["chunk_kda_fwd"] = _n + 1
    if _n < 5:
        logger.info("kda_hook NATIVE-PATH #%d: chunk_kda_fwd -> kunlun_ops"
                       ".kimi_delta_attention T=%d n_seq=%d", _n + 1, q.shape[1],
                       cu_cpu.numel() - 1)
    if _FORCE_DTYPE:
        # 只翻本算子的输入输出 dtype；initial_state 池与写回语义完全不动
        if _FORCE_DTYPE == "bf16":
            _qd, _ad = torch.bfloat16, torch.float32
        elif _FORCE_DTYPE == "fp16":
            _qd, _ad = torch.float16, torch.float16
        else:
            raise ValueError("SGLANG_KUNLUN_KDA_FORCE_DTYPE 只支持 bf16/fp16，收到 %r"
                             % _FORCE_DTYPE)
        logger.warning("KDA-FORCE-DTYPE %s: model=%s -> q/k/v=%s aux=%s (T=%d)",
                       _FORCE_DTYPE, q.dtype, _qd, _ad, q.shape[1])
        _ht = torch.empty_like(h0.to(_ad))
        _o = torch.empty(q.shape[0], q.shape[1], q.shape[2], v.shape[-1],
                         dtype=_qd, device=v.device)
        _ret = kunlun_ops.kimi_delta_attention(
            q.to(_qd).contiguous(),
            k.to(_qd).contiguous(),
            v.to(_qd).contiguous(),
            g.to(_ad).contiguous(),
            beta.to(_ad).contiguous(),
            h0.to(_ad),
            _ht,
            _o,
            scale,
            cu_cpu,
            cu_xpu,
            False,
        )
        if _n < 5:
            logger.info("kda_hook NATIVE-PATH #%d: returned %d", _n + 1, _ret)
        initial_state.index_copy_(0, slots, _ht.to(initial_state.dtype))
        return _o.to(q.dtype)

    _ret = kunlun_ops.kimi_delta_attention(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta.to(aux_dtype).contiguous(),
        h0,
        ht,
        o,
        scale,
        cu_cpu,
        cu_xpu,
        False,
    )
    if _n < 5:
        logger.info("kda_hook NATIVE-PATH #%d: returned %d", _n + 1, _ret)
    initial_state.index_copy_(0, slots, ht.to(initial_state.dtype))
    return o


def _normalize_activation(activation: Union[bool, str, None]) -> Optional[str]:
    """Map the upstream ``activation`` argument onto a kunlun_ops act name."""

    if activation is None or activation is False:
        return None
    if activation is True:
        return "silu"
    if activation in ("silu", "swish"):
        return "silu"
    raise NotImplementedError(f"kunlun causal_conv1d: unsupported act {activation!r}")


def _conv_state_as_nwc(conv_state: torch.Tensor) -> torch.Tensor:
    """Return the state buffer as ``[lines, state_len, dim]`` without a copy.

    Upstream passes ``[lines, dim, state_len]``. When that tensor is a
    transposed view of an NWC buffer (``stride(-2) == 1``) the transpose is
    simply undone; otherwise a contiguous NWC copy is unavoidable, and the
    caller must write it back.
    """

    if conv_state.stride(-2) == 1:
        return conv_state.transpose(-1, -2)
    return conv_state.transpose(-1, -2).contiguous()


def _state_in_dtype(state_nwc: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Return the state in ``dtype``.

    kunlun_ops dispatches the conv on one dtype for x / y / weight / state, but
    the KDA pool may hold conv states in fp32 while activations are bf16. The
    state buffer is small (tens of MB for the whole pool), so a cast copy is
    acceptable; the caller writes it back.
    """

    if state_nwc.dtype == dtype:
        return state_nwc
    return state_nwc.to(dtype)


def _apply_activation(y: torch.Tensor, act: Optional[str]) -> torch.Tensor:
    """Apply the activation in torch.

    ``kunlun_ops`` accepts an ``act`` / ``silu_activation`` argument but this
    build ignores it: with ``act="silu"`` the output matches the *un*-activated
    reference to 1.9e-7. Silently dropping the activation would be a
    hard-to-spot accuracy bug, so the activation is always applied here and
    ``act`` is never handed to the kernel.
    """

    if act is None:
        return y
    assert act == "silu"
    return torch.nn.functional.silu(y)


@_kda_op(_L2NORM_MODULE, "l2norm_fwd")
def l2norm_fwd_kunlun(
    x: torch.Tensor,
    eps: float = 1e-6,
    output_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Row-wise ``x / sqrt(sum(x*x) + eps)`` over the last dim.

    ``chunk_kda`` calls this on q and k before the chunk pipeline. The
    ``xspeedgate_ops`` op is fp32-only with eps hardwired to 1e-6 and wants a 4D
    input, which is exactly the ``chunk_kda`` call shape - only the dtype needs
    bridging. The torch reference does the reduction in fp32 too, to match the
    Triton kernel, which accumulates in fp32 regardless of input dtype.
    """

    if not _FORCE_TORCH and x.dim() == 4 and abs(eps - 1e-6) < 1e-12:
        res = torch.ops.xspeedgate_ops.l2norm_fwd(x.float().contiguous())
        return res.to(output_dtype or x.dtype)

    flat = x.reshape(-1, x.shape[-1]).float()
    normed = flat * torch.rsqrt(flat.pow(2).sum(-1, keepdim=True) + eps)
    return normed.to(output_dtype or x.dtype).view(x.shape)


_WARNED_HOST_LOD: set = set()


def _conv_lod_from_host(
    host_lod: Optional[dict],
    key: str,
    seq_lens_cpu: List[int],
    cu_seqlen: int,
    xpu_tensor: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """int32 host copy of one conv lod tensor, without draining the device queue.

    ``host_lod`` is the bundle the upstream call site passes down (see the
    ``host_lod`` documentation on ``causal_conv1d_fn``): every value is produced
    where it is already known -- ``seq_lens_cpu`` for the lod, the step's metadata
    for the cache slots, ``extend_prefix_lens_cpu`` for the flag. A key that is
    absent falls back to ``xpu_tensor.cpu()``, i.e. the previous behaviour, so this
    is a pure win when the caller cooperates and a no-op when it does not.

    A host value is only used once it has been checked against this forward: a lod
    that does not describe the packed batch makes the vendor kernel address the
    neighbouring rows of the fused projection instead of its own -- right
    magnitude, uncorrelated output, and no error from the op. Anything that does
    not check out is reported once and served from the device copy, so an
    unanticipated layout degrades to the old path instead of corrupting a result
    or killing a serving step.
    """

    if xpu_tensor is None:
        return None
    batch_size = len(seq_lens_cpu)
    cpu = None if host_lod is None else host_lod.get(key)
    if cpu is None and key == "query_start_loc_cpu":
        # Pure function of the caller's host lengths, so rebuild it rather than
        # paying for a device copy when the call site did not supply one.
        offsets = [0]
        for length in seq_lens_cpu:
            offsets.append(offsets[-1] + length)
        if offsets[-1] == cu_seqlen:
            cpu = torch.tensor(offsets, dtype=torch.int32)
    if cpu is None:
        return xpu_tensor.cpu()
    if key == "query_start_loc_cpu":
        ok = cpu.numel() == batch_size + 1 and int(cpu[-1]) == cu_seqlen
        expected = "numel=%d last=%d" % (batch_size + 1, cu_seqlen)
    else:
        # The device tensor is what the kernel will index, so a host mirror that
        # matches its length is the same array the old `.cpu()` would have
        # produced -- regardless of how many of those rows this conv handles.
        ok = cpu.numel() == xpu_tensor.numel()
        expected = "numel=%d" % xpu_tensor.numel()
    if not ok:
        if key not in _WARNED_HOST_LOD:
            _WARNED_HOST_LOD.add(key)
            logger.warning(
                "kda causal_conv1d: host %s does not describe this forward "
                "(numel=%d last=%s, expected %s) -- falling back to the device copy",
                key,
                cpu.numel(),
                cpu[-1].item(),
                expected,
            )
        return xpu_tensor.cpu()
    return cpu


@_kda_op(_CONV_MODULE, "causal_conv1d_fn")
def causal_conv1d_fn_kunlun(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens_cpu: List[int],
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    pad_slot_id: int = PAD_SLOT_ID,
    validate_data: bool = False,
    host_lod: Optional[dict] = None,
    **kwargs,
) -> torch.Tensor:
    """Varlen depthwise causal conv on ``x[dim, cu_seqlen]`` via kunlun_ops.

    ``host_lod`` carries the host-side lod the vendor binding asks for alongside
    the device pointers (keys: ``query_start_loc_cpu``, ``cache_indices_cpu``,
    ``has_initial_state_cpu``). The caller produces them where they are known, so
    this wrapper does not have to fetch them from the device; anything missing
    falls back to the device copy.
    """

    assert x.dim() == 2, f"kunlun causal_conv1d_fn expects 2D x, got {tuple(x.shape)}"
    assert x.stride(0) == 1, "kunlun causal_conv1d_fn needs channel-last x"
    dim, cu_seqlen = x.shape
    width = weight.shape[1]

    # The op addresses x as packed NWC ([tokens, dim] with row pitch == dim).
    # channel-last alone is not enough: the KDA backend passes
    # `mixed_qkv.transpose(0, 1)`, and mixed_qkv is a torch.split slice of the
    # fused qkvbfg projection, so the row pitch is the fused width (4160), not
    # dim (3072). stride(0) == 1 still holds, so this used to pass the assert and
    # then read 1088 elements of the neighbouring gate/beta block per row --
    # output with the right magnitude but uncorrelated (measured cos 0.013).
    if x.stride(1) != dim:
        x = x.transpose(0, 1).contiguous().transpose(0, 1)

    # Do not use empty_like: it would inherit the caller's (possibly non-packed)
    # strides for the same reason.
    out = torch.empty(cu_seqlen, dim, dtype=x.dtype, device=x.device).transpose(0, 1)
    state_nwc = _conv_state_as_nwc(conv_states)
    state_arg = _state_in_dtype(state_nwc, x.dtype)
    num_cache_lines, state_width, state_dim = state_arg.shape
    # zzl-CONVFIX: snapshot the carried-in window; the native kernel does not
    # write the output window (it stays zero), so it is rebuilt in torch below.
    _zzl_prior = state_arg.detach().clone()
    assert state_dim == dim, f"conv state dim {state_dim} != x dim {dim}"
    assert state_width >= width - 1

    batch_size = len(seq_lens_cpu)
    # The vendor binding needs each lod as both a host and a device pointer
    # (api::VectorParam<int>), so the host side has to come from somewhere. Ask the
    # caller first (causal_conv1d_fn's host_lod) and only drain the stream when it
    # had nothing to give: one blocking sync per conv call used to add up to 54 per
    # KDA layer group per step, each of them waiting for the whole queued step.
    qsl_xpu = query_start_loc.to(torch.int32)
    qsl_cpu = _conv_lod_from_host(
        host_lod, "query_start_loc_cpu", seq_lens_cpu, cu_seqlen, qsl_xpu
    )
    cache_idx_xpu = None if cache_indices is None else cache_indices.to(torch.int32)
    cache_idx_cpu = _conv_lod_from_host(
        host_lod, "cache_indices_cpu", seq_lens_cpu, cu_seqlen, cache_idx_xpu
    )
    init_xpu = None if has_initial_state is None else has_initial_state.to(torch.int32)
    init_cpu = _conv_lod_from_host(
        host_lod, "has_initial_state_cpu", seq_lens_cpu, cu_seqlen, init_xpu
    )

    kunlun_ops.causal_conv1d_fn(
        x,
        out,
        dim,
        cu_seqlen,
        weight.to(x.dtype),
        width,
        state_arg,
        num_cache_lines,
        state_width,
        qsl_cpu,
        qsl_xpu,
        batch_size,
        # The binding types the optional bias as float32 regardless of x dtype.
        bias=None if bias is None else bias.float(),
        cache_indices_cpu=cache_idx_cpu,
        cache_indices_xpu=cache_idx_xpu,
        has_initial_state_cpu=init_cpu,
        has_initial_state_xpu=init_xpu,
        act=_CONV_ACT_ARG,
        pad_slot_id=pad_slot_id,
        is_ncw=False,
    )
    # The native prefill conv does not populate the persistent window (it is
    # left all zero), and decode then reads a zero window and diverges from the
    # first generated token.  Rebuild each sequence's window from the last
    # (width - 1) pre-conv inputs, oldest-first, prepending the carried-in
    # window when this chunk is shorter than the window.  Layout matches the
    # pool: [lines, dim, state_len].
    if cache_indices is not None:
        _sl = conv_states.shape[-1]
        _xt = x.transpose(0, 1)                    # [cu_seqlen, dim] oldest-first
        _ci = cache_indices.reshape(-1).to(torch.long)
        _hasinit = None if has_initial_state is None else has_initial_state.reshape(-1)
        for _s in range(batch_size):
            _line = int(_ci[_s].item())
            if _line < 0 or _line >= conv_states.shape[0]:
                continue
            _t0 = int(qsl_cpu[_s].item())
            _t1 = int(qsl_cpu[_s + 1].item())
            _newtok = _xt[_t0:_t1]                 # [T, dim]
            if _hasinit is not None and bool(_hasinit[_s].item()):
                _pri = _zzl_prior[_line].to(_newtok.dtype)   # [state_width, dim]
                _full = torch.cat([_pri, _newtok], dim=0)
            else:
                _full = _newtok
            _win = _full[-_sl:]                    # [<=_sl, dim]
            _wcol = torch.zeros(_sl, dim, dtype=conv_states.dtype, device=x.device)
            if _win.shape[0] > 0:
                _wcol[_sl - _win.shape[0]:] = _win.to(conv_states.dtype)
            conv_states[_line] = _wcol.transpose(0, 1)       # -> [dim, _sl]
    elif state_arg.data_ptr() != conv_states.data_ptr():
        # No cache indices (non-KDA / non-varlen): keep the previous behaviour.
        conv_states.copy_(state_arg.transpose(-1, -2))
    if _CONV_ACT_ARG is None:
        return _apply_activation(out, _normalize_activation(activation))
    return out


def _tree_verify_parent_map(
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Derive ``retrieve_parent_token`` from the child/sibling links.

    Mirrors the fused prologue of ``_causal_conv1d_update_kernel``: walking the
    tokens in order, a token's first child inherits it as parent, and a token's
    first sibling inherits *that token's* parent. Token 0 keeps parent 0 (n/a).

    The loop bound is ``draft_token_num`` (a static python int), and every step
    is a scatter of device tensors -- no ``.item()`` on the link values, which
    would be a device->host sync and is invalid under cuda-graph capture.
    """

    nxt = retrieve_next_token.long()
    sib = retrieve_next_sibling.long()
    parent = torch.zeros_like(nxt[:, :num_tokens])
    for t in range(num_tokens):
        child = nxt[:, t : t + 1]
        c_idx = child.clamp_min(0)
        cur = parent.gather(1, c_idx)
        parent.scatter_(
            1, c_idx, torch.where(child >= 0, torch.full_like(cur, t), cur)
        )
        # The sibling must be resolved after the child, in this same iteration:
        # it copies parent[t], which earlier iterations have already finalised.
        sibling = sib[:, t : t + 1]
        s_idx = sibling.clamp_min(0)
        cur = parent.gather(1, s_idx)
        parent.scatter_(
            1, s_idx, torch.where(sibling >= 0, parent[:, t : t + 1], cur)
        )
    return parent


def _masked_index_copy_(
    dst: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor,
    valid: torch.Tensor,
) -> None:
    """``dst[indices[i]] = values[i]`` for rows where ``valid[i]``, statically.

    ``index_copy_`` leaves the order undefined when indices repeat, and masked
    rows have to be aliased onto some real row rather than sliced away (a
    boolean-mask slice is a data-dependent shape, which cuda-graph capture
    cannot express). Aliasing both the index *and* the payload onto the first
    valid row makes every duplicate write byte-identical, so the order stops
    mattering. An all-masked batch rewrites each row with its own contents.
    """

    first = torch.argmax(valid.to(torch.uint8)).reshape(1)
    idx = torch.where(
        valid, indices, indices.index_select(0, first).expand_as(indices)
    )
    mask = valid.reshape(-1, *([1] * (values.dim() - 1)))
    val = torch.where(
        mask, values, values.index_select(0, first).expand_as(values)
    )
    val = torch.where(valid.any(), val, dst.index_select(0, idx))
    dst.index_copy_(0, idx, val.to(dst.dtype))


def _causal_conv1d_update_verify(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    act: Optional[str],
    conv_state_indices: torch.Tensor,
    intermediate_conv_window: Optional[torch.Tensor],
    intermediate_state_indices: Optional[torch.Tensor],
    retrieve_next_token: Optional[torch.Tensor],
    retrieve_next_sibling: Optional[torch.Tensor],
    retrieve_parent_token: Optional[torch.Tensor],
    pad_slot_id: int,
) -> torch.Tensor:
    """MTP verify depthwise causal conv (chain and draft tree), in torch.

    kunlun_ops.causal_conv1d_update covers the plain decode-step update, not the
    verify variant's per-step intermediate-window checkpointing or the tree
    taps, so this is ported. The one real difference from a chain: each draft
    token convolves against its *tree ancestors* rather than its left
    neighbours, so the taps are gathered along the parent chain -- and a chain
    is just the special case ``parent[i] == i-1``, so both share one path.

    Trick that keeps this simple: prepend the ``width-1`` prior state columns
    to the token axis, giving ``buf = [state[0..K-2], x[0..T-1]]``. In that
    index space "go to parent" is ``K-1 + parent[i]`` for a token ``i > 0`` and
    plain ``-1`` once the walk falls off token 0 into the state columns --
    which is exactly the reference kernel's col2/col1/col0 fallback chain.

    Matches the kernel's other three effects as well: the state writeback is
    the *linear* last ``width-1`` tokens (the tree fixup happens later, from
    the intermediate window), the intermediate window records the ancestor tap
    values (self at slot K-2, parent at K-3, ...), and ``retrieve_parent_token``
    is produced as a side output.
    """

    assert x.dim() == 3, f"verify conv expects [batch, dim, seqlen], got {tuple(x.shape)}"
    assert act == "silu", f"verify conv expects silu, got {act}"
    batch, dim, num_tokens = x.shape
    width = weight.shape[1]
    state_len = width - 1
    assert conv_state.shape[1] == dim
    assert conv_state.shape[2] >= state_len

    if retrieve_next_token is None:
        # Chain verify (eagle topk=1): no tree mask, so each token's parent is
        # simply its left neighbour -- which is exactly what the reference
        # kernel's non-tree branch (the sliding col0/col1/col2 shift) computes,
        # window snapshots included. The reference also leaves
        # retrieve_parent_token untouched in this mode, so neither do we.
        parent = (
            (torch.arange(num_tokens, device=x.device) - 1)
            .clamp_min(0)
            .unsqueeze(0)
            .expand(batch, num_tokens)
        )
    else:
        parent = _tree_verify_parent_map(
            retrieve_next_token, retrieve_next_sibling, num_tokens
        )
        if retrieve_parent_token is not None:
            # The reference kernel bails out before this store for padded rows,
            # leaving them stale; writing the (equally ignored) computed value
            # keeps the code branch-free.
            retrieve_parent_token[:, :num_tokens].copy_(
                parent.to(retrieve_parent_token.dtype)
            )

    coord = conv_state_indices.long()
    valid = coord != pad_slot_id
    gather = coord.clamp(0, conv_state.shape[0] - 1)
    # Read the prior window before the writeback below overwrites it.
    old = conv_state.index_select(0, gather)[:, :, :state_len].float()
    buf = torch.cat([old, x.float()], dim=2)  # [batch, dim, K-1 + T]

    # Tap-chain successor table over buf's token axis.
    steps = torch.arange(num_tokens, device=x.device)
    pmap = (
        (torch.arange(state_len + num_tokens, device=x.device) - 1)
        .clamp_min(0)
        .unsqueeze(0)
        .repeat(batch, 1)
    )
    pmap[:, state_len:] = torch.where(
        steps.unsqueeze(0) > 0,
        parent + state_len,
        torch.full_like(parent, state_len - 1),
    )

    acc = x.new_zeros(batch, dim, num_tokens, dtype=torch.float32)
    if bias is not None:
        acc = acc + bias.float().reshape(1, -1, 1)
    window = None
    if intermediate_conv_window is not None:
        window = x.new_zeros(batch, num_tokens, dim, state_len)

    cur = (steps + state_len).unsqueeze(0).expand(batch, num_tokens)
    for j in range(width):
        tap = torch.gather(buf, 2, cur.unsqueeze(1).expand(batch, dim, num_tokens))
        acc = acc + tap * weight[:, width - 1 - j].float().reshape(1, -1, 1)
        slot = width - 2 - j
        if window is not None and slot >= 0:
            window[:, :, :, slot] = tap.transpose(1, 2).to(window.dtype)
        cur = pmap.gather(1, cur)

    out = _apply_activation(acc, act).to(x.dtype)

    # Writeback: linear shift-left, i.e. the trailing state_len entries of
    # [prior window, x] -- the tree structure deliberately plays no part here.
    _masked_index_copy_(
        conv_state[:, :, :state_len], gather, buf[:, :, num_tokens:], valid
    )
    if window is not None:
        assert intermediate_state_indices is not None
        inter = intermediate_conv_window[:, :num_tokens]
        inter_idx = intermediate_state_indices.long().clamp(0, inter.shape[0] - 1)
        _masked_index_copy_(inter, inter_idx, window, valid)
    return out


@_kda_op(_CONV_MODULE, "causal_conv1d_update")
def causal_conv1d_update_kunlun(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Union[bool, str, None] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    conv_state_indices: Optional[torch.Tensor] = None,
    num_accept_tokens: Optional[torch.Tensor] = None,
    intermediate_conv_window: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
    retrieve_next_token: Optional[torch.Tensor] = None,
    retrieve_next_sibling: Optional[torch.Tensor] = None,
    retrieve_parent_token: Optional[torch.Tensor] = None,
    pad_slot_id: int = PAD_SLOT_ID,
    metadata=None,
    validate_data: bool = False,
) -> torch.Tensor:
    """Decode-step depthwise causal conv update via kunlun_ops."""

    act = _normalize_activation(activation)
    if any(
        arg is not None
        for arg in (
            intermediate_state_indices,
            retrieve_next_token,
            retrieve_next_sibling,
            retrieve_parent_token,
        )
    ):
        # MTP verify: per-step intermediate-window checkpointing, and under a
        # draft tree taps that follow the tree -- neither is expressible with
        # the kunlun_ops op. Handled in torch instead.
        assert cache_seqlens is None, "verify + circular conv state cache"
        assert num_accept_tokens is None, (
            "verify with num_accept_tokens changes the effective state_len "
            "(width-1+seqlen-1); only the width-1 form is ported"
        )
        return _causal_conv1d_update_verify(
            x=x,
            conv_state=conv_state,
            weight=weight,
            bias=bias,
            act=act,
            conv_state_indices=conv_state_indices,
            intermediate_conv_window=intermediate_conv_window,
            intermediate_state_indices=intermediate_state_indices,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            retrieve_parent_token=retrieve_parent_token,
            pad_slot_id=pad_slot_id,
        )

    if act is None:
        raise NotImplementedError(
            "kunlun causal_conv1d_update only exposes the silu activation switch"
        )

    # kunlun_ops updates x in place; upstream call sites keep using their own
    # input afterwards, so operate on a private buffer.
    if x.dim() == 2:
        # clone() instead of contiguous(): for a [1, dim] tensor (or any tensor
        # whose singleton batch dim makes unsqueeze(1) "contiguous" by stride
        # rules), unsqueeze(1).contiguous() is a no-op that returns the caller's
        # storage, so the kernel writes straight back into mixed_qkv.
        work = x.unsqueeze(1).clone()  # [batch, 1, dim], NWC
        is_ncw = False
    elif x.dim() == 3:
        work = x.contiguous()  # [batch, dim, seqlen], NCW
        is_ncw = True
    else:
        raise AssertionError(f"unexpected x shape {tuple(x.shape)}")

    state_nwc = _conv_state_as_nwc(conv_state)
    state_arg = _state_in_dtype(state_nwc, work.dtype)
    kunlun_ops.causal_conv1d_update(
        work,
        state_arg,
        weight.to(work.dtype),
        bias=None if bias is None else bias.float(),
        silu_activation=False,
        cache_seqlens=cache_seqlens,
        conv_state_indices=conv_state_indices,
        intermediate_conv_window=intermediate_conv_window,
        is_ncw=is_ncw,
        pad_slot_id=pad_slot_id,
        num_accepted_tokens=num_accept_tokens,
    )
    if state_arg.data_ptr() != conv_state.data_ptr():
        conv_state.copy_(state_arg.transpose(-1, -2))
    work = _apply_activation(work, act)
    return work.squeeze(1) if x.dim() == 2 else work


_CUMSUM_MODULE = "sglang.kernels.ops.attention.fla.cumsum"
_LN_GATED_MODULE = "sglang.kernels.ops.attention.fla.layernorm_gated"


def _chunk_bounds(
    length: int, chunk_size: int, cu_seqlens: Optional[torch.Tensor], device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token start / end index of the chunk it belongs to, along the T axis.

    Chunks restart at every sequence boundary when ``cu_seqlens`` is given, and
    the last chunk of a sequence is truncated at that sequence's end.
    """

    pos = torch.arange(length, device=device)
    if cu_seqlens is None:
        start = torch.div(pos, chunk_size, rounding_mode="floor") * chunk_size
        stop = (start + chunk_size).clamp_max(length)
        return start, stop

    bounds = cu_seqlens.to(torch.int64).to(device)
    seq_id = torch.bucketize(pos, bounds[1:], right=False)
    seq_start = bounds.index_select(0, seq_id)
    seq_stop = bounds.index_select(0, seq_id + 1)
    offset = pos - seq_start
    start = seq_start + torch.div(offset, chunk_size, rounding_mode="floor") * chunk_size
    return start, torch.minimum(start + chunk_size, seq_stop)


def _chunk_local_cumsum(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool,
    scale: Optional[float],
    cu_seqlens: Optional[torch.Tensor],
    head_first: bool,
    output_dtype: Optional[torch.dtype],
    t_axis: int,
) -> torch.Tensor:
    """Torch reference for the chunk-local gate cumsum (shadow path)."""
    x = g.float()
    if scale is not None:
        x = x * scale

    length = x.shape[t_axis]
    start, stop = _chunk_bounds(length, chunk_size, cu_seqlens, x.device)

    total = x.cumsum(dim=t_axis)
    shape = [1] * x.dim()
    shape[t_axis] = length
    if reverse:
        # suffix sum inside the chunk: cum[end - 1] - cum[t] + x[t]
        edge = total.index_select(t_axis, (stop - 1).clamp_min(0))
        out = edge - total + x
    else:
        # prefix sum inside the chunk: cum[t] - (cum[start] - x[start])
        exclusive = total - x
        out = total - exclusive.index_select(t_axis, start)
    return out.to(output_dtype or g.dtype)


def _chunk_local_cumsum_op(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool,
    scale: Optional[float],
    cu_seqlens: Optional[torch.Tensor],
    head_first: bool,
    output_dtype: Optional[torch.dtype],
    chunk_indices: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """``xspeedgate_ops.chunk_local_cumsum``, or None if it does not apply.

    Two measured limitations decide the guard, neither of them documented in the
    op stub:

    - 4D (vector) input is accepted but computed wrong (cos 0.0026 vs the torch
      reference), so only the 3D scalar layout may use the op.
    - ``cu_seqlens`` is ignored: the cumsum runs across sequence boundaries
      (cos 0.9967-0.9997, max abs diff 7-17). Passing the upstream-style
      ``chunk_indices`` alongside does not change the result, so there is no way
      to get correct varlen output out of it.

    The op also has no ``scale`` argument, so the scale is applied afterwards;
    cumsum is linear, so pre- and post-scaling agree.
    """

    if _FORCE_TORCH or chunk_size & (chunk_size - 1) != 0:
        return None
    if g.dim() != 3 or cu_seqlens is not None:
        return None

    out = torch.ops.xspeedgate_ops.chunk_local_cumsum(
        g.contiguous(),
        chunk_size,
        reverse,
        cu_seqlens,
        chunk_indices,
        head_first,
    )
    if scale is not None:
        out = out * scale
    return out.to(output_dtype or g.dtype)


@_kda_op(_CUMSUM_MODULE, "chunk_local_cumsum_scalar")
def chunk_local_cumsum_scalar_kunlun(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    head_first: bool = False,
    output_dtype: Optional[torch.dtype] = torch.float,
    chunk_indices: Optional[torch.LongTensor] = None,
) -> torch.Tensor:
    """``chunk_local_cumsum_scalar`` (``[B, T, H]`` / ``[B, H, T]``)."""

    out = _chunk_local_cumsum_op(
        g, chunk_size, reverse, scale, cu_seqlens, head_first, output_dtype, chunk_indices
    )
    if out is not None:
        return out

    return _chunk_local_cumsum(
        g,
        chunk_size,
        reverse,
        scale,
        cu_seqlens,
        head_first,
        output_dtype,
        t_axis=2 if head_first else 1,
    )


@_kda_op(_CUMSUM_MODULE, "chunk_local_cumsum_vector")
def chunk_local_cumsum_vector_kunlun(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    head_first: bool = False,
    output_dtype: Optional[torch.dtype] = torch.float,
    chunk_indices: Optional[torch.LongTensor] = None,
) -> torch.Tensor:
    """Torch port of ``chunk_local_cumsum_vector`` (``[B, T, H, S]`` / ``[B, H, T, S]``)."""

    out = _chunk_local_cumsum_op(
        g, chunk_size, reverse, scale, cu_seqlens, head_first, output_dtype, chunk_indices
    )
    if out is not None:
        return out

    return _chunk_local_cumsum(
        g,
        chunk_size,
        reverse,
        scale,
        cu_seqlens,
        head_first,
        output_dtype,
        t_axis=2 if head_first else 1,
    )


def _gate_activation(z: torch.Tensor, activation: str) -> torch.Tensor:
    """KDA gate activation: fp32, natural-log space, per token."""
    if activation in ("swish", "silu"):
        return z * torch.sigmoid(z)
    if activation == "sigmoid":
        return torch.sigmoid(z)
    raise NotImplementedError(f"kunlun layernorm_gated: activation={activation!r}")


@_kda_op(_LN_GATED_MODULE, "_layer_norm_fwd")
def layer_norm_fwd_kunlun(
    x,
    weight,
    bias,
    eps,
    z=None,
    out=None,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
    activation: str = "swish",
):
    """``_layer_norm_fwd`` (grouped, optionally gated, layer/RMS norm).

    ``kunlun_ops.rms_norm_gated`` covers the RMS + ungrouped + no-bias case and,
    unlike ``xspeedgate_ops.rms_norm_gated_fwd``, it accepts bf16 (measured
    cos 0.999997), so the op path applies to the shape this model actually runs.
    It only produces ``out``; the single upstream caller
    (``layernorm_gated.py:333``) discards ``mean`` / ``rstd``, so None is fine.

    In the torch reference, statistics are per ``(row, group)`` in fp32;
    ``mean`` / ``rstd`` keep the upstream ``[ngroups * M]`` flat layout with
    ``group * M + row`` indexing.
    """

    M, N = x.shape
    if group_size is None:
        group_size = N
    ngroups = N // group_size

    if out is None:
        out = torch.empty_like(x)

    if (
        not _FORCE_TORCH
        and is_rms_norm
        and bias is None
        and ngroups == 1
        and z is not None
        and activation in ("swish", "silu")
        and x.dtype == z.dtype == weight.dtype
    ):
        kunlun_ops.rms_norm_gated(
            x.contiguous(),
            out,
            z.contiguous(),
            weight.contiguous(),
            eps,
            None,
            norm_before_gate,
            True,
        )
        return out, None, None

    xf = x.float().reshape(M, ngroups, group_size)
    if z is not None and not norm_before_gate:
        xf = xf * _gate_activation(z.float().reshape(M, ngroups, group_size), activation)

    if is_rms_norm:
        mean = None
        centered = xf
    else:
        mean_g = xf.mean(dim=-1, keepdim=True)
        centered = xf - mean_g
        mean = mean_g.squeeze(-1).transpose(0, 1).reshape(-1).contiguous()

    rstd_g = torch.rsqrt(centered.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = centered * rstd_g
    rstd = rstd_g.squeeze(-1).transpose(0, 1).reshape(-1).contiguous()

    y = y.reshape(M, N) * weight.float()
    if bias is not None:
        y = y + bias.float()
    if z is not None and norm_before_gate:
        y = y * _gate_activation(z.float(), activation)

    out.copy_(y.to(out.dtype))
    return out, mean, rstd


@_kda_op(_KDA_MODULE, "fused_recurrent_kda_fwd")
def fused_recurrent_kda_fwd_kunlun(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    inplace_final_state: bool = True,
    cu_seqlens: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Torch port of the KDA recurrent forward (``g`` is already the log gate).

    ``h *= exp(g)``; ``v -= h @ k``; ``v *= beta``; ``h += outer(v, k)``;
    ``o = h @ q``, per token, per sequence.
    """

    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[3]
    n_seq = B if cu_seqlens is None else cu_seqlens.numel() - 1

    q_f = q.float().reshape(-1, H, K)
    k_f = k.float().reshape(-1, H, K)
    v_f = v.float().reshape(-1, HV, V)
    g_f = g.float().reshape(-1, HV, K)
    beta_f = beta.float().reshape(-1, HV)

    if use_qk_l2norm_in_kernel:
        q_f = q_f * torch.rsqrt(q_f.pow(2).sum(-1, keepdim=True) + 1e-6)
        k_f = k_f * torch.rsqrt(k_f.pow(2).sum(-1, keepdim=True) + 1e-6)
    q_f = q_f * scale
    if HV != H:
        repeat = HV // H
        q_f = q_f.repeat_interleave(repeat, dim=1)
        k_f = k_f.repeat_interleave(repeat, dim=1)

    if cu_seqlens is None:
        offsets = [(i * T, (i + 1) * T) for i in range(n_seq)]
    else:
        marks = cu_seqlens.tolist()
        offsets = list(zip(marks[:-1], marks[1:]))

    o = q.new_empty(B, T, HV, V)
    o_f = o.reshape(-1, HV, V)
    finals = []
    for i, (start, stop) in enumerate(offsets):
        h = initial_state[i].float()
        for t in range(start, stop):
            h = h * g_f[t].unsqueeze(-2).exp()
            kt = k_f[t]
            vt = (v_f[t] - (h * kt.unsqueeze(-2)).sum(-1)) * beta_f[t].unsqueeze(-1)
            h = h + vt.unsqueeze(-1) * kt.unsqueeze(-2)
            o_f[t] = (h * q_f[t].unsqueeze(-2)).sum(-1).to(o.dtype)
        finals.append(h)

    final_state = torch.stack(finals).to(initial_state.dtype)
    if inplace_final_state:
        initial_state[:n_seq].copy_(final_state)
        final_state = initial_state
    return o, final_state


@_kda_op(_RECURRENT_MODULE_PACKED, "fused_recurrent_kda_packed_decode")
def fused_recurrent_kda_packed_decode_kunlun(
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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Torch port of the packed T=1 KDA decode path.

    Splits ``mixed_qkv`` into q/k/v and reuses the gated delta-rule decode step,
    which already implements the identical recurrence and state write-back.

    Runs the native XSG packed-decode kernel unless SGLANG_KUNLUN_KDA_TORCH=1
    forces the torch chain. Padding slots (idx <= 0) emit zeros and leave the
    state untouched, matching the installed kernel_ops wrapper contract.
    """

    if not _FORCE_TORCH:
        o = torch.ops.xspeedgate_ops.fused_recurrent_kda_packed_decode(
            mixed_qkv.contiguous(),
            a.reshape(a.shape[0], -1).contiguous(),
            b.reshape(b.shape[0], -1).contiguous(),
            A_log.reshape(-1).contiguous(),
            dt_bias.reshape(-1).contiguous(),
            lower_bound,
            initial_state,
            ssm_state_indices.to(torch.int32).contiguous(),
            scale,
            20.0,  # SOFTPLUS_THRESHOLD, fixed upstream
        )
        out.copy_(o.transpose(0, 1).reshape(out.shape).to(out.dtype))
        return out, initial_state

    B = mixed_qkv.shape[0]
    HV, V, K = initial_state.shape[-3:]
    H = (mixed_qkv.shape[1] - HV * V) // (2 * K)

    q = mixed_qkv[:, : H * K].reshape(B, 1, H, K)
    k = mixed_qkv[:, H * K : 2 * H * K].reshape(B, 1, H, K)
    v = mixed_qkv[:, 2 * H * K :].reshape(B, 1, HV, V)

    o = fused_sigmoid_gating_delta_rule_update_kunlun(
        A_log=A_log,
        a=a.reshape(B, 1, HV * K),
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=q,
        k=k,
        v=v,
        b=b.reshape(B, 1, HV),
        initial_state_source=initial_state,
        initial_state_indices=ssm_state_indices,
        scale=scale,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        is_kda=True,
        lower_bound=lower_bound,
    )
    out.copy_(o.reshape(out.shape).to(out.dtype))
    return out, initial_state
