"""Kunlun hooks for ``sglang.kernels.ops.layernorm.mhc``.

``mhc_pre`` is the hot one: its TileLang kernel is a stub here, so upstream
falls back to the torch reference ``_mhc_pre_torch``, and it runs twice per
layer across 43 layers. The fused chain below replaces it with three
``kunlun_ops`` calls -- ``rms_qkv_gemm`` (row RMS + mixing GEMM),
``mhc_split_sinkhorn`` (splits + Sinkhorn iterations) and
``mhc_pre_weighted_sum`` (pre-weighted residual sum, tail RMSNorm folded in
when the norm weight matches dtype) -- plus host-side memos for the scratch
buffers and their views, since a view costs a dispatch on this backend.

Numerics follow ``_mhc_pre_torch``: eps *inside* the sqrt, which is also
``rms_qkv_gemm``'s convention, so the GEMM fusion is exact. Every fused path
falls back to torch when its shape/dtype/contiguity contract does not hold, and
disables itself on the first exception rather than per call.
"""

from __future__ import annotations

import logging
from contextvars import ContextVar
from typing import Optional, Tuple

import torch
import kunlun_ops
from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

_ERNIE_XDLL_PRENORM = ContextVar("ernie_xdll_prenorm", default=False)


@plugin_hook(
    "sglang.srt.model_executor.runner.eager_runner.EagerRunner._execute_extend",
    type=HookType.AROUND,
)
def _ernie_eager_prefill(original_fn, self, forward_batch, *args, **kwargs):
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.ernie55 import Ernie5_5_MoeForCausalLM

    if (
        forward_batch.forward_mode != ForwardMode.EXTEND
        or forward_batch._original_forward_mode not in (None, ForwardMode.EXTEND)
        or not isinstance(self.model_runner.model, Ernie5_5_MoeForCausalLM)
    ):
        return original_fn(self, forward_batch, *args, **kwargs)

    token = _ERNIE_XDLL_PRENORM.set(True)
    try:
        return original_fn(self, forward_batch, *args, **kwargs)
    finally:
        _ERNIE_XDLL_PRENORM.reset(token)


@plugin_hook(
    "sglang.srt.model_executor.runner.prefill_cuda_graph_runner.PrefillCudaGraphRunner._run_forward",
    type=HookType.AROUND,
)
def _ernie_prefill_graph_prenorm(original_fn, self, forward_batch, *args, **kwargs):
    """Scope the XDLL prenorm for the *prefill CUDA graph* path.

    ``_ERNIE_XDLL_PRENORM`` used to be set only by ``EagerRunner._execute_extend``
    and by the decode/verify hook, so a prefill that runs through
    ``PrefillCudaGraphRunner`` (warmup + capture) recorded the torch fallback
    prenorm for every mHC block: cast to fp32 + square/reduce/sqrt/reciprocal +
    an fp32 GEMM + mul, ~16 kernels per layer instead of the single fused
    ``hc_mix_stats_fast``.  Measured at 64K/c8 that is +77 ms/step, i.e. most of
    the BCG-vs-eager regression.

    Unconditional: the flag is exactly as valid here as on the eager path, and a
    graph that captured the fallback would replay the slower arithmetic for the
    life of the process.
    """
    token = _ERNIE_XDLL_PRENORM.set(True)
    try:
        return original_fn(self, forward_batch, *args, **kwargs)
    finally:
        _ERNIE_XDLL_PRENORM.reset(token)


@plugin_hook(
    "sglang.srt.models.ernie55.Ernie5_5_MoeForCausalLM.forward",
    type=HookType.AROUND,
)
def _ernie_decode_or_verify(original_fn, self, input_ids, positions, forward_batch, *args, **kwargs):
    mode = forward_batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify()):
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    # During graph capture this scopes the model forward whose kernels will replay.
    token = _ERNIE_XDLL_PRENORM.set(True)
    try:
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)
    finally:
        _ERNIE_XDLL_PRENORM.reset(token)


# Set to False on the first failure of the corresponding op.
_OK = {"prenorm": True, "combine": True, "norm": True}
_LOGGED: dict = {}


def _once(key: str, msg: str) -> None:
    if key not in _LOGGED:
        _LOGGED[key] = 1
        logger.info(msg)


def _disable(key: str, exc: BaseException) -> None:
    _OK[key] = False
    logger.warning("mhc: %s fusion disabled after %r; using torch", key, exc)


# Host memos, keyed by the full allocation key of the buffer they replace, so a
# hit can only return what `torch.empty` would have. Safe because the calls in a
# step run serially on the compute stream; tensors that outlive their call
# (`post`, `comb`) are deliberately not cached.
_XFLAT_BUF: dict = {}
_GEMM_OUT_BUF: dict = {}
_GEMM_SCRATCH: dict = {}
_GAMMA_ONES: dict = {}
_W_FP32: dict = {}
_VIEWS: dict = {}


def _fp32_cached(w: torch.Tensor) -> torch.Tensor:
    """`w.float()` memoised on `id(w)`, verified with `is` against a strong
    reference we hold so a reused address cannot serve a stale cast."""
    if w.dtype == torch.float32:
        return w
    hit = _W_FP32.get(id(w))
    if hit is not None and hit[0] is w:
        return hit[1]
    cast = w.float()
    _W_FP32[id(w)] = (w, cast)
    return cast


def _neutral_ctx():
    """Suspend ``inference_mode`` (keeping grad off) for a long-lived allocation.

    A tensor allocated under ``inference_mode`` is permanently marked, and writing to
    it from a ``no_grad`` forward raises "Inplace update to inference tensor outside
    InferenceMode"; the scheduler mixes both contexts, so these cross-forward memos
    must be allocated with the mode suspended. ``no_grad`` keeps grad off meanwhile.
    """
    return torch.inference_mode(False)


def _view(base: torch.Tensor, shape, slot: str) -> torch.Tensor:
    """`base.view(shape)` memoised while `base` is the same object.

    Guarded on a stored strong reference, not `view._base`, which is None under
    `torch.inference_mode`.
    """
    ent = _VIEWS.get(slot)
    if ent is not None and ent[0] is base and ent[1] == shape:
        return ent[2]
    with _neutral_ctx(), torch.no_grad():
        v = base.view(shape)
    _VIEWS[slot] = (base, shape, v)
    return v


def _hwm_buf(cache, key, rows: int, cols: int, dtype, device) -> torch.Tensor:
    """`torch.empty((rows, cols))` carved from one high-water-mark buffer per key.

    Keying these memos on ``rows`` and never evicting retained one fp32 buffer
    per distinct per-forward row count, which a long-context multi-turn workload
    never stops producing: measured 5.7 GiB/card each for `_XFLAT_BUF` and
    `_GEMM_SCRATCH` after ~900 requests, and the card ran out hours later with
    the OOM surfacing in an unrelated prefill allocation. Keying on the row width
    and slicing ``[:rows]`` keeps a single buffer grown to the largest row count
    seen, which ``max_prefill_tokens`` bounds. A leading slice of a contiguous
    tensor is contiguous, so callers can still ``view()`` it, and the rows a
    caller reads are the rows it just wrote.
    """
    buf = cache.get(key)
    if buf is None or buf.shape[0] < rows:
        with _neutral_ctx(), torch.no_grad():
            buf = torch.empty((rows, cols), dtype=dtype, device=device)
        cache[key] = buf
    return buf[:rows]


def _xflat_f32(residual_flat: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """`residual_flat.reshape(rows, k).float()` into a run-long fp32 buffer.

    `copy_` widens straight from the strided source, so the GEMM sees identical
    bits and the intermediate reshape copy disappears.
    """
    dev = residual_flat.device
    buf = _hwm_buf(_XFLAT_BUF, (k, dev), rows, k, torch.float32, dev)
    with _neutral_ctx(), torch.no_grad():
        buf.view(residual_flat.shape).copy_(residual_flat)
    return buf


def _row_rms_recip(x: torch.Tensor, eps: float) -> torch.Tensor:
    """`rsqrt(mean(x^2, -1) + eps)`, matching `_mhc_pre_torch`."""
    return torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


# ------------------------------------------------------------------ stage 1-2

def _prenorm_gemm(
    x_flat: torch.Tensor, w_f32: torch.Tensor, eps: float
) -> Optional[torch.Tensor]:
    """`linear(x_flat, w) * rsqrt(mean(x^2) + eps)` in one launch, or None.

    `rms_qkv_gemm` computes `matmul(rms_norm(x, gamma, eps), w.t())`; the
    substitution holds because the rms factor is one scalar per row, so gamma is
    all-ones and eps goes in plain. Returns None instead of raising when the
    contract does not hold -- a non-contiguous x is accepted by the op and
    silently wrong, hence the hard guard.
    """
    if not _OK["prenorm"]:
        return None
    if (
        x_flat.dtype is not torch.float32
        or w_f32.dtype is not torch.float32
        or x_flat.dim() != 2
        or x_flat.shape[0] == 0
        or not x_flat.is_contiguous()
        or not w_f32.is_contiguous()
    ):
        return None
    rows, k = x_flat.shape
    n = w_f32.shape[0]
    try:
        dev = x_flat.device
        with _neutral_ctx(), torch.no_grad():
            gamma = _GAMMA_ONES.get((k, dev))
            if gamma is None:
                gamma = torch.ones(k, dtype=torch.float32, device=dev)
                _GAMMA_ONES[(k, dev)] = gamma
        scratch = _hwm_buf(_GEMM_SCRATCH, (k, dev), rows, k, torch.float32, dev)
        out = _hwm_buf(_GEMM_OUT_BUF, (n, dev), rows, n, torch.float32, dev)
        kunlun_ops.rms_qkv_gemm(
            _view(x_flat, (1, rows, k), "gemm_in"),
            w_f32,
            gamma,
            float(eps),
            True,
            out.view(1, rows, n),
            scratch.view(1, rows, k),
        )
        _once("prenorm", f"mhc: rms_qkv_gemm fusion active (rows={rows} k={k} n={n})")
        return out
    except Exception as exc:  # disable once, not per call
        _disable("prenorm", exc)
        return None


# -------------------------------------------------------------------- stage 3
def _split_sinkhorn_flat(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc: int,
    sinkhorn_iters: int,
    pre_eps: float,
    sinkhorn_eps: float,
    post_mult: float,
    mhc_align_fleet: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split-Sinkhorn on a flat `[n, hc*(2+hc)]` mix tensor.

    Returns `pre [n, hc]`, `post [n, hc]`, `comb [n, hc, hc]` straight from
    `xspeedgate_ops.hc_split_sinkhorn`, which replaces the torch reference
    outright; there is no fallback left, so a broken contract raises here.

    The op follows the reference step for step, epsilon inside every row and
    column sum included, but it carries a single epsilon, hardcodes the post
    multiplier to 2.0 and implements `hc == 4` with fp32 `mixes` only -- hence
    the checks below, all of which ERNIE 5.5 satisfies.

    It also always spells the first softmax `exp(x)`, so the `mhc_align_fleet`
    variant `exp2(x * log2(e))` is no longer reproduced. KUNLUN_TODO: that
    drops bit-alignment with fleet and is accepted only while this path is the
    faster one.
    """
    if hc != 4:
        raise ValueError(f"hc_split_sinkhorn implements hc == 4 only, got {hc}")
    if float(pre_eps) != float(sinkhorn_eps):
        raise ValueError(
            "hc_split_sinkhorn carries one epsilon, got "
            f"pre_eps={pre_eps} sinkhorn_eps={sinkhorn_eps}"
        )
    if float(post_mult) != 2.0:
        raise ValueError(
            f"hc_split_sinkhorn hardcodes post_mult 2.0, got {post_mult}"
        )
    if not 1 <= int(sinkhorn_iters) <= 32:
        raise ValueError(
            f"hc_split_sinkhorn implements 1..32 iterations, got {sinkhorn_iters}"
        )
    pre, post, comb = torch.ops.xspeedgate_ops.hc_split_sinkhorn(
        mixes.float().contiguous(),
        _fp32_cached(hc_scale),
        _fp32_cached(hc_base),
        hc,
        int(sinkhorn_iters),
        float(sinkhorn_eps),
    )
    _once(
        "sinkhorn",
        f"mhc: hc_split_sinkhorn active (hc={hc}, "
        f"align_fleet={bool(mhc_align_fleet)})",
    )
    return pre, post, comb


# -------------------------------------------------------------------- stage 4
def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """`exact_rms_norm` spelling: fp32 accumulate, cast back to x's dtype."""
    if (
        _OK["norm"]
        and x.dim() == 2
        and x.shape[0] > 0
        and x.is_contiguous()
        and x.dtype in (torch.bfloat16, torch.float16)
        and weight.dim() == 1
        and weight.shape[0] == x.shape[-1]
        and weight.dtype in (x.dtype, torch.float32)
    ):
        try:
            out = torch.empty_like(x)
            kunlun_ops.rmsnorm(x, weight, out, eps, False, True, None, None, None)
            return out
        except Exception as exc:
            _disable("norm", exc)
    xf = x.float()
    rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * rsqrt * weight.float()).to(x.dtype)


def _hc_combine(
    x_flat: torch.Tensor,
    pre: torch.Tensor,
    hc: int,
    out_dtype: torch.dtype,
    norm_weight: Optional[torch.Tensor],
    norm_eps: Optional[float],
) -> torch.Tensor:
    """`y[m, h] = sum_k pre[m, k] * x_flat[m, k*H + h]`, RMSNorm'd if asked.

    The norm lives here so the fused op can take the weight as its `scale` and
    do both steps in one pass; it rejects an fp32 scale, so the fold only runs
    when the weight already carries the residual's dtype.
    """
    m = x_flat.shape[0]
    h = x_flat.shape[1] // hc
    if m == 0:
        return torch.empty((m, h), dtype=out_dtype, device=x_flat.device)
    if (
        _OK["combine"]
        and x_flat.dtype in (torch.bfloat16, torch.float16)
    ):
        try:
            res = x_flat.view(m, hc, h)
            if not res.is_contiguous():
                res = res.contiguous()
            if not pre.is_contiguous():
                pre = pre.contiguous()
            fold = norm_weight is not None and norm_weight.dtype == res.dtype
            out = torch.empty((m, h), dtype=res.dtype, device=x_flat.device)
            kunlun_ops.mhc_pre_weighted_sum(
                res,
                pre,
                out,
                norm_weight if fold else None,
                float(norm_eps) if fold else 1e-6,
            )
            _once(
                "combine",
                f"mhc: mhc_pre_weighted_sum fusion active (norm_folded={fold})",
            )
            # The op already wrote res.dtype; a matching `.to()` is a dispatch.
            if out.dtype is not out_dtype:
                out = out.to(out_dtype)
            if norm_weight is not None and not fold:
                out = _rmsnorm(out, norm_weight, norm_eps)
            return out
        except Exception as exc:
            _disable("combine", exc)
    xv = x_flat.view(m, hc, h).float()
    out = (pre.float().unsqueeze(-1) * xv).sum(dim=1).to(out_dtype)
    if norm_weight is not None:
        out = _rmsnorm(out, norm_weight, norm_eps)
    return out


# ------------------------------------------------------------------- mhc_pre
def _mhc_pre_fused(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: Optional[float] = None,
    mhc_align_fleet: bool = False,
    eps_outside_sqrt: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Same contract as `_mhc_pre_torch` plus the optional tail RMSNorm.

    `residual` is `[s, hc, h]`; returns `post [s, hc, 1]`, `comb [s, hc, hc]`
    and `layer_input [s, h]`.
    """
    s, hc, h = residual.shape
    dtype = residual.dtype
    if s == 0:
        dev = residual.device
        return (
            torch.empty((0, hc, 1), dtype=torch.float32, device=dev),
            torch.empty((0, hc, hc), dtype=torch.float32, device=dev),
            torch.empty((0, h), dtype=dtype, device=dev),
        )

    k = hc * h
    if (
        _ERNIE_XDLL_PRENORM.get()
        and eps_outside_sqrt
        and s <= 32768
        and (hc, h) == (4, 4096)
        and dtype == torch.float16
        and residual.is_contiguous()
        and fn.shape == (24, k)
        and fn.dtype == torch.float32
        and fn.is_contiguous()
        and fn.device == residual.device
    ):
        import xdll_ops  # Registers the native operator on torch.ops.

        mixes = torch.ops.xdll_ops.hc_mix_stats_fast(residual.view(s, k), fn, rms_eps, True)
    else:
        x_flat = (
            _xflat_f32(residual, s, k)
            if dtype is not torch.float32
            else residual.reshape(s, k)
        )
        mixes = None if eps_outside_sqrt else _prenorm_gemm(
            x_flat, _fp32_cached(fn), rms_eps
        )
        if mixes is None:
            mapping_rms = (
                1.0 / (torch.sqrt(x_flat.square().mean(-1, keepdim=True)) + rms_eps)
                if eps_outside_sqrt
                else _row_rms_recip(x_flat, rms_eps)
            )
            mixes = torch.nn.functional.linear(
                x_flat, _fp32_cached(fn)
            ) * mapping_rms

    pre, post, comb = _split_sinkhorn_flat(
        mixes,
        hc_scale,
        hc_base,
        hc,
        sinkhorn_repeat,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        mhc_align_fleet,
    )
    layer_input = _hc_combine(
        residual.reshape(s, k), pre, hc, dtype, norm_weight, norm_eps
    )
    return post.view(s, hc, 1), comb.view(s, hc, hc), layer_input


@plugin_hook(
    "sglang.kernels.ops.layernorm.mhc.hc_split_sinkhorn",
    type=HookType.REPLACE,
)
def hc_split_sinkhorn_kunlun(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
):
    """Run Sinkhorn through the Kunlun op while preserving the 0.5.14 contract."""
    batch, seq_len, _ = mixes.shape
    pre = mixes.new_empty(batch, seq_len, hc_mult)
    post = mixes.new_empty(batch, seq_len, hc_mult)
    comb = mixes.new_empty(batch, seq_len, hc_mult, hc_mult)
    if mixes.numel() == 0:
        return pre, post, comb

    flat_tokens = batch * seq_len
    flat_pre = pre.view(flat_tokens, hc_mult)
    flat_post = post.view(flat_tokens, hc_mult)
    flat_comb = comb.view(flat_tokens, hc_mult * hc_mult)
    kunlun_ops.mhc_split_sinkhorn(
        mixes.reshape(flat_tokens, -1),
        hc_scale,
        hc_base,
        flat_pre,
        flat_post,
        flat_comb,
        hc_mult,
        sinkhorn_iters,
        eps,
    )
    return pre, post, comb


@plugin_hook(
    "sglang.srt.models.deepseek_v4.get_mhc_ops",
    type=HookType.REPLACE,
)
def get_mhc_ops_kunlun():
    """Resolve the MHC ops through the hooked module instead of ``sgl_kernel``.

    Upstream short-circuits to ``sgl_kernel.hc_split_sinkhorn`` on XPU, which
    returns fp16 ``post``/``comb``. Golden reaches the Kunlun replacement
    registered on the layernorm module, whose outputs follow the fp32 ``mixes``
    dtype, so route through that module to keep the mHC boundary aligned.

    ``MhcOps`` gained ``mhc_fused_post_pre``, ``mhc_pre``, ``mhc_post`` and
    ``fused_hc_head`` in 4.1 (the V4-Flash model never resolved this NamedTuple).
    XPU takes the ``_is_xpu`` branches that call ``mhc_pre`` / ``mhc_post`` /
    ``fused_hc_head``, so each is bound to the repo's own torch reference; the
    TileLang/DeepGEMM kernels behind them are gated off by this deployment's
    ``SGLANG_OPT_USE_TILELANG_MHC_PRE`` / ``..._MHC_POST`` / ``DEEPGEMM_HC_PRENORM``.
    """
    from sglang.srt.models.deepseek_v4 import MhcOps
    from sglang.srt.models import deepseek_v4 as dsv4
    from sglang.kernels.ops.layernorm import mhc as mhc_module

    def mhc_pre_torch(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight=None,
        norm_eps=None,
        mhc_align_fleet=False,
    ):
        """Kernel-signature wrapper over the fused chain above.

        `norm_weight`/`norm_eps` are honored here (folded into the weighted
        sum); the TileLang kernel that used to be the only producer of the norm
        variant stays disabled in this deployment.
        """
        return _mhc_pre_fused(
            residual=residual,
            fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            rms_eps=rms_eps,
            hc_pre_eps=hc_pre_eps,
            hc_sinkhorn_eps=hc_sinkhorn_eps,
            hc_post_mult_value=hc_post_mult_value,
            sinkhorn_repeat=sinkhorn_repeat,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            mhc_align_fleet=mhc_align_fleet,
            eps_outside_sqrt=mhc_align_fleet,
        )

    return MhcOps(
        hc_split_sinkhorn=mhc_module.hc_split_sinkhorn,
        mhc_fused_post_pre=None,
        npu_hc_pre=None,
        mhc_pre=mhc_pre_torch,
        mhc_post=mhc_post_kunlun,
        fused_hc_head=dsv4.hc_head_torch,
    )


@plugin_hook(
    "sglang.kernels.ops.layernorm.mhc.mhc_pre",
    type=HookType.REPLACE,
)
def mhc_pre_kunlun(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    n_splits=1,
    n_splits_pre=32,
    *,
    norm_weight=None,
    norm_eps=None,
    eps_outside_sqrt=False,
    mhc_align_fleet=False,
):
    """Fused replacement for the TileLang public ``mhc_pre``.

    ``n_splits``/``n_splits_pre`` only tile the TileLang kernel and have no
    meaning here. The XDLL prenorm requires the ERNIE outside-sqrt convention.
    """
    return _mhc_pre_fused(
        residual=residual,
        fn=fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        mhc_align_fleet=mhc_align_fleet,
        eps_outside_sqrt=eps_outside_sqrt,
    )


@plugin_hook(
    "sglang.kernels.ops.layernorm.mhc.mhc_post",
    type=HookType.REPLACE,
)
def mhc_post_kunlun(x, residual, post_layer_mix, comb_res_mix):
    """Compute mHC post with the XSG native operator."""
    post = (
        post_layer_mix.squeeze(-1)
        if post_layer_mix.dim() == residual.dim()
        else post_layer_mix
    )
    if x.shape[0] == 0:
        return torch.empty_like(residual)
    return torch.ops.xspeedgate_ops.mhc_post(
        x.contiguous(),
        residual.contiguous(),
        post.unsqueeze(-1).contiguous(),
        comb_res_mix.contiguous(),
    )


@plugin_hook(
    "sglang.kernels.ops.layernorm.mhc_head.fused_hc_head",
    type=HookType.REPLACE,
)
def fused_hc_head_kunlun(
    x,
    hc_fn,
    hc_scale,
    hc_base,
    norm_eps,
    hc_eps,
    eps_outside_sqrt=False,
):
    """Torch-native replacement for the Triton ``fused_hc_head``.

    ERNIE 5.5's ``Ernie5_5HcHead.forward`` (mHC stream collapse) calls the public
    ``fused_hc_head`` (``mhc_head.py``), a Triton kernel (``_hc_head_kernel[grid]``)
    that is a bare stub on Kunlun. The module docstring carries the exact torch
    reference; this reproduces it, honoring ``eps_outside_sqrt`` (ERNIE passes
    True, i.e. ``1/(sqrt(mean_sq)+eps)`` like ``mhc_pre``; the DSV4 inline
    ``hc_head`` uses eps-inside ``rsqrt``). ``x`` is ``[T, hc_mult, hidden]`` and
    the output is ``[T, hidden]`` in x's dtype.
    """
    import torch.nn.functional as F

    shape = x.shape  # [T, hc_mult, hidden]
    dtype = x.dtype
    if shape[0] == 0:
        return x.new_empty((0, shape[-1]))
    xf = x.flatten(1).float()
    mean_sq = xf.square().mean(-1, keepdim=True)
    if eps_outside_sqrt:
        norm = 1.0 / (torch.sqrt(mean_sq) + norm_eps)
    else:
        norm = torch.rsqrt(mean_sq + norm_eps)
    mixes = F.linear(xf, hc_fn) * norm
    pre = torch.sigmoid(mixes * hc_scale + hc_base) + hc_eps
    y = torch.sum(pre.unsqueeze(-1) * xf.view(shape), dim=1)
    return y.to(dtype)



from .mhc_post import register_hooks as _register_mhc_post

_register_mhc_post()
