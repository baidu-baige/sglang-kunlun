# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Shim for ``_router_triton_kernel`` (GLM-5.3 noaux_tc fused router).

Upstream (``python/sglang/kernels/ops/moe/moe_fused_gate.py:90``) fuses, in one
pass over ``scores [M, 256]`` fp32:

1. ``activated = sigmoid(scores)``            (SCORING_FUNC=1 -> sigmoid)
2. grouped routing                           (skipped: ``n_group == 1``)
3. ``topk`` argmax passes over ``activated + bias``, ties -> lower expert id
4. the emitted weight is the **bias-free** ``activated`` of the winner
5. fused shared-expert column                (skipped: ``num_fused_shared_experts == 0``)
6. ``w /= sum(w) + 1e-20``                   (RENORMALIZE / ``norm_topk_prob``)
7. ``w *= routed_scaling_factor``            (APPLY_SCALE, off: the MoE wrapper applies 2.5)

Two implementations are provided:

* **native** — ``kunlun_ops.moe_sigmoid_group_topk_norm`` (the op the plugin
  already used for the ``sgl_jit``/``sgl_kernel`` router twins).  Preferred on
  P800 because it also produces the ``[block_num, E]`` block statistic the
  sorted-MoE pre-pass wants;
* **torch** — :func:`router_torch`, a line-by-line reading of the Triton body.
  It is the A/B oracle for the native path and the fallback when the native op
  is unavailable.

``_NATIVE_RENORMALIZES`` records the empirically verified native behaviour (see
``work/shim/torch_shim_card.md``): the native op returns weights that already
sum to 1 for a renormalizing config, so the shim must not divide again.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch

from sglang_kunlun.shims import _common

logger = logging.getLogger(__name__)

KERNEL = "_router_triton_kernel"
MODULE_PATHS = (
    "sglang.kernels.ops.moe.moe_fused_gate",
    "sglang.srt.layers.moe.moe_fused_gate",
)

#: Verified in the pod: ``moe_sigmoid_group_topk_norm`` normalises the emitted
#: weights (sum == 1) and does *not* scale by ``routed_scaling_factor`` unless a
#: scale != 1.0 is passed.  Keep the flag so the A/B result is auditable.
_NATIVE_RENORMALIZES = True

_SCORING_SIGMOID = 0
_SCORING_SQRT_SOFTPLUS = 1
_SCORING_SOFTMAX = 2

#: Which native rung :func:`router_dispatch` tries first.  ``xsg`` (the default)
#: keeps the historical order -- ``xspeedgate_ops.router_triton_kernel`` before
#: ``kunlun_ops.moe_sigmoid_group_topk_norm``; ``kunlun`` reverses it.  Both rungs
#: stay compiled in, each falls through to the next one and the torch oracle
#: stays the tail, so the switch only decides the order (and with it which rung
#: pays the failed attempt when its op is unavailable).
ROUTER_RUNG_SWITCH = "SGLANG_KUNLUN_GLM53_ROUTER_RUNG"
_RUNG_XSG = "xsg"
_RUNG_KUNLUN = "kunlun"
_router_rung: Optional[str] = None


def router_rung() -> str:
    """Return the preferred native rung (``xsg`` unless the env says otherwise)."""
    global _router_rung
    if _router_rung is not None:
        return _router_rung
    raw = os.environ.get(ROUTER_RUNG_SWITCH)
    value = (raw or "").strip().lower()
    if value not in (_RUNG_XSG, _RUNG_KUNLUN):
        if value:
            logger.warning(
                "sglang-kunlun glm53 shims: %s=%r is not %s/%s; keeping %s",
                ROUTER_RUNG_SWITCH,
                raw,
                _RUNG_XSG,
                _RUNG_KUNLUN,
                _RUNG_XSG,
            )
        value = _RUNG_XSG
    _router_rung = value
    logger.info(
        "sglang-kunlun glm53 shims: router rung order %s first (%s=%s)",
        value,
        ROUTER_RUNG_SWITCH,
        os.environ.get(ROUTER_RUNG_SWITCH, "unset"),
    )
    return value


def _scoring_activation(
    scores: torch.Tensor,
    scoring_func: int,
    bias: torch.Tensor,
    softcap: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(activated, biased)`` exactly as the Triton kernel computes them."""
    if scoring_func == _SCORING_SIGMOID:
        activated = torch.sigmoid(scores)
        biased = activated + bias
    elif scoring_func == _SCORING_SQRT_SOFTPLUS:
        # tl.where(scores > 20, scores, log(1 + exp(scores))) -> sqrt
        sp = torch.where(scores > 20.0, scores, torch.log1p(torch.exp(scores)))
        activated = torch.sqrt(sp)
        biased = activated + bias
    else:
        logit = scores
        if softcap:
            z = logit / softcap
            logit = softcap * (2.0 * torch.sigmoid(2.0 * z) - 1.0)
        biased = logit + bias
        biased = biased.masked_fill(torch.isnan(biased), -1e30)
        probs = torch.softmax(biased, dim=-1)
        return probs, biased
    return activated, biased


def router_torch(
    scores: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    *,
    scoring_func: int = _SCORING_SIGMOID,
    num_fused_shared_experts: int = 0,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    apply_routed_scaling_factor_on_output: bool = False,
    moe_softcapping: float = 0.0,
    num_expert_group: int = 1,
    topk_group: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-torch replica of ``_router_triton_kernel`` (fp32 end to end)."""
    if scores.dim() != 2:
        raise ValueError(f"router: scores must be 2D, got {tuple(scores.shape)}")
    num_rows, num_experts = scores.shape
    k_total = int(topk)
    k_routed = k_total - int(num_fused_shared_experts)

    work = scores.to(torch.float32)
    bias = bias.to(torch.float32).reshape(-1)
    activated, biased = _scoring_activation(
        work, scoring_func, bias, float(moe_softcapping)
    )

    # NaN -> finite floor, then mask the padded expert columns to -inf.
    biased = torch.where(torch.isnan(biased), torch.full_like(biased, -1e30), biased)

    if num_expert_group > 1:
        experts_per_group = num_experts // num_expert_group
        group_ids = torch.arange(num_expert_group, device=scores.device)
        grouped = biased.view(num_rows, num_expert_group, experts_per_group)
        top1 = grouped.amax(dim=2)
        # second largest: mask one occurrence of the max, like the kernel does
        masked = torch.where(
            grouped == top1.unsqueeze(-1),
            torch.full_like(grouped, float("-inf")),
            grouped,
        )
        top2 = masked.amax(dim=2)
        group_score = top1 + top2
        keep = torch.zeros(
            (num_rows, num_experts), dtype=torch.bool, device=scores.device
        )
        cur = group_score
        for _ in range(int(topk_group)):
            gmax = cur.amax(dim=1, keepdim=True)
            # lowest group id wins ties
            winner = torch.where(
                cur == gmax, group_ids.unsqueeze(0), num_expert_group + 1
            ).amin(dim=1)
            keep |= group_ids.unsqueeze(0) == winner.unsqueeze(1)
            cur = torch.where(
                group_ids.unsqueeze(0) == winner.unsqueeze(1),
                torch.full_like(cur, float("-inf")),
                cur,
            )
        keep = keep.repeat_interleave(experts_per_group, dim=1)
        biased = biased.masked_fill(~keep, float("-inf"))

    selected_vals = torch.zeros(
        (num_rows, k_total), dtype=torch.float32, device=scores.device
    )
    selected_idx = torch.zeros(
        (num_rows, k_total), dtype=torch.int32, device=scores.device
    )

    col_ids = torch.arange(num_experts, device=scores.device)
    cur = biased
    for slot in range(k_routed):
        max_val = cur.amax(dim=1, keepdim=True)
        # ties resolve to the lowest expert id (kernel: min(lane) over == max)
        win = torch.where(
            cur == max_val, col_ids.unsqueeze(0), num_experts + 1
        ).amin(dim=1)
        taken = (col_ids.unsqueeze(0) == win.unsqueeze(1)).to(activated.dtype)
        win_activated = (activated * taken).sum(dim=1)
        selected_vals[:, slot] = win_activated
        selected_idx[:, slot] = win.to(torch.int32)
        cur = torch.where(
            col_ids.unsqueeze(0) == win.unsqueeze(1),
            torch.full_like(cur, float("-inf")),
            cur,
        )

    routed_sum = selected_vals[:, :k_routed].sum(dim=1)
    if k_routed < k_total:
        shared = routed_sum / float(routed_scaling_factor)
        for slot in range(k_routed, k_total):
            selected_vals[:, slot] = shared
            selected_idx[:, slot] = num_experts + (slot - k_routed)

    if renormalize:
        norm = torch.where(routed_sum > 0.0, routed_sum, torch.ones_like(routed_sum))
        selected_vals = selected_vals / norm.unsqueeze(1)
    if apply_routed_scaling_factor_on_output:
        selected_vals = selected_vals * float(routed_scaling_factor)
    return selected_vals, selected_idx


def router_native_xsg(
    scores: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    *,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    apply_routed_scaling_factor_on_output: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Router through the skm-003 delivered ``xspeedgate_ops.router_triton_kernel``.

    The delivered op is the fused ``noaux_tc`` router of this exact request
    (single group, sigmoid scoring, bias-free emitted weights, optional
    renormalisation, optional ``routed_scaling_factor``), so the whole
    ``activated -> +bias -> top-k (ties to the lower id) -> renormalise`` chain
    runs on device instead of the torch ``topk`` loop.
    """
    op = _common.native_op(KERNEL, "glm53_router_sigmoid_topk")
    if op is None:
        raise RuntimeError("xspeedgate_ops.glm53_router_sigmoid_topk unavailable")
    _common.note_native(KERNEL, "glm53_router_sigmoid_topk")
    # ``scores`` already arrives fp32 + contiguous on this model, where both
    # ``.to(torch.float32)`` and ``.contiguous()`` are identity calls; keep the
    # block cast only when the dtype/layout really need it (bit-identical either
    # way, one whole [M, E] copy per layer saved when it does not).
    scores_f32 = (
        scores
        if scores.dtype is torch.float32 and scores.is_contiguous()
        else scores.to(torch.float32).contiguous()
    )
    weights, indices = op(
        scores_f32,
        bias.to(torch.float32).reshape(-1).contiguous(),
        int(topk),
        bool(renormalize),
        float(routed_scaling_factor),
        bool(apply_routed_scaling_factor_on_output),
    )
    return weights, indices.to(torch.int32)


def router_native(
    scores: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    *,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    apply_routed_scaling_factor_on_output: bool = False,
    num_expert_group: int = 1,
    topk_group: int = 1,
    block_static: Optional[torch.Tensor] = None,
    out_weights: Optional[torch.Tensor] = None,
    out_indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Router through ``kunlun_ops.moe_sigmoid_group_topk_norm``.

    When both caller outputs match the native ABI, write directly into them;
    otherwise keep the owned-buffer fallback.
    """
    import kunlun_ops

    num_rows, num_experts = scores.shape
    if block_static is None:
        block_static = torch.empty(
            12, num_experts, dtype=torch.int32, device=scores.device
        )
    direct_outputs = (
        out_weights is not None
        and out_indices is not None
        and tuple(out_weights.shape) == (num_rows, int(topk))
        and tuple(out_indices.shape) == (num_rows, int(topk))
        and out_weights.dtype == torch.float32
        and out_indices.dtype == torch.int32
        and out_weights.device == scores.device
        and out_indices.device == scores.device
        and bias.device == scores.device
        and block_static.device == scores.device
        and out_weights.is_contiguous()
        and out_indices.is_contiguous()
    )
    if direct_outputs:
        assert out_weights is not None and out_indices is not None
        topk_weights: torch.Tensor = out_weights
        topk_ids: torch.Tensor = out_indices
    else:
        topk_weights = torch.empty(
            num_rows, int(topk), dtype=torch.float32, device=scores.device
        )
        topk_ids = torch.empty(
            num_rows, int(topk), dtype=torch.int32, device=scores.device
        )
    if num_rows == 0:
        return topk_weights, topk_ids
    scale = (
        float(routed_scaling_factor)
        if apply_routed_scaling_factor_on_output
        else 1.0
    )
    kwargs = dict(
        x=scores.to(torch.float32).contiguous(),
        topk_index=topk_ids,
        norm_score=topk_weights,
        bias=bias.to(torch.float32).reshape(-1).contiguous(),
        scale=scale,
        n_group=int(num_expert_group),
        topk_group=int(topk_group),
    )
    try:
        kunlun_ops.moe_sigmoid_group_topk_norm(block_statistic=block_static, **kwargs)
    except TypeError:
        # older builds spell the side-output ``block_static``
        kunlun_ops.moe_sigmoid_group_topk_norm(block_static=block_static, **kwargs)
    if renormalize and not _NATIVE_RENORMALIZES:
        summed = topk_weights.sum(dim=1, keepdim=True)
        topk_weights = topk_weights / torch.where(
            summed > 0.0, summed, torch.ones_like(summed)
        )
    return topk_weights, topk_ids


def router_dispatch(
    scores: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    *,
    scoring_func: int = _SCORING_SIGMOID,
    num_fused_shared_experts: int = 0,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    apply_routed_scaling_factor_on_output: bool = False,
    moe_softcapping: float = 0.0,
    num_expert_group: int = 1,
    topk_group: int = 1,
    block_static: Optional[torch.Tensor] = None,
    out_weights: Optional[torch.Tensor] = None,
    out_indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pick the native router when its contract holds, else the torch oracle.

    Both native rungs are always available; ``SGLANG_KUNLUN_GLM53_ROUTER_RUNG``
    only decides which one is tried first (see :func:`router_rung`):

    1. ``xsg`` (default) -- the skm-003 delivered
       ``xspeedgate_ops.router_triton_kernel`` first, then
       ``kunlun_ops.moe_sigmoid_group_topk_norm``;
    2. ``kunlun`` -- the reversed order, so the op that also emits the sorted-MoE
       block statistic is not gated behind a failed ``xsg`` attempt;
    3. :func:`router_torch` stays the tail either way, and each rung falls
       through to the next one on failure.

    The native rungs themselves also stay behind
    ``SGLANG_KUNLUN_GLM53_NATIVE[_ROUTER_TRITON_KERNEL]``.
    """
    single_group = int(num_expert_group) == 1 and int(topk_group) == 1
    native_ok = (
        _common.on_device(scores)
        and scoring_func == _SCORING_SIGMOID
        and float(moe_softcapping) == 0.0
        and int(num_fused_shared_experts) == 0
        and scores.dim() == 2
        and scores.shape[0] > 0
        and int(topk) <= 32
        and int(topk) <= int(scores.shape[1])
    )
    if native_ok:
        if not single_group:
            rung_order = [_RUNG_KUNLUN]
        elif router_rung() == _RUNG_KUNLUN:
            rung_order = [_RUNG_KUNLUN, _RUNG_XSG]
        else:
            rung_order = [_RUNG_XSG, _RUNG_KUNLUN]
        for rung in rung_order:
            try:
                if rung == _RUNG_KUNLUN:
                    return router_native(
                        scores,
                        bias,
                        topk,
                        renormalize=renormalize,
                        routed_scaling_factor=routed_scaling_factor,
                        apply_routed_scaling_factor_on_output=(
                            apply_routed_scaling_factor_on_output
                        ),
                        num_expert_group=num_expert_group,
                        topk_group=topk_group,
                        block_static=block_static,
                        out_weights=out_weights,
                        out_indices=out_indices,
                    )
                return router_native_xsg(
                    scores,
                    bias,
                    topk,
                    renormalize=renormalize,
                    routed_scaling_factor=routed_scaling_factor,
                    apply_routed_scaling_factor_on_output=(
                        apply_routed_scaling_factor_on_output
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - fall through to the next rung
                if rung == _RUNG_XSG:
                    _common.native_failed(KERNEL, "router_triton_kernel", exc)
                else:
                    logger.warning(
                        "sglang-kunlun glm53 shims: native router rung %s failed "
                        "(%s: %s); falling through to the next rung",
                        rung,
                        type(exc).__name__,
                        exc,
                    )
    return router_torch(
        scores,
        bias,
        topk,
        scoring_func=scoring_func,
        num_fused_shared_experts=num_fused_shared_experts,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        apply_routed_scaling_factor_on_output=(
            apply_routed_scaling_factor_on_output
        ),
        moe_softcapping=moe_softcapping,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
    )


def _kernel_body(
    scores_ptr,
    bias_ptr,
    out_weights_ptr,
    out_indices_ptr,
    M,
    routed_scaling_factor,
    moe_softcapping,
    N=None,
    K=None,
    K_ROUTED=None,
    N_GROUP=1,
    TOPK_GROUP=1,
    SCORING_FUNC=_SCORING_SIGMOID,
    RENORMALIZE=True,
    APPLY_SCALE=False,
    **_ignored,
) -> None:
    """Triton-kernel entry: fill ``out_weights_ptr`` / ``out_indices_ptr`` in place."""
    _common.note(KERNEL)
    weights, indices = router_dispatch(
        scores_ptr,
        bias_ptr,
        int(K if K is not None else out_weights_ptr.shape[1]),
        scoring_func=int(SCORING_FUNC),
        num_fused_shared_experts=int(
            (K if K is not None else out_weights_ptr.shape[1]) - (K_ROUTED or K)
        ),
        renormalize=bool(RENORMALIZE),
        routed_scaling_factor=float(routed_scaling_factor),
        apply_routed_scaling_factor_on_output=bool(APPLY_SCALE),
        moe_softcapping=float(moe_softcapping or 0.0),
        num_expert_group=int(N_GROUP),
        topk_group=int(TOPK_GROUP),
        out_weights=out_weights_ptr,
        out_indices=out_indices_ptr,
    )
    if weights is not out_weights_ptr:
        out_weights_ptr.copy_(weights)
    if indices is not out_indices_ptr:
        out_indices_ptr.copy_(indices)


def install() -> bool:
    """Install the ``_router_triton_kernel`` shim (idempotent)."""
    if not _common.enabled(KERNEL):
        logger.info(
            "sglang-kunlun glm53 shims: %s disabled by %s",
            KERNEL,
            _common.switch_name(KERNEL),
        )
        return False
    return _common.patch_symbol_for(
        KERNEL,
        MODULE_PATHS,
        KERNEL,
        lambda _original: _common.kernel_launcher(KERNEL, _kernel_body),
    )
