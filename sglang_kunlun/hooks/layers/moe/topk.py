# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun MoE top-k hooks.

Two functional differences vs upstream:
  * The fused sigmoid+grouped-topk+norm JIT kernel
    (``sglang.jit_kernel.grouped_topk.grouped_topk``) is replaced with
    ``kunlun_ops.moe_sigmoid_group_topk_norm`` — the upstream JIT path nvcc-
    compiles ``moe/grouped_topk.cuh`` with ``-std=c++20`` which the Kunlun
    nvcc (11.7) rejects. The replacement returns ``(topk_values, topk_indices)``
    exactly like upstream; the per-block routing statistic that Kunlun's MoE
    needs is regenerated on demand in ``unquant.py`` via
    ``kunlun_ops.gen_block_statistic`` (so dropping it here is fine).
  * ``select_experts`` returns a Kunlun-specific ``StandardTopKOutput``
    that carries the extra ``block_statistic`` field alongside the
    standard ``topk_weights`` / ``topk_ids`` / ``router_logits``.
"""
from __future__ import annotations

import torch
from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.layers.moe import get_moe_runner_backend
from sglang.srt.layers.moe.topk import (
    TopKConfig,
    TopKOutputFormat,
    biased_grouped_topk,
    _use_aiter,
    _post_process_topk_ids,
    grouped_topk,
    fused_topk_native,
    fused_topk,
    fused_topk_softmax_torch_raw_logits,
    biased_topk_impl,
)
from typing import Optional, NamedTuple, Tuple
from sglang.srt.eplb import expert_location_dispatch
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
import kunlun_ops


class StandardTopKOutput(NamedTuple):
    """Standard top-k output format."""

    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    router_logits: torch.Tensor
    block_statistic: torch.Tensor

    @property
    def format(self) -> TopKOutputFormat:
        """TopKOutputFormat"""
        return TopKOutputFormat.STANDARD


# NOTE: the JIT replacement for ``sglang.jit_kernel.grouped_topk.grouped_topk``
# lives in ``sglang_kunlun/kernels/kernel_ops.py`` (registered + installed via
# ``kernel_ops.install()`` BEFORE the hook modules are imported). Registering it
# here would be too late — install() has already run by the time this module is
# imported, so the upstream nvcc-JIT kernel would not get patched.


def _try_xsg_single_group_sigmoid_topk(
    router_logits: torch.Tensor,
    correction_bias: Optional[torch.Tensor],
    *,
    use_grouped_topk: bool,
    num_expert_group: Optional[int],
    topk_group: Optional[int],
    scoring_func: Optional[str],
    num_fused_shared_experts: int,
    top_k: int,
    renormalize: bool,
    routed_scaling_factor: float,
    apply_routed_scaling_factor_on_output: bool,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fast path for single-group sigmoid biased top-k (e.g. GLM-5.3 noaux_tc).

    Delegates directly to ``glm53_router.router_native_xsg`` to avoid the
    ``biased_grouped_topk -> moe_fused_gate -> _kernel_body`` wrapper and its
    extra ``copy_`` calls, while staying governed by the same ``glm53_router``
    switches (``SGLANG_KUNLUN_GLM53_ROUTER_RUNG``, ``SGLANG_KUNLUN_GLM53_NATIVE``,
    ``_common.enabled``, ``_common.on_device``) and telemetry (``note_native``).
    Returns ``None`` when any precondition does not hold or when the op is
    unavailable/fails, so the caller cleanly falls back to the standard path.
    """
    # 1. 与 glm53_router.router_dispatch 对齐前置契约：仅接管单组 sigmoid + bias、
    #    无 fused shared experts、非空 2D logits 且 top_k 在算子支持范围 (0, 32] 内的调用；
    #    多组（如 DeepSeek V3/R1）或其他配置直接返回 None 走原路由路径。
    if not (
        use_grouped_topk
        and correction_bias is not None
        and (num_expert_group is None or num_expert_group == 1)
        and (topk_group is None or topk_group == 1)
        and scoring_func in (None, "sigmoid")
        and not num_fused_shared_experts
        and router_logits.dim() == 2
        and router_logits.shape[0] > 0
        and 0 < int(top_k) <= 32
        and int(top_k) <= int(router_logits.shape[1])
    ):
        return None

    # 延迟导入 shim，避免 hook 模块加载顺序引发循环依赖。
    from sglang_kunlun.shims import _common as _shim_common
    from sglang_kunlun.shims import glm53_router as _glm53_router

    # 2. 与 glm53_router 共用同一套运行期开关和设备守卫：
    #    - on_device: 阻止 CPU tensor 误入设备算子；
    #    - enabled / native_op: 尊重 SGLANG_KUNLUN_GLM53_SHIMS 与 NATIVE 开关；
    #    - router_rung == xsg: 当指定 SGLANG_KUNLUN_GLM53_ROUTER_RUNG=kunlun 时让位给原路径。
    if not (
        _shim_common.on_device(router_logits)
        and _shim_common.enabled(_glm53_router.KERNEL)
        and _glm53_router.router_rung() == _glm53_router._RUNG_XSG
        and _shim_common.native_op(
            _glm53_router.KERNEL, "glm53_router_sigmoid_topk"
        )
        is not None
    ):
        return None

    # 3. 仅捕获算子执行期异常并打印 warning 后回退，禁止扩大 try 范围吞掉上层构造/后处理错误。
    try:
        return _glm53_router.router_native_xsg(
            router_logits,
            correction_bias,
            int(top_k),
            renormalize=bool(renormalize),
            routed_scaling_factor=float(routed_scaling_factor),
            apply_routed_scaling_factor_on_output=bool(
                apply_routed_scaling_factor_on_output
            ),
        )
    except Exception as exc:  # noqa: BLE001 - fall back to standard routing path
        _shim_common.native_failed(
            _glm53_router.KERNEL, "glm53_router_sigmoid_topk", exc
        )
        return None


@plugin_hook(
    "sglang.srt.layers.moe.topk.select_experts",
    type=HookType.REPLACE,
)
def select_experts_kunlun(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    topk_config: TopKConfig,
    *,
    layer_id: Optional[int] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
    expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo] = None,
) -> StandardTopKOutput:
    """select_experts"""
    top_k = topk_config.top_k
    use_grouped_topk = topk_config.use_grouped_topk
    topk_group = topk_config.topk_group
    num_expert_group = topk_config.num_expert_group
    renormalize = topk_config.renormalize
    num_fused_shared_experts = topk_config.num_fused_shared_experts
    custom_routing_function = topk_config.custom_routing_function
    correction_bias = topk_config.correction_bias
    torch_native = topk_config.torch_native
    routed_scaling_factor = topk_config.routed_scaling_factor
    apply_routed_scaling_factor_on_output = (
        topk_config.apply_routed_scaling_factor_on_output
    )

    scoring_func = topk_config.scoring_func

    router_logits, correction_bias = (
        expert_location_dispatch.transform_select_experts_inputs(
            router_logits=router_logits,
            correction_bias=correction_bias,
            info=expert_location_dispatch_info,
        )
    )

    # DeepSeek V2/V3/R1 series models use grouped_top_k
    # remove num_fused_shared_experts from grouped_topk/biased_grouped_topk
    num_routed_topk = top_k - num_fused_shared_experts
    block_statistic = None
    # GLM-5.3 noaux_tc 单组直通：直接走 glm53_router.router_native_xsg，
    # 省去 biased_grouped_topk -> moe_fused_gate -> _kernel_body 多层封装及两次 .copy_()。
    # 注意：命中后不要在此提前 return，必须与下方分支统一汇合到函数末尾执行
    # _post_process_topk_ids、on_select_experts 并返回完整的 4 字段 StandardTopKOutput
    # （历史上提前 return 漏传 block_statistic 且被 except Exception 静默吞掉，曾导致重复执行两次 router）。
    xsg_result = _try_xsg_single_group_sigmoid_topk(
        router_logits,
        correction_bias,
        use_grouped_topk=use_grouped_topk,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        scoring_func=scoring_func,
        num_fused_shared_experts=num_fused_shared_experts,
        top_k=top_k,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
    )
    if xsg_result is not None:
        topk_weights, topk_ids = xsg_result
    elif use_grouped_topk:
        assert topk_group is not None
        assert num_expert_group is not None
        if correction_bias is None:
            topk_weights, topk_ids = grouped_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=num_routed_topk if _use_aiter else top_k,
                renormalize=renormalize,
                num_expert_group=num_expert_group,
                topk_group=topk_group,
                num_fused_shared_experts=num_fused_shared_experts,
                routed_scaling_factor=routed_scaling_factor,
                apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
            )
        else:
            topk_weights, topk_ids = biased_grouped_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                correction_bias=correction_bias,
                topk=num_routed_topk if _use_aiter else top_k,
                renormalize=renormalize,
                num_expert_group=num_expert_group,
                topk_group=topk_group,
                num_fused_shared_experts=num_fused_shared_experts,
                routed_scaling_factor=routed_scaling_factor,
                apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
            )
    elif torch_native and custom_routing_function is None:
        assert (
            num_token_non_padded is None
        ), "num_token_non_padded is not yet supported in fused_topk_native"
        assert expert_location_dispatch_info is None
        assert not apply_routed_scaling_factor_on_output, "Not implemented"
        topk_weights, topk_ids = fused_topk_native(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=num_routed_topk if _use_aiter else top_k,
            renormalize=renormalize,
            correction_bias=correction_bias,
            scoring_func=scoring_func,
        )
    elif custom_routing_function is None:
        if scoring_func == "sqrtsoftplus":
            topk_weights, topk_ids = biased_topk_impl(
                hidden_states=hidden_states,
                gating_output=router_logits,
                correction_bias=correction_bias,
                topk=num_routed_topk if _use_aiter else top_k,
                renormalize=renormalize,
                scoring_func=scoring_func,
                num_fused_shared_experts=num_fused_shared_experts,
                routed_scaling_factor=routed_scaling_factor,
                num_token_non_padded=num_token_non_padded,
                expert_location_dispatch_info=expert_location_dispatch_info,
                apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
            )
        elif (
            get_moe_runner_backend().is_flashinfer_trtllm_routed()
            and scoring_func == "softmax"
            and correction_bias is None
        ):
            # flashinfer_trtllm_routed uses raw-logits topk
            topk_weights, topk_ids = fused_topk_softmax_torch_raw_logits(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=num_routed_topk if _use_aiter else top_k,
                renormalize=renormalize,
            )
        else:
            # Qwen3MOE uses fused_topk
            topk_weights, topk_ids = fused_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=num_routed_topk if _use_aiter else top_k,
                renormalize=renormalize,
                correction_bias=correction_bias,
                scoring_func=scoring_func,
            )
    else:
        assert (
            num_token_non_padded is None
        ), "num_token_non_padded is not yet supported in custom_routing_function"
        assert expert_location_dispatch_info is None
        assert not apply_routed_scaling_factor_on_output, "Not implemented"
        topk_weights, topk_ids = custom_routing_function(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=num_routed_topk if _use_aiter else top_k,
            renormalize=renormalize,
        )

    topk_ids, topk_weights, recorder_topk_ids = _post_process_topk_ids(
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        topk_config=topk_config,
        router_logits=router_logits,
        num_token_non_padded=num_token_non_padded,
        layer_id=layer_id,
        expert_location_dispatch_info=expert_location_dispatch_info,
    )

    get_global_expert_distribution_recorder().on_select_experts(
        topk_ids=recorder_topk_ids
    )

    return StandardTopKOutput(topk_weights, topk_ids, router_logits, block_statistic)
