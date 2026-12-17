# Adapted from sgl-project/sglang (https://github.com/sgl-project/sglang)
# Copyright 2023-2024 SGLang Team
#
# This file has been modified by Baidu, Inc. to support Kunlun XPU.
# Modifications Copyright (c) 2026 Baidu, Inc. All rights reserved.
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
"""Kunlun MoE top-k hooks.

``select_experts`` is a REPLACE hook that keeps the upstream routing flow and
substitutes Kunlun kernels at the three call sites where the nvcc-JIT kernels
cannot run on XPU:

* biased (``sqrtsoftplus``, the DeepSeek-V4 gate) -> ``kunlun_ops.moe_fused_gate_dsv4``
  (fused sigmoid + grouped top-k + renormalisation), followed by the EPLB
  logical->physical remap and the padded-region mask in
  ``biased_topk_dsv4_kunlun``.
* grouped / fused / native / custom branches -> upstream implementations,
  reachable through the module-level bindings (the grouped-top-k JIT kernel
  they reach for is swapped at import time by ``kernels/kernel_ops.py``).
* mask -> ``torch.ops.xspeedgate_ops.mask_topk_ids_padded_region``, with an
  int64 -> int32 fallback that preserves the caller dtype.

The output is the plain 3-field ``StandardTopKOutput``; consumers regenerate
``block_statistic`` on demand via ``kunlun_ops.gen_block_statistic`` when they
need it.
"""

from __future__ import annotations

from typing import Optional, Tuple

import kunlun_ops
import torch
from sglang.srt.environ import envs
from sglang.srt.eplb import expert_location_dispatch
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.layers.moe import get_moe_runner_backend
from sglang.srt.layers.moe.topk import (
    StandardTopKOutput,
    TopKConfig,
    _use_aiter,
    fused_topk,
    fused_topk_native,
    fused_topk_softmax_torch_raw_logits,
    grouped_topk,
)
from sglang.srt.plugins.hook_registry import HookType, plugin_hook


def _topk_ids_logical_to_physical(
    topk_ids: torch.Tensor,
    info: Optional[ExpertLocationDispatchInfo],
) -> torch.Tensor:
    """EPLB logical->physical remap; a no-op when the dispatcher is off."""
    return expert_location_dispatch.topk_ids_logical_to_physical(topk_ids, info)


def _mask_topk_ids_padded_region_kunlun(
    topk_ids: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor],
) -> None:
    """Mask the padded region of ``topk_ids`` in place via xspeedgate_ops.

    The kernel requires int32; callers holding another dtype (int64 shows up on
    some EPLB paths) are masked on an int32 copy that is written back, so the
    caller dtype is preserved.
    """
    if num_token_non_padded is None:
        return
    nnp = num_token_non_padded.to(device=topk_ids.device, dtype=torch.int32)
    if topk_ids.dtype == torch.int32:
        torch.ops.xspeedgate_ops.mask_topk_ids_padded_region(topk_ids, nnp)
    else:
        topk_ids_i32 = topk_ids.to(torch.int32)
        torch.ops.xspeedgate_ops.mask_topk_ids_padded_region(topk_ids_i32, nnp)
        topk_ids.copy_(topk_ids_i32)


def _maybe_override_topk_ids_random(
    topk_ids: torch.Tensor, num_experts: int
) -> torch.Tensor:
    """Benchmark override: swap ``topk_ids`` for random ids.

    Driven by ``SGLANG_HACK_OVERRIDE_TOPK_IDS_RANDOM`` when the running sglang
    build defines it; a missing attribute simply means "not overridden".
    """
    override = getattr(envs, "SGLANG_HACK_OVERRIDE_TOPK_IDS_RANDOM", None)
    if override is None or not override.get() or topk_ids.numel() == 0:
        return topk_ids
    n_tokens, k = topk_ids.shape
    scores = torch.rand(n_tokens, num_experts, device=topk_ids.device)
    return scores.topk(k, dim=-1).indices.to(topk_ids.dtype)


def biased_topk_dsv4_kunlun(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: Optional[float],
    apply_routed_scaling_factor_on_output: bool,
    num_expert_group: Optional[int],
    topk_group: Optional[int],
    num_fused_shared_experts: int,
    expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo],
    num_token_non_padded: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek-V4 biased gate: one fused kernel plus the routing tail.

    DeepSeek-V4 checkpoints carry no ``n_group`` / ``topk_group`` (grouping is
    a DeepSeek-V3 concept), so ``sqrtsoftplus`` routing runs through a single
    fused kernel (``kunlun_ops.moe_fused_gate_dsv4``) that handles the
    sqrtsoftplus scoring, biased selection and renormalisation at once, which
    is measurably shorter than the grouped-variant kernel. The EPLB
    logical->physical remap and the padded-region mask follow, mirroring the
    non-fused routing tail. Returns float32 weights / int32 ids.
    """
    num_rows = hidden_states.shape[0]
    topk_weights = torch.empty(
        num_rows, topk, dtype=torch.float32, device=gating_output.device
    )
    topk_ids = torch.empty(
        num_rows, topk, dtype=torch.int32, device=gating_output.device
    )
    kunlun_ops.moe_fused_gate_dsv4(
        gating_output.to(torch.float32),
        correction_bias,
        topk_weights,
        topk_ids,
        topk,
        "sqrtsoftplus",
        num_fused_shared_experts,
        renormalize,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output,
    )
    topk_ids = _topk_ids_logical_to_physical(topk_ids, expert_location_dispatch_info)
    _mask_topk_ids_padded_region_kunlun(topk_ids, num_token_non_padded)
    return topk_weights, topk_ids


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

    num_routed_topk = top_k - num_fused_shared_experts
    if use_grouped_topk:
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
                num_token_non_padded=num_token_non_padded,
                expert_location_dispatch_info=expert_location_dispatch_info,
                apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
            )
        else:
            # DeepSeek-V4 biased gate (sqrtsoftplus): fused Kunlun kernel plus
            # the routing tail instead of the upstream biased_grouped_topk.
            topk_weights, topk_ids = biased_topk_dsv4_kunlun(
                hidden_states=hidden_states,
                gating_output=router_logits,
                correction_bias=correction_bias,
                topk=num_routed_topk if _use_aiter else top_k,
                renormalize=renormalize,
                routed_scaling_factor=routed_scaling_factor,
                apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
                num_expert_group=num_expert_group,
                topk_group=topk_group,
                num_fused_shared_experts=num_fused_shared_experts,
                expert_location_dispatch_info=expert_location_dispatch_info,
                num_token_non_padded=num_token_non_padded,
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
            topk_weights, topk_ids = biased_topk_dsv4_kunlun(
                hidden_states=hidden_states,
                gating_output=router_logits,
                correction_bias=correction_bias,
                topk=num_routed_topk if _use_aiter else top_k,
                renormalize=renormalize,
                routed_scaling_factor=routed_scaling_factor,
                apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
                num_expert_group=num_expert_group,
                topk_group=topk_group,
                num_fused_shared_experts=num_fused_shared_experts,
                expert_location_dispatch_info=expert_location_dispatch_info,
                num_token_non_padded=num_token_non_padded,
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

    topk_ids = _maybe_override_topk_ids_random(
        topk_ids, num_experts=router_logits.shape[-1]
    )
    get_global_expert_distribution_recorder().on_select_experts(topk_ids=topk_ids)
    return StandardTopKOutput(topk_weights, topk_ids, router_logits)


# ---------------------------------------------------------------------------
# Fused XPU replacements for the EPLB expert-location dispatch helpers.
# ---------------------------------------------------------------------------


@plugin_hook(
    "sglang.srt.eplb.expert_location_dispatch.transform_select_experts_inputs",
    type=HookType.REPLACE,
)
def transform_select_experts_inputs_xpu(router_logits, correction_bias, info):
    """XPU fused version of the fake-mode gating fill.

    Semantics identical to upstream (0.5.14 eplb/expert_location_dispatch.py):
    fake mode fills router_logits uniform(5,10) in-place and zeroes
    correction_bias (fresh tensor, model params untouched); non-fake is no-op.
    """
    if (info is not None) and (info.ep_dispatch_algorithm == "fake"):
        torch.ops.xspeedgate_ops.transform_select_experts_inputs(
            router_logits, None, True, None
        )
        if correction_bias is not None:
            correction_bias = torch.zeros_like(correction_bias)
    return router_logits, correction_bias


@plugin_hook(
    "sglang.srt.eplb.expert_location_dispatch._topk_ids_logical_to_physical_dynamic",
    type=HookType.REPLACE,
)
def _topk_ids_logical_to_physical_dynamic_xpu(
    topk_ids: torch.Tensor, info
) -> torch.Tensor:
    """XPU fused dynamic dispatch.

    Replaces the upstream 3-kernel chain (randint + modulo-gather + map-gather)
    with one ``moe_redundant_topk_dispatch`` call. Output dtype follows the map
    (same as upstream); RNG differs bitwise from torch but stays uniform and
    independent -- acceptable for redundant-expert selection.
    """
    return torch.ops.xspeedgate_ops.moe_redundant_topk_dispatch(
        topk_ids,
        info.partial_logical_to_all_physical_map,
        info.partial_logical_to_all_physical_map_num_valid,
    )
