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
"""Hooks for ``sglang.srt.models.deepseek_v2`` (MoEGate and MegaMoE wiring).

For DeepSeek V4 the router gate is a plain ``hidden_states @ self.weight.T``
matmul instead of the upstream ``linear_bf16_fp32`` / ``F.linear`` path. The
module also reroutes ``DeepseekV2MoE`` onto the Kunlun MegaMoE kernels when
the corresponding environment flags are enabled.
"""

from __future__ import annotations

import contextlib
import logging

import torch
from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.utils import BumpAllocator

from sglang_kunlun.environ import envs as patch_envs

logger = logging.getLogger(__name__)


@plugin_hook(
    target="sglang.srt.models.deepseek_v2.MoEGate.forward",
    type=HookType.REPLACE,
)
def gate_v4_forward_kunlun(
    self,
    hidden_states,
    gemm_output_zero_allocator=None,
    forward_batch=None,
):
    """Kunlun MoEGate forward falling back."""
    if hidden_states.dtype == torch.bfloat16 and self.weight.dtype == torch.bfloat16:
        logits = hidden_states @ self.weight.T
    elif hidden_states.dtype == torch.float16 and self.weight.dtype == torch.float16:
        logits = hidden_states @ self.weight.T

    return logits


@plugin_hook(
    target="sglang.srt.models.deepseek_v2.DeepseekV2MLP.forward",
    type=HookType.REPLACE,
)
def _dsv2_mlp_forward(
    self,
    x,
    forward_batch=None,
    should_allreduce_fusion: bool = False,
    use_reduce_scatter: bool = False,
    gemm_output_zero_allocator: BumpAllocator = None,
):
    """DeepseekV2 MLP forward with the W4A8 weight layout and swiglu_limit."""
    if (self.tp_size == 1) and x.shape[0] == 0:
        return x

    if (
        gemm_output_zero_allocator is not None
        and x.shape[0] <= 256
        and self.gate_up_proj.weight.dtype == torch.uint8
    ):
        y = gemm_output_zero_allocator.allocate(
            x.shape[0] * self.gate_up_proj.output_size_per_partition
        ).view(x.shape[0], self.gate_up_proj.output_size_per_partition)
        x = (x, None, y)

    gate_up, _ = self.gate_up_proj(x)
    if self.swiglu_limit is None:
        x = self.act_fn(gate_up)
    else:
        x = torch.ops.xspeedgate_ops.silu_and_mul_with_swiglu_limit(
            gate_up, self.swiglu_limit
        )
    x, _ = self.down_proj(
        x,
        skip_all_reduce=should_allreduce_fusion or use_reduce_scatter,
    )
    return x


# ---------------------------------------------------------------------------
# MegaMoE (int8/int4 fused kernels).
#
# Older forks patch the ``DeepseekV2MoE`` class methods. SGLang 0.5.14 moved
# that logic to module-level functions in ``sglang.srt.layers.moe.mega_moe``,
# and ``DeepseekV2MoE.forward`` imports them from the module *at call time*,
# so patching the module attributes here is enough to reroute -- and only
# reroutes when the Kunlun env flags are on, leaving the native deep_gemm path
# untouched otherwise.
# ---------------------------------------------------------------------------

try:
    from sglang.srt.layers.moe import mega_moe as _mega_moe_mod
except Exception as _e:  # pragma: no cover
    _mega_moe_mod = None
    logger.warning("kunlun megamoe: failed to import sglang mega_moe module: %s", _e)

if _mega_moe_mod is not None:

    _orig_should_use_mega_moe = _mega_moe_mod.should_use_mega_moe
    _orig_forward_mega_moe = _mega_moe_mod.forward_mega_moe

    def _should_use_kunlun_mega_moe(moe) -> bool:
        """Whether this MoE layer runs the fused MegaMoE kernel."""
        experts = getattr(moe, "experts", None)
        if experts is None:
            return False
        return getattr(experts, "use_int8_mega_moe", False) or getattr(
            experts, "use_int4_mega_moe", False
        )

    def _should_use_mega_moe_kunlun(moe, hidden_states):
        if not _should_use_kunlun_mega_moe(moe):
            return _orig_should_use_mega_moe(moe, hidden_states)
        # The per-layer symmetric buffer already caps the accepted token count
        # (assert in _forward_mega_moe), so no extra cap gate here -- falling
        # through to the native deep_gemm path would crash on XPU anyway.
        return True

    def _forward_mega_moe_kunlun(
        moe,
        hidden_states,
        forward_batch=None,
        input_ids_global=None,
    ):
        if not _should_use_kunlun_mega_moe(moe):
            return _orig_forward_mega_moe(
                moe, hidden_states, forward_batch, input_ids_global
            )

        from sglang.srt.model_executor.runner import get_is_capture_mode

        num_tokens = hidden_states.shape[0]
        fused_shared = getattr(moe.experts, "use_fused_shared_mega_moe", False)

        if fused_shared:
            # The shared experts are a dense phase inside the kernel, so there
            # is nothing to overlap at this level. Keep the pre-existing layout:
            # the mega kernel runs on alt_stream while capturing. Launching it
            # on the main stream instead breaks accuracy once the shared dense
            # phase is on -- the kernel is sensitive to which stream it sits
            # on. Do not merge this branch into the one below.
            fused_overlap_flag = (
                moe.alt_stream is not None
                and moe.num_fused_shared_experts == 0
                and num_tokens > 0
                and get_is_capture_mode()
            )
            if fused_overlap_flag:
                current_stream = torch.cuda.current_stream()
                moe.alt_stream.wait_stream(current_stream)
                mega_stream_ctx = torch.cuda.stream(moe.alt_stream)
            else:
                mega_stream_ctx = contextlib.nullcontext()
            with mega_stream_ctx:
                y = _run_mega_routed_kunlun(
                    moe, hidden_states, forward_batch, input_ids_global, num_tokens
                )
            if fused_overlap_flag:
                current_stream.wait_stream(moe.alt_stream)
            return y

        # Not fused: the shared experts need their own GEMM. Put it on
        # alt_stream so the main stream goes straight into gate/topk and the
        # mega kernel (the layout of the regular deepep forward). No
        # get_is_capture_mode() gate: that pinned the eager/prefill path to the
        # serial branch.
        sbo_overlap_flag = (
            moe.alt_stream is not None
            and moe.num_fused_shared_experts == 0
            and num_tokens > 0
        )

        if sbo_overlap_flag:
            current_stream = torch.cuda.current_stream()
            moe.alt_stream.wait_stream(current_stream)
            with torch.cuda.stream(moe.alt_stream):
                shared_output = moe._forward_shared_experts(hidden_states)
                if shared_output is not None:
                    # Allocated on alt_stream but consumed by the y.add_() below
                    # on the main stream: record both streams so the caching
                    # allocator cannot hand the block to a later alt_stream
                    # allocation while the main stream still has the add_
                    # pending.
                    shared_output.record_stream(moe.alt_stream)
                    shared_output.record_stream(current_stream)
        else:
            shared_output = moe._forward_shared_experts(hidden_states)

        y = _run_mega_routed_kunlun(
            moe, hidden_states, forward_batch, input_ids_global, num_tokens
        )

        if sbo_overlap_flag:
            current_stream.wait_stream(moe.alt_stream)

        if shared_output is not None:
            y.add_(shared_output)
        return y

    def _run_mega_routed_kunlun(
        moe,
        hidden_states,
        forward_batch,
        input_ids_global,
        num_tokens,
    ):
        from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
        from sglang.srt.server_args import get_global_server_args

        if num_tokens > 0:
            router_logits = moe.gate(hidden_states, forward_batch=forward_batch)
            topk_kwargs = {"input_ids": input_ids_global} if moe.is_hash else {}
            topk_output = moe.topk(
                hidden_states,
                router_logits,
                num_token_non_padded=(
                    forward_batch.num_token_non_padded
                    if forward_batch is not None
                    else None
                ),
                expert_location_dispatch_info=ExpertLocationDispatchInfo.init_new(
                    layer_id=moe.layer_id,
                ),
                **topk_kwargs,
            )
        else:
            topk_output = moe.topk.empty_topk_output(hidden_states.device)

        if getattr(moe.experts, "use_int4_mega_moe", False):
            y = moe.experts.forward_int4_mega_moe(hidden_states, topk_output)
        else:
            y = moe.experts.forward_int8_mega_moe(hidden_states, topk_output)

        if get_global_server_args().dtype in ["float16", "fp16", "half"]:
            limit = int(patch_envs.SGLANG_FP16_LIMIT_IN_MOE.get())
            y = y.clamp(min=-limit, max=limit).to(torch.float16)
        if not moe.experts.should_fuse_routed_scaling_factor_in_topk and not getattr(
            moe.experts, "use_fused_shared_mega_moe", False
        ):
            # Skipped when the shared experts are fused in as a dense phase: y
            # is then (routed + shared) and routed_scaling_factor has already
            # been folded into the routed topk weights inside
            # _forward_mega_moe. Scaling y here would scale shared as well.
            y.mul_(moe.routed_scaling_factor)
        return y

    _mega_moe_mod.should_use_mega_moe = _should_use_mega_moe_kunlun
    _mega_moe_mod.forward_mega_moe = _forward_mega_moe_kunlun
    logger.info(
        "[Patch] sglang.srt.layers.moe.mega_moe.should_use_mega_moe / "
        "forward_mega_moe -> kunlun mega moe"
    )
