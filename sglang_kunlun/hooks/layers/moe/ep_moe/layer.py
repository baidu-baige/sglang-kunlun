# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun plugin hooks for ``sglang.srt.layers.moe.ep_moe.layer``."""
from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph as is_in_piecewise_cuda_graph,
)
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe import (
    get_deepep_mode,
    get_moe_a2a_backend,
    get_moe_runner_backend,
)
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.token_dispatcher.deepep import (
    DeepEPLLCombineInput,
    DeepEPNormalCombineInput,
)
from sglang.srt.layers.moe.topk import TopKOutput, TopKOutputChecker
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.srt.layers.quantization.w4afp8 import W4AFp8Config, W4AFp8MoEMethod
from sglang.srt.utils import get_bool_env_var, dispose_tensor
from sglang.srt.layers.activation import SiluAndMul

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        DeepEPLLDispatchOutput,
        DeepEPNormalDispatchOutput,
        DispatchOutput,
    )


from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config, W8A8Int8MoEMethod
from kunlun_ops import (
    dequant2d_per_token,
    m_grouped_gemm_bf16_bf16_bf16_nt_contiguous_v3,
    m_grouped_gemm_bf16_bf16_bf16_nt_masked_v3,
    m_grouped_gemm_fp16_fp16_bf16_nt_contiguous_castte_v3,
    m_grouped_gemm_fp16_fp16_bf16_nt_contiguous_v3,
    m_grouped_gemm_fp16_fp16_bf16_nt_masked_castte_v3,
    m_grouped_gemm_fp16_fp16_bf16_nt_masked_v3,
    m_grouped_gemm_I8_I8_bf16_nt_contiguous_v3,
    m_grouped_gemm_I8_I8_bf16_nt_masked,
    m_grouped_gemm_I8_I8_bf16_nt_masked_v3,
    per_token_dequant2d_with_mask,
    silu_and_mul_mask_fwd,
)
logger = logging.getLogger(__name__)


class _DSV4ClampedSiluAndMul(torch.nn.Module):
    """SiluAndMul with the DeepSeek-V4 swiglu_limit clamp on the gate/up inputs.

    DSV4 requires clamping routed-expert SwiGLU inputs to ``swiglu_limit`` (the shared
    expert and the reference implementation already do this). Without the clamp, the
    BOS/attention-sink token activations grow across layers into an fp16 Inf/NaN cascade
    and greedy decoding collapses to repeating token 0. No-op when |g|, |u| < limit.
    """

    def __init__(self, limit: float):
        super().__init__()
        self.limit = float(limit)

    def forward(self, x):
        """Clamp the SwiGLU gate/up to swiglu_limit, then SiLU-multiply."""
        gate, up = x.chunk(2, dim=-1)
        gate = gate.clamp(max=self.limit)
        up = up.clamp(min=-self.limit, max=self.limit)
        return (torch.nn.functional.silu(gate.float()) * up.float()).to(x.dtype)


class ReusedBuffer:
    """
    ReusedBuffer
    """
    def __init__(self, buffer: torch.Tensor):
        """
        init
        """
        self.buffer = buffer
        self.buffer_size_in_bytes = self.buffer.numel() * self.buffer.element_size()

    def empty(self, shape, dtype):
        """
        empty
        """
        # Calculate the number of elements needed based on the requested dtype
        num_elements = torch.Size(shape).numel()
        element_size = torch.tensor([], dtype=dtype).element_size()
        requested_size_in_bytes = num_elements * element_size
        # Check if buffer has enough space
        assert (
            requested_size_in_bytes <= self.buffer_size_in_bytes
        ), "Buffer does not have enough space."

        # Create a view of the buffer with the requested shape and dtype
        # Reinterpret the buffer as the desired dtype without actual data conversion
        allocated_tensor = self.buffer.view(dtype=dtype)[:num_elements].view(shape)
        return allocated_tensor


class Bfp16orFp16NormalMoeBuffer:
    """
    condition:
    (1) N <= M <= local_num_experts * N
    (2) F < H. e.g.: F = 2048, H = 7168
    solution:
        recv_x   -> recv_x_all_i8 -> recv_x_all_bfp16 -> gateup_out_bfp16 -> 
        down_inp_bfp16 -> down_out_bfp16 -> x_to_combine
        [N, H]i8 -> [M, H]i8      -> [M, H]bfp16      -> [M, 2*F]bfp16    -> 
        [M, F]bfp16    -> [M, H]bfp16    -> [N, H]bfp16
        buffer0: (recv_x_all_i8, gateup_out_bfp16, down_out_bfp16, x_to_combine) : 
        max(M * H * 2, M * 2*F * 2, N * H * 2)
        buffer1: (recv_x_all_bfp16, down_inp_bfp16): max(M * H * 2, M * F * 2)
    """

    def __init__(
        self,
        num_tokens,
        num_selected,
        hidden_size,
        ffn_hidden_size,
        device,
        is_bfp16=True,
    ):
        """
        init
        """

        self.N = num_tokens
        self.M = num_selected
        self.H = hidden_size
        self.F = ffn_hidden_size
        self.device = device
        self.inter_dtype = torch.bfloat16 if is_bfp16 else torch.float16
        self._init_new()

    def _init_new(self):
        """
        init_new
        """

        buffer0_size = max(
            self.M * self.H * 2, self.M * 2 * self.F * 2, self.N * self.H * 2
        )
        buffer1_size = max(self.M * self.H * 2, self.M * self.F * 2)
        try:
            # Zero-initialised: the buffers are reinterpreted as bf16/fp16 and the
            # grouped GEMMs only write the rows of the experts that actually got
            # tokens. Uninitialised bytes read back as NaN, and a single NaN row
            # poisons the shared-scale int8 quantisation (and therefore every
            # token) on the first forward, before any expert has filled them.
            self.buffer0 = ReusedBuffer(
                torch.zeros(buffer0_size, dtype=torch.uint8, device=self.device)
            )
            self.buffer1 = ReusedBuffer(
                torch.zeros(buffer1_size, dtype=torch.uint8, device=self.device)
            )
        except Exception as e:
            logger.info(
                f"Failed to allocate memory for Moe infer buffers: N={self.N}, M={self.M}. \
                F={self.F} H={self.H}. buffer0 size: {buffer0_size}, buffer1 size: {buffer1_size}"
            )
            raise e

    @property
    def recv_x_all_int8(self):
        """
        recv_x_all_int8
        """

        return self.buffer0.empty((self.M, self.H), torch.int8)

    @property
    def recv_x_all(self):
        """
        recv_x_all
        """

        return self.buffer1.empty((self.M, self.H), self.inter_dtype)

    @property
    def gateup_output(self):
        """
        gateup_output is bfp16
        """
        return self.buffer0.empty((self.M, self.F * 2), torch.bfloat16)

    @property
    def down_inp_bfp16(self):
        """
        down_inp_bfp16
        """

        return self.buffer1.empty((self.M, self.F), self.inter_dtype)

    @property
    def down_output(self):
        """
        down_output
        """

        return self.buffer0.empty((self.M, self.H), torch.bfloat16)

    @property
    def x_to_combine(self):
        """
        x_to_combine
        """

        return self.buffer0.empty((self.N, self.H), torch.bfloat16)


class W8A8NormalMoeBuffer:
    """
    condition:
    (1) N <= M <= local_num_experts * N
    (2) F < H. e.g.: F = 2048, H = 7168
    solution:
    recv_x   -> recv_x_all -> gateup_out    -> down_inp_bfp16 -> down_inp_i8 -> down_out -> x_to_combine
    [N, H]i8 -> [M, H]i8   -> [M, 2*F]bfp16 -> [M, F]bfp16    -> [M, F]i8    -> [M, H]bfp16 - - comibine- -> [N, H]bfp16
    buffer0: (recv_x_all, down_inp_bfp16, x_to_combine) : max(M * H * 2, M * F * 2, N * H * 2)
    buffer1: (gateup_out, down_out): max(M * 2 * F * 2, M * H * 2)
    """

    def __init__(
        self,
        num_tokens,
        num_selected,
        hidden_size,
        ffn_hidden_size,
        device,
    ):
        """
        init
        """

        self.N = num_tokens
        self.M = num_selected
        self.H = hidden_size
        self.F = ffn_hidden_size
        self.device = device
        self._init_new()

    def _init_new(self):
        """
        init_new
        """

        buffer0_size = max(
            self.M * self.H * 1, self.M * self.F * 2, self.N * self.H * 2
        )
        buffer1_size = max(self.M * 2 * self.F * 2, self.M * self.H * 2)
        # Zero-initialised for the same reason as Bfp16orFp16NormalMoeBuffer.
        self.buffer0 = ReusedBuffer(
            torch.zeros(buffer0_size, dtype=torch.uint8, device=self.device)
        )
        self.buffer1 = ReusedBuffer(
            torch.zeros(buffer1_size, dtype=torch.uint8, device=self.device)
        )

    @property
    def recv_x_all_int8(self):
        """
        recv_x_all_int8
        """

        # return self.buffer0[: self.M * self.H * 1].view(-1, self.H).view(torch.int8)
        return self.buffer0.empty((self.M, self.H), torch.int8)

    @property
    def gateup_output(self):
        """
        gateup_output
        """

        # return self.buffer1[: self.M * 2 * self.F * 2].view(-1, self.F * 2).view(torch.bfloat16)
        return self.buffer1.empty((self.M, self.F * 2), torch.bfloat16)

    @property
    def down_inp_bfp16(self):
        """
        down_inp_bfp16
        """

        return self.buffer0.empty((self.M, self.F), torch.bfloat16)

    @property
    def down_input_int8(self):
        """
        down_input_int8
        """

        return torch.empty(
            (self.M, self.F),
            dtype=torch.int8,
            device=self.device,
        )

    @property
    def down_output(self):
        """
        down_output
        """

        # return self.buffer1[: self.M * self.H * 2].view(-1, self.H).view(torch.bfloat16)
        return self.buffer1.empty((self.M, self.H), torch.bfloat16)

    @property
    def x_to_combine(self):
        """
        x_to_combine
        """

        return self.buffer1.empty((self.N, self.H), torch.bfloat16)


# ---------------------------------------------------------------------------
# perf-055 · local slot count for the K3 W4A16 EP path, without a D2H read.
#
# ``forward_k3_marlin_ep`` used to call ``int(lod[-1].item())`` between
# ``moe_ep_pre_sorted`` and the first ``quant2d``.  That one scalar read
# drains the stream and parks the host exactly where the next launch has to
# be issued, so the copy + wake-up is exposed as device idle time on every
# call (perf-019 trace §4.5: 600 such gaps per step, ~1.1 ms each).
#
# The number is already on the host: the DeepEP normal dispatch returns
# ``num_recv_tokens_per_expert`` -- one received-token count per LOCAL expert,
# as a plain Python list (``deep_ep.buffer_v2.BufferV2.dispatch`` documents
# "type: List, not tensor", and ``forward_deepgemm_contiguous`` in this same
# file already sums it into ``num_all_tokens``).  Its sum is the number of
# (recv row, local expert) pairs, i.e. exactly the number of non-negative
# entries of the received ``topk_idx``, which is what ``moe_ep_pre_sorted``
# accumulates into ``lod[-1]``.  Reading it costs nothing on the device.
#
# The equivalence is checked against ``lod[-1]`` on the first few calls and
# then every ``_EP_LOCAL_ROWS_CHECK_EVERY`` calls; any mismatch (or anything
# unexpected in the metadata) permanently falls back to the original
# ``int(lod[-1].item())`` read.  ``SGLANG_KUNLUN_EP_LOCAL_ROWS_FAST=0``
# disables the fast path outright.
# ---------------------------------------------------------------------------
_EP_LOCAL_ROWS_ENV = "SGLANG_KUNLUN_EP_LOCAL_ROWS_FAST"
_EP_LOCAL_ROWS_CHECK_FIRST = 4
_EP_LOCAL_ROWS_CHECK_EVERY = 512
_EP_LOCAL_ROWS_PROBE = {"fast": True, "validated": False, "calls": 0}


def _ep_local_rows_fast(per_expert_recv, num_local, rows_full):
    """Local (recv row, expert) slot count from dispatch metadata, or ``-1``.

    ``-1`` means "not usable here, read it from the device" -- the caller then
    keeps the original ``lod[-1]`` read.  Nothing here touches a device tensor.
    """
    probe = _EP_LOCAL_ROWS_PROBE
    if not probe["fast"]:
        return -1
    if not isinstance(per_expert_recv, list) or not per_expert_recv:
        return -1
    if num_local and len(per_expert_recv) != num_local:
        probe["fast"] = False
        logger.warning(
            "ep_moe: num_recv_tokens_per_expert has %d entries but this rank owns "
            "%d routed experts; keeping the lod[-1] read",
            len(per_expert_recv),
            num_local,
        )
        return -1
    total = 0
    for count in per_expert_recv:
        try:
            count = int(count)
        except (TypeError, ValueError):
            probe["fast"] = False
            logger.warning(
                "ep_moe: non-integer recv count %r; keeping the lod[-1] read", count
            )
            return -1
        if count < 0:
            probe["fast"] = False
            logger.warning(
                "ep_moe: negative recv count %d; keeping the lod[-1] read", count
            )
            return -1
        total += count
    if total > rows_full:
        probe["fast"] = False
        logger.warning(
            "ep_moe: metadata sums to %d slots but only %d exist; keeping the "
            "lod[-1] read",
            total,
            rows_full,
        )
        return -1
    return total


def _ep_local_rows_check(local_rows, lod):
    """Assert the metadata count against ``lod[-1]`` on sampled calls.

    Costs one ``.item()`` on the sampled calls only (first
    ``_EP_LOCAL_ROWS_CHECK_FIRST`` calls, then one in
    ``_EP_LOCAL_ROWS_CHECK_EVERY``); its whole purpose is to prove that the
    cheap source reproduces the value the kernel computes, and to switch back
    to the kernel's number if it ever does not.
    """
    probe = _EP_LOCAL_ROWS_PROBE
    probe["calls"] += 1
    calls = probe["calls"]
    if calls > _EP_LOCAL_ROWS_CHECK_FIRST and calls % _EP_LOCAL_ROWS_CHECK_EVERY != 0:
        return local_rows
    lod_rows = int(lod[-1].item())
    if lod_rows == local_rows:
        probe["validated"] = True
        logger.warning(
            "ep_moe: local_rows=%d matches lod[-1] (metadata check, call %d)",
            local_rows,
            calls,
        )
        return local_rows
    probe["fast"] = False
    logger.warning(
        "ep_moe: local_rows metadata %d != lod[-1] %d; using lod[-1] from now on",
        local_rows,
        lod_rows,
    )
    return lod_rows


class DeepEPMoE(FusedMoE):
    """
    MoE Expert Parallel Impl based on DeepEP (https://github.com/deepseek-ai/DeepEP/tree/main)
    Mooncake EP shares the same class, as they expose the same interface.
    """

    _has_printed = False

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        layer_id: int,
        num_fused_shared_experts: int = 0,
        params_dtype: Optional[torch.dtype] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        activation: str = "silu",
        routed_scaling_factor: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            layer_id=layer_id,
            num_fused_shared_experts=num_fused_shared_experts,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
            activation=activation,
            routed_scaling_factor=routed_scaling_factor,
            **kwargs,
        )
        self.should_fuse_routed_scaling_factor_in_topk = True
        if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM and isinstance(
            quant_config, Fp8Config
        ):
            self.deprecate_flag = True
        else:
            self.deprecate_flag = False

        if self.deprecate_flag:
            return

        if isinstance(quant_config, Fp8Config):
            self.use_block_quant = getattr(self.quant_method, "block_quant", False)
            self.use_fp8_w8a8 = True
            self.fp8_dtype = torch.float8_e4m3fn
            self.use_w4afp8 = False
        elif isinstance(quant_config, W4AFp8Config):
            self.use_w4afp8 = True
            self.use_fp8_w8a8 = False
            self.use_block_quant = False
        elif isinstance(quant_config, W8A8Int8Config):
            self.use_fp8_w8a8 = True
            self.use_block_quant = getattr(self.quant_method, "block_quant", False)
            self.block_shape = (
                self.quant_method.quant_config.weight_block_size
                if self.use_block_quant
                else None
            )
            self.activation_scheme = None
            self.fp8_dtype = torch.int8
        else:
            self.use_w4afp8 = False
            self.use_fp8_w8a8 = False
            self.use_block_quant = False
            self.use_w4afp8 = False

        self.deepep_mode = get_deepep_mode()
        self.act_fn = SiluAndMul()
        # DSV4 routed-expert SwiGLU swiglu_limit clamp (see _DSV4ClampedSiluAndMul).
        _swiglu_limit = getattr(self.moe_runner_config, "swiglu_limit", None)
        if _swiglu_limit is not None:
            self.act_fn = _DSV4ClampedSiluAndMul(_swiglu_limit)
 
    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        """forward"""
        if is_in_piecewise_cuda_graph():
            assert TopKOutputChecker.format_is_standard(
                topk_output
            ), "Only standard topk output is supported for piecewise cuda graph"
            return torch.ops.sglang.moe_forward_piecewise_cuda_graph_impl(
                hidden_states,
                topk_output.topk_weights,
                topk_output.topk_ids,
                topk_output.router_logits,
                self.layer_id,
            )
        else:
            return self.forward_impl(hidden_states, topk_output)

    def forward_impl(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        """forward_impl"""

        if self.deprecate_flag:
            return super().forward_impl(
                hidden_states,
                topk_output,
            )

        # Optional opt-in cocopod MegaMoE fast path (W4A8 GLM-5.3 / W8A8 GLM-5.3-Flash).
        # Default OFF; returns None when disabled or unsupported.
        from sglang_kunlun.hooks.layers.moe.megamoe_cocopod import (
            try_cocopod_megamoe_forward,
        )

        megamoe_out = try_cocopod_megamoe_forward(self, hidden_states, topk_output)
        if megamoe_out is not None:
            hidden_states = megamoe_out
        else:
            # TODO: can we call super().forward here?
            dispatch_output = self.dispatcher.dispatch(
                hidden_states=hidden_states, topk_output=topk_output
            )
            combine_input = self.run_moe_core(dispatch_output)
            hidden_states = self.dispatcher.combine(
                combine_input=combine_input,
            )
        # Clamp before casting to fp16 to prevent sink-token overflow.
        hidden_states = hidden_states.clamp(min=-10, max=10).to(torch.float16)

        return hidden_states

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        """dispatch"""
        return self.dispatcher.dispatch(
            hidden_states=hidden_states,
            topk_output=topk_output,
        )

    def forward_deepgemm_contiguous(
        self,
        dispatch_output: "DeepEPNormalOutput",
    ):
        """
        forward_deepgemm_contiguous
        """
        import kunlun_ops
        hidden_states, hidden_states_scale, topk_idx, topk_weights, num_recv_tokens_per_expert = (
            dispatch_output
        )
        hidden_states_fp8 = (hidden_states, hidden_states_scale)
        forward_int8: bool = self.w2_weight.dtype == torch.int8

        def wrapper_m_grouped_gemm_nt_contiguous_v3(
            lhs: torch.Tensor,
            rhs: torch.Tensor,
            out: torch.Tensor,
            m_indices: torch.Tensor,
            lod_force_sdnn: bool = False,
        ):
            assert lhs.dtype == rhs.dtype
            assert lhs.dtype in [torch.bfloat16, torch.float16]
            if lhs.dtype == torch.bfloat16:
                return m_grouped_gemm_bf16_bf16_bf16_nt_contiguous_v3(
                    lhs, rhs, out, m_indices, lod_force_sdnn
                )
            else:
                return m_grouped_gemm_fp16_fp16_bf16_nt_contiguous_v3(
                    lhs, rhs, out, m_indices, lod_force_sdnn
                )

        recv_x_int8, recv_x_scale = hidden_states_fp8
        device = recv_x_int8.device
        num_tokens, hidden_size = recv_x_int8.shape
        ffn_hidden_size = self.w13_weight.shape[1] // 2
        if num_tokens == 0:
            return torch.empty_like(recv_x_int8, dtype=torch.bfloat16)
        if num_recv_tokens_per_expert is None:
            return hidden_states_fp8.bfloat16()
        assert isinstance(num_recv_tokens_per_expert, list)
        num_all_tokens = sum(num_recv_tokens_per_expert)
        assert num_all_tokens >= num_tokens, f"{num_all_tokens} >= {num_tokens}"
        topk = topk_idx.shape[1]

        weight_dtype = self.w13_weight.dtype
        num_recv_tokens_per_expert_cpu_tensor = torch.tensor(
            num_recv_tokens_per_expert,
            dtype=torch.int32,
            device="cpu",
        )
        num_recv_tokens_per_expert_list_start_cpu = torch.zeros(
            len(num_recv_tokens_per_expert) + 1, dtype=torch.int32
        )
        num_recv_tokens_per_expert_list_start_cpu[1:] = torch.cumsum(
            num_recv_tokens_per_expert_cpu_tensor,
            dim=0,
            dtype=torch.int32,
        )

        if forward_int8:
            moe_buffer = W8A8NormalMoeBuffer(
                num_tokens,
                num_all_tokens,
                hidden_size,
                ffn_hidden_size,
                recv_x_int8.device,
            )
        else:
            moe_buffer = Bfp16orFp16NormalMoeBuffer(
                num_tokens,
                num_all_tokens,
                hidden_size,
                ffn_hidden_size,
                recv_x_int8.device,
                is_bfp16=self.w13_weight.dtype == torch.bfloat16
                or self.moe_castte_mode,
            )

        if get_bool_env_var("XSGL_NATIVE_DEEPEP_NORMAL"):
            recv_x_all_int8 = torch.zeros(
                num_all_tokens, hidden_size, device=device, dtype=weight_dtype
            )
            input_scale = torch.zeros(
                num_all_tokens, 1, device=device, dtype=torch.float32
            )
            m_indices = num_recv_tokens_per_expert.to(torch.int32)
            token_counts = torch.zeros(num_tokens, dtype=torch.int32, device=device)
            token_to_m = torch.zeros(num_tokens, topk, dtype=torch.int32, device=device)
            token_weights = torch.zeros(
                num_all_tokens, dtype=torch.bfloat16, device=device
            )
            num_recv_tokens_per_expert_list_start = (
                num_recv_tokens_per_expert_list_start_cpu.to(device)
            )
            for token_idx in range(num_tokens):
                for j in range(topk):
                    if topk_idx[token_idx, j] != -1:
                        expert = topk_idx[token_idx, j].item()
                        m_idx = num_recv_tokens_per_expert_list_start[expert]
                        recv_x_all_int8[m_idx, :] = recv_x_int8[token_idx, :]
                        input_scale[m_idx, :] = recv_x_scale[token_idx, :]
                        token_to_m[token_idx, token_counts[token_idx]] = m_idx
                        token_counts[token_idx] += 1
                        token_weights[m_idx] = topk_weights[token_idx][j]
                        num_recv_tokens_per_expert_list_start[expert] += 1
        else:
            recv_x_all_int8 = moe_buffer.recv_x_all_int8
            # ``dispatch_convert`` only fills the rows that actually received a
            # token; ``num_all_tokens`` is padded up to the expert alignment, so
            # the tail rows stay untouched. Zero-initialise (like the
            # XSGL_NATIVE_DEEPEP_NORMAL branch above) — with torch.empty those
            # rows carry uninitialised bytes, which read back as NaN scales /
            # weights / group ids on the first forward after start-up and poison
            # the grouped GEMM output for the real tokens as well.
            input_scale = torch.zeros(
                num_all_tokens, 1, device=device, dtype=torch.float32
            )
            m_indices = torch.zeros(num_all_tokens, dtype=torch.int32, device=device)
            token_counts = torch.zeros(num_tokens, dtype=torch.int32, device=device)
            token_to_m = torch.zeros(num_tokens, topk, dtype=torch.int32, device=device)
            token_weights = torch.zeros(
                num_all_tokens, dtype=torch.bfloat16, device=device
            )
            torch.ops.custom_ops.dispatch_convert(
                recv_x_int8,
                recv_x_scale,
                topk_idx,
                topk_weights,
                num_recv_tokens_per_expert_list_start_cpu.to(
                    recv_x_int8.device, non_blocking=True
                ),
                num_tokens,
                num_all_tokens,
                hidden_size,
                self.num_local_experts,
                recv_x_all=recv_x_all_int8,
                recv_x_all_scale=input_scale,
                m_indices=m_indices,
                token_counts=token_counts,
                token_to_m=token_to_m,
                token_weights=token_weights,
            )
            m_indices = num_recv_tokens_per_expert_cpu_tensor.to(
                recv_x_int8.device, non_blocking=True
            )

        # GroupGemm-0

        gateup_output = moe_buffer.gateup_output
        if forward_int8:
            m_grouped_gemm_I8_I8_bf16_nt_contiguous_v3(
                (recv_x_all_int8, input_scale),
                (self.w13_weight, self.w13_weight_scale),
                gateup_output.view(num_all_tokens, self.w13_weight.shape[1]),
                m_indices,
            )
        else:
            recv_x_all = moe_buffer.recv_x_all
            dequant2d_per_token(
                recv_x_all_int8, input_scale, recv_x_all, is_absmax=True
            )

            if recv_x_all.dtype != self.w13_weight.dtype:
                recv_x_all = recv_x_all.to(self.w13_weight.dtype)
            # dequant2d(recv_x_all_int8, input_scale, recv_x_all)
            wrapper_m_grouped_gemm_nt_contiguous_v3(
                recv_x_all,
                self.w13_weight,
                gateup_output.view(num_all_tokens, self.w13_weight.shape[1]),
                m_indices,
            )

        # Act
        down_input = self.act_fn(gateup_output)
        d = down_input.shape[1]

        down_output = moe_buffer.down_output
        if forward_int8:
            # GroupGemm-1
            down_input_int8 = moe_buffer.down_input_int8
            kunlun_ops.quant2d(
                down_input,
                down_input_int8,
                input_scale,
            )
            m_grouped_gemm_I8_I8_bf16_nt_contiguous_v3(
                (down_input_int8, input_scale),
                (self.w2_weight, self.w2_weight_scale),
                down_output.view(num_all_tokens, self.w2_weight.shape[1]),
                m_indices,
            )
        else:
            if down_input.dtype != self.w2_weight.dtype:
                down_input = down_input.to(self.w2_weight.dtype)
            wrapper_m_grouped_gemm_nt_contiguous_v3(
                down_input,
                self.w2_weight,
                down_output.view(num_all_tokens, self.w2_weight.shape[1]),
                m_indices,
            )

        x_to_combine = torch.zeros(
            (num_tokens, hidden_size), dtype=torch.bfloat16, device=device
        )

        if get_bool_env_var("XSGL_NATIVE_DEEPEP_NORMAL"):
            for token_idx in range(num_tokens):
                for j in range(token_counts[token_idx]):
                    m_idx = token_to_m[token_idx, j]
                    x_to_combine[token_idx] += down_output[m_idx] * token_weights[m_idx]
        else:
            token_to_m = token_to_m.to(torch.int64)
            torch.ops.custom_ops.combine_convert(
                down_output,
                token_counts,
                token_to_m,
                token_weights,
                num_tokens,
                num_all_tokens,
                hidden_size,
                algo=0,
                y=x_to_combine,
            )

        # DSV4_ROUTED_NORM_CAP: fp16 overflow guard for attention-sink (BOS) tokens.
        # The reference (same deepep+int8+fp16 config) keeps the BOS routed output
        # bounded; our int8 routed path is ~2%/layer larger and compounds on the BOS
        # attention-sink token until the fp16 residual overflows (>65504) -> Inf/NaN ->
        # greedy repeats token 0. Direction-preserving per-token rescale, applied only to
        # tokens whose L2 norm exceeds the cap; normal tokens are untouched. No-op when
        # the env var is unset/0. Keeps the int8 path (no dtype change).
        _norm_cap = float(os.environ.get("DSV4_ROUTED_NORM_CAP", "0"))
        if _norm_cap > 0.0 and x_to_combine.numel() > 0:
            _xf = x_to_combine.float()
            _norm = _xf.norm(dim=-1, keepdim=True)
            _scale = torch.clamp(_norm_cap / torch.clamp(_norm, min=1e-6), max=1.0)
            x_to_combine = (_xf * _scale).to(x_to_combine.dtype)
        return x_to_combine

    def forward_deepgemm_masked_bfp16(
        self,
        hidden_states_fp8: Tuple[torch.Tensor, torch.Tensor],
        masked_m: torch.Tensor,
        expected_m: int,
    ):
        """
        forward_deepgemm_masked_bfp16
        """
        assert self.quant_method is not None
        assert self.moe_runner_config.activation == "silu"

        def wrapper_m_grouped_gemm_nt_masked_v3(
            lhs: torch.Tensor,
            rhs: torch.Tensor,
            out: torch.Tensor,
            mask_m: torch.Tensor,
            expected_m: int,
            lod_force_sdnn: bool = False,
        ):
            assert lhs.dtype == rhs.dtype
            if lhs.dtype == torch.bfloat16:
                return m_grouped_gemm_bf16_bf16_bf16_nt_masked_v3(
                    lhs, rhs, out, mask_m, expected_m, lod_force_sdnn
                )
            else:
                return m_grouped_gemm_fp16_fp16_bf16_nt_masked_v3(
                    lhs, rhs, out, mask_m, expected_m, lod_force_sdnn
                )

        # GroupGemm-0
        if isinstance(hidden_states_fp8, tuple):
            hidden_states_fp16 = torch.empty_like(
                hidden_states_fp8[0], dtype=self.w13_weight.dtype
            )
            if (hidden_states_fp8[0].dtype == torch.bfloat16
                or hidden_states_fp8[0].dtype == torch.float16):
                hidden_states_fp16 = hidden_states_fp8[0]
            else:
                hidden_states_fp16 = torch.empty_like(
                    hidden_states_fp8[0], dtype=self.w13_weight.dtype
                )
                per_token_dequant2d_with_mask(
                    hidden_states_fp8[0],
                    hidden_states_fp8[1],
                    masked_m,
                    hidden_states_fp16,
                    is_absmax=True,
                )
            # dequant2d(hidden_states_fp8[0], hidden_states_fp8[1], hidden_states_fp16)
        else:
            assert (
                hidden_states_fp8.dtype == torch.bfloat16
                or hidden_states_fp8.dtype == torch.float16
            )
            hidden_states_fp16 = hidden_states_fp8

        num_groups, m, k = hidden_states_fp16.size()
        n = self.w13_weight.size(1)
        expected_m = min(expected_m, m)

        gateup_output = torch.empty(
            (num_groups, m, n), device=hidden_states_fp8[0].device, dtype=torch.bfloat16
        )
        # GroupGemm-0
        if hidden_states_fp16.dtype != self.w13_weight.dtype:
            hidden_states_fp16 = hidden_states_fp16.to(self.w13_weight.dtype)

        wrapper_m_grouped_gemm_nt_masked_v3(
            hidden_states_fp16, self.w13_weight, gateup_output, masked_m, expected_m
        )
        dispose_tensor(hidden_states_fp8[0])
        dispose_tensor(hidden_states_fp16)

        # Act
        down_input = torch.empty(
            (
                num_groups,
                m,
                n // 2,
            ),
            device=gateup_output.device,
            dtype=torch.bfloat16,
        )
        silu_and_mul_mask_fwd(
            gateup_output.view(-1, gateup_output.shape[2]),
            down_input.view(-1, gateup_output.shape[2] // 2),
            masked_m,
        )
        del gateup_output
        # GroupGemm-1
        n = self.w2_weight.size(1)
        down_output = torch.empty(
            (num_groups, m, n), device=down_input.device, dtype=torch.bfloat16
        )
        if down_input.dtype != self.w2_weight.dtype:
            down_input = down_input.to(self.w2_weight.dtype)
        wrapper_m_grouped_gemm_nt_masked_v3(
            down_input, self.w2_weight, down_output, masked_m, expected_m
        )

        return down_output

    def forward_deepgemm_masked(
        self,
        dispatch_output: "DeepEPLLOutput",
    ):
        """
        forward_deepgemm_masked
        """
        import kunlun_ops
        hidden_states, hidden_states_scale,  _, _, masked_m, expected_m = dispatch_output
        assert self.quant_method is not None
        assert self.moe_runner_config.activation == "silu"
        hidden_states_fp8 = (hidden_states, hidden_states_scale)
        if self.w13_weight.dtype != torch.int8:
            return self.forward_deepgemm_masked_bfp16(
                hidden_states_fp8, masked_m, expected_m
            )
        # GroupGemm-0
        num_groups, m, k = hidden_states_fp8[0].size()
        n = self.w13_weight.size(1)
        expected_m = min(expected_m, m)
        gateup_output = torch.empty(
            (num_groups, m, n), device=hidden_states_fp8[0].device, dtype=torch.bfloat16
        )
        w13_scale = (
            self.w13_weight_scale_inv
            if self.use_block_quant
            else self.w13_weight_scale
        )
        kunlun_ops.m_grouped_gemm_I8_I8_bf16_nt_masked(
            hidden_states_fp8,
            (self.w13_weight, w13_scale),
            gateup_output,
            masked_m,
            expected_m,
        )
        dispose_tensor(hidden_states_fp8[0])

        # Act
        down_input = torch.empty(
            (
                gateup_output.shape[0],
                gateup_output.shape[1],
                gateup_output.shape[2] // 2,
            ),
            device=gateup_output.device,
            dtype=self.fp8_dtype,
        )
        scale_block_size = 128
        scale_block_size = gateup_output.shape[2] // 2  # per_col quant

        down_input_scale = torch.empty(
            (
                gateup_output.shape[0],
                gateup_output.shape[1],
                gateup_output.shape[2] // 2 // scale_block_size,
            ),
            device=gateup_output.device,
            dtype=torch.float32,
        )
        kunlun_ops.silu_and_per_token_group_quant_I8(gateup_output,
                                          down_input,
                                          down_input_scale,
                                          masked_m)
        del gateup_output

        # GroupGemm-1
        n = self.w2_weight.size(1)
        down_input_fp8 = (
            down_input, down_input_scale
        )
        down_output = torch.empty(
            (num_groups, m, n), device=down_input.device, dtype=torch.bfloat16
        )
        w2_scale = (
            self.w2_weight_scale_inv
            if self.use_block_quant
            else self.w2_weight_scale
        )
        m_grouped_gemm_I8_I8_bf16_nt_masked(
            down_input_fp8,
            (self.w2_weight, w2_scale),
            down_output,
            masked_m,
            expected_m,
        )

        return down_output

    def _is_kunlun_glm53_w4a8(self) -> bool:
        """GLM-5.3 packed-int4 experts (glm53_quant converted them to w*_weight_packed).

        The DeepEP LL branch used to fall through to forward_deepgemm_masked, which
        reads ``w13_weight`` -- an attribute this checkpoint's W4A8 MoE never has
        (it keeps ``w13_weight_packed`` + per-channel ``w13_weight_scale``).  Detect
        the converted layers so LL routes to the packed-int4 compute below.
        """
        return (
            getattr(self, "is_kunlun_int4_converted", False)
            and not self.use_fp8_w8a8
            and not self.use_w4afp8
            and hasattr(self, "w13_weight_packed")
            and hasattr(self, "w2_weight_packed")
        )

    def forward_kunlun_packed_masked(
        self,
        dispatch_output: "DeepEPLLDispatchOutput",
    ):
        """GLM-5.3 W4A8 packed-int4 compute for the DeepEP low-latency layout.

        LL dispatch hands back tokens already grouped per LOCAL expert in the
        ``[num_local_experts, m_max, hidden]`` layout plus ``masked_m`` (rows per
        expert).  The packed-int4 GEMM (``kunlun_ops.moe_fc`` with
        ``use_pack_int4``) works on a *compacted* row order with a lod, so:

          1. build ``lod`` from ``masked_m`` and a stable permutation that moves the
             valid rows to the front (expert-major) -- all device ops, fixed shapes;
          2. gather to the compact order, run quant2d -> moe_fc(w13) -> SwiGLU ->
             quant2d -> moe_fc(w2), exactly like the native GLM-5.3 apply;
          3. scatter the compact result back into the padded expert layout the
             low-latency combine expects (garbage rows land in a spare row).

        No host synchronisation is used, so the path stays CUDA-graph capturable.
        """
        import kunlun_ops

        (
            hidden_states,
            hidden_states_scale,
            _topk_ids,
            _topk_weights,
            masked_m,
            _expected_m,
        ) = dispatch_output

        assert self.moe_runner_config.activation == "silu"
        device = hidden_states.device if not isinstance(hidden_states, tuple) else hidden_states[0].device
        w13 = self.w13_weight_packed
        w2 = self.w2_weight_packed
        num_local = w13.shape[0]
        gateup_n = w13.shape[1]
        inter_dim = gateup_n // 2

        # bf16 dispatch is what the packed-int4 path needs; dequantise an fp8
        # dispatch (block-128 scales) rather than failing.
        if isinstance(hidden_states, tuple):
            hidden_states, hidden_states_scale = hidden_states
        if hidden_states.dtype != torch.bfloat16:
            bf16_states = torch.empty(
                hidden_states.shape, dtype=torch.bfloat16, device=device
            )
            if hidden_states_scale is not None:
                per_token_dequant2d_with_mask(
                    hidden_states,
                    hidden_states_scale,
                    masked_m,
                    bf16_states,
                    is_absmax=True,
                )
            else:
                bf16_states.copy_(hidden_states.to(torch.bfloat16))
            hidden_states = bf16_states

        m_max, hidden_size = hidden_states.shape[1], hidden_states.shape[2]
        rows = num_local * m_max
        # 算子接入 r2(20261119, wheel 4e83327):整段前处理 23→1 launch
        # (fused_packed_masked_prepare)。只保证 [0, lod[-1]) 行定义;x 须连续;
        # perm 返回 int32。无法使用(异常/形状不符)回退原 torch/kunlun 链(下)。
        try:
            if hidden_states.is_contiguous():
                (x_q, x_scale, lod, slot_expert, perm, sorted_idx) = \
                    torch.ops.xspeedgate_ops.fused_packed_masked_prepare(
                        hidden_states, masked_m)
                valid_rows = lod[-1]
            else:
                raise ValueError("hidden_states not contiguous")
        except Exception:
            counts = masked_m.to(torch.int32).reshape(num_local)
            lod = torch.cat(
                [
                    torch.zeros(1, dtype=torch.int32, device=device),
                    counts.cumsum(0, dtype=torch.int32),
                ]
            )
            valid_rows = lod[-1]

            # Stable permutation: valid rows first (expert-major, row order kept),
            # every invalid row pushed behind them.  Fixed length == rows.
            row_ids = torch.arange(rows, dtype=torch.int32, device=device)
            cols = torch.arange(m_max, dtype=torch.int32, device=device).unsqueeze(0)
            valid = cols < counts.unsqueeze(1)  # [num_local, m_max]
            keys = torch.where(
                valid.reshape(-1), row_ids, row_ids + rows
            )
            perm = torch.argsort(keys, stable=True)

            # Quantise first, then compact.  A gather straight out of the DeepEP
            # symmetric-heap tensor faults (index_select over that buffer raises an
            # XPU kernel exception, error 714), while the quant kernel reads it fine;
            # gathering the int8 rows afterwards also halves the moved bytes.
            x_q_padded = torch.empty(rows, hidden_size, dtype=torch.int8, device=device)
            x_scale_padded = torch.empty(rows, dtype=torch.float32, device=device)
            kunlun_ops.quant2d(
                hidden_states.reshape(rows, hidden_size),
                x_q_padded,
                x_scale_padded,
                force_sdnn=False,
            )
            x_q = x_q_padded.index_select(0, perm)
            x_scale = x_scale_padded.index_select(0, perm)

            # Per-sorted-slot expert id.  Derived from the permutation itself rather
            # than torch.repeat_interleave(counts, output_size=rows): on XPU that op
            # faults with an illegal memory access whenever a rank's counts sum to
            # zero, which is the ordinary idle-rank case in decode.
            slot_expert = (perm // m_max).to(torch.int32).view(rows, 1)
            sorted_idx = torch.arange(rows, dtype=torch.int32, device=device)

        gateup = torch.empty(rows, gateup_n, dtype=torch.bfloat16, device=device)
        # moe_fc_v3 (not moe_fc): only the v3 grouped-GEMM block accepts
        # use_pack_int4, and in sorted mode it reads x rows sequentially for
        # positions [0, lod[-1]) and ignores sorted_tokens_idx -- so `perm`
        # above must already have moved the valid rows to the front.
        kunlun_ops.moe_fc_v3(
            x=x_q,
            weight=w13,
            sorted_tokens_num_lod=lod,
            sorted_tokens_idx=sorted_idx,
            moe_topk=1,
            y=gateup,
            act=None,
            x_perchannel_max=x_scale.unsqueeze(1),
            w_perchannel_max=self.w13_weight_scale,
            topk_ids=slot_expert,
            scale_n=0,
            scale_k=0,
            use_pack_int4=True,
            sort_mode=True,
            recommended_expert_tokens=1,
        )

        # ``moe_fc_v3`` writes valid rows compacted at the front of ``gateup``.
        # ``kunlun_ops.swiglu`` has no row mask, so feeding it the whole
        # ``num_local * m_max`` buffer sweeps the pad (~293us/call).  The valid
        # count is at most the DeepEP dispatch cap, a Python int fixed at
        # startup, so slicing to it neither syncs nor breaks CUDA graph.
        # ``silu_and_mul_mask_fwd`` (``swiglu_unt2``) returns ret=2 under graph
        # capture, so it is not used here.
        from sglang.srt.environ import envs

        swiglu_rows = min(
            rows,
            num_local
            * int(envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()),
        )
        act_out = torch.empty(swiglu_rows, inter_dim, dtype=torch.bfloat16, device=device)
        try:
            kunlun_ops.swiglu(x=gateup[:swiglu_rows], y=act_out)
        except Exception as exc:  # noqa: BLE001 - same fallback as the native apply
            logger.warning(
                "sglang-kunlun deepep ll: kunlun_ops.swiglu failed (%s); "
                "using the torch SwiGLU",
                exc,
            )
            gate = gateup[:swiglu_rows]
            act_out.copy_(
                (
                    torch.nn.functional.silu(gate[:, :inter_dim].to(torch.float32))
                    * gate[:, inter_dim:].to(torch.float32)
                ).to(torch.bfloat16)
            )
        del gateup

        hidden_q = torch.empty(swiglu_rows, inter_dim, dtype=torch.int8, device=device)
        hidden_scale_head = torch.empty(swiglu_rows, dtype=torch.float32, device=device)
        kunlun_ops.quant2d(act_out, hidden_q, hidden_scale_head, force_sdnn=False)
        del act_out
        # ``moe_fc_v3`` still indexes the full compact buffer; only the head was
        # activated and quantized.  The tail stays zero and is past ``lod[-1]``.
        hidden_q_full = torch.zeros(rows, inter_dim, dtype=torch.int8, device=device)
        hidden_scale = torch.zeros(rows, dtype=torch.float32, device=device)
        hidden_q_full[:swiglu_rows].copy_(hidden_q)
        hidden_scale[:swiglu_rows].copy_(hidden_scale_head)
        del hidden_q, hidden_scale_head

        down = torch.empty(rows, hidden_size, dtype=torch.bfloat16, device=device)
        kunlun_ops.moe_fc_v3(
            x=hidden_q_full,
            weight=w2,
            sorted_tokens_num_lod=lod,
            sorted_tokens_idx=sorted_idx,
            moe_topk=1,
            y=down,
            act=None,
            x_perchannel_max=hidden_scale.unsqueeze(1),
            w_perchannel_max=self.w2_weight_scale,
            topk_ids=slot_expert,
            scale_n=0,
            scale_k=0,
            use_pack_int4=True,
            sort_mode=True,
            recommended_expert_tokens=1,
        )

        # Back to the padded expert layout the LL combine consumes.  One spare
        # row absorbs the invalid tail so the scatter keeps a static shape.
        try:
            # 稳定排序保证 perm[:valid_rows] 是有效行目标、perm[valid_rows:] 全 >= rows
            # （无效行 keys = row_ids + rows 落到 spare 行），与算子契约
            # "仅 i < valid_rows 散写、其余行恒零" 等价。
            padded = torch.ops.xspeedgate_ops.deepep_ll_scatter_padded(
                down.contiguous(), perm.to(torch.int32).contiguous(),
                valid_rows.to(torch.int32).reshape(()))
            return padded[:rows].view(num_local, m_max, hidden_size)
        except Exception:
            pass
        dest = torch.where(row_ids < valid_rows, perm, torch.full_like(perm, rows))
        padded = torch.zeros(rows + 1, hidden_size, dtype=torch.bfloat16, device=device)
        padded.index_copy_(0, dest, down)
        return padded[:rows].view(num_local, m_max, hidden_size)

    def _is_kunlun_k3_marlin(self) -> bool:
        """K3 W4A16 packed-int4 path: weights live on w13/w2_weight_packed."""
        return (
            not self.use_w4afp8
            and not self.use_fp8_w8a8
            and hasattr(self, "w13_weight_packed")
        )

    def forward_k3_marlin_ep(self, dispatch_output):
        """K3 W4A16 (packed int4) compute for DeepEP normal dispatch output.

        Mirrors wna16_moe_apply_weights_kunlun (quant2d -> moe_fc(w13) -> SiTU
        -> quant2d -> moe_fc(w2)), but consumes DeepEP recv tensors: each recv
        row is a token whose topk experts may be partly owned by this rank.
        Only local experts are computed; per-(token, expert) rows are weighted
        locally and summed per recv token, then the DeepEP combine sums the
        partial results across ranks. routed_scaling_factor is already fused
        into topk_weights (should_fuse_routed_scaling_factor_in_topk=True on
        DeepEPMoE), so it must NOT be re-applied here.
        """
        import kunlun_ops
        from sglang_kunlun.kernels.kernel_ops import situ_and_mul

        (
            recv_x_int8,
            recv_x_scale,
            topk_idx,
            topk_w,
            num_recv_tokens_per_expert,
        ) = dispatch_output
        device = recv_x_int8.device
        num_tokens, hidden_size = recv_x_int8.shape
        if num_tokens == 0:
            return torch.zeros((0, hidden_size), dtype=torch.bfloat16, device=device)

        # Local (recv row, expert) slots -- resolved from the dispatch metadata
        # handed back by the DeepEP normal dispatcher, so no stream sync sits
        # between moe_ep_pre_sorted and the first quant2d.  ``-1`` means the
        # metadata was unusable and the original ``lod[-1]`` read is kept.
        num_local = self._num_local_routed
        rows_full = num_tokens * topk_idx.shape[1]
        local_rows = -1
        if get_bool_env_var(_EP_LOCAL_ROWS_ENV, "1"):
            local_rows = _ep_local_rows_fast(
                num_recv_tokens_per_expert, num_local, rows_full
            )
        if local_rows == 0 and _EP_LOCAL_ROWS_PROBE["validated"]:
            # Nothing routed to this rank: skip dequant + pre-sort entirely.
            # Only taken once the metadata path has been checked against
            # lod[-1] at least once; before that it falls through and the
            # regular zero-row exit below decides.
            return torch.zeros(
                (num_tokens, hidden_size), dtype=torch.bfloat16, device=device
            )

        # int8-dispatch -> bf16 activation (inverse of dispatch_a quant2d)
        recv_x = torch.empty(
            (num_tokens, hidden_size), dtype=torch.bfloat16, device=device
        )
        kunlun_ops.dequant2d_per_token(
            recv_x_int8, recv_x_scale, recv_x, is_absmax=True
        )

        # DeepEP normal dispatch returns topk_idx already remapped to LOCAL
        # expert ids on this rank, with -1 for experts owned elsewhere
        # (probe-verified: max < num_local on every rank; upstream
        # forward_deepgemm_contiguous indexes the 112-entry local start
        # array with these ids directly).
        if topk_idx.dtype != torch.int32:
            topk_idx = topk_idx.to(torch.int32)

        # ---- native EP pre-processing (UT-verified contracts) ----
        # moe_ep_pre_sorted treats the problem as [expert_num=num_local,
        # ep_size=1, ep_rank=0]: DeepEP's LOCAL ids (-1 = remote) map 1:1 to
        # the reduced expert space, so no global remap is needed. block_num
        # must equal ctx->ncluster() on P800 (12); block_statistic requires
        # gen_block_statistic first (all-zero stat -> silently empty output).
        block_statistic = torch.empty(
            (12, num_local), dtype=torch.int32, device=device
        )
        kunlun_ops.gen_block_statistic(topk_idx, block_statistic)

        # One full-slot scratch shared by the two full-slot stages below: the
        # sorted input (consumed by the first quant2d) and the down-projection
        # output (produced much later). Their lifetimes do not overlap, so this
        # is one rows_full x hidden allocation instead of two.
        slot_buf = torch.empty(
            (rows_full, hidden_size), dtype=torch.bfloat16, device=device
        )
        moe_index = torch.zeros(
            (num_tokens, topk_idx.shape[1]), dtype=torch.int32, device=device
        )
        expert_m = torch.zeros(num_local, dtype=torch.int32, device=device)
        lod = torch.zeros(num_local + 1, dtype=torch.int32, device=device)
        kunlun_ops.moe_ep_pre_sorted(
            recv_x,
            topk_idx,
            block_statistic,
            1,          # ep_size (reduced problem)
            0,          # ep_rank
            slot_buf,
            moe_index,
            expert_m,
            lod,
        )
        del recv_x  # dead: only moe_ep_pre_sorted consumed it
        # Local rows only: UT4-verified that valid moe_index slots are packed
        # at [0, lod[-1]) in expert-sorted order; rows beyond that are remote
        # slots and MUST NOT enter moe_fc (lod covers [0, lod[-1]) only --
        # feeding full rows triggers the deferred error-700 seen in v2).
        if local_rows < 0:
            # Dispatch metadata was unusable: the original device read.
            local_rows = int(lod[-1].item())
        else:
            local_rows = _ep_local_rows_check(local_rows, lod)
        if local_rows == 0:
            return torch.zeros(
                (num_tokens, hidden_size), dtype=torch.bfloat16, device=device
            )
        x_sorted = slot_buf[:local_rows]

        # ---- up-projection: per-token int8 quant on the sorted rows ----
        gateup_n = self.w13_weight_packed.shape[1]
        x_q = torch.empty((local_rows, hidden_size), dtype=torch.int8, device=device)
        x_scale = torch.empty(local_rows, dtype=torch.float32, device=device)
        kunlun_ops.quant2d(x_sorted, x_q, x_scale, force_sdnn=False)

        # v3 uses this scalar only as a tiling hint.  Do not read lod[1] back
        # to host: a cold first expert can report zero even when the local
        # workload is non-empty.  Use the integer mean local expert load and
        # keep the hint positive for every non-empty invocation.
        expert_tokens = max(1, local_rows // num_local)
        sorted_topk_ids = torch.repeat_interleave(
            torch.arange(num_local, dtype=torch.int32, device=device),
            lod[1:] - lod[:-1],
            output_size=local_rows,
        ).view(local_rows, 1)
        y1 = torch.empty((local_rows, gateup_n), dtype=torch.bfloat16, device=device)
        kunlun_ops.moe_fc_v3(
            x=x_q,
            weight=self.w13_weight_packed,
            sorted_tokens_num_lod=lod,
            sorted_tokens_idx=torch.arange(local_rows, dtype=torch.int32, device=device),
            moe_topk=1,
            y=y1,
            act=None,
            x_perchannel_max=x_scale,
            w_perchannel_max=self.w13_weight_scale,
            topk_ids=sorted_topk_ids,
            scale_n=0,
            scale_k=0,
            use_pack_int4=True,
            sort_mode=True,
            recommended_expert_tokens=expert_tokens,
        )

        # SiTU activation (Kimi-K3)
        cfg = self.moe_runner_config
        beta = cfg.gemm1_alpha if cfg.gemm1_alpha is not None else 1.0
        linear_beta = (
            cfg.gemm1_clamp_limit if cfg.gemm1_clamp_limit is not None else beta
        )
        cache2 = situ_and_mul(y1.view(local_rows, gateup_n), None, beta, linear_beta)
        del y1, x_q, x_scale

        # ---- down-projection: rows already expert-sorted -> arange idx ----
        inter_dim = gateup_n // 2
        cache2_q = torch.empty((local_rows, inter_dim), dtype=torch.int8, device=device)
        cache2_scale = torch.empty(local_rows, dtype=torch.float32, device=device)
        kunlun_ops.quant2d(cache2, cache2_q, cache2_scale, force_sdnn=False)
        del cache2
        # v3 writes a 2D output for a 2D input. The GEMM writes into the head of
        # the shared full-slot scratch, so no local-sized buffer and no scatter
        # step are needed.
        #
        # `slot_buf` held the sorted input until the quant2d above and is dead
        # here; the down-projection output reuses that storage instead of a
        # second rows_full x hidden buffer. Valid moe_index entries refer only
        # to the GEMM output in [0, local_rows); the tail need not be cleared.
        y2_full = slot_buf
        y2_local = y2_full[:local_rows]
        kunlun_ops.moe_fc_v3(
            x=cache2_q,
            weight=self.w2_weight_packed,
            sorted_tokens_num_lod=lod,
            sorted_tokens_idx=torch.arange(local_rows, dtype=torch.int32, device=device),
            moe_topk=1,
            y=y2_local,
            act=None,
            x_perchannel_max=cache2_scale,
            w_perchannel_max=self.w2_weight_scale,
            topk_ids=sorted_topk_ids,
            scale_n=0,
            scale_k=0,
            use_pack_int4=True,
            sort_mode=True,
            recommended_expert_tokens=expert_tokens,
        )
        del cache2_q, cache2_scale

        # ---- native EP post-processing: weighted gather-back per token.
        # Cross-rank summation happens in the DeepEP combine.
        ones_scale = torch.ones_like(topk_w, dtype=torch.float32)
        out = torch.empty(
            (num_tokens, hidden_size), dtype=torch.bfloat16, device=device
        )
        # --- FIX(2026-09-30): normed_score must share x's dtype (bf16). ---
        # Passing fp32 (the framework's native topk_weights dtype) selects the
        # TN=float32 instantiation of xpuops3::infer_moe_ep_ffn_post_fusion,
        # whose shared-memory sizing is wrong:
        #   dequant_sm_size = (SM_SIZE - ncores*L*(sizeof(T)+sizeof(TID)))/sizeof(TD)
        # but the SM layout actually consumes sizeof(TID)+sizeof(TN) per slot.
        # With T=bf16(2) and TN=float32(4) the "whole dequant table fits on SM"
        # test over-estimates by 8192 entries (40960 vs the real 32768), so for
        # m*topk in (32768, 40960] the full-table GM2SM DMA overruns the SM
        # region -> dmesg "dma operation exceed memory size" in
        # infer_moe_ep_ffn_post_fusion -> error 299 -> scheduler crash.
        # With TN==T the formula coincides with the layout and the window
        # disappears (verified: m*topk=36864 bf16 -> OK, fp32 -> faults).
        # topk_weights are renormalized sigmoid routing weights (sum=1, ~1/16
        # each); bf16 matches the bf16 expert outputs and is what the UT uses.
        # dequant_scale stays fp32 (documented contract, and it is not optional).
        kunlun_ops.moe_ep_post(
            y2_full.view(num_tokens, topk_idx.shape[1], hidden_size),
            moe_index,
            topk_w.to(torch.bfloat16),
            ones_scale,
            out,
        )
        return out

    def run_moe_core(
        self,
        dispatch_output: DispatchOutput,
    ):
        """run_moe_core"""
        if self.deprecate_flag:
            return super().run_moe_core(
                dispatch_output,
            )

        from sglang.srt.layers.moe.token_dispatcher import DispatchOutputChecker

        if DispatchOutputChecker.format_is_deepep_normal(dispatch_output):
            if self._is_kunlun_k3_marlin():
                output = self.forward_k3_marlin_ep(dispatch_output)
            elif self.use_fp8_w8a8:
                output = self.forward_deepgemm_contiguous(dispatch_output)
            elif self.use_w4afp8:
                output = self.forward_cutlass_w4afp8(dispatch_output)
            else:
                output = self.forward_deepgemm_contiguous(dispatch_output)
        elif DispatchOutputChecker.format_is_deepep_ll(dispatch_output):
            if self._is_kunlun_glm53_w4a8():
                output = self.forward_kunlun_packed_masked(dispatch_output)
            elif self.use_fp8_w8a8:
                output = self.forward_deepgemm_masked(dispatch_output)
            elif (
                get_moe_runner_backend().is_flashinfer_cutedsl()
                and self.quant_config.get_name() == "modelopt_fp4"
            ):
                output = self.forward_flashinfer_cutedsl(dispatch_output)
            elif self.use_w4afp8:
                output = self.forward_cutlass_w4afp8_masked(dispatch_output)
            else:
                output = self.forward_deepgemm_masked(dispatch_output)

        combine_input_wrapper = (
            DeepEPNormalCombineInput
            if DispatchOutputChecker.format_is_deepep_normal(dispatch_output)
            else DeepEPLLCombineInput
        )
        return combine_input_wrapper(
            hidden_states=output,
            topk_ids=dispatch_output.topk_ids,
            topk_weights=dispatch_output.topk_weights,
        )

    def combine(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        overlap_args: Optional[Dict[str, Any]] = None,
    ):
        """combine"""
        return self.dispatcher.combine(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            overlap_args=overlap_args,
        )

    def forward_flashinfer_cutedsl(
        self,
        dispatch_output: DeepEPLLDispatchOutput,
    ):
        """forward_flashinfer_cutedsl"""
        hidden_states, hidden_states_scale, _, _, masked_m, _ = dispatch_output
        assert self.quant_method is not None
        assert self.moe_runner_config.activation == "silu"

        output = self.quant_method.apply_without_routing_weights(
            layer=self,
            x=(hidden_states, hidden_states_scale),
            masked_m=masked_m,
            moe_runner_config=self.moe_runner_config,
        )
        return output

    def forward_cutlass_w4afp8(
        self,
        dispatch_output: DeepEPNormalDispatchOutput,
    ):
        """forward_cutlass_w4afp8"""
        assert self.moe_runner_config.activation == "silu"
        assert isinstance(self.quant_method, W4AFp8MoEMethod)
        return self.quant_method.apply_deepep_normal(
            layer=self,
            dispatch_output=dispatch_output,
        )

    def forward_cutlass_w4afp8_masked(
        self,
        dispatch_output: DeepEPLLDispatchOutput,
    ):
        """forward_cutlass_w4afp8_masked"""
        assert self.moe_runner_config.activation == "silu"
        assert isinstance(self.quant_method, W4AFp8MoEMethod)
        assert (
            envs.SGLANG_DEEPEP_BF16_DISPATCH.get()
        ), "W4AFP8 does not support FP8 dispatch; please set SGLANG_DEEPEP_BF16_DISPATCH=1."
        return self.quant_method.apply_deepep_ll(
            layer=self,
            dispatch_output=dispatch_output,
        )

@plugin_hook(
    "sglang.srt.layers.moe.ep_moe.layer.get_moe_impl_class",
    type=HookType.REPLACE,
)
def get_moe_impl_class(quant_config: Optional[QuantizationConfig]):
    """Return the Kunlun MoE implementation class for the given quantization."""
    if get_moe_a2a_backend().is_deepep() or get_moe_a2a_backend().is_mooncake():
        return DeepEPMoE

    return FusedMoE
