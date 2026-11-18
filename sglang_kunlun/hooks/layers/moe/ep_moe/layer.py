"""Kunlun plugin hooks for ``sglang.srt.layers.moe.ep_moe.layer``."""
from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph as is_in_piecewise_cuda_graph,
)
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.dp_attention import (
    get_is_extend_in_batch,
    set_is_extend_in_batch,
)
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

from sglang.srt.layers.moe.topk import (
    StandardTopKOutput,
    TopKOutput,
    TopKOutputChecker,
    TopKOutputFormat,
)

from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.w4afp8 import W4AFp8Config, W4AFp8MoEMethod
from sglang_kunlun.compat import server_arg
from sglang.srt.utils import get_bool_env_var, dispose_tensor
from sglang.srt.layers.activation import SiluAndMul, SituAndMul

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        DeepEPLLDispatchOutput,
        DeepEPNormalDispatchOutput,
        DispatchOutput,
    )


from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config, W8A8Int8MoEMethod
from sglang_kunlun.hooks.layers.quantization.compressed_tensors.compressed_tensors import (
    KunlunCompressedTensorsConfig,
    KunlunCompressedTensorsWNA16MoE,
)
from kunlun_ops import (
    dequant2d_per_token,
    m_grouped_gemm_bf16_bf16_bf16_nt_contiguous_v3,
    m_grouped_gemm_bf16_bf16_bf16_nt_masked_v3,
    m_grouped_gemm_fp16_fp16_bf16_nt_contiguous_castte_v3,
    m_grouped_gemm_fp16_fp16_bf16_nt_contiguous_v3,
    m_grouped_gemm_fp16_fp16_bf16_nt_masked_castte_v3,
    m_grouped_gemm_fp16_fp16_bf16_nt_masked_v3,
    m_grouped_gemm_fp16_I4_bf16_nt_contiguous_v3,
    m_grouped_gemm_fp16_I4_bf16_nt_masked_v3,
    m_grouped_gemm_fp16_I4_fp16_nt_masked_v3,
    m_grouped_gemm_I8_I4_bf16_nt_contiguous_v3,
    m_grouped_gemm_I8_I4_bf16_nt_masked_v3,
    m_grouped_gemm_I8_I8_bf16_nt_contiguous_v3,
    m_grouped_gemm_I8_I8_bf16_nt_masked,
    m_grouped_gemm_I8_I8_bf16_nt_masked_v3,
    per_token_dequant2d_with_mask,
    silu_and_mul_mask_fwd,
    silu_and_per_token_group_quant_I8,
)

# Not every wheel ships the fp16 contiguous I4 variant; fall back to the bf16
# one when it is missing so `MOE_FP16` never turns into a NameError.
try:
    from kunlun_ops import (
        m_grouped_gemm_fp16_I4_fp16_nt_contiguous_v3 as _I4_FP16_CONTIGUOUS,
    )
except ImportError:  # pragma: no cover - depends on the wheel
    _I4_FP16_CONTIGUOUS = None
logger = logging.getLogger(__name__)

# P800 computes bf16 slower than fp16, and the decode MoE chain today is
# fp16 in -> bf16 GEMM out -> bf16 SwiGLU -> `.to(torch.float16)` -> bf16 GEMM
# out: the slower dtype plus one full conversion pass over [groups, m, inter]
# every step. The vendor ships an fp16-output twin of the masked GEMM
# (`m_grouped_gemm_fp16_I4_fp16_nt_masked_v3`), so the chain can stay fp16.
# Off by default until a cell says it pays.
_MOE_FP16_OUT = os.environ.get("SGLANG_KUNLUN_MOE_FP16_OUT", "0") not in (
    "0",
    "",
    "false",
    "False",
)


def _situ_mask_params(config):
    """``(beta, linear_beta)`` for a SiTU activation, else None."""
    if config.activation != "situ":
        return None
    beta = getattr(config, "gemm1_alpha", None)
    linear_beta = getattr(config, "gemm1_clamp_limit", None)
    return (
        1.0 if beta is None else float(beta),
        -1.0 if linear_beta is None else float(linear_beta),
    )


def _situ_kernel_supported(params) -> bool:
    """The masked SiTU kernels only implement the ERNIE 5.5 constants."""
    beta, linear_beta = params
    return abs(beta - 4.0) <= 1e-9 and abs(linear_beta - 25.0) <= 1e-9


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


# The normal-mode MoE scratch buffers are sized from `num_all_tokens`, which
# changes every call, so allocating them per layer per forward hands the caching
# allocator a new block size each time. Measured on the prefill node: GPU memory
# climbed ~5.6 GB per SLO cell (78 -> 95 GB), prompt throughput decayed 102k ->
# 71k over three cells, and the second cell of boot_v42 died with
# `OutOfMemory: tried to allocate 2.95 GiB ... 10.29 GiB is free` -- a
# fragmentation failure, not a capacity one, raised from `_init_new` below.
#
# One scratch tensor per (device, slot) that only ever grows fixes that: the
# steady state is two blocks at the high-water size instead of an unbounded set
# of near-miss sizes. Reuse is safe because `combine_b` ends every MoE layer
# with `event.current_stream_wait()`, so the next layer's writes cannot overtake
# the comm stream still reading the previous layer's rows.
_MOE_SCRATCH_GRANULARITY = 256 * 1024 * 1024
_moe_scratch: Dict[Tuple[str, str], torch.Tensor] = {}


def _moe_scratch_buffer(slot: str, size_in_bytes: int, device) -> torch.Tensor:
    """Return a zeroed scratch tensor of at least ``size_in_bytes`` for ``slot``."""
    key = (str(device), slot)
    buffer = _moe_scratch.get(key)
    if buffer is None or buffer.numel() < size_in_bytes:
        rounded = (
            (size_in_bytes + _MOE_SCRATCH_GRANULARITY - 1)
            // _MOE_SCRATCH_GRANULARITY
            * _MOE_SCRATCH_GRANULARITY
        )
        # Drop the old block first, so its bytes are available for the new one.
        _moe_scratch.pop(key, None)
        del buffer
        buffer = torch.zeros(rounded, dtype=torch.uint8, device=device)
        _moe_scratch[key] = buffer
        logger.info(
            "MoE scratch %s grown to %.2f GiB (requested %.2f GiB)",
            slot,
            rounded / 1024**3,
            size_in_bytes / 1024**3,
        )
    else:
        # Same zero-init semantics as the `torch.zeros` this replaces, and the
        # same cost: only the prefix the views can reach is cleared.
        buffer[:size_in_bytes].zero_()
    return buffer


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
                _moe_scratch_buffer("bf16_or_fp16.buffer0", buffer0_size, self.device)
            )
            self.buffer1 = ReusedBuffer(
                _moe_scratch_buffer("bf16_or_fp16.buffer1", buffer1_size, self.device)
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
            _moe_scratch_buffer("w8a8.buffer0", buffer0_size, self.device)
        )
        self.buffer1 = ReusedBuffer(
            _moe_scratch_buffer("w8a8.buffer1", buffer1_size, self.device)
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


# Persistent zero-filled scratch for the sliced SiTU chain. The high-water mark
# keeps "every row past `rows` is zero" true: one buffer per shape is shared by
# all layers, so a previous call may have written further out.
_SITU_SCRATCH: dict = {}


def _situ_static_rows(bucket: int) -> int:
    """Row bound for the sliced SiTU chain under graph capture, or 0 to skip it.

    Capture cannot read ``masked_m`` back, so the bound has to be static. The LL
    receive buffer is ``[num_local_experts, M * num_ranks, hidden]`` with
    ``M = SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK``, and under attention
    DP that M *is* the whole step's global token budget (max_running x draft
    tokens), so one expert cannot receive more than M rows -- a factor
    ``num_ranks`` below the padded bucket. Without attention DP every rank
    carries its own full batch, the bound no longer holds, and the chain keeps
    the whole bucket.
    """
    try:
        from sglang.srt.runtime_context import get_parallel

        if int(getattr(get_parallel(), "attn_dp_size", 1) or 1) <= 1:
            return 0
    except Exception:  # noqa: BLE001 - no runtime context: stay on the safe path
        return 0
    try:
        from sglang.srt import environ as _environ

        m = int(_environ.envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get())
    except Exception:  # noqa: BLE001
        return 0
    return m if 0 < m < bucket else 0


def _situ_scratch(key, shape, dtype, device, rows):
    """Return a shared zero buffer whose rows past ``rows`` are guaranteed 0."""
    buf = _SITU_SCRATCH.get(key)
    if buf is None:
        buf = torch.zeros(shape, dtype=dtype, device=device)
        _SITU_SCRATCH[key] = buf
        _SITU_SCRATCH[key + ("hw",)] = 0
    hw = _SITU_SCRATCH.get(key + ("hw",), 0)
    if hw > rows:
        buf[:, rows:hw, :].zero_()
    _SITU_SCRATCH[key + ("hw",)] = rows
    return buf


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
        # 0.5.22 的 ``deep_gemm_wrapper/__init__.py`` 只 re-export
        # ``entrypoint``，``ENABLE_JIT_DEEPGEMM`` 留在 ``configurer`` 里。
        from sglang.srt.layers.deep_gemm_wrapper.configurer import (
            ENABLE_JIT_DEEPGEMM,
        )

        if ENABLE_JIT_DEEPGEMM and isinstance(
            quant_config, Fp8Config
        ):
            self.deprecate_flag = True
        else:
            self.deprecate_flag = False

        if self.deprecate_flag:
            return

        self.use_w4a16 = False
        self.use_w4a8 = False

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
        elif isinstance(quant_config, KunlunCompressedTensorsConfig):
            scheme = getattr(self, "scheme", None)
            packed_int4 = isinstance(scheme, KunlunCompressedTensorsWNA16MoE)
            self.use_w4a8 = packed_int4 and bool(
                getattr(scheme, "quantize_activations", False)
            )
            self.use_w4a16 = packed_int4 and not self.use_w4a8
            self.use_fp8_w8a8 = not packed_int4
            self.use_block_quant = False
            self.block_shape = None
            self.activation_scheme = None
            self.fp8_dtype = torch.int8
            self.use_w4afp8 = False
            if packed_int4 and layer_id == 0:
                logger.info(
                    "[DeepEPMoE] packed INT4 experts detected, using %s",
                    "W4A8 (INT8 activations)"
                    if self.use_w4a8
                    else "W4A16 (FP16 activations)",
                )
        else:
            self.use_w4afp8 = False
            self.use_fp8_w8a8 = False
            self.use_block_quant = False
            self.use_w4afp8 = False

        self.deepep_mode = get_deepep_mode()
        _activation = str(
            getattr(self.moe_runner_config, "activation", None) or "silu"
        ).lower()
        # DSV4 routed-expert SwiGLU swiglu_limit clamp (see _DSV4ClampedSiluAndMul).
        _swiglu_limit = getattr(self.moe_runner_config, "swiglu_limit", None)
        if _activation == "situ":
            _beta = float(getattr(self.moe_runner_config, "gemm1_alpha", None) or 1.0)
            self.act_fn = SituAndMul(
                beta=_beta,
                linear_beta=getattr(self.moe_runner_config, "gemm1_clamp_limit", None),
            )
        elif _swiglu_limit is not None:
            self.act_fn = _DSV4ClampedSiluAndMul(_swiglu_limit)
        else:
            self.act_fn = SiluAndMul()
        # Same clamp for the mask-aware kunlun_ops activations, which take the
        # limit as an argument (<= 0.0 disables it).
        self.swiglu_limit = 0.0 if _swiglu_limit is None else float(_swiglu_limit)
 
    def _a2a_forward_with_output_impl(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        router_logits: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        # Eager run under breakable cuda graph. The dispatcher resolves its
        # mode from the extend flag, and the graph runners force that flag
        # False around capture, so pin it for this body.
        saved_is_extend_in_batch = get_is_extend_in_batch()
        set_is_extend_in_batch(True)
        try:
            output.copy_(
                self.forward_impl(
                    hidden_states,
                    StandardTopKOutput(topk_weights, topk_ids, router_logits),
                )
            )
        finally:
            set_is_extend_in_batch(saved_is_extend_in_batch)

    def _a2a_forward_capture_stub(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        router_logits: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        # Capture pass only: record the buffer address, skip the rank-coupled
        # a2a. Warmup and replay run the real body.
        output.zero_()

    a2a_forward_with_output = eager_on_graph(
        True, on_capture=_a2a_forward_capture_stub
    )(_a2a_forward_with_output_impl)

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        pre_quant_input: Optional[Tuple] = None,
    ):
        """forward"""
        # `FusedMoE.forward` (our direct base) carries a trailing
        # `pre_quant_input`: the MoE input quantized once per layer
        # (`DeepseekV2MoE._maybe_quant_moe_input_once`) or the MXFP8
        # `Mxfp8RoutedInputPreQuant`, passed *by keyword* from
        # deepseek_v2.forward_normal / forward_normal_dual_stream. The parameter
        # is not new in 0.5.22 (0.5.19 had it too) -- this override simply never
        # mirrored it, so such a call would TypeError. Mirror the name and let
        # `forward_impl` decide whether it can be honoured; the two graph
        # branches below cannot: `a2a_forward_with_output` has a fixed tensor
        # signature and the piecewise MoE op drops pre_quant_input (upstream
        # says so in `DeepseekV2MoE._should_quant_routed_input_mxfp8`).
        if pre_quant_input is not None and (
            is_in_breakable_cuda_graph() or is_in_piecewise_cuda_graph()
        ):
            raise NotImplementedError(
                "DeepEPMoE.forward: pre_quant_input cannot be threaded through "
                "the cuda-graph MoE paths (the breakable eager a2a node and the "
                "piecewise MoE op both take plain tensors)"
            )
        # DeepEP NORMAL mode is not capturable: its dispatch/combine is
        # rank-coupled and reads host-side layout, so breakable capture runs
        # the whole a2a + MoE as an eager node (mirrors upstream EPMoE).
        if is_in_breakable_cuda_graph():
            # Gate on the declared format rather than upstream's isinstance
            # helper: Kunlun's select_experts hook returns its own
            # standard-format carrier, which the checker does not know.
            assert topk_output.format == TopKOutputFormat.STANDARD, (
                "Only standard topk output is supported for breakable cuda graph"
            )
            output = torch.empty_like(hidden_states)
            self.a2a_forward_with_output(
                hidden_states,
                topk_output.topk_weights,
                topk_output.topk_ids,
                topk_output.router_logits,
                output,
            )
            return output
        if is_in_piecewise_cuda_graph():
            # Check the protocol property rather than isinstance against one
            # concrete class. Kunlun's select_experts returns its *own*
            # StandardTopKOutput (it carries an extra `block_statistic` field,
            # see hooks/layers/moe/topk.py), so upstream's isinstance-based
            # checker rejects a carrier that is standard in every way this
            # graph op cares about -- it only reads topk_weights/topk_ids/
            # router_logits below.
            assert topk_output.format == TopKOutputFormat.STANDARD, (
                "Only standard topk output is supported for piecewise cuda graph; "
                f"got {type(topk_output).__name__} ({topk_output.format!r})"
            )
            return torch.ops.sglang.moe_forward_piecewise_cuda_graph_impl(
                hidden_states,
                topk_output.topk_weights,
                topk_output.topk_ids,
                topk_output.router_logits,
                self.layer_id,
            )
        else:
            return self.forward_impl(hidden_states, topk_output, pre_quant_input)

    def forward_impl(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        pre_quant_input: Optional[Tuple] = None,
    ):
        """forward_impl"""

        if self.deprecate_flag:
            # The deprecated path is plain `FusedMoE.forward_impl`, which knows
            # how to splice `pre_quant_input` into the standard dispatch output
            # (`_dispatch_with_pre_quant`), so hand it over untouched.
            return super().forward_impl(
                hidden_states,
                topk_output,
                pre_quant_input=pre_quant_input,
            )

        # The DeepEP dispatcher has no pre-quantized-input seam -- it quantizes
        # inside dispatch and its DispatchOutput is not the standard format
        # `FusedMoE._dispatch_with_pre_quant` requires. Upstream's own
        # DeepEPMoE does not even accept the argument, so a non-None value here
        # would be silently dropped (and, for `Mxfp8RoutedInputPreQuant`, would
        # leave its side stream unjoined under graph capture). Fail loudly
        # instead; None keeps the previous behaviour exactly.
        if pre_quant_input is not None:
            raise NotImplementedError(
                "DeepEPMoE.forward_impl: pre_quant_input is not supported on the "
                "DeepEP path (the dispatcher quantizes internally and produces a "
                "non-standard DispatchOutput)"
            )

        # TODO: can we call super().forward here?
        dispatch_output = self.dispatcher.dispatch(
            hidden_states=hidden_states, topk_output=topk_output
        )
        combine_input = self.run_moe_core(dispatch_output)
        hidden_states = self.dispatcher.combine(
            combine_input=combine_input,
        )
        if server_arg("dtype") in ["float16", "fp16", "half"]:
            limit = int(os.environ.get("SGLANG_FP16_LIMIT_IN_MOE", "10"))
            hidden_states = hidden_states.clamp(min=-limit, max=limit).to(torch.float16)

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
                is_bfp16=self.w13_weight.dtype == torch.bfloat16,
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

    def _w4_scatter_tokens(self, dispatch_output, *, int8_activations: bool):
        """Scatter dispatched INT8 tokens into per-expert contiguous rows.

        Shared prologue of the two packed-INT4 contiguous paths: it mirrors
        ``forward_deepgemm_contiguous`` but returns the per-expert token counts
        the INT4 grouped GEMMs expect as ``m_indices``.
        """
        (
            hidden_states,
            hidden_states_scale,
            topk_idx,
            topk_weights,
            num_recv_tokens_per_expert,
        ) = dispatch_output
        device = hidden_states.device
        num_tokens, hidden_size = hidden_states.shape
        ffn_hidden_size = self.w13_weight_packed.shape[1] // 2
        num_all_tokens = sum(num_recv_tokens_per_expert)
        assert num_all_tokens >= num_tokens, f"{num_all_tokens} >= {num_tokens}"
        topk = topk_idx.shape[1]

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

        if int8_activations:
            moe_buffer = W8A8NormalMoeBuffer(
                num_tokens, num_all_tokens, hidden_size, ffn_hidden_size, device
            )
        else:
            # INT8 activations land in buffer0, their FP16 dequant in buffer1.
            moe_buffer = Bfp16orFp16NormalMoeBuffer(
                num_tokens,
                num_all_tokens,
                hidden_size,
                ffn_hidden_size,
                device,
                is_bfp16=False,
            )
        # ``dispatch_convert`` only fills the rows that actually received a
        # token, so every metadata tensor must be zero-initialised (see
        # forward_deepgemm_contiguous for what uninitialised rows do).
        recv_x_all_int8 = moe_buffer.recv_x_all_int8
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
            hidden_states,
            hidden_states_scale,
            topk_idx,
            topk_weights,
            num_recv_tokens_per_expert_list_start_cpu.to(device, non_blocking=True),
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
        return (
            moe_buffer,
            recv_x_all_int8,
            input_scale,
            # the INT4 grouped GEMMs take per-expert token counts, not per-token ids
            num_recv_tokens_per_expert_cpu_tensor.to(device, non_blocking=True),
            (token_counts, token_to_m, token_weights),
            num_all_tokens,
        )

    def _w4_combine_tokens(
        self,
        down_output: torch.Tensor,
        scatter_meta,
        num_tokens: int,
        num_all_tokens: int,
        hidden_size: int,
    ):
        """Reduce the expert-sorted rows back to one row per token."""
        token_counts, token_to_m, token_weights = scatter_meta
        x_to_combine = torch.zeros(
            (num_tokens, hidden_size), dtype=torch.bfloat16, device=down_output.device
        )
        torch.ops.custom_ops.combine_convert(
            down_output,
            token_counts,
            token_to_m.to(torch.int64),
            token_weights,
            num_tokens,
            num_all_tokens,
            hidden_size,
            algo=0,
            y=x_to_combine,
        )
        return x_to_combine
    def forward_w4a16_contiguous(
        self,
        dispatch_output: "DeepEPNormalDispatchOutput",
    ):
        """Contiguous (normal) MoE over compressed-tensors packed INT4 weights.

        Token scatter/gather is the same as ``forward_deepgemm_contiguous``;
        the grouped GEMMs are Kunlun's FP16 x INT4 kernels instead. The normal
        dispatcher always hands us per-token INT8 activations, so they are
        dequantized to FP16 first (there is no BF16 x INT4 grouped GEMM).
        """
        hidden_states, _, _, _, num_recv_tokens_per_expert = dispatch_output
        num_tokens, hidden_size = hidden_states.shape
        if num_tokens == 0:
            return torch.empty_like(hidden_states, dtype=torch.bfloat16)
        if num_recv_tokens_per_expert is None:
            return hidden_states.bfloat16()
        assert isinstance(num_recv_tokens_per_expert, list)

        w13_weight, w2_weight = self.w13_weight_packed, self.w2_weight_packed
        (
            moe_buffer,
            recv_x_all_int8,
            input_scale,
            m_indices,
            scatter_meta,
            num_all_tokens,
        ) = self._w4_scatter_tokens(dispatch_output, int8_activations=False)

        # GroupGemm-0
        recv_x_all = moe_buffer.recv_x_all
        dequant2d_per_token(recv_x_all_int8, input_scale, recv_x_all, is_absmax=True)
        gateup_output = moe_buffer.gateup_output
        # Same I4->fp16 choice as the masked path: the contiguous variant is what
        # the EAGLE draft and draft-extend prefill run through, and P800 computes
        # fp16 faster than bf16 (`reference_p800_dtype`). `_MOE_FP16_OUT` covers
        # both so the flag means "fp16 MoE chain" rather than "decode only".
        _gemm0 = (
            _I4_FP16_CONTIGUOUS
            if (_MOE_FP16_OUT and _I4_FP16_CONTIGUOUS is not None)
            else m_grouped_gemm_fp16_I4_bf16_nt_contiguous_v3
        )
        _gemm0(
            recv_x_all,
            (w13_weight, self.w13_weight_scale),
            gateup_output.view(num_all_tokens, w13_weight.shape[1]),
            m_indices,
        )

        # Act
        down_input = self.act_fn(gateup_output)
        # reuse buffer1 (recv_x_all is dead by now) for the FP16 down input
        down_input_fp16 = moe_buffer.down_inp_bfp16
        down_input_fp16.copy_(down_input)
        del down_input

        # GroupGemm-1
        down_output = moe_buffer.down_output
        (
            _I4_FP16_CONTIGUOUS
            if (_MOE_FP16_OUT and _I4_FP16_CONTIGUOUS is not None)
            else m_grouped_gemm_fp16_I4_bf16_nt_contiguous_v3
        )(
            down_input_fp16,
            (w2_weight, self.w2_weight_scale),
            down_output.view(num_all_tokens, w2_weight.shape[1]),
            m_indices,
        )

        return self._w4_combine_tokens(
            down_output, scatter_meta, num_tokens, num_all_tokens, hidden_size
        )
    def forward_w4a8_contiguous(
        self,
        dispatch_output: "DeepEPNormalDispatchOutput",
    ):
        """Contiguous MoE over packed INT4 weights with INT8 activations.

        Same scatter/gather as ``forward_w4a16_contiguous``, but the dispatched
        per-token INT8 activations feed Kunlun's INT8 x INT4 grouped GEMM
        directly (no FP16 dequant) and the SwiGLU output is re-quantized to
        per-token INT8 before the down projection.
        """
        import kunlun_ops

        hidden_states, _, _, _, num_recv_tokens_per_expert = dispatch_output
        num_tokens, hidden_size = hidden_states.shape
        if num_tokens == 0:
            return torch.empty_like(hidden_states, dtype=torch.bfloat16)
        if num_recv_tokens_per_expert is None:
            return hidden_states.bfloat16()
        assert isinstance(num_recv_tokens_per_expert, list)

        w13_weight, w2_weight = self.w13_weight_packed, self.w2_weight_packed
        (
            moe_buffer,
            recv_x_all_int8,
            input_scale,
            m_indices,
            scatter_meta,
            num_all_tokens,
        ) = self._w4_scatter_tokens(dispatch_output, int8_activations=True)

        # GroupGemm-0
        gateup_output = moe_buffer.gateup_output
        m_grouped_gemm_I8_I4_bf16_nt_contiguous_v3(
            (recv_x_all_int8, input_scale),
            (w13_weight, self.w13_weight_scale),
            gateup_output.view(num_all_tokens, w13_weight.shape[1]),
            m_indices,
        )

        # Act, then per-token INT8 requant. ``input_scale`` is dead after
        # GroupGemm-0 and is reused for the down input scales.
        down_input = self.act_fn(gateup_output)
        down_input_int8 = moe_buffer.down_input_int8
        kunlun_ops.quant2d(down_input, down_input_int8, input_scale)
        del down_input

        # GroupGemm-1
        down_output = moe_buffer.down_output
        m_grouped_gemm_I8_I4_bf16_nt_contiguous_v3(
            (down_input_int8, input_scale),
            (w2_weight, self.w2_weight_scale),
            down_output.view(num_all_tokens, w2_weight.shape[1]),
            m_indices,
        )

        return self._w4_combine_tokens(
            down_output, scatter_meta, num_tokens, num_all_tokens, hidden_size
        )
    def forward_w4a16_masked(
        self,
        dispatch_output: "DeepEPLLDispatchOutput",
    ):
        """Masked (low-latency) MoE over packed INT4 weights, FP16 activations.

        Kunlun only provides an FP16-activation INT4 grouped GEMM, so the
        dispatched activations are materialized as FP16 while the GEMM outputs
        stay BF16.
        """
        hidden_states, hidden_states_scale, _, _, masked_m, expected_m = dispatch_output
        w13_weight, w2_weight = self.w13_weight_packed, self.w2_weight_packed

        if hidden_states_scale is None:
            # BF16 dispatch (SGLANG_DEEPEP_BF16_DISPATCH).
            hidden_states_fp16 = hidden_states.to(torch.float16)
        else:
            hidden_states_fp16 = torch.empty_like(
                hidden_states, dtype=torch.float16
            )
            per_token_dequant2d_with_mask(
                hidden_states,
                hidden_states_scale,
                masked_m,
                hidden_states_fp16,
                is_absmax=True,
            )
        if hidden_states_fp16 is not hidden_states:
            dispose_tensor(hidden_states)

        num_groups, m, _ = hidden_states_fp16.size()
        expected_m = min(expected_m, m)

        # GroupGemm-0
        n = w13_weight.size(1)
        # See `_MOE_FP16_OUT`: keeping the chain in fp16 avoids both the slower
        # bf16 arithmetic on P800 and the `.to(torch.float16)` pass before
        # GroupGemm-1.
        out_dtype = torch.float16 if _MOE_FP16_OUT else torch.bfloat16
        gemm_masked = (
            m_grouped_gemm_fp16_I4_fp16_nt_masked_v3
            if _MOE_FP16_OUT
            else m_grouped_gemm_fp16_I4_bf16_nt_masked_v3
        )
        gateup_output = torch.empty(
            (num_groups, m, n),
            device=hidden_states_fp16.device,
            dtype=out_dtype,
        )
        gemm_masked(
            hidden_states_fp16,
            (w13_weight, self.w13_weight_scale),
            gateup_output,
            masked_m,
            expected_m,
        )
        dispose_tensor(hidden_states_fp16)

        # Act (silu_and_mul_mask_fwd requires matching in/out dtypes)
        down_input = torch.empty(
            (num_groups, m, n // 2),
            device=gateup_output.device,
            dtype=gateup_output.dtype,
        )
        situ_params = _situ_mask_params(self.moe_runner_config)
        if situ_params is not None and _situ_kernel_supported(situ_params):
            # One masked kernel for SiTU + multiply; invalid rows are zeroed
            # from the device counts without a host round trip.
            import kunlun_ops

            kunlun_ops.situ_and_mul_masked(
                gateup_output, down_input, masked_m, *situ_params
            )
        elif situ_params is not None:
            import xspeedgate_ops  # noqa: F401  # registers torch.ops.xspeedgate_ops

            _counts = masked_m
            if _counts.dtype != torch.int32:
                _counts = _counts.to(torch.int32)
            activated = torch.zeros_like(down_input)
            torch.ops.xspeedgate_ops.masked_situ_and_mul(
                activated, gateup_output, _counts, *situ_params
            )
            down_input = activated
        else:
            silu_and_mul_mask_fwd(
                gateup_output.view(-1, n),
                down_input.view(-1, n // 2),
                masked_m,
                limit=self.swiglu_limit,
            )
        del gateup_output

        # GroupGemm-1
        down_output = torch.empty(
            (num_groups, m, w2_weight.size(1)),
            device=down_input.device,
            dtype=out_dtype,
        )
        gemm_masked(
            # Already fp16 on the `_MOE_FP16_OUT` path, so the conversion pass
            # over [groups, m, inter] disappears with it.
            down_input if down_input.dtype == torch.float16 else down_input.to(torch.float16),
            (w2_weight, self.w2_weight_scale),
            down_output,
            masked_m,
            expected_m,
        )
        return down_output
    def forward_w4a8_masked(
        self,
        dispatch_output: "DeepEPLLDispatchOutput",
    ):
        """Masked (low-latency) MoE over packed INT4 weights, INT8 activations.

        Mirrors the INT8 branch of ``forward_deepgemm_masked``, but swaps the
        grouped GEMMs for Kunlun's INT8 x INT4 masked kernels and uses the
        packed INT4 weights.
        """
        hidden_states, hidden_states_scale, _, _, masked_m, expected_m = dispatch_output
        assert self.quant_method is not None
        assert self.moe_runner_config.activation in ("silu", "situ")
        assert hidden_states_scale is not None, (
            "W4A8 DeepEP low-latency needs INT8 dispatch; unset "
            "SGLANG_DEEPEP_BF16_DISPATCH or run W4A16 instead."
        )
        w13_weight, w2_weight = self.w13_weight_packed, self.w2_weight_packed

        # GroupGemm-0
        num_groups, m, _ = hidden_states.size()
        n = w13_weight.size(1)
        # Every argument is built the way 0.5.8's `apply_deepep_ll` builds it
        # (`aima_sglang/.../compressed_tensors_moe.py:2836-2867`): freshly
        # allocated contiguous `torch.empty` outputs and the dispatch's
        # per-token amax handed over untouched. The masked layout needs that --
        # it runs the vendor op in SortedByExpertPadding mode, which asserts
        # `a.stride[0] == a.shape[1] * a.stride[1]` and
        # `expert_num == a.shape[-3]` (strings from
        # xBLAS/src/host/launcher/moe/launcher.h in torch_xmlir/libxpu_blas.so),
        # so a `.view()` of a reused buffer aborts the launch rather than
        # quietly costing time.
        #
        # `expected_m` is positional ballast, not a tile hint: the wrapper
        # `kunlun_ops/_deepgemm.py:352-384` takes it and never reads it. Only the
        # four tensors, `scale_n`/`scale_k` recomputed from the weight-scale
        # shape, and the masked flag reach `xpu_kunlun_ops.moe_fc_v3`. The row
        # bound the kernel honours is `masked_m`, through the device-side lod
        # `moe_expert_m_to_lod` builds from it, so clamping `expected_m`
        # host-side changes nothing in either direction.
        #
        # Which `moe_bf16_rn_*` instantiation runs is not decided here either.
        # xBLAS assembles the name host-side as "moe_bf16_rn_" + the chosen
        # AlgoConfig loop order (xBLAS/src/host/launcher/moe/algo3/
        # launch_kernel.cpp), and the three variants the decode traces show --
        # `kn_mnk`, `mn_kmn`, `km_nmk` -- share one template_instantiation_hash
        # 5705316909179429569 (/tmp/.xblas_cache/1.1.0.0/kXPU3/jlevel1/
        # 3645340146/3083505228/5705316909179429569/kernel.meta.json), i.e.
        # identical dtypes, sort modes, scale locations and pointer null-ness.
        # The pick comes from the runtime sizes plus the launch's cluster unit,
        # and the only size this function does not own is `m`:
        # num_max_dispatch_tokens_per_rank * ep_size, fixed by the launcher env
        # SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.
        gateup_output = torch.empty(
            (num_groups, m, n), device=hidden_states.device, dtype=torch.bfloat16
        )
        m_grouped_gemm_I8_I4_bf16_nt_masked_v3(
            (hidden_states, hidden_states_scale),
            (w13_weight, self.w13_weight_scale),
            gateup_output,
            masked_m,
            expected_m,
        )
        dispose_tensor(hidden_states)

        # Act: SiTU (situ checkpoints) or SwiGLU + per-token INT8 quant.
        half = n // 2
        down_input = torch.empty(
            (num_groups, m, half),
            device=gateup_output.device,
            dtype=torch.int8,
        )
        scale_block_size = half  # per-token quant (one scale per row)
        down_input_scale = torch.empty(
            (num_groups, m, half // scale_block_size),
            device=gateup_output.device,
            dtype=torch.float32,
        )
        situ_params = _situ_mask_params(self.moe_runner_config)
        if situ_params is not None and _situ_kernel_supported(situ_params):
            # SiTU + per-token INT8 requant in one masked kernel, the SiTU
            # counterpart of silu_and_per_token_group_quant_I8 below.
            import kunlun_ops

            kunlun_ops.situ_quant_masked(
                gateup_output, down_input, down_input_scale, masked_m, *situ_params
            )
        elif situ_params is not None:
            import kunlun_ops
            import xspeedgate_ops  # noqa: F401

            _counts = masked_m
            if _counts.dtype != torch.int32:
                _counts = _counts.to(torch.int32)
            activated = torch.zeros_like(gateup_output[..., : down_input.shape[-1]])
            torch.ops.xspeedgate_ops.masked_situ_and_mul(
                activated, gateup_output, _counts, *situ_params
            )
            kunlun_ops.quant2d(
                activated.contiguous().view(-1, activated.shape[-1]),
                down_input.view(-1, down_input.shape[-1]),
                down_input_scale.view(-1),
                force_sdnn=False,
            )
        else:
            silu_and_per_token_group_quant_I8(
                gateup_output,
                down_input,
                down_input_scale,
                masked_m,
                limit=self.swiglu_limit,
            )
        del gateup_output

        # GroupGemm-1
        down_output = torch.empty(
            (num_groups, m, w2_weight.size(1)),
            device=down_input.device,
            dtype=torch.bfloat16,
        )
        m_grouped_gemm_I8_I4_bf16_nt_masked_v3(
            (down_input, down_input_scale),
            (w2_weight, self.w2_weight_scale),
            down_output,
            masked_m,
            expected_m,
        )
        return down_output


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
        # ERNIE 5.5's latent MoE is SiTU, not SiLU; a hard "silu" assert here
        # kept the whole low_latency path from starting.
        activation = str(getattr(self.moe_runner_config, "activation", None) or "silu")
        assert activation in ("silu", "situ"), activation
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
            # int8 by construction here (bf16 already branched to _bfp16).
            # Not self.fp8_dtype: a w8a8_int8 config may never set it.
            dtype=torch.int8,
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
        # Run the SiTU chain on the live rows only. LL dispatch returns
        # [num_local_experts, M * num_ranks, hidden] -- [64, 1024, 4096] at
        # M=128 on 8 cards -- while only masked_m rows carry data (4-16 in
        # decode). The two masked GEMMs keep the full bucket shape: they address
        # by the fixed layout and ignore stride, so shrinking them is garbage.
        # Outside graph capture the count is max(masked_m), one D2H and exact;
        # under capture it comes from the static bound below.
        _rows = 0
        _bucket = gateup_output.shape[1]
        if activation == "situ":
            if torch.cuda.is_current_stream_capturing():
                _rows = _situ_static_rows(_bucket)
            else:
                _rows = max(1, int(masked_m.max().item()))
            if _rows <= 0 or _rows >= _bucket:
                _rows = 0
        if _rows:
            _half = gateup_output.shape[2] // 2
            _act = _situ_scratch(
                ("act", gateup_output.shape[0], _bucket, _half),
                (gateup_output.shape[0], _bucket, _half),
                gateup_output.dtype,
                gateup_output.device,
                _rows,
            )
            _di = _situ_scratch(
                ("di", down_input.shape[0], _bucket, down_input.shape[2]),
                (down_input.shape[0], _bucket, down_input.shape[2]),
                down_input.dtype,
                down_input.device,
                _rows,
            )
            _ds = _situ_scratch(
                ("ds", down_input_scale.shape[0], _bucket, down_input_scale.shape[2]),
                (down_input_scale.shape[0], _bucket, down_input_scale.shape[2]),
                down_input_scale.dtype,
                down_input_scale.device,
                _rows,
            )
            beta = getattr(self.moe_runner_config, "gemm1_alpha", None)
            linear_beta = getattr(self.moe_runner_config, "gemm1_clamp_limit", None)
            _part = torch.ops.xspeedgate_ops.situ_and_mul(
                gateup_output[:, :_rows, :]
                .contiguous()
                .view(-1, gateup_output.shape[2]),
                1.0 if beta is None else float(beta),
                -1.0 if linear_beta is None else float(linear_beta),
            ).view(gateup_output.shape[0], _rows, _half)
            _act[:, :_rows, :].copy_(_part)
            del _part
            _er = torch.arange(_rows, device=_act.device)
            _valid = _er[None, :] < masked_m.to(torch.int64)[:, None]
            _act[:, :_rows, :].masked_fill_(~_valid.unsqueeze(-1), 0.0)
            # Quantize into temporaries and copy in, so rows past _rows keep
            # the scratch's *quantized* zero rather than uninitialized memory.
            _sdi = torch.empty(
                (_di.shape[0], _rows, _di.shape[2]), device=_di.device, dtype=_di.dtype
            )
            _sds = torch.empty(
                (_ds.shape[0], _rows, _ds.shape[2]), device=_ds.device, dtype=_ds.dtype
            )
            kunlun_ops.quant2d(
                _act[:, :_rows, :].contiguous().view(-1, _half),
                _sdi.view(-1, _di.shape[2]),
                _sds.view(-1),
                force_sdnn=False,
            )
            _di[:, :_rows, :].copy_(_sdi)
            _ds[:, :_rows, :].copy_(_sds)
            del _sdi, _sds
            down_input, down_input_scale = _di, _ds
        elif activation == "situ":
            # KLX SiTU over the gate/up halves, then per-row absmax INT8
            # quant. Rows past masked_m are uninitialized torch.empty memory and
            # make the quant kernel raise KL_XID_KERNEL_EXCEPTION, so zero them
            # first; the masked GEMM never reads them, so it costs nothing.
            beta = getattr(self.moe_runner_config, "gemm1_alpha", None)
            linear_beta = getattr(self.moe_runner_config, "gemm1_clamp_limit", None)
            act = torch.ops.xspeedgate_ops.situ_and_mul(
                gateup_output.view(-1, gateup_output.shape[2]),
                1.0 if beta is None else float(beta),
                -1.0 if linear_beta is None else float(linear_beta),
            ).view(down_input.shape)
            expert_rows = torch.arange(down_input.shape[1], device=down_input.device)
            valid = expert_rows[None, :] < masked_m.to(torch.int64)[:, None]
            act.masked_fill_(~valid.unsqueeze(-1), 0.0)
            kunlun_ops.quant2d(
                act.view(-1, down_input.shape[2]),
                down_input.view(-1, down_input.shape[2]),
                down_input_scale.view(-1),
                force_sdnn=False,
            )
            del act
        else:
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
            if self.use_w4a8:
                output = self.forward_w4a8_contiguous(dispatch_output)
            elif self.use_w4a16:
                output = self.forward_w4a16_contiguous(dispatch_output)
            elif self.use_fp8_w8a8:
                output = self.forward_deepgemm_contiguous(dispatch_output)
            elif self.use_w4afp8:
                output = self.forward_cutlass_w4afp8(dispatch_output)
            else:
                output = self.forward_deepgemm_contiguous(dispatch_output)
        elif DispatchOutputChecker.format_is_deepep_ll(dispatch_output):
            if self.use_w4a8:
                output = self.forward_w4a8_masked(dispatch_output)
            elif self.use_w4a16:
                output = self.forward_w4a16_masked(dispatch_output)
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
def get_moe_impl_class(
    quant_config: Optional[QuantizationConfig],
    *,
    context: Optional[Any] = None,
):
    """Return the Kunlun MoE implementation class for the given quantization."""
    del context
    if get_moe_a2a_backend().is_deepep() or get_moe_a2a_backend().is_mooncake():
        return DeepEPMoE

    return FusedMoE
