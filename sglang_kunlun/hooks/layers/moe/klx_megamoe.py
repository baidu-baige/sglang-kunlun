"""KLX/Kunlun MegaMoE: hydrax symmetric-memory fused MoE for W4A8 experts."""

from __future__ import annotations

import contextvars
import logging
import os
from typing import Optional

import torch

from sglang.srt.layers.moe.utils import get_moe_a2a_backend

from sglang_kunlun.kernels.batch_mm_state import batch_has_mm

logger = logging.getLogger(__name__)

MEGAMOE_TOKEN_ALIGNMENT = 384
MEGAMOE_SUPPORTED_CAPACITIES = (
    384,
    768,
    1024,
    1152,
    2048,
    2304,
    4096,
    4224,
    8192,
    8448,
)
_FALLBACK_GATE_UP_BLOCK = 256
MEGAMOE_WS_BASE_BYTES = 302_845_952
MEGAMOE_WS_BYTES_PER_TOKEN = 1_431_128


class _MegaMoEState:
    """Process-local workspace caches and logging guards."""

    symm_buffers: dict = {}
    max_tokens_seen: int = 0
    alt_stream = None
    alt_stream_logged: bool = False


def _resolved_args():
    """Return resolved server arguments from the active runtime context."""
    try:
        from sglang.srt.runtime_context import get_server_args

        return get_server_args()
    except (ImportError, RuntimeError):
        from sglang.srt.server_args import get_global_server_args

        return get_global_server_args()


def _w4_scale() -> float:
    return float(os.environ.get("SGLANG_KLX_MEGAMOE_W4_SCALE", "1.0"))


def _fully_overlapped() -> bool:
    return os.environ.get("SGLANG_KLX_MEGAMOE_FULLY_OVERLAPPED", "1") != "0"


def _shared_alt_stream_enabled() -> bool:
    return os.environ.get("SGLANG_KLX_MEGAMOE_SHARED_ALT_STREAM", "1") != "0"


def _configured_max_capacity() -> Optional[int]:
    """Read explicit per-rank token capacity override when set."""
    for name in (
        "SGLANG_KLX_MEGAMOE_MAX_CAPACITY",
        "SGLANG_KUNLUN_MEGA_MOE_MAX_TOKENS",
    ):
        raw = os.environ.get(name, "").strip()
        if raw:
            return max(1, int(raw))
    return None


def gate_up_interleave_block() -> int:
    """Read gate/up row interleave granularity from hydrax or fallback."""
    env = os.environ.get("SGLANG_KUNLUN_MEGA_MOE_INTERLEAVE_GRAN", "").strip()
    if env:
        return max(1, int(env))
    try:
        from hydrax.xaccelerator.mega_moe import (
            MEGA_MOE_L1_INTERLEAVE_GRANULARITY as gran,
        )

        return max(1, int(gran))
    except Exception as exc:
        logger.warning(
            "[megamoe] failed to read MEGA_MOE_L1_INTERLEAVE_GRANULARITY (%s: %s); "
            "using %d.",
            type(exc).__name__,
            exc,
            _FALLBACK_GATE_UP_BLOCK,
        )
        return _FALLBACK_GATE_UP_BLOCK


def megamoe_capacity(num_tokens: int) -> Optional[int]:
    """Return smallest nominal capacity bucket covering `num_tokens`."""
    for cap in MEGAMOE_SUPPORTED_CAPACITIES:
        if num_tokens <= cap:
            return cap
    return None


def _decode_graph_max_bs(server_args) -> int:
    """Return largest captured decode batch size per DP rank."""
    cg = getattr(server_args, "cuda_graph_config", None)
    if cg is not None:
        decode = getattr(cg, "decode", None)
        if getattr(decode, "backend", None) == "disabled":
            return 0
        return int(getattr(decode, "max_bs", 0) or 0)
    return int(getattr(server_args, "cuda_graph_max_bs", 0) or 0)


def _dp_size(server_args) -> int:
    """Return attention-DP width dividing requests across ranks."""
    for name in ("attn_dp_size", "dp_size"):
        value = getattr(server_args, name, None)
        if value:
            return int(value)
    return 1


def megamoe_required_tokens_per_rank(server_args) -> int:
    """Compute maximum per-rank token count produced by a single forward."""
    mode = str(getattr(server_args, "disaggregation_mode", None) or "null")
    draft = (
        int(getattr(server_args, "speculative_num_draft_tokens", 0) or 1)
        if getattr(server_args, "speculative_algorithm", None)
        else 1
    )
    required = 1
    if mode != "decode":
        chunk = int(getattr(server_args, "chunked_prefill_size", 0) or 1)
        if getattr(server_args, "enable_prefill_cp", False):
            cp_size = max(1, int(getattr(server_args, "attn_cp_size", 1) or 1))
            chunk = -(-chunk // cp_size)
        required = max(required, chunk)
    if mode != "prefill":
        if not getattr(server_args, "disable_cuda_graph", False):
            required = max(required, _decode_graph_max_bs(server_args) * draft)
        max_reqs = getattr(server_args, "max_running_requests", None)
        if max_reqs:
            required = max(required, -(-int(max_reqs) // _dp_size(server_args)) * draft)
    return required


def megamoe_capacity_for(server_args) -> int:
    """Return aligned per-rank symmetric workspace token capacity."""
    override = _configured_max_capacity()
    if override is not None:
        aligned = -(-override // MEGAMOE_TOKEN_ALIGNMENT) * MEGAMOE_TOKEN_ALIGNMENT
        return max(MEGAMOE_TOKEN_ALIGNMENT, aligned)
    required = megamoe_required_tokens_per_rank(server_args)
    cap_ceiling = max(MEGAMOE_SUPPORTED_CAPACITIES)
    capacity = min(required, cap_ceiling)
    aligned = -(-capacity // MEGAMOE_TOKEN_ALIGNMENT) * MEGAMOE_TOKEN_ALIGNMENT
    return max(MEGAMOE_TOKEN_ALIGNMENT, aligned)


def megamoe_xshmem_size(server_args) -> int:
    """Return XSHMEM_SYMMETRIC_SIZE bytes needed by MegaMoE workspace."""
    capacity = megamoe_capacity_for(server_args)
    return int((MEGAMOE_WS_BASE_BYTES + MEGAMOE_WS_BYTES_PER_TOKEN * capacity) * 1.15)


def _moe_ep_device_group():
    """Return the process group over which routed experts are sharded."""
    try:
        from sglang.srt.distributed import get_moe_ep_group

        return get_moe_ep_group().device_group
    except Exception:
        from sglang.srt.distributed.parallel_state import get_tp_group

        return get_tp_group().device_group


def _get_symm_buffer(
    group,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_shared_experts: int = 0,
):
    """Build and cache one hydrax symmetric workspace per MoE shape."""
    from hydrax.xaccelerator.mega_moe_fusion import get_symm_buffer

    key = (
        id(group),
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        num_shared_experts,
    )
    buf = _MegaMoEState.symm_buffers.get(key)
    if buf is None:
        from sglang.srt.model_executor.runner import get_is_capture_mode

        if get_is_capture_mode():
            raise RuntimeError(
                "MegaMoE symmetric workspace missing during CUDA graph capture: "
                f"experts={num_experts} cap={num_max_tokens_per_rank} topk={num_topk} "
                f"hidden={hidden} ffn={intermediate_hidden}"
            )
        buf = get_symm_buffer(
            group,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            num_shared_experts=num_shared_experts,
            use_fp8_dispatch=False,
        )
        _MegaMoEState.symm_buffers[key] = buf
        logger.warning(
            "[megamoe] symm buffer ready: experts=%d cap=%d topk=%d hidden=%d ffn=%d",
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
        )
    return buf


def _block_interleave_gate_up(t: torch.Tensor) -> torch.Tensor:
    """Permute [E, 2I, ...] from [gate; up] into block-interleaved rows."""
    num_experts, two_i = t.shape[0], t.shape[1]
    half = two_i // 2
    gran = gate_up_interleave_block()
    assert half % gran == 0, f"intermediate_size {half} must be divisible by {gran}"
    rest = t.shape[2:]
    gate = t[:, :half].reshape(num_experts, half // gran, gran, *rest)
    up = t[:, half:].reshape(num_experts, half // gran, gran, *rest)
    return (
        torch.stack([gate, up], dim=2).reshape(num_experts, two_i, *rest).contiguous()
    )


def build_megamoe_expert_weights(layer) -> bool:
    """Rewrite W4A8 expert weights into hydrax layout in place after loading."""
    if getattr(layer, "_megamoe_weights_built", False):
        return True

    num_experts = int(getattr(layer, "num_experts", 0) or 0)
    local_experts = int(layer.w13_weight_packed.shape[0])
    layer_world = max(1, num_experts // max(1, local_experts))
    group_world = int(_moe_ep_device_group().size())
    if layer_world != group_world:
        logger.warning(
            "[megamoe] skipping layer (experts=%d local=%d => ep=%d != group=%d).",
            num_experts,
            local_experts,
            layer_world,
            group_world,
        )
        return False

    w13 = layer.w13_weight_packed.data
    w13_scale = layer.w13_weight_scale.data
    w13.copy_(_block_interleave_gate_up(w13))
    w13_scale.copy_(_block_interleave_gate_up(w13_scale))

    w4_scale = _w4_scale()
    w13_sf = w13_scale.squeeze(-1) if w13_scale.dim() == 3 else w13_scale
    w2_sf = (
        layer.w2_weight_scale.data.squeeze(-1)
        if layer.w2_weight_scale.data.dim() == 3
        else layer.w2_weight_scale.data
    )
    l1_scale_fp32 = (w13_sf.to(torch.float32) * w4_scale).contiguous()
    l2_scale_fp32 = (w2_sf.to(torch.float32) * w4_scale).contiguous()

    # Keep ``megamoe_l1/l2_weights[1]`` backed by the exact same storage as
    # ``layer.w13/w2_weight_scale.data`` so dynamic EPLB P2P expert migration
    # (which transfers ``get_moe_weights()`` parameters in-place) updates the
    # MegaMoE FP32 scales atomically alongside the packed INT4 weights.
    if isinstance(getattr(layer, "w13_weight_scale", None), torch.nn.Parameter):
        w13_orig_shape = layer.w13_weight_scale.data.shape
        if (
            layer.w13_weight_scale.data.dtype == torch.float32
            and layer.w13_weight_scale.data.is_contiguous()
        ):
            layer.w13_weight_scale.data.copy_(l1_scale_fp32.view(w13_orig_shape))
        else:
            layer.w13_weight_scale.data = l1_scale_fp32.view(w13_orig_shape).contiguous()
        l1_scale_fp32 = layer.w13_weight_scale.data.view(l1_scale_fp32.shape)

    if isinstance(getattr(layer, "w2_weight_scale", None), torch.nn.Parameter):
        w2_orig_shape = layer.w2_weight_scale.data.shape
        if (
            layer.w2_weight_scale.data.dtype == torch.float32
            and layer.w2_weight_scale.data.is_contiguous()
        ):
            layer.w2_weight_scale.data.copy_(l2_scale_fp32.view(w2_orig_shape))
        else:
            layer.w2_weight_scale.data = l2_scale_fp32.view(w2_orig_shape).contiguous()
        l2_scale_fp32 = layer.w2_weight_scale.data.view(l2_scale_fp32.shape)

    layer.megamoe_l1_weights = (
        w13.view(torch.int8),
        l1_scale_fp32,
    )
    layer.megamoe_l2_weights = (
        layer.w2_weight_packed.data.view(torch.int8),
        l2_scale_fp32,
    )
    layer._megamoe_weights_built = True
    layer._mega_moe_weights_built = True
    return True


def _permute_l1_blocks_inplace(t: torch.Tensor) -> None:
    """Block-interleave [gate; up] along dim 0 in place with 2-block staging."""
    gran = gate_up_interleave_block()
    two_i = t.shape[0]
    half = two_i // 2
    assert half % gran == 0, f"intermediate_size {half} must be divisible by {gran}"
    num_blocks = two_i // gran
    gate_blocks = half // gran

    def inv(src_block: int) -> int:
        if src_block < gate_blocks:
            return 2 * src_block
        return 2 * (src_block - gate_blocks) + 1

    staging = torch.empty((2, gran, *t.shape[1:]), dtype=t.dtype, device=t.device)
    done = bytearray(num_blocks)
    for start in range(num_blocks):
        if done[start]:
            continue
        staging[0].copy_(t[start * gran : (start + 1) * gran])
        cur = start
        while True:
            dest = inv(cur)
            done[cur] = 1
            if dest == start:
                t[dest * gran : (dest + 1) * gran].copy_(staging[0])
                break
            staging[1].copy_(t[dest * gran : (dest + 1) * gran])
            t[dest * gran : (dest + 1) * gran].copy_(staging[0])
            staging[0].copy_(staging[1])
            cur = dest


def build_megamoe_shared_expert_weights(moe) -> bool:
    """Fuse replicated W8A8 INT8 shared experts into the MegaMoE op in place."""
    if getattr(moe, "_megamoe_shared_built", False):
        return True
    shared = getattr(moe, "shared_experts", None)
    if shared is None:
        return False
    up = getattr(shared, "gate_up_proj", None)
    down = getattr(shared, "down_proj", None)
    if up is None or down is None:
        return False
    w_up = getattr(up, "weight", None)
    s_up = getattr(up, "weight_scale", None)
    w_down = getattr(down, "weight", None)
    s_down = getattr(down, "weight_scale", None)
    if (
        w_up is None
        or s_up is None
        or w_down is None
        or s_down is None
        or w_up.data.dtype is not torch.int8
        or w_down.data.dtype is not torch.int8
    ):
        return False
    if getattr(shared, "tp_size", 1) != 1:
        return False
    shared_inter = w_up.data.shape[0] // 2
    if shared_inter % 512 != 0 or shared_inter % gate_up_interleave_block() != 0:
        return False

    _permute_l1_blocks_inplace(s_up.data.view(-1, 1))
    _permute_l1_blocks_inplace(w_up.data)
    moe.mega_shared_l1_weights = (w_up.data, s_up.data.reshape(-1).contiguous())
    moe.mega_shared_l2_weights = (w_down.data, s_down.data.reshape(-1).contiguous())
    moe._megamoe_shared_built = True
    return True


def megamoe_init_symm_buffer(experts, num_shared_experts: int = 0) -> None:
    """Allocate symmetric workspace outside graph capture."""
    if not getattr(experts, "_megamoe_weights_built", False):
        return
    config = experts.moe_runner_config
    capacity = megamoe_capacity_for(_resolved_args())
    _get_symm_buffer(
        _moe_ep_device_group(),
        num_experts=experts.num_experts,
        num_max_tokens_per_rank=capacity,
        num_topk=config.top_k,
        hidden=config.hidden_size,
        intermediate_hidden=config.intermediate_size_per_partition,
        num_shared_experts=num_shared_experts,
    )


def allocate_megamoe_buffers_for_model(model: torch.nn.Module) -> None:
    """Build fused W8A8 shared experts (if any) and allocate one symmetric buffer per MoE shape."""
    if not get_moe_a2a_backend().is_megamoe():
        return
    # ERNIE 5.5's routed experts run through hooks/models/ernie55.py's own
    # SiTU symmetric buffer, allocated lazily on the first forward (AFTER the
    # KV pool is sized). Preallocating the swiglu-flavoured workspace here
    # burned ~16 GB per rank before KV sizing and shrank the pool from 2.26M
    # to 0.79M tokens per rank, while the buffer itself was never used.
    archs = getattr(getattr(model, "config", None), "architectures", None) or []
    if any("Ernie5_5" in a for a in archs):
        return
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    handled_experts = set()
    for module in model.modules():
        if isinstance(module, DeepseekV2MoE) and getattr(
            module.experts, "_megamoe_weights_built", False
        ):
            fused = build_megamoe_shared_expert_weights(module)
            megamoe_init_symm_buffer(
                module.experts, num_shared_experts=1 if fused else 0
            )
            handled_experts.add(id(module.experts))
    for module in model.modules():
        if getattr(module, "_megamoe_weights_built", False) and id(module) not in handled_experts:
            megamoe_init_symm_buffer(module, num_shared_experts=0)


def should_use_megamoe(moe) -> bool:
    """Return True when this MoE module has hydrax-converted W4A8 weights."""
    return get_moe_a2a_backend().is_megamoe() and getattr(
        moe.experts, "_megamoe_weights_built", False
    )


class _PrequantInput:
    """One shared dynamic-int8 quantization of the MoE input."""

    __slots__ = ("x", "key", "x_q", "x_scale")

    def __init__(self, x, x_q, x_scale):
        self.x = x
        self.key = (x.data_ptr(), tuple(x.shape), x.dtype, tuple(x.stride()))
        self.x_q = x_q
        self.x_scale = x_scale

    def matches(self, x: torch.Tensor) -> bool:
        if x is self.x:
            return True
        return (
            x.data_ptr() == self.key[0]
            and tuple(x.shape) == self.key[1]
            and x.dtype == self.key[2]
            and tuple(x.stride()) == self.key[3]
        )


_PREQUANT = contextvars.ContextVar("kunlun_moe_prequant", default=None)
_LOGGED_SHARED_QUANT = False


def shared_input_prequant_enabled() -> bool:
    """Whether the MoE input is quantized once and shared with the shared experts.

    On by default. Set `SGLANG_KUNLUN_MOE_SHARE_INPUT_QUANT=0` to have the
    shared-expert path and MegaMoE quantize `hidden_states` independently.
    """
    return os.environ.get("SGLANG_KUNLUN_MOE_SHARE_INPUT_QUANT", "1").strip().lower() not in (
        "0",
        "",
        "false",
        "no",
    )


def _shared_gate_up_is_w8a8(shared_experts) -> bool:
    gate_up = getattr(shared_experts, "gate_up_proj", None)
    if gate_up is None:
        return False
    scheme = getattr(gate_up, "scheme", None)
    if scheme is None:
        scheme = getattr(getattr(gate_up, "quant_method", None), "scheme", None)
    if scheme is None:
        return False
    from sglang_kunlun.hooks.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
        KunlunCompressedTensorsW8A8Int8,
    )

    return isinstance(scheme, KunlunCompressedTensorsW8A8Int8)


def active_prequant_for(x: torch.Tensor) -> Optional[_PrequantInput]:
    """Return the active shared quant result when ``x`` matches its input."""
    pre = _PREQUANT.get()
    if pre is None:
        return None
    return pre if pre.matches(x) else None


def _maybe_shared_prequant(
    moe, hidden_states: torch.Tensor, fused_shared: bool, skip_shared_experts: bool
) -> Optional[_PrequantInput]:
    """Quantize the MoE input once before shared experts + routed MegaMoE.

    Both consumers read the same `(x_q, x_scale)`: the shared expert's W8A8
    gate_up runs on the alt stream after `alt_stream.wait_stream(current)`, and
    the routed MegaMoE call uses the contextvar-derived tuple on the main
    stream. Skipped (falling back to each path quantizing independently) when
    shared experts are fused inside the op or the input is ineligible.
    """
    global _LOGGED_SHARED_QUANT
    if (
        not shared_input_prequant_enabled()
        or fused_shared
        or skip_shared_experts
        or getattr(moe, "num_fused_shared_experts", 0)
        or getattr(moe, "_fuse_shared_experts_inside_sbo", False)
    ):
        return None
    shared_experts = getattr(moe, "shared_experts", None)
    if shared_experts is None or not _shared_gate_up_is_w8a8(shared_experts):
        return None
    if not (
        isinstance(hidden_states, torch.Tensor)
        and hidden_states.dim() == 2
        and hidden_states.numel() > 0
        and hidden_states.is_contiguous()
        and hidden_states.dtype in (torch.float16, torch.bfloat16)
    ):
        return None
    from sglang_kunlun.hooks.layers.quantization.compressed_tensors.utils import (
        dynamic_quantize_int8,
    )

    x_q, x_scale = dynamic_quantize_int8(hidden_states, keepdim=False)
    pre = _PrequantInput(hidden_states, x_q, x_scale)
    if not _LOGGED_SHARED_QUANT:
        _LOGGED_SHARED_QUANT = True
        logger.info(
            "[kunlun] MoE shared-expert + MegaMoE input quant shared "
            "(rows=%d, hidden=%d, dtype=%s)",
            hidden_states.shape[0],
            hidden_states.shape[1],
            hidden_states.dtype,
        )
    return pre


def _prepare_inputs(hidden_states, topk_ids, topk_weights, pre=None):
    """Quantize activations to per-token int8 and hand the routing through as-is."""
    import kunlun_ops

    if pre is not None and pre.matches(hidden_states):
        return pre.x_q, pre.x_scale, topk_ids, topk_weights.to(torch.float32)
    x = hidden_states.contiguous()
    q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    absmax = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
    kunlun_ops.quant2d(x, q, absmax, force_sdnn=True)
    return q, absmax.view(-1), topk_ids, topk_weights.to(torch.float32)


def _idle_routing(hidden_states, hidden_size, num_topk):
    """Build one masked dummy row so an idle rank can enter cross-rank barriers."""
    zeros = hidden_states.new_zeros((1, hidden_size))
    ids = torch.full((1, num_topk), -1, dtype=torch.int32, device=zeros.device)
    weights = torch.zeros((1, num_topk), dtype=torch.float32, device=zeros.device)
    return zeros, ids, weights


def _top_k_of(moe) -> int:
    config = getattr(moe.topk, "topk_config", None)
    return config.top_k if config is not None else moe.topk.top_k


def _log_max_tokens(num_tokens: int, capacity: int) -> None:
    """Log high-water mark of per-rank token count on growth."""
    if num_tokens <= _MegaMoEState.max_tokens_seen:
        return
    _MegaMoEState.max_tokens_seen = num_tokens
    logger.warning(
        "[megamoe] largest fused call so far: num_tokens=%d (capacity=%d%s)",
        num_tokens,
        capacity,
        "" if num_tokens <= capacity else " OVER CAPACITY",
    )


def _routed_scale_of(moe) -> float:
    if getattr(moe, "routed_scaling_factor_fused_in_topk", False):
        return 1.0
    raw = getattr(moe, "routed_scaling_factor", None)
    return 1.0 if raw in (None, 1.0) else float(raw)


def _clamp_moe_output(output: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    if target_dtype == torch.float16:
        limit = float(os.environ.get("SGLANG_FP16_LIMIT_IN_MOE", "10"))
        return output.to(target_dtype).clamp(min=-limit, max=limit)
    return output.to(target_dtype)


def _run_fused(
    moe,
    hidden_states,
    topk_ids,
    topk_weights,
    num_tokens: int,
    fused_shared: bool = False,
    pre=None,
):
    """Execute hydrax symmetric-memory int8xint4 MegaMoE op."""
    from hydrax.xaccelerator import mega_moe_fusion

    fused_op = (
        mega_moe_fusion.int8_int4_mega_moe_fully_overlapped
        if _fully_overlapped()
        else mega_moe_fusion.int8_int4_mega_moe
    )

    hidden_size = hidden_states.shape[-1]
    experts = moe.experts
    config = experts.moe_runner_config
    rows = max(num_tokens, 1)
    capacity = megamoe_capacity_for(_resolved_args())
    if num_tokens > capacity:
        raise RuntimeError(
            f"MegaMoE got {num_tokens} rows > per-rank capacity {capacity}; "
            "raise SGLANG_KLX_MEGAMOE_MAX_CAPACITY."
        )
    assert topk_ids.shape[-1] == config.top_k and hidden_size == config.hidden_size, (
        f"MegaMoE routing/hidden mismatch: got topk={topk_ids.shape[-1]} "
        f"hidden={hidden_size}, expected topk={config.top_k} hidden={config.hidden_size}"
    )

    buf = _get_symm_buffer(
        _moe_ep_device_group(),
        num_experts=experts.num_experts,
        num_max_tokens_per_rank=capacity,
        num_topk=config.top_k,
        hidden=config.hidden_size,
        intermediate_hidden=config.intermediate_size_per_partition,
        num_shared_experts=1 if fused_shared else 0,
    )
    _log_max_tokens(num_tokens, capacity)
    x, x_sf, ids, weights = _prepare_inputs(
        hidden_states, topk_ids, topk_weights, pre=pre
    )
    if fused_shared:
        # Routed and shared are summed inside the op, so the factor has to ride on
        # the routing weights -- scaling ``y`` afterwards would hit shared too.
        scale = _routed_scale_of(moe)
        if scale != 1.0:
            weights = weights * scale

    # Allocate the serving dtype directly: the op writes `y` in its dtype, so
    # under fp16 this avoids a full [T, hidden] bf16->fp16 cast every layer.
    y = torch.empty(
        rows, hidden_size, dtype=hidden_states.dtype, device=hidden_states.device
    )
    op_kwargs = {}
    if config.swiglu_limit is not None:
        op_kwargs["activation_clamp"] = float(config.swiglu_limit)
    if fused_shared:
        op_kwargs["shared_l1_weights"] = moe.mega_shared_l1_weights
        op_kwargs["shared_l2_weights"] = moe.mega_shared_l2_weights
    fused_op(
        y,
        x=x,
        x_sf=x_sf,
        topk_idx=ids,
        topk_weights=weights,
        l1_weights=experts.megamoe_l1_weights,
        l2_weights=experts.megamoe_l2_weights,
        sym_buffer=buf,
        **op_kwargs,
    )
    out = y[:num_tokens]
    return out.to(hidden_states.dtype) if fused_shared else _clamp_moe_output(out, hidden_states.dtype)


def _alt_stream_for(moe):
    """Return side stream used to overlap shared experts with router + top-k."""
    stream = getattr(moe, "alt_stream", None)
    if stream is not None:
        return stream
    if not _shared_alt_stream_enabled():
        return None
    if _MegaMoEState.alt_stream is None:
        _MegaMoEState.alt_stream = torch.cuda.Stream()
    if not _MegaMoEState.alt_stream_logged:
        _MegaMoEState.alt_stream_logged = True
        logger.warning(
            "[megamoe] running shared expert on dedicated side stream for overlap."
        )
    return _MegaMoEState.alt_stream


def _run_shared_experts(moe, hidden_states, gemm_output_zero_allocator=None):
    """Launch shared experts on side stream while main stream runs router + top-k."""
    if hidden_states.shape[0] == 0:
        return None, None
    alt_stream = _alt_stream_for(moe)
    if alt_stream is None:
        return (
            moe._forward_shared_experts(hidden_states, gemm_output_zero_allocator),
            None,
        )
    alt_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(alt_stream):
        out = moe._forward_shared_experts(hidden_states, gemm_output_zero_allocator)
        if out is not None:
            out.record_stream(alt_stream)
    return out, alt_stream


def forward_megamoe_deepseek(
    moe,
    hidden_states: torch.Tensor,
    forward_batch=None,
    gemm_output_zero_allocator=None,
    input_ids_global: Optional[torch.Tensor] = None,
    skip_shared_experts: bool = False,
):
    """Run DeepseekV2MoE (DSV4.1 / GLM-5.3) forward through KLX MegaMoE."""
    hidden_dim = hidden_states.shape[-1]
    hidden_states = hidden_states.view(-1, hidden_dim)
    num_tokens = hidden_states.shape[0]

    fused_shared = (
        not skip_shared_experts
        and getattr(moe, "mega_shared_l1_weights", None) is not None
    )
    pre = _maybe_shared_prequant(
        moe, hidden_states, fused_shared, skip_shared_experts
    )
    if skip_shared_experts or fused_shared:
        shared_output, alt_stream = None, None
    elif pre is not None:
        token = _PREQUANT.set(pre)
        try:
            shared_output, alt_stream = _run_shared_experts(
                moe, hidden_states, gemm_output_zero_allocator
            )
        finally:
            _PREQUANT.reset(token)
    else:
        shared_output, alt_stream = _run_shared_experts(
            moe, hidden_states, gemm_output_zero_allocator
        )

    if num_tokens > 0:
        router_logits = moe.gate(
            hidden_states,
            gemm_output_zero_allocator=gemm_output_zero_allocator,
            forward_batch=forward_batch,
        )
        if (
            not getattr(moe, "is_hash", False)
            and getattr(moe.gate, "e_score_correction_bias_vl", None) is not None
            and batch_has_mm()
        ):
            from sglang.srt.multimodal.dsv41.vl_routing import vision_topk

            topk_output = vision_topk(moe, router_logits, input_ids_global)
        else:
            topk_kwargs = {}
            if getattr(moe, "is_hash", False):
                topk_kwargs["input_ids"] = input_ids_global
            if forward_batch is not None and hasattr(
                forward_batch, "moe_num_token_non_padded"
            ):
                topk_kwargs["num_token_non_padded"] = (
                    forward_batch.moe_num_token_non_padded()
                )
            topk_output = moe.topk(hidden_states, router_logits, **topk_kwargs)
        topk_ids, topk_weights = topk_output.topk_ids, topk_output.topk_weights
        routed_input = hidden_states
    else:
        routed_input, topk_ids, topk_weights = _idle_routing(
            hidden_states, hidden_dim, _top_k_of(moe)
        )

    if alt_stream is not None:
        torch.cuda.current_stream().wait_stream(alt_stream)

    out = _run_fused(
        moe, routed_input, topk_ids, topk_weights, num_tokens, fused_shared, pre=pre
    )
    if fused_shared:
        # The factor already rode on the routing weights (see ``_run_fused``).
        out = _clamp_moe_output(out, hidden_states.dtype)
    else:
        # 0.5.22 applied routed_scaling_factor as this add's alpha
        # (``x.add_(final_hidden_states, alpha=...)``), so the scalar cost no
        # extra kernel; only the fused-shared case above cannot do that.
        scale = _routed_scale_of(moe)
        if shared_output is not None:
            out = shared_output.add_(out, alpha=scale)
        elif scale != 1.0:
            out = out * scale
    return out.view(-1, hidden_dim)
