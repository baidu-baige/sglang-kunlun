"""Kunlun plugin hooks for ``sglang.srt.layers.moe.token_dispatcher.deepep``."""
from __future__ import annotations

import os
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, NamedTuple, Optional, Tuple, Union

from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.dp_attention import get_is_extend_in_batch
from sglang.srt.layers.moe.token_dispatcher.base import (
    BaseDispatcher,
    BaseDispatcherConfig,
    CombineInput,
    CombineInputFormat,
    DispatcherBaseHooks,
    DispatchOutput,
    DispatchOutputFormat,
)
from sglang.srt.layers.moe.topk import TopKOutput
from sglang.srt.layers.moe.utils import (
    DeepEPMode,
    get_deepep_config,
    get_moe_runner_backend,
    is_tbo_enabled,
)
from sglang.srt.utils import (
    get_bool_env_var,
    is_blackwell,
    load_json_config,
)


if TYPE_CHECKING:
    from sglang.srt.batch_overlap.single_batch_overlap import CombineOverlapArgs

# DeepEP is optional: the wheel is absent on single-node TP-only hosts, and
# upstream only imports it lazily inside the dispatcher methods
# (``srt/layers/moe/token_dispatcher/deepep.py:52``).  Importing it at module
# scope here made the whole hook package unimportable.  Every use of
# Config/Buffer below sits in a method body, so an absent wheel now surfaces
# only if a DeepEP dispatcher is actually constructed.
try:
    from deep_ep import Config
    from deep_ep.buffer_v2 import BufferV2 as Buffer
except ImportError:  # pragma: no cover - depends on the host wheel set
    Config = None
    Buffer = None
    logging.getLogger(__name__).warning(
        "deep_ep not installed; DeepEP dispatcher hooks registered but unusable"
    )

from enum import Enum, IntEnum, auto

import torch
import torch.distributed as dist

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

# See ``_dispatch_core``: the host-side layout pre-pass looks like dead weight
# (``BufferV2.dispatch`` drops the four layout args). It was suspected of both
# causing and curing ``deep_ep.cpp:410 'recv_num_tokens >= 0 and
# bkcl_notify_dispatch_standard failed'``; neither held -- the assert fires with
# it on and with it off, and the 0.5.8 production dispatcher ran for months with
# all four args at None. Default off (matching 0.5.8); the knob stays so the
# comparison can be redone.
_DISPATCH_LAYOUT_PREPASS = get_bool_env_var(
    "SGLANG_KUNLUN_DEEPEP_DISPATCH_LAYOUT", "false"
)


class DeepEPPDispatchHooks(DispatcherBaseHooks):
    """DeepEPPDispatchHooks"""

    def __call__(self, dispatcher: BaseDispatcher):
        for hook_fun in self.hook_dict.values():
            hook_fun(dispatcher)


class DeepEPNormalDispatchOutput(NamedTuple):
    """DeepEP normal dispatch output."""

    hidden_states: torch.Tensor
    hidden_states_scale: Optional[torch.Tensor]
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    num_recv_tokens_per_expert: List[int]

    @property
    def format(self) -> DispatchOutputFormat:
        """format"""
        return DispatchOutputFormat.DEEPEP_NORMAL


class DeepEPLLDispatchOutput(NamedTuple):
    """DeepEP low latency dispatch output."""

    hidden_states: torch.Tensor
    hidden_states_scale: Optional[torch.Tensor]
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    masked_m: torch.Tensor
    expected_m: int

    @property
    def format(self) -> DispatchOutputFormat:
        """format"""
        return DispatchOutputFormat.DEEPEP_LL


assert isinstance(DeepEPNormalDispatchOutput, DispatchOutput)
assert isinstance(DeepEPLLDispatchOutput, DispatchOutput)


class DeepEPNormalCombineInput(NamedTuple):
    """DeepEP normal combine input."""

    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor

    @property
    def format(self) -> CombineInputFormat:
        """format"""
        return CombineInputFormat.DEEPEP_NORMAL


class DeepEPLLCombineInput(NamedTuple):
    """DeepEP low latency combine input."""

    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor

    @property
    def format(self) -> CombineInputFormat:
        """format"""
        return CombineInputFormat.DEEPEP_LL


assert isinstance(DeepEPNormalCombineInput, CombineInput)
assert isinstance(DeepEPLLCombineInput, CombineInput)


class DeepEPDispatchMode(IntEnum):
    """DeepEPDispatchMode"""
    NORMAL = auto()
    LOW_LATENCY = auto()


# DeepEP low-latency QP contract: ``num_qps_per_rank`` "requires that this
# number equals to the number of local experts" (vendor wheel's own
# ``deep_ep/buffer_v2.py``), and the only channel reaching the runtime is
# ``XSHMEM_QP_NUM_PER_RANK`` -- ``BufferV2.__init__`` never forwards the keyword
# argument to C++. Violating it does not degrade gracefully: xshmem locks the
# value into IBGDA at init while ``init_low_latency_buffer`` raises GlobalConf
# later, the two disagree for the rest of the process, and
# ``kl3_low_latency_combine`` writes to a mis-computed remote address (``axi
# wresp error`` + ``KL_XID64_AXI_ADDR_ERROR``), which needs a platform reboot.
# Rewriting the variable here is too late (IBGDA is already connected), so the
# only useful behaviour is to refuse to start.
def _check_ll_qp_contract(num_experts: int, ep_size: int) -> int:
    """Verify XSHMEM_QP_NUM_PER_RANK == num_experts // ep_size, or raise."""
    if ep_size <= 0 or num_experts <= 0:
        return 0
    expected = num_experts // ep_size
    hint = (
        f"export XSHMEM_QP_NUM_PER_RANK={expected} before starting the process"
        " (the launcher must do it; env.sh must not overwrite it)"
    )
    if num_experts % ep_size:
        raise RuntimeError(
            f"low-latency QP contract: num_experts={num_experts} is not divisible by "
            f"ep_size={ep_size}, so DeepEP low-latency cannot satisfy "
            '"num_qps_per_rank == number of local experts". Use an ep size that '
            "divides the expert count, or run --deepep-mode normal."
        )
    raw = os.environ.get("XSHMEM_QP_NUM_PER_RANK")
    if raw is None:
        raise RuntimeError(
            "low-latency QP contract: XSHMEM_QP_NUM_PER_RANK is unset while "
            f"deepep low-latency is enabled; it must be {expected} "
            f"(num_experts={num_experts} / ep_size={ep_size}). {hint}"
        )
    try:
        actual = int(raw)
    except ValueError as exc:
        raise RuntimeError(
            f"low-latency QP contract: XSHMEM_QP_NUM_PER_RANK={raw!r} is not an int. {hint}"
        ) from exc
    if actual != expected:
        raise RuntimeError(
            f"low-latency QP contract: XSHMEM_QP_NUM_PER_RANK={actual} but the "
            f"low-latency contract requires {expected} "
            f"(num_experts={num_experts} / ep_size={ep_size}). Starting anyway "
            "would build IBGDA queue pairs for the wrong count and fault inside "
            "kl3_low_latency_combine with axi wresp / KL_XID64_AXI_ADDR_ERROR, "
            f"which needs a platform reboot to clear. {hint}."
        )
    return expected


class DeepEPBuffer:
    """DeepEPBuffer

    One buffer can only serve one (hidden_size, num_max_dispatch_tokens_per_rank,
    num_experts): low_latency's recv segmentation, counter/signal offsets and
    ``clean_low_latency_buffer``'s sizing are all functions of num_local_experts, while
    the kernel uses the ``num_experts`` passed at each call (see ``_dispatch_core``).
    Under DSV4.1 DSPARK, target has 384 experts and draft has 128; a singleton buffer
    lets draft reuse the one target built, and dispatch DMAs at misaligned addresses --
    error code=700. So keep one per key, at the cost of the draft one occupying an extra
    chunk of symmetric memory.

    normal mode further splits by ``slot``: each two-batch-overlap sub-batch owns its own.
    Kunlun DeepEP's normal port only keeps the layout of the last dispatch; if two
    sub-batches share one buffer, they will overwrite each other whenever both
    ``dispatch -> combine`` transactions are in flight at once.

    ``slot=0`` is the only slot used when TBO is off; low_latency always stays in slot 0 --
    its ``return_recv_hook`` API is designed to be in-flight anyway, and the LL buffer is
    expensive.
    """

    # (slot, hidden_size, num_max_dispatch_tokens_per_rank, num_experts) -> Buffer
    _buffers: dict = {}
    # How many normal-mode slots to keep; set by ``create_moe_dispatcher_kunlun`` once the
    # sub-batch count is known.
    _num_slots: int = 1
    _dispatch_mode: Optional[DeepEPDispatchMode] = None

    @classmethod
    def set_num_slots(cls, num_slots: int):
        """Declare how many normal-mode buffers to keep (one per TBO sub-batch)."""
        cls._num_slots = max(cls._num_slots, int(num_slots))

    @classmethod
    def get_deepep_buffer(
        cls,
        group: dist.ProcessGroup,
        hidden_size: int,
        param_bytes: int,
        deepep_mode: DeepEPMode,
        num_max_dispatch_tokens_per_rank: int = -1,
        num_experts: int = -1,
        slot: int = 0,
    ):
        """get_deepep_buffer"""
        if deepep_mode == DeepEPMode.AUTO:
            enable_low_latency = cls._dispatch_mode == DeepEPDispatchMode.LOW_LATENCY
            enable_normal = not enable_low_latency
        else:
            enable_normal = deepep_mode.enable_normal()
            enable_low_latency = deepep_mode.enable_low_latency()
        mode_tag = "ll" if enable_low_latency else "normal"
        key = (mode_tag, slot, hidden_size, num_max_dispatch_tokens_per_rank, num_experts)
        buffer = cls._buffers.get(key)
        if buffer is not None:
            return buffer

        num_nvl_bytes, num_rdma_bytes = 0, 0
        if enable_normal:
            hidden_bytes = hidden_size * param_bytes
            for config in (
                DeepEPConfig.get_instance().normal_dispatch_config
                or Buffer.get_dispatch_config(group.size()),
                DeepEPConfig.get_instance().normal_combine_config
                or Buffer.get_combine_config(group.size()),
            ):
                num_nvl_bytes = max(
                    config.get_nvl_buffer_size_hint(hidden_bytes, group.size()),
                    num_nvl_bytes,
                )
                num_rdma_bytes = max(
                    config.get_rdma_buffer_size_hint(hidden_bytes, group.size()),
                    num_rdma_bytes,
                )
        if enable_low_latency:
            # QP count must equal the local expert count; see the note above.
            _check_ll_qp_contract(num_experts, group.size())
            assert num_max_dispatch_tokens_per_rank != -1
            assert num_experts != -1 and num_experts % group.size() == 0
            num_rdma_bytes = max(
                Buffer.get_low_latency_rdma_size_hint(
                    num_max_dispatch_tokens_per_rank,
                    hidden_size,
                    group.size(),
                    num_experts,
                ),
                num_rdma_bytes,
            )

        # We should calculate num_qps_per_rank consistently with DeepEP's test script logic:
        if deepep_mode == DeepEPMode.NORMAL:
            # refer: https://github.com/deepseek-ai/DeepEP/blob/main/tests/test_internode.py#L235
            num_qps_per_rank = DeepEPConfig.get_instance().num_sms
        elif deepep_mode == DeepEPMode.LOW_LATENCY:
            # refer: https://github.com/deepseek-ai/DeepEP/blob/main/tests/test_low_latency.py#L176
            num_qps_per_rank = num_experts // group.size()
        elif deepep_mode == DeepEPMode.AUTO:
            # low-latency and normal mode all need run
            # refer: https://github.com/deepseek-ai/DeepEP/blob/main/tests/test_internode.py#L235
            num_qps_per_rank = max(
                DeepEPConfig.get_instance().num_sms, num_experts // group.size()
            )
        else:
            raise NotImplementedError

        # if not _is_npu:
        total_num_sms = torch.cuda.get_device_properties(
            device="cuda"
        ).multi_processor_count
        if (
            (deepep_mode != DeepEPMode.LOW_LATENCY)
            and not is_tbo_enabled()
            and (DeepEPConfig.get_instance().num_sms < total_num_sms // 2)
        ):
            logger.warning(
                f"Only use {DeepEPConfig.get_instance().num_sms} SMs for DeepEP communication. "
                f"This may result in highly suboptimal performance. "
                f"Consider using --deepep-config to change the behavior."
            )
        
        buffer = Buffer(
            group,
            num_nvl_bytes,
            num_rdma_bytes,
            low_latency_mode=enable_low_latency,
            num_qps_per_rank=num_qps_per_rank,
            # TODO can be false when unneeded
            allow_mnnvl=True,
            num_experts=num_experts,
        )
        cls._buffers[key] = buffer
        logger.info(
            "Initialized DeepEP buffer: ep_size=%s mode=%s slot=%s hidden_size=%s "
            "num_max_dispatch_tokens_per_rank=%s num_experts=%s "
            "num_local_experts=%s num_qps_per_rank=%s total_buffers=%s",
            group.size(),
            deepep_mode,
            slot,
            hidden_size,
            num_max_dispatch_tokens_per_rank,
            num_experts,
            num_experts // group.size() if num_experts > 0 else -1,
            num_qps_per_rank,
            len(cls._buffers),
        )

        # ``Buffer.__init__`` performs an all_gather_object, so all ranks must build the
        # same set of buffers at the same program point. Build the remaining sub-batch
        # slots all at once here rather than lazily on their first dispatch -- otherwise
        # the ranks' call sites would diverge and the collective would hang.
        if slot == 0 and enable_normal:
            for extra_slot in range(1, cls._num_slots):
                cls.get_deepep_buffer(
                    group,
                    hidden_size,
                    param_bytes,
                    deepep_mode,
                    num_max_dispatch_tokens_per_rank,
                    num_experts,
                    slot=extra_slot,
                )

        return buffer

    @classmethod
    def clean_buffer(cls):
        """clean_buffer: clear each buffer according to its own key's sizing; they must not be mixed."""
        for (
            _mode_tag,
            _slot,
            hidden_size,
            num_max_dispatch_tokens_per_rank,
            num_experts,
        ), buffer in cls._buffers.items():
            if not buffer.low_latency_mode:
                continue
            buffer.clean_low_latency_buffer(
                num_max_dispatch_tokens_per_rank,
                hidden_size,
                num_experts,
            )

    @classmethod
    def set_dispatch_mode_as_normal(cls):
        """set_dispatch_mode_as_normal"""
        cls._dispatch_mode = DeepEPDispatchMode.NORMAL

    @classmethod
    def set_dispatch_mode_as_low_latency(cls):
        """set_dispatch_mode_as_low_latency"""
        if cls._dispatch_mode == DeepEPDispatchMode.NORMAL:
            cls.clean_buffer()
        cls._dispatch_mode = DeepEPDispatchMode.LOW_LATENCY

    @classmethod
    def set_dispatch_mode(cls, mode: DeepEPMode):
        """set_dispatch_mode"""
        if mode.is_low_latency():
            cls.set_dispatch_mode_as_low_latency()
        elif mode.is_normal():
            cls.set_dispatch_mode_as_normal()
        else:
            raise Exception("unsupported mode")


@plugin_hook(
    "sglang.srt.layers.moe.token_dispatcher.deepep.DeepEPConfig",
    type=HookType.REPLACE,
)
class DeepEPConfig(BaseDispatcherConfig):
    """Kunlun DeepEP dispatcher configuration."""
    _instance = None

    def __init__(self):
        config_str = get_deepep_config()
        if config_str:
            config_parsed = load_json_config(config_str)
            if torch.distributed.get_rank() == 0:
                logger.info(f"Use DeepEP Config: {config_parsed}")
            config_dispatch = config_parsed["normal_dispatch"]
            config_combine = config_parsed["normal_combine"]

            self.normal_dispatch_config = Config(**config_dispatch)
            self.normal_combine_config = Config(**config_combine)

            assert config_dispatch["num_sms"] == config_combine["num_sms"]
            self.num_sms = config_dispatch["num_sms"]
        else:
            self.normal_dispatch_config = None
            self.normal_combine_config = None
            self.num_sms = Buffer.num_sms

    @classmethod
    def get_instance(cls):
        """get_instance"""
        if cls._instance is None:
            cls._instance = DeepEPConfig()
        return cls._instance


def _attn_cp_size() -> int:
    """Return prefill context-parallel width (1 when CP is inactive)."""
    try:
        from sglang.srt.runtime_context import get_parallel

        return int(getattr(get_parallel(), "attn_cp_size", 1) or 1)
    except Exception:
        return 1


class _DeepEPDispatcherImplBase:
    """_DeepEPDispatcherImplBase"""
    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        router_topk: int,
        permute_fusion: bool,
        num_experts: int,
        num_local_experts: int,
        hidden_size: int,
        params_dtype: torch.dtype,
        deepep_mode: DeepEPMode,
        buffer_slot: int = 0,
    ):
        """__init__"""
        self.group = group
        self.router_topk = router_topk
        self.permute_fusion = permute_fusion
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.hidden_size = hidden_size
        self.params_dtype = params_dtype
        self.deepep_mode = deepep_mode
        # Which normal-mode DeepEP buffer this impl uses; one per TBO sub-batch.
        self.buffer_slot = buffer_slot

        self.params_bytes = 2
        # A large value will lead to large memory occupation, thus users should change it accordingly
        self.num_max_dispatch_tokens_per_rank = (
            envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
        )
        # DeepEP internode_ll dispatch uses FINISHED_SUM_TAG=1024
        # and the logic requires num-tokens-sent-from-one-rank-to-another-rank less than it
        assert self.num_max_dispatch_tokens_per_rank <= 1024

        self.handle = None

        self.quant_config: Optional[dict] = None

        self.overlap_args: Optional[CombineOverlapArgs] = None
        self.meta_overlap_args: Optional[dict] = None

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        """dispatch_a"""
        raise NotImplementedError

    def dispatch_b(self, *args, **kwargs):
        """dispatch_b"""
        raise NotImplementedError

    def combine_a(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        """combine_a"""
        raise NotImplementedError

    def combine_b(self, *args, **kwargs):
        """combine_b"""
        raise NotImplementedError

    def _get_buffer(self):
        """_get_buffer"""
        raise NotImplementedError

    def set_quant_config(self, quant_config: dict) -> None:
        """set_quant_config"""
        self.quant_config = quant_config

    def set_overlap_args(
        self, combine_overlap_args: CombineOverlapArgs, meta_overlap_args: dict
    ) -> None:
        """set_overlap_args"""
        self.overlap_args = combine_overlap_args
        self.meta_overlap_args = meta_overlap_args

    def clear_overlap_args(self) -> None:
        """clear_overlap_args"""
        self.overlap_args = None
        self.meta_overlap_args = None


class _DeepEPDispatcherImplNormal(_DeepEPDispatcherImplBase):
    """_DeepEPDispatcherImplNormal"""
    def __init__(self, async_finish: bool, **kwargs):
        super().__init__(**kwargs)

        self.async_finish = async_finish
        self.src2dst = None
        self.quant_config = {}

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        """dispatch_a"""
        topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids
        self._normal_orig_num_tokens = hidden_states.shape[0]
        if self._normal_orig_num_tokens == 0:
            hidden_states = hidden_states.new_zeros((1, hidden_states.shape[1]))
            topk_ids = topk_ids.new_zeros((1, topk_ids.shape[1]))
            topk_weights = topk_weights.new_zeros((1, topk_weights.shape[1]))
        else:
            # A chunk smaller than the CP width leaves the other ranks with an
            # empty shard; the vendor's notify then reports a negative token
            # count and every prefill rank dies with `deep_ep.cpp:410
            # bkcl_notify_dispatch_standard failed` (measured on
            # `#new-seq: N, #new-token: 1` batches). Repeat rows up to the CP
            # width and slice them back in combine_b. Repetition keeps the
            # routed ids valid, unlike the zero pad above.
            cp_size = _attn_cp_size()
            if cp_size > 1 and self._normal_orig_num_tokens < cp_size:
                from sglang_kunlun.hooks.layers.moe.cp_tiny_batch import (
                    pad_to_cp,
                    pad_topk_to_cp,
                )

                hidden_states, _ = pad_to_cp(hidden_states, cp_size)
                topk_ids, topk_weights, _ = pad_topk_to_cp(
                    topk_ids, topk_weights, cp_size
                )

        import kunlun_ops
        # `.to()` returns self when the dtype already matches, so a router that
        # produces int32 costs nothing here; the cast only fires for dtypes that
        # would otherwise be re-converted on every layer of every forward.
        if topk_ids.dtype is not torch.int32:
            topk_ids = topk_ids.to(torch.int32)
        num_tokens, hidden_size = hidden_states.shape
        hidden_states_int8 = torch.empty(
                num_tokens,
                hidden_size,
                device='cuda',
                dtype=torch.int8
        )
        hidden_states_scale = torch.empty(
                num_tokens,
                1,
                device='cuda',
                dtype=torch.float32,
        ) # can't be col major
        if num_tokens > 0:
            # `force_sdnn=True` is what the 0.5.8 dispatch used for the same
            # per-token int8 quant (`compressed_tensors_moe.py:2820` in
            # `apply_deepep_ll`). Without it the vendor op takes its generic
            # elementwise path, which the trace shows as
            # `xpuops3::infer_quant2d_smallm` on every layer of every step;
            # 0.5.8's trace is dominated by `infer_quant2d_bigm` (14.5k launches
            # against our 90, at matched load) because sdnn selects the
            # matrix-unit variant. Same values, different engine.
            kunlun_ops.quant2d(
                hidden_states,
                hidden_states_int8,
                hidden_states_scale,
                force_sdnn=True,
            )
        x_to_dispatch = (hidden_states_int8, hidden_states_scale)
        hidden_states = x_to_dispatch
        
        previous_event = Buffer.capture() if self.async_finish else None
        return hidden_states, topk_ids, topk_weights, previous_event

    def dispatch_b(self, hidden_states, topk_ids, topk_weights, previous_event):
        """dispatch_b"""
        if topk_weights.dtype != torch.float32:
            topk_weights = topk_weights.to(torch.float32)
        (
            hidden_states,
            topk_ids,
            topk_weights,
            num_recv_tokens_per_expert,
            event,
        ) = self._dispatch_core(hidden_states, topk_ids, topk_weights, previous_event)
        event.current_stream_wait() if self.async_finish else ()

        if isinstance(hidden_states, tuple):
            hidden_states, hidden_states_scale = hidden_states
        else:
            hidden_states_scale = None

        return DeepEPNormalDispatchOutput(
            hidden_states,
            hidden_states_scale,
            topk_ids,
            topk_weights,
            num_recv_tokens_per_expert,
        )

    def _dispatch_core(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        previous_event,
    ):
        """_dispatch_core"""
        buffer = self._get_buffer()

        # The vendor `BufferV2.dispatch` DROPS all four layout arguments
        # (`deep_ep/buffer_v2.py:539-553` forwards only x/scales/topk/num_experts
        # to `runtime.dispatch`), so the host-side pre-pass changes nothing about
        # what the runtime computes -- it only adds one comm-stream kernel and
        # replaces `previous_event` with the layout's event. The 0.5.8 fork's
        # effective dispatcher (`sgl_kernel/patch/.../deepep.py:467-470`) left all
        # four as None and ran this load for months; `num_experts` reaches the
        # runtime from `Buffer.__init__` either way.
        #
        # Keeping the pre-pass is what the tail deadlock at ~196/200 requests
        # points at (py-spy: `buffer_v2.py:545` inside `runtime.dispatch`, both
        # roles silent, no OOM, no traceback), so it is off by default now. Set
        # `SGLANG_KUNLUN_DEEPEP_DISPATCH_LAYOUT=1` to restore it; the assertion it
        # was added for (`deep_ep.cpp:410 bkcl_notify_dispatch_standard failed`)
        # is the symptom to watch for if it is needed again.
        num_tokens_per_rank = None
        num_tokens_per_rdma_rank = None
        num_tokens_per_expert = None
        is_token_in_rank = None
        if _DISPATCH_LAYOUT_PREPASS:
            (
                num_tokens_per_rank,
                num_tokens_per_rdma_rank,
                num_tokens_per_expert,
                is_token_in_rank,
                previous_event,
            ) = buffer.get_dispatch_layout(
                topk_ids,
                self.num_experts,
                previous_event=previous_event,
                async_finish=self.async_finish,
                allocate_on_comm_stream=previous_event is not None,
            )

        # FIXME: `handle` should be transmitted with tokens from dispatch to combine.
        # However, doing this would incur an unknown synchronization error, but keeping
        # `handle` as a member variable works.
        (
            recv_x,
            recv_topk_ids,
            recv_topk_weights,
            num_recv_tokens_per_expert,
            self.handle,
            event,
        ) = buffer.dispatch(
            x,
            topk_idx=topk_ids,
            topk_weights=topk_weights,
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            previous_event=previous_event,
            async_finish=self.async_finish,
            allocate_on_comm_stream=(previous_event is not None) and self.async_finish,
            expert_alignment=128,
            config=DeepEPConfig.get_instance().normal_dispatch_config,
        )
        get_global_expert_distribution_recorder().on_deepep_dispatch_normal(
            num_recv_tokens_per_expert,
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            num_tokens_per_expert=num_tokens_per_expert,
        )

        return (
            recv_x,
            recv_topk_ids,
            recv_topk_weights,
            num_recv_tokens_per_expert,
            event,
        )

    def combine_a(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        """combine_a"""
        output = hidden_states

        previous_event = Buffer.capture() if self.async_finish else None
        return output, previous_event

    def combine_b(self, output, previous_event):
        """combine_b"""
        hidden_states, event = self._combine_core(output, previous_event)
        event.current_stream_wait() if self.async_finish else ()
        self.handle = None
        self.src2dst = None
        orig = getattr(self, "_normal_orig_num_tokens", None)
        if orig == 0:
            hidden_states = hidden_states[:0]
        elif orig is not None and hidden_states.shape[0] > orig:
            # drop the rows repeated for a micro batch (see dispatch_a)
            hidden_states = hidden_states[:orig]
        return hidden_states

    def _combine_core(self, x: torch.Tensor, previous_event):
        """_combine_core"""
        buffer = self._get_buffer()
        combined_x, _, event = buffer.combine(
            x,
            self.handle,
            async_finish=self.async_finish,
            previous_event=previous_event,
            allocate_on_comm_stream=previous_event is not None,
            config=DeepEPConfig.get_instance().normal_combine_config,
        )
        return combined_x, event

    def _get_buffer(self):
        """_get_buffer"""
        DeepEPBuffer.set_dispatch_mode_as_normal()

        return DeepEPBuffer.get_deepep_buffer(
            self.group,
            self.hidden_size,
            self.params_bytes,
            self.deepep_mode,
            self.num_max_dispatch_tokens_per_rank,
            self.num_experts,
            slot=self.buffer_slot,
        )


class _DeepEPDispatcherImplLowLatency(_DeepEPDispatcherImplBase):
    """_DeepEPDispatcherImplLowLatency"""
    def __init__(self, return_recv_hook: bool, **kwargs):
        super().__init__(**kwargs)

        """
        num_max_dispatch_tokens_per_rank: the actual batch size in the decoding engine should be less than 256
        https://github.com/deepseek-ai/DeepEP?tab=readme-ov-file#example-use-in-inference-decoding
        """
        self.return_recv_hook = return_recv_hook
        self.device_module = torch.get_device_module()
        self.quant_config = {}
        buffer = self._get_buffer()

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        """dispatch_a"""
        buffer = self._get_buffer()
        topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids

        if hidden_states.dtype is torch.float16:
            hidden_states = hidden_states.to(torch.bfloat16)

        # KUNLUN_LL_IDLE_PAD: the native low_latency dispatch/combine faults -714 when a
        # dp-attention DP rank is idle (0 tokens). Pad to a single dummy token so this rank
        # still joins the collective with a valid shape; combine_b drops the dummy row.
        self._ll_orig_num_tokens = hidden_states.shape[0]
        if self._ll_orig_num_tokens == 0:
            hidden_states = hidden_states.new_zeros((1, hidden_states.shape[1]))
            topk_ids = topk_ids.new_zeros((1, topk_ids.shape[1]))
            topk_weights = topk_weights.new_zeros((1, topk_weights.shape[1]))

        expected_m = (
            hidden_states.shape[0] * buffer.group_size * topk_ids.shape[1]
            + self.num_experts
        ) // self.num_experts
        hidden_states, masked_m, hook = self._dispatch_core(
            hidden_states,
            topk_ids,
        )
        return (
            hidden_states,
            topk_ids,
            topk_weights,
            masked_m,
            expected_m,
            hook,
        )

    def dispatch_b(
        self,
        hidden_states,
        topk_ids,
        topk_weights,
        masked_m,
        expected_m,
        hook,
    ):
        """dispatch_b"""
        hook() if self.return_recv_hook else () #event.current_stream_wait()

        get_global_expert_distribution_recorder().on_deepep_dispatch_low_latency(
            masked_m
        )

        if isinstance(hidden_states, tuple):
            hidden_states, hidden_states_scale = hidden_states
        else:
            hidden_states_scale = None

        deepep_output = DeepEPLLDispatchOutput(
            hidden_states,
            hidden_states_scale,
            topk_ids,
            topk_weights,
            masked_m,
            expected_m,
        )
        return deepep_output

    def _dispatch_core(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
    ):
        """_dispatch_core"""
        use_nvfp4 = use_fp8 = False
        input_global_scale = self.quant_config.get("input_global_scale", None)
        if input_global_scale is not None:
            use_nvfp4 = True
        elif not envs.SGLANG_DEEPEP_BF16_DISPATCH.get():
            use_fp8 = True

        buffer = self._get_buffer()
        packed_recv_hidden, self.packed_recv_count, self.handle, _, hook = (
            buffer.low_latency_dispatch(
                hidden_states,
                topk_ids,
                self.num_max_dispatch_tokens_per_rank,
                self.num_experts,
                use_fp8=use_fp8,
                async_finish=not self.return_recv_hook,
                return_recv_hook=self.return_recv_hook,
            )
        )
        return packed_recv_hidden, self.packed_recv_count, hook

    def combine_a(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        """combine_a"""
        hidden_states, hook = self._combine_core(
            hidden_states,
            topk_ids,
            topk_weights,
        )
        return hidden_states, hook

    def combine_b(self, hidden_states, hook):
        """combine_b"""
        overlap_args = self.overlap_args
        if overlap_args is not None:
            overlap_args.stream.wait_stream(self.device_module.current_stream())

        hook() if self.return_recv_hook else () #event.current_stream_wait()

        if overlap_args is not None:
            self.device_module.current_stream().wait_stream(overlap_args.stream)

        # KUNLUN_LL_IDLE_PAD: drop the dummy row added for an idle rank in dispatch_a.
        if getattr(self, "_ll_orig_num_tokens", None) == 0:
            hidden_states = hidden_states[:0]
        return hidden_states

    def _combine_core(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        """_combine_core"""
        buffer = self._get_buffer()
        overlap_args = self.overlap_args
        meta_overlap_args = self.meta_overlap_args

        ctx = nullcontext()
        if overlap_args is not None:
            overlap_args.stream.wait_event(overlap_args.wait_event)
            ctx = torch.cuda.stream(overlap_args.stream)

            if is_blackwell():
                overlap_args_dict = dict(
                    overlap=overlap_args.overlap,
                    src_signals=overlap_args.signal,
                    src_signal_expect_value=overlap_args.threshold,
                )
            else:
                overlap_args_dict = dict(
                    overlap=overlap_args.overlap,
                    packed_recv_count=self.packed_recv_count,
                    comp_signal=overlap_args.signal,
                    block_m=meta_overlap_args["block_m"],
                    threshold=meta_overlap_args["threshold"],
                    num_sms=overlap_args.num_sms,
                )
        else:
            overlap_args_dict = {}

        with ctx:
            combined_hidden_states, _, hook = buffer.low_latency_combine(
                x=hidden_states,
                topk_idx=topk_ids,
                topk_weights=topk_weights,
                handle=self.handle,
                async_finish=not self.return_recv_hook,
                return_recv_hook=self.return_recv_hook,
                **overlap_args_dict,
            )

        self.packed_recv_count = self.handle = None
        return combined_hidden_states, hook

    def _get_buffer(self):
        """_get_buffer"""
        DeepEPBuffer.set_dispatch_mode_as_low_latency()
        return DeepEPBuffer.get_deepep_buffer(
            self.group,
            self.hidden_size,
            self.params_bytes,
            self.deepep_mode,
            self.num_max_dispatch_tokens_per_rank,
            self.num_experts,
        )


@dataclass
class _Stage(Enum):
    INITIAL = auto()
    AFTER_DISPATCH_A = auto()
    AFTER_DISPATCH_B = auto()
    AFTER_COMBINE_A = auto()


@plugin_hook(
    "sglang.srt.layers.moe.token_dispatcher.deepep.DeepEPDispatcher",
    type=HookType.REPLACE,
)
class DeepEPDispatcher(BaseDispatcher):
    """Kunlun DeepEP dispatcher implementation."""
    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        router_topk: int,
        permute_fusion: bool = False,
        num_experts: int = None,
        num_local_experts: int = None,
        hidden_size: int = None,
        params_dtype: torch.dtype = None,
        deepep_mode: DeepEPMode = DeepEPMode.AUTO,
        async_finish: bool = False,
        return_recv_hook: bool = False,
        buffer_slot: int = 0,
        # 0.5.23: ``MaybeTboDeepEPDispatcher.__init__`` always forwards
        # ``runner_backend=`` to ``DeepEPDispatcher`` on the deepep path
        # (``two_batch_overlap.py:1164``), so a replacement class that does not
        # accept it is a TypeError at MoE construction on every deepep boot.
        # Upstream threads it into the impls' ``common_kwargs``, but nothing on
        # the DeepEP path reads it back (only the flashinfer dispatchers do), so
        # keep it on the wrapper and out of the Kunlun impls' kwargs.
        runner_backend=None,
    ):
        super().__init__()

        self.deepep_mode = deepep_mode
        self.runner_backend = runner_backend

        common_kwargs = dict(
            group=group,
            router_topk=router_topk,
            permute_fusion=permute_fusion,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            params_dtype=params_dtype,
            deepep_mode=deepep_mode,
            buffer_slot=buffer_slot,
        )

        # KUNLUN_LL_NORMAL_FALLBACK: stash kwargs so we can lazily build the NORMAL dispatcher even when
        # --deepep-mode low_latency was requested (Kunlun native low_latency_combine faults
        # -714 on dp-attention idle ranks; we fall back to idle-tolerant NORMAL).
        self._normal_common_kwargs = common_kwargs
        self._normal_async_finish = async_finish
        self._normal_dispatcher = None
        self._low_latency_dispatcher = None
        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher = _DeepEPDispatcherImplLowLatency(
                return_recv_hook=return_recv_hook,
                **common_kwargs,
            )
        if self.deepep_mode.enable_normal():
            self._normal_dispatcher = _DeepEPDispatcherImplNormal(
                async_finish=async_finish,
                **common_kwargs,
            )

        self._stage = _Stage.INITIAL
        self._deepep_dispatch_hooks = DeepEPPDispatchHooks()

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ) -> DispatchOutput:
        """dispatch"""
        self.dispatch_a(hidden_states, topk_output)
        if self._deepep_dispatch_hooks is not None:
            self._deepep_dispatch_hooks(self)
        ret = self.dispatch_b()
        return ret

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        """dispatch_a"""
        self._update_stage(_Stage.INITIAL, _Stage.AFTER_DISPATCH_A)
        inner_state = self._get_impl().dispatch_a(
            hidden_states=hidden_states,
            topk_output=topk_output,
        )
        self._dispatch_intermediate_state = inner_state

    def dispatch_b(self):
        """dispatch_b"""
        self._update_stage(_Stage.AFTER_DISPATCH_A, _Stage.AFTER_DISPATCH_B)
        inner_state = self._dispatch_intermediate_state
        del self._dispatch_intermediate_state
        return self._get_impl().dispatch_b(*inner_state)

    def combine(
        self,
        combine_input: CombineInput,
    ) -> torch.Tensor:
        """combine"""
        self.combine_a(combine_input)
        ret = self.combine_b()
        return ret

    def combine_a(
        self,
        combine_input: CombineInput,
    ):
        """combine_a"""
        hidden_states, topk_ids, topk_weights = combine_input
        self._update_stage(_Stage.AFTER_DISPATCH_B, _Stage.AFTER_COMBINE_A)
        inner_state = self._get_impl().combine_a(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )
        self._combine_intermediate_state = inner_state

    def combine_b(self):
        """combine_b"""
        self._update_stage(_Stage.AFTER_COMBINE_A, _Stage.INITIAL)
        inner_state = self._combine_intermediate_state
        del self._combine_intermediate_state
        return self._get_impl().combine_b(*inner_state)

    def _ensure_normal_dispatcher(self) -> _DeepEPDispatcherImplBase:
        """KUNLUN_LL_NORMAL_FALLBACK: lazily build the NORMAL dispatcher (not created when mode==low_latency)."""
        if self._normal_dispatcher is None:
            self._normal_dispatcher = _DeepEPDispatcherImplNormal(
                async_finish=self._normal_async_finish,
                **self._normal_common_kwargs,
            )
        return self._normal_dispatcher

    def set_buffer_slot(self, slot: int):
        """Pick which normal-mode DeepEP buffer this dispatcher uses.

        Called once per TBO sub-batch from the dispatcher construction site, so
        that the two in-flight ``dispatch -> combine`` transactions do not share
        normal-mode buffer state. Also updates the stashed kwargs used by the
        lazy ``_ensure_normal_dispatcher`` path.
        """
        self._normal_common_kwargs["buffer_slot"] = slot
        if self._normal_dispatcher is not None:
            self._normal_dispatcher.buffer_slot = slot

    def _get_impl(self) -> _DeepEPDispatcherImplBase:
        """_get_impl"""
        # KUNLUN_AUTO_DECODE_LL (port of kimi 0.5.19 commit e6b094968df82): route by phase.
        # Pure NORMAL mode always uses the normal dispatcher. AUTO MUST use the capturable LL
        # path for decode -- NORMAL dispatch calls bkcl_notify_dispatch_standard (dynamic,
        # blocking) which DEADLOCKS inside the decode CUDA-graph capture -> notify_dispatch
        # timeout -- and the normal path for prefill/extend. The previous
        # ``if self.deepep_mode.enable_normal()`` sent AUTO (enable_normal() is True) down the
        # normal path unconditionally, so decode-graph capture hung. Idle DP ranks under
        # dp-attention are handled by the 1-token padding in the LL impl above.
        if self.deepep_mode == DeepEPMode.NORMAL:
            return self._ensure_normal_dispatcher()
        is_extend_in_batch = get_is_extend_in_batch()
        resolved_deepep_mode = self.deepep_mode.resolve(is_extend_in_batch)
        if resolved_deepep_mode == DeepEPMode.NORMAL:
            return self._ensure_normal_dispatcher()
        elif resolved_deepep_mode == DeepEPMode.LOW_LATENCY:
            return self._low_latency_dispatcher
        else:
            raise ValueError(f"Invalid deepep_mode: {self.deepep_mode}")

    def _update_stage(self, old_stage, new_stage):
        """_update_stage"""
        assert self._stage == old_stage
        self._stage = new_stage

    def set_quant_config(self, quant_config: dict):
        """set_quant_config"""
        super().set_quant_config(quant_config)
        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher.set_quant_config(quant_config)
        if self.deepep_mode.enable_normal():
            self._normal_dispatcher.set_quant_config(quant_config)

    def set_overlap_args(
        self, combine_overlap_args: CombineOverlapArgs, meta_overlap_args: dict
    ):
        """set_overlap_args"""
        super().set_overlap_args(combine_overlap_args, meta_overlap_args)
        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher.set_overlap_args(
                combine_overlap_args, meta_overlap_args
            )
        if self.deepep_mode.enable_normal():
            self._normal_dispatcher.set_overlap_args(
                combine_overlap_args, meta_overlap_args
            )

    def clear_overlap_args(self):
        """clear_overlap_args"""
        super().clear_overlap_args()
        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher.clear_overlap_args()
        if self.deepep_mode.enable_normal():
            self._normal_dispatcher.clear_overlap_args()

    def register_deepep_dispatch_hook(self, hook):
        """register_deepep_dispatch_hook"""
        return self._deepep_dispatch_hooks.register_hook(hook)
