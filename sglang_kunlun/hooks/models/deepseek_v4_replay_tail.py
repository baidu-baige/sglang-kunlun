"""Kunlun hook for the decoder bounded-replay tail under prefill CP.

Upstream ``DecoderReplayTail`` (``models/deepseek_v4_replay_tail.py``) sizes its
row buckets by ``SWA_WINDOW`` and refuses to capture when the tail carries CP
metadata (``plan`` returns False on ``tail.cp_metadata is not None``).  Under
prefill CP every request's SWA tail is interleaved across ranks, so a rank
holds ``ceil(SWA_WINDOW / cp_size)`` rows per request; the bucket step, the
MoE row bound and the warm gate all have to be re-sized accordingly, and the
captured/replayed tail has to bind the graph-owned local row count onto the CP
metadata the MoE dispatch reads.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Tuple

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)


def _prefill_tail_graph_enabled() -> bool:
    """Whether Kunlun's prefill late-layer tail graph is enabled."""
    return os.environ.get("SGLANG_KUNLUN_PREFILL_TAIL_GRAPH", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _tail_graph_debug_enabled() -> bool:
    """Whether tail-graph debug logging is enabled; independent of feature gate."""
    return os.environ.get("SGLANG_KUNLUN_DEBUG_TAIL_GRAPH", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


@plugin_hook(
    "sglang.srt.model_executor.runner.row_bucket_graph_runner.RowBucketGraphRunner.ready",
    type=HookType.REPLACE,
)
def ready_kunlun(self, num_tokens: int, floor: Optional[int] = None) -> bool:
    """Whether graphs may run from this step on; every extend forward reports
    its token count here. Kernels that size cached workspaces lazily by row
    count reallocate them on a bigger step, which would leave earlier captures
    reading freed memory; a full prefill chunk has grown them all.

    ``floor`` lowers the warm threshold (e.g. for CP, whose chunks are sized
    by ``max_prefill_tokens`` rather than ``chunked_prefill_size``).
    """
    if not self._warm:
        from sglang.srt.runtime_context import get_schedule

        chunk = get_schedule().chunked_prefill_size
        if not chunk or chunk <= 0:
            chunk = 8192
        if floor is not None and floor > 0:
            chunk = min(chunk, floor)
        self._warm = num_tokens >= chunk
    return self._warm


@plugin_hook(
    "sglang.srt.models.deepseek_v4_replay_tail.DecoderReplayTail.maybe_create",
    type=HookType.REPLACE,
)
def maybe_create_kunlun(cls, model: torch.nn.Module):
    """Sized the tail buckets for prefill CP's interleaved SWA rows."""
    if not _prefill_tail_graph_enabled():
        if _tail_graph_debug_enabled():
            logger.info(
                "[tail-graph-debug] decoder tail graph disabled by SGLANG_KUNLUN_PREFILL_TAIL_GRAPH=0"
            )
        return None
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.deepseek_v4_backend import SWA_WINDOW
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.utils import is_cuda

    max_rows = envs.SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS.get()
    if not (
        model.tail_writes_source_kv
        and is_cuda()
        and max_rows > 0
        # Borrowed graph-pool storage forbids capturing mid-serving.
        and not envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.get()
    ):
        return None

    cp_size = max(1, int(get_parallel().attn_cp_size))
    # Under prefill CP every request's SWA tail is interleaved across ranks,
    # so a rank holds ceil(SWA_WINDOW / cp_size) rows per request.
    row_step = (
        max(1, (SWA_WINDOW + cp_size - 1) // cp_size)
        if cp_size > 1
        else SWA_WINDOW
    )
    if cp_size > 1:
        max_rows = max_rows - max_rows % row_step
    if _tail_graph_debug_enabled():
        logger.info(
            "[tail-graph-debug] decoder tail graph enabled: cp_size=%s row_step=%s "
            "max_rows=%s layers=%s..%s",
            cp_size,
            row_step,
            max_rows,
            model.late_layer_start,
            model.end_layer,
        )
    return cls(
        model=model,
        layer_ids=range(model.late_layer_start, model.end_layer),
        row_step=row_step,
        max_rows=max_rows,
    )


@plugin_hook(
    "sglang.srt.models.deepseek_v4_replay_tail.DecoderReplayTail._can_capture_moe_bound",
    type=HookType.REPLACE,
)
def can_capture_moe_bound_kunlun(forward_batch) -> bool:
    """CP routes the MoE bound through the CP strategy's local count; the tail
    body binds that to the graph-owned ``num_token_non_padded`` scalar (see
    ``_layer_stack``), so it is safe to capture."""
    if (
        forward_batch.attn_cp_metadata is not None
        and forward_batch.forward_mode.is_context_parallel_extend()
    ):
        return True
    # Only these two count domains have graph-owned replay buffers.
    bound = forward_batch.moe_num_token_non_padded()
    return (
        bound is None
        or bound is forward_batch.num_token_non_padded
        or (
            forward_batch.attn_tp_sequence_sharded
            and bound is forward_batch.global_num_token_non_padded
        )
    )


@plugin_hook(
    "sglang.srt.models.deepseek_v4_replay_tail.DecoderReplayTail.plan",
    type=HookType.REPLACE,
)
def plan_kunlun(
    self,
    tail,
    *,
    forward_batch,
    num_tokens: int,
    tail_in_graph: bool,
) -> Tuple[bool, Optional[List[int]]]:
    """Whether this step uses a tail graph and, under DP attention, every rank's
    tail rows; also feeds the warm gate."""
    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
        is_unified_kv_triton,
    )
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
    from sglang.srt.runtime_context import get_parallel, get_schedule

    if not _prefill_tail_graph_enabled():
        return False, None
    dp = get_parallel().attn_dp_size > 1
    if not (tail is not None or (dp and forward_batch.is_extend_in_batch)):
        return False, None
    if forward_batch.dp_spec_prefill_coordination_applied:
        return False, None
    cp_size = max(1, int(get_parallel().attn_cp_size))
    scattered = self._scattered_dp(
        tail,
        tail_in_graph=tail_in_graph,
        forward_batch=forward_batch,
        num_tokens=num_tokens,
    )
    # ``num_tokens`` is a rank's CP-local row count; convert it back to the
    # global token count the warm gate is sized against.
    warm_tokens = num_tokens * cp_size if cp_size > 1 else num_tokens
    if scattered is not None:
        self.runner.ready(scattered[0] * cp_size)
    else:
        counts = forward_batch.global_num_tokens_cpu
        if dp and counts:
            self.runner.ready(max(counts))
        else:
            self.runner.ready(
                warm_tokens,
                floor=(
                    get_schedule().max_prefill_tokens if cp_size > 1 else None
                ),
            )
    # A CP tail block must fill the row bucket exactly: its local row count
    # is a multiple of the per-request local tail (SWA_WINDOW / cp_size).
    # A short request whose tail is smaller than one window would otherwise
    # pad the bucket and the SWA store would write the wrong row count.
    if (
        tail is not None
        and tail.cp_metadata is not None
        and tail.positions.shape[0] % self.runner.row_step != 0
    ):
        return False, None
    if (
        tail_in_graph
        or get_is_capture_mode()
        or is_unified_kv_triton()
        or get_global_expert_distribution_recorder().recording
        or not self.runner.warm
        or not self._can_capture_moe_bound(forward_batch)
    ):
        return False, None
    if not dp:
        return (
            tail is not None
            and self.runner.bucket_rows(tail.positions.shape[0]) is not None,
            None,
        )
    if scattered is not None:
        _, dp_rows, can_replay = scattered
    elif get_moe_a2a_backend().is_none() and forward_batch.is_extend_in_batch:
        dp_rows = forward_batch.global_late_layer_num_tokens_cpu
        can_replay = forward_batch.global_late_layer_tail_graph_compatible
    else:
        return False, None
    # A live decode rank has no prefill tail. Fall back on every rank so
    # that it keeps its rows and the tail collectives still agree.
    if (
        not can_replay
        or dp_rows is None
        or self.runner.bucket_rows(max(dp_rows)) is None
    ):
        return False, None
    return True, dp_rows


@plugin_hook(
    "sglang.srt.models.deepseek_v4_replay_tail.DecoderReplayTail._layer_stack",
    type=HookType.REPLACE,
)
def layer_stack_kunlun(
    self,
    state,
    *,
    positions: torch.Tensor,
    input_ids: torch.Tensor,
    input_ids_global: torch.Tensor,
    forward_batch,
    capture_dspark: bool,
):
    """The graphs' body; mirrors the model loop past the tail switch."""
    from contextlib import nullcontext

    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        Phase,
        check_cuda_graph_backend,
    )
    from sglang.srt.models import deepseek_v4_boundary as hc_boundary

    model = self._model
    aux: List[torch.Tensor] = []
    cp_metadata = getattr(forward_batch, "attn_cp_metadata", None)
    if (
        cp_metadata is not None
        and forward_batch.forward_mode.is_context_parallel_extend()
        and getattr(cp_metadata, "moe_local_token_count", None) is None
    ):
        # The captured/replayed tail reads the graph-owned local row count.
        cp_metadata.moe_local_token_count = forward_batch.num_token_non_padded
    residual_batch.start(forward_batch)
    hidden_states = residual_batch.set_written(state, forward_batch)
    try:
        for i in self._layer_ids:
            layer = model.layers[i]
            assert layer.engram is None
            if capture_dspark and i in model.dspark_layers_to_capture:
                call = hc_boundary.LayerCall(input_ids, input_ids_global)
                next_boundary = (
                    hc_boundary.HcRead(layer, True)
                    .bind(forward_batch, call)
                    .next_boundary
                )
                hidden_states = state = hc_boundary.materialize(
                    hidden_states, forward_batch, next=next_boundary
                )
                from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean

                # The draft head reads the attention input of its target layers.
                aux.append(mhc_stream_mean(state.residual))
            ctx = (
                nullcontext()
                if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                else get_global_expert_distribution_recorder().with_current_layer(i)
            )
            with ctx:
                hidden_states = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    input_ids=input_ids,
                    forward_batch=forward_batch,
                    input_ids_global=input_ids_global,
                )
        state = residual_batch.read_output(
            hidden_states, forward_batch, hc_boundary.FinalRead(), None
        )
    finally:
        residual_batch.clear(forward_batch)
    state = state.materialized(model.layers[self._layer_ids[-1]].hc_cfg)
    return state.residual, state.pre, aux
