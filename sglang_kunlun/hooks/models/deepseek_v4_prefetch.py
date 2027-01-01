"""Kunlun hook for the DeepSeek V4 pre-mix layer loop.

REPLACEs ``DeepseekV4Model._forward_layers_hc_pre_from_prev`` to prefetch every
engram layer's lookup before the layer loop, where the device queue is still
short and the host read-back inside the lookup drains much less queued work than
from inside the layer itself.  ``Engram.forward`` (see dsv41_engram_int8.py)
consumes the cached rows for the same hash_ids slice and falls back to the
inline lookup otherwise.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)


def _tail_graph_align_debug_enabled() -> bool:
    """Whether to run the eager tail reference and compare graph outputs."""
    value = os.environ.get("SGLANG_KUNLUN_DEBUG_TAIL_GRAPH_ALIGN")
    if value is None:
        value = os.environ.get("SGLANG_KUNLUN_DEBUG_TAIL_GRAPH", "0")
    return value.strip().lower() in ("1", "true", "yes", "on")


def _tail_align_tensor_diff(name: str, graph_t, eager_t):
    if graph_t is None and eager_t is None:
        return {"name": name, "mismatch": False, "detail": "both None"}
    if graph_t is None or eager_t is None:
        return {
            "name": name,
            "mismatch": True,
            "detail": f"None mismatch graph={graph_t is not None} eager={eager_t is not None}",
        }
    if graph_t.shape != eager_t.shape:
        return {
            "name": name,
            "mismatch": True,
            "detail": f"shape graph={tuple(graph_t.shape)} eager={tuple(eager_t.shape)}",
        }
    dtype_mismatch = graph_t.dtype != eager_t.dtype
    g = graph_t.detach().to(torch.float32)
    e = eager_t.detach().to(torch.float32)
    if g.numel() == 0:
        return {
            "name": name,
            "mismatch": dtype_mismatch,
            "detail": f"empty dtype={graph_t.dtype}/{eager_t.dtype}",
        }
    finite = bool(torch.isfinite(g).all()) and bool(torch.isfinite(e).all())
    diff = (g - e).abs()
    max_abs = float(diff.max().item())
    allclose = bool(torch.allclose(g, e, rtol=1e-2, atol=1e-2, equal_nan=True))
    mismatch = dtype_mismatch or (not finite) or (not allclose)
    return {
        "name": name,
        "mismatch": mismatch,
        "detail": (
            f"shape={tuple(graph_t.shape)} dtype={graph_t.dtype}/{eager_t.dtype} "
            f"max_abs={max_abs:.6g} allclose={allclose} finite={finite}"
        ),
    }


def _tail_graph_align_report(graph_out, eager_out) -> None:
    graph_res, graph_pre, graph_aux = graph_out
    eager_res, eager_pre, eager_aux = eager_out
    rows = [
        _tail_align_tensor_diff("residual", graph_res, eager_res),
        _tail_align_tensor_diff("pre", graph_pre, eager_pre),
    ]
    graph_aux = list(graph_aux or [])
    eager_aux = list(eager_aux or [])
    if len(graph_aux) != len(eager_aux):
        rows.append(
            {
                "name": "aux_count",
                "mismatch": True,
                "detail": f"graph={len(graph_aux)} eager={len(eager_aux)}",
            }
        )
    else:
        for i, (gt, et) in enumerate(zip(graph_aux, eager_aux)):
            rows.append(_tail_align_tensor_diff(f"aux[{i}]", gt, et))
    mismatches = [row for row in rows if row["mismatch"]]
    detail = "; ".join(f"{row['name']}: {row['detail']}" for row in rows)
    if mismatches:
        logger.error("[tail-align-debug] tail graph/eager MISMATCH: %s", detail)
    else:
        logger.info("[tail-align-debug] tail graph/eager match: %s", detail)

if TYPE_CHECKING:
    from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
    from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


@plugin_hook(
    "sglang.srt.models.deepseek_v4.DeepseekV4Model._forward_layers_hc_pre_from_prev",
    type=HookType.REPLACE,
)
def _forward_layers_hc_pre_from_prev_kunlun(
    self,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
    input_ids: torch.Tensor,
    input_ids_global: torch.Tensor,
    capture_dspark: bool,
    dspark_aux_hidden_states: Optional[AuxHiddenStatePacker],
) -> Tuple[torch.Tensor, torch.Tensor, Optional[LateLayerTail]]:
    from contextlib import nullcontext

    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        Phase,
        check_cuda_graph_backend,
    )
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.models import deepseek_v4_boundary as hc_boundary
    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang.srt.models.deepseek_common.decoder_swa_bounded_replay import (
        enter_late_layer_dp,
        exit_late_layer_dp,
        late_layer_dp_counts,
    )
    from sglang.srt.models.deepseek_common.utils import _is_cuda, _is_hip
    from sglang.srt.models.deepseek_v4 import (
        _gather_late_layer_ids,
        _low_ratio_sources_break,
        bcg_deepseek_v4_engram_hash_ids,
        bcg_deepseek_v4_enter_late_layer_tail,
        bcg_deepseek_v4_exit_late_layer_tail,
        bcg_deepseek_v4_write_tail_source_kv,
    )
    from sglang.srt.models.deepseek_v4_platform_stage import (
        forward_layer_fused_boundary,
        fused_boundary_attn_input,
    )
    from sglang.srt.runtime_context import get_forward, get_parallel
    assert self.pp_group.world_size == 1, "pre-mix hand-off across PP is not wired"
    hash_ids = None
    cp_extend = (
        is_cp_active(forward_batch) and forward_batch.forward_mode.is_extend()
    )
    if self.engram_hasher is not None:
        if cp_extend:
            # N-gram hashing needs each token's predecessors, so hash the
            # whole prompt before selecting this CP rank's interleaved rows.
            total = int(forward_batch.attn_cp_metadata.total_seq_lens)
            global_input_ids = forward_batch.input_ids[:total]
            if is_in_breakable_cuda_graph():
                hash_ids = self.engram_hasher.new_hash_ids(global_input_ids)
                bcg_deepseek_v4_engram_hash_ids(
                    self.engram_hasher, global_input_ids, hash_ids
                )
            else:
                hash_ids = self.engram_hasher(global_input_ids, forward_batch)
            parallel = get_parallel()
            hash_ids = hash_ids[parallel.attn_cp_rank :: parallel.attn_cp_size]
            pad_rows = hidden_states.shape[0] - hash_ids.shape[0]
            if pad_rows > 0:
                hash_ids = torch.cat(
                    [hash_ids, hash_ids.new_zeros(pad_rows, *hash_ids.shape[1:])]
                )
        elif (
            forward_batch.forward_mode.is_extend() and is_in_breakable_cuda_graph()
        ):
            hash_ids = self.engram_hasher.new_hash_ids(input_ids)
            bcg_deepseek_v4_engram_hash_ids(self.engram_hasher, input_ids, hash_ids)
        else:
            hash_ids = self.engram_hasher(input_ids, forward_batch)
    if hash_ids is not None and not is_in_breakable_cuda_graph():
        # Every engram layer's lookup depends only on its hash-id slice, not
        # on any layer activation, so resolve them all before the first layer
        # -- where the device queue is still short and the host read-back
        # inside the lookup drains much less queued work than from inside the
        # layer itself. `Engram.forward` consumes the cached rows for the same
        # hash_ids slice and falls back to the inline lookup otherwise.
        for layer in self.layers[self.start_layer : self.end_layer]:
            engram = getattr(layer, "engram", None)
            if engram is not None:
                engram.prefetch_lookup(
                    hash_ids[:, engram.layer_hash_index],
                    forward_batch,
                    cp_all_tokens=cp_extend,
                )
    tail = None
    if (
        self.late_layer_start is not None
        and forward_batch.forward_mode.is_extend_without_speculative()
    ):
        attn_backend = get_attn_backend()
        tail = attn_backend.tail_forward_metadata.late_layer_tail
        self._check_late_layer_tail_readers(forward_batch, tail)
    tail_in_graph = (
        tail is not None
        and tail.scatter_indices is not None
        and is_in_breakable_cuda_graph()
    )
    late_dp_counts = None
    saved_dp = None
    if (
        self.late_layer_start is not None
        and get_parallel().attn_dp_size > 1
        # The prefill graph's capture batch leaves is_extend_in_batch unset.
        and (forward_batch.is_extend_in_batch or tail_in_graph or _is_hip)
    ):
        late_dp_counts = late_layer_dp_counts(
            forward_batch,
            (
                tail.token_indices.shape[0]
                if tail is not None
                else hidden_states.shape[0]
            ),
            in_graph=tail_in_graph,
        )
    use_tail_graph, tail_graph_dp_rows = False, None
    if self.decoder_replay_tail is not None:
        use_tail_graph, tail_graph_dp_rows = self.decoder_replay_tail.plan(
            tail,
            forward_batch=forward_batch,
            num_tokens=input_ids.shape[0],
            tail_in_graph=tail_in_graph,
        )
    saved_full = None
    # The HIP defer_post gate excludes residual readers. CUDA materializes
    # its producer update explicitly before these readers below.
    # mHC assumes full token rows per rank; LayerNorm SP needs its own path.
    assert not get_forward().sp_active
    state = mhc.HcState(hidden_states)
    if _is_cuda:
        residual_batch.start(forward_batch)
        hidden_states = residual_batch.set_written(state, forward_batch)
    for i in range(self.start_layer, self.end_layer):
        if _is_cuda:
            layer = self.layers[i]
            if (
                (
                    (tail is not None or use_tail_graph)
                    and i == self.late_layer_start
                )
                or layer.engram is not None
                or (capture_dspark and i in self.dspark_layers_to_capture)
            ):
                call = hc_boundary.LayerCall(
                    input_ids,
                    input_ids_global,
                )
                next_boundary = (
                    hc_boundary.HcRead(layer, True)
                    .bind(forward_batch, call)
                    .next_boundary
                )
                hidden_states = state = hc_boundary.materialize(
                    hidden_states, forward_batch, next=next_boundary
                )
        if tail is not None and i == self.late_layer_start:
            if self.tail_writes_source_kv:
                source = self.layers[i]
                if _is_hip and source.hc_boundary_fused:
                    # The previous FFN hc_post has not run yet, so run it here too.
                    source_x = fused_boundary_attn_input(source, state)
                else:
                    source_x = mhc.combine(source.attn_hc, state)
                if _low_ratio_sources_break(attn_backend, forward_batch):
                    bcg_deepseek_v4_write_tail_source_kv(
                        source.self_attn, source_x, positions
                    )
                else:
                    attn_backend.write_tail_source_kv(
                        layer=source.self_attn,
                        x=source_x,
                        positions=positions,
                        forward_batch=forward_batch,
                    )
            # Decode reaches back at most SWA_WINDOW positions.
            if tail_in_graph:
                # Eager break: re-run at replay so the backend swaps onto the
                # live batch's tail metadata; the gathers below are captured
                # against the persistent index buffers.
                bcg_deepseek_v4_enter_late_layer_tail()
                saved_full = attn_backend.prefill_graph_late_layer_saved
                if (
                    self.decoder_replay_tail is not None
                    and self.decoder_replay_tail.breaks_out_of_prefill_graph(
                        tail, num_tokens=input_ids.shape[0]
                    )
                ):
                    residual, pre, aux = (
                        self.decoder_replay_tail.run_in_prefill_graph(
                            state=state,
                            positions=positions,
                            input_ids=input_ids,
                            input_ids_global=input_ids_global,
                            capture_dspark=capture_dspark,
                            block_rows=tail.token_indices.shape[0],
                            source_kv_layer_id=(
                                self.late_layer_start
                                if self.tail_writes_source_kv
                                else None
                            ),
                        )
                    )
                    if capture_dspark:
                        dspark_aux_hidden_states.extend(aux)
                    residual_batch.clear(forward_batch)
                    bcg_deepseek_v4_exit_late_layer_tail()
                    return residual, pre, tail
            else:
                saved_full = attn_backend.enter_late_layer_tail(forward_batch)
            state = state.take_rows(tail.rows)
            if _is_cuda:
                hidden_states = residual_batch.set_written(state, forward_batch)
            input_ids = tail.rows(input_ids)
            if not (
                get_parallel().attn_dp_size > 1 and get_moe_a2a_backend().is_none()
            ):
                input_ids_global = tail.rows(input_ids_global)
            positions = tail.positions
            if hash_ids is not None:
                hash_ids = tail.rows(hash_ids)
            if use_tail_graph:
                eager_ref = None
                if (
                    _tail_graph_align_debug_enabled()
                    and not is_in_breakable_cuda_graph()
                ):
                    try:
                        eager_state = state.take_rows(lambda t: t.clone())
                        eager_ref = self.decoder_replay_tail._run_layers_eagerly(
                            state=eager_state,
                            positions=positions.clone(),
                            input_ids=input_ids.clone(),
                            input_ids_global=(
                                None
                                if input_ids_global is None
                                else input_ids_global.clone()
                            ),
                            forward_batch=forward_batch,
                            capture_dspark=capture_dspark,
                            dp_rows=tail_graph_dp_rows,
                        )
                    except Exception:
                        logger.exception("[tail-align-debug] eager tail reference failed")
                residual, pre, aux = self.decoder_replay_tail.run(
                    state=state,
                    positions=positions,
                    input_ids=input_ids,
                    input_ids_global=input_ids_global,
                    forward_batch=forward_batch,
                    capture_dspark=capture_dspark,
                    dp_rows=tail_graph_dp_rows,
                )
                if eager_ref is not None:
                    _tail_graph_align_report((residual, pre, aux), eager_ref)
                if capture_dspark:
                    dspark_aux_hidden_states.extend(aux)
                residual_batch.clear(forward_batch)
                attn_backend.exit_late_layer_tail(saved_full, forward_batch)
                return residual, pre, tail
        if use_tail_graph and tail is None and i == self.late_layer_start:
            residual, pre, aux = self.decoder_replay_tail.run_idle(
                state=state,
                positions=positions,
                input_ids=input_ids,
                input_ids_global=input_ids_global,
                forward_batch=forward_batch,
                capture_dspark=capture_dspark,
                dp_rows=tail_graph_dp_rows,
            )
            if capture_dspark:
                dspark_aux_hidden_states.extend(aux)
            residual_batch.clear(forward_batch)
            return residual, pre, None
        if late_dp_counts is not None and i == self.late_layer_start:
            saved_dp = enter_late_layer_dp(forward_batch, late_dp_counts)
            if get_moe_a2a_backend().is_none():
                # Full-prefill IDs are not indexed by this rank's tail rows.
                input_ids_global = (
                    _gather_late_layer_ids(input_ids, late_dp_counts, forward_batch)
                    if self.late_layer_vl_routing
                    else None
                )
        engram = self.layers[i].engram
        if engram is not None:
            # No local name holds the pre-Engram residual: it would stay alive
            # until the next Engram layer.
            hidden_states = engram(
                state.residual,
                hash_ids[:, engram.layer_hash_index],
                forward_batch,
                input_ids=input_ids,
                cp_all_tokens=cp_extend,
            )
            state = state.with_residual(hidden_states)
            if _is_cuda:
                hidden_states = residual_batch.set_written(state, forward_batch)
        if capture_dspark and i in self.dspark_layers_to_capture:
            from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean

            # The draft head reads the attention input of its target layers.
            aux = state.residual
            if tail is not None and i < self.late_layer_start:
                aux = tail.rows(aux)
            mhc_stream_mean(aux, out=dspark_aux_hidden_states.slot(aux[:, 0]))
            del aux
        ctx = (
            nullcontext()
            if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
            else get_global_expert_distribution_recorder().with_current_layer(i)
        )
        with ctx:
            if _is_cuda:
                hidden_states = self.layers[i](
                    positions=positions,
                    hidden_states=hidden_states,
                    input_ids=input_ids,
                    forward_batch=forward_batch,
                    input_ids_global=input_ids_global,
                )
            else:
                if _is_hip and self.layers[i].hc_boundary_fused:
                    state = forward_layer_fused_boundary(
                        self,
                        i,
                        state,
                        positions=positions,
                        input_ids=input_ids,
                        forward_batch=forward_batch,
                        input_ids_global=input_ids_global,
                        capture_dspark=capture_dspark,
                    )
                    continue
                state = self.layers[i].forward_hc_pre_from_prev(
                    positions=positions,
                    state=state,
                    input_ids=input_ids,
                    forward_batch=forward_batch,
                    input_ids_global=input_ids_global,
                )
    if _is_cuda:
        state = residual_batch.read_output(
            hidden_states, forward_batch, hc_boundary.FinalRead(), None
        )
        residual_batch.clear(forward_batch)
    state = state.materialized(self.layers[self.end_layer - 1].hc_cfg)
    if saved_dp is not None:
        exit_late_layer_dp(forward_batch, saved_dp)
    if saved_full is not None:
        if tail_in_graph:
            bcg_deepseek_v4_exit_late_layer_tail()
        else:
            attn_backend.exit_late_layer_tail(saved_full, forward_batch)
        return state.residual, state.pre, tail
    return state.residual, state.pre, None


