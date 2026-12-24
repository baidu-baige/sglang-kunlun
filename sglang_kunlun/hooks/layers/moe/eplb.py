"""Kunlun XPU dynamic online EPLB hooks.

Provides three Kunlun adaptations for SGLang 1.0 ``--enable-eplb`` without
touching upstream ``sglang``:
  1. Replaces Triton-only ``sglang.kernels.ops.moe.eplb_map_record`` histogram
     kernels (``record_physical_counts`` and ``eplb_map_and_record``) with
     zero-host-sync PyTorch device ops (``torch.where`` + ``scatter_add_``),
     avoiding Triton ``_CudaTarget.arch`` crashes and avoiding boolean-mask
     ``nonzero()`` D2H synchronizations.
  2. Wraps ``EPLBManager._entrypoint`` with window-gated recording (enabled by
     default when ``buffer_size < rebalance_num_iterations``, disable with
     ``SGLANG_KUNLUN_EPLB_WINDOW_GATE=0`` / ``EPLB_WINDOW_GATE_RECORD=0``) so
     physical expert counting runs only during the final ``buffer_size`` steps
     of each rebalance cycle instead of wasting ~29 ms/step on overwritten
     circular-buffer entries, plus optional fast initial cold-boot convergence
     via ``SGLANG_KUNLUN_EPLB_FAST_WARMUP_ITERS`` / ``EPLB_FAST_WARMUP_ITERS``.
  3. Logs zero-GPU-sync CPU rebalance chunk telemetry (``[EPLB_TELEMETRY]``) on
     TP rank 0 when ``EPLBManager.rebalance`` executes.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from typing import Optional

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)


def record_physical_counts_kunlun(
    topk_ids: torch.Tensor,
    load_buffer: torch.Tensor,
) -> None:
    """Zero-host-sync replacement for Triton ``record_physical_counts``."""
    if topk_ids is None or topk_ids.numel() == 0:
        return
    flat = topk_ids.reshape(-1).to(torch.int64)
    num_phys = int(load_buffer.numel())
    valid = (flat >= 0) & (flat < num_phys)
    safe_idx = torch.where(valid, flat, 0)
    load_buffer.scatter_add_(0, safe_idx, valid.to(load_buffer.dtype))


def eplb_map_and_record_kunlun(
    topk_ids: torch.Tensor,
    dispatch: Optional[torch.Tensor],
    load_buffer: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor],
) -> torch.Tensor:
    """Zero-host-sync replacement for Triton ``eplb_map_and_record``."""
    out = topk_ids.clone()
    if out.numel() == 0:
        return out
    if dispatch is not None:
        num_logical = int(dispatch.numel())
        valid_log = (out >= 0) & (out < num_logical)
        safe_log = torch.where(valid_log, out, 0).to(torch.int64)
        mapped = dispatch[safe_log].to(out.dtype)
        out = torch.where(valid_log, mapped, out)
    if num_token_non_padded is not None:
        rows = torch.arange(
            out.shape[0],
            dtype=num_token_non_padded.dtype,
            device=out.device,
        )
        masked_for_cnt = out.masked_fill((rows >= num_token_non_padded)[:, None], -1)
        record_physical_counts_kunlun(masked_for_cnt, load_buffer)
    else:
        record_physical_counts_kunlun(out, load_buffer)
    return out


def _install_eplb_kernel_replacements() -> None:
    import sglang.kernels.ops.moe.eplb_map_record as emr
    import sglang.srt.eplb.expert_distribution as ed
    import sglang.srt.eplb.expert_location_dispatch as eld

    emr.record_physical_counts = record_physical_counts_kunlun
    emr.eplb_map_and_record = eplb_map_and_record_kunlun
    ed.record_physical_counts = record_physical_counts_kunlun
    eld.eplb_map_and_record = eplb_map_and_record_kunlun


_install_eplb_kernel_replacements()


class _RebalanceTelemetryState:
    count: int = 0


def _window_gate_enabled() -> bool:
    for env_name in ("SGLANG_KUNLUN_EPLB_WINDOW_GATE", "EPLB_WINDOW_GATE_RECORD"):
        raw = os.environ.get(env_name)
        if raw is not None:
            return raw.strip().lower() not in ("0", "false", "off", "no")
    return True


def _fast_warmup_iters() -> int:
    for env_name in (
        "SGLANG_KUNLUN_EPLB_FAST_WARMUP_ITERS",
        "EPLB_FAST_WARMUP_ITERS",
    ):
        raw = os.environ.get(env_name)
        if raw:
            try:
                return int(raw)
            except ValueError:
                pass
    return 0


@plugin_hook(
    "sglang.srt.eplb.eplb_manager.EPLBManager.rebalance",
    type=HookType.AROUND,
)
def _rebalance_with_telemetry_kunlun(original_fn, self, *args, **kwargs):
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.runtime_context import get_parallel

    is_tp0 = False
    try:
        is_tp0 = get_parallel().tp_rank == 0
    except Exception:
        pass

    meta_before = get_global_expert_location_metadata()
    before_cpu = (
        meta_before.physical_to_logical_map_cpu.clone()
        if (is_tp0 and meta_before is not None)
        else None
    )
    t_span_start = time.perf_counter()
    chunk_durations_ms = []
    gen = original_fn(self, *args, **kwargs)
    t_seg = time.perf_counter()
    try:
        while True:
            val = next(gen)
            chunk_durations_ms.append((time.perf_counter() - t_seg) * 1000.0)
            yield val
            t_seg = time.perf_counter()
    except StopIteration:
        chunk_durations_ms.append((time.perf_counter() - t_seg) * 1000.0)

    total_span_s = time.perf_counter() - t_span_start
    if is_tp0 and before_cpu is not None:
        _RebalanceTelemetryState.count += 1
        meta_after = get_global_expert_location_metadata()
        after_cpu = meta_after.physical_to_logical_map_cpu
        diff_per_layer = (before_cpu != after_cpu).sum(dim=1).tolist()
        changed_slots = int(sum(diff_per_layer))
        changed_layers = int(sum(1 for v in diff_per_layer if v > 0))
        digest = hashlib.sha256(
            after_cpu.contiguous().numpy().tobytes()
        ).hexdigest()[:16]
        sum_active_ms = sum(chunk_durations_ms)
        max_seg_ms = max(chunk_durations_ms) if chunk_durations_ms else 0.0
        logger.info(
            "[EPLB_TELEMETRY] idx=%d segments=%d active_cpu_p2p_ms=%.2f "
            "max_seg_ms=%.2f total_span_s=%.3f changed_slots=%d "
            "changed_layers=%d map_sha16=%s",
            _RebalanceTelemetryState.count,
            len(chunk_durations_ms),
            sum_active_ms,
            max_seg_ms,
            total_span_s,
            changed_slots,
            changed_layers,
            digest,
        )


@plugin_hook(
    "sglang.srt.eplb.eplb_manager.EPLBManager._entrypoint",
    type=HookType.AROUND,
)
def _window_gated_entrypoint_kunlun(original_fn, self, *args, **kwargs):
    if not _window_gate_enabled():
        yield from original_fn(self, *args, **kwargs)
        return

    import sglang.srt.eplb.expert_distribution as ed
    from sglang.srt.runtime_context import get_exec

    buf_raw = get_exec().moe.expert_distribution_recorder_buffer_size
    buf_sz = (
        int(buf_raw)
        if (buf_raw is not None and int(buf_raw) > 0)
        else int(self._rebalance_num_iterations)
    )
    warmup_iters = _fast_warmup_iters()
    cycle_idx = 0
    while True:
        n_iters = (
            warmup_iters
            if (cycle_idx == 0 and warmup_iters >= buf_sz)
            else int(self._rebalance_num_iterations)
        )
        rec = ed.get_global_expert_distribution_recorder()
        skip_iters = max(0, n_iters - buf_sz)
        if skip_iters > 0 and rec.recording:
            rec.stop_record()
        for step_i in range(n_iters):
            if step_i == skip_iters and not rec.recording:
                rec.start_record()
            yield

        gen = self.rebalance()
        first = True
        for item in gen:
            if first:
                first = False
                if skip_iters > 0 and rec.recording:
                    rec.stop_record()
            yield item
        if skip_iters > 0 and rec.recording:
            rec.stop_record()
        cycle_idx += 1
