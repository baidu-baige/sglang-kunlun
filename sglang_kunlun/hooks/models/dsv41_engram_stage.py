"""Host engram table + decode CUDA graph: per-step prefetch into fixed HBM stage."""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Tuple

import torch

from sglang.srt.arg_groups.engram_config import EngramPlacement, EngramReplication
from sglang.srt.environ import envs
from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import log_info_on_rank0

logger = logging.getLogger(__name__)

_DECODE_RUNNER = (
    "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner"
)
MODE_DECODE = 0
MODE_VERIFY = 1
MM_PAD_SHIFT_VALUE = 1_000_000


def host_engram_replication() -> Optional[str]:
    """Return the configured CPU table layout for either SGLang API."""
    legacy = getattr(envs, "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE", None)
    if legacy is not None:
        return envs.SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT.get() if legacy.get() else None

    from sglang.srt.runtime_context import get_exec

    config = get_exec().offload.engram_config
    return config.replication if config is not None and config.placement == "cpu" else None


def _stage_enabled() -> bool:
    """Return True when EngramConfig places a per-node shared table on CPU."""
    if os.environ.get("SGLANG_KUNLUN_ENGRAM_STAGE", "1").strip().lower() in (
        "0",
        "false",
        "no",
    ):
        return False
    try:
        cfg = get_exec().offload.engram_config
    except Exception:
        return False
    if cfg is None:
        return False
    return (
        cfg.placement == EngramPlacement.CPU
        and cfg.replication == EngramReplication.PER_NODE
    )


class EngramHostStager:
    """Per-step host->HBM prefetch of the rows one decode step will look up."""

    def __init__(self) -> None:
        """Start without stage storage; allocation precedes graph capture."""
        self._layers: List[Tuple[int, object]] = []
        self._hasher = None
        self._cols = 0
        self._dim = 0
        self._max_rows = 0
        self._stage: List[torch.Tensor] = []
        self._pinned: List[torch.Tensor] = []
        self._pin_rows: List[torch.Tensor] = []
        self._pin_scales: List[torch.Tensor] = []
        self._dev_rows: List[torch.Tensor] = []
        self._dev_scales: List[torch.Tensor] = []
        # Ping-pong generations of the int8-row staging above.  The H2D in
        # `_stage_on_device` is non-blocking, so the next call for the same
        # layer must not gather into a buffer the DMA is still reading.
        self._pin_rows_alt: List[torch.Tensor] = []
        self._pin_scales_alt: List[torch.Tensor] = []
        self._dev_rows_alt: List[torch.Tensor] = []
        self._dev_scales_alt: List[torch.Tensor] = []
        self._row_gen: List[int] = []
        # Packed host layout (`SGLANG_KUNLUN_ENGRAM_PACKED`): each row is
        # `[dim int8 | one bf16 scale]` interleaved, so one `index_select` per
        # chunk replaces the weight+scale pair.  Same ping-pong contract.
        self._packed = False
        self._packed_stride = 0
        self._packed_tables: List[torch.Tensor] = []
        self._pin_packed: List[torch.Tensor] = []
        self._pin_packed_alt: List[torch.Tensor] = []
        self._dev_packed: List[torch.Tensor] = []
        self._dev_packed_alt: List[torch.Tensor] = []
        self._device_dequant = os.environ.get(
            "SGLANG_KUNLUN_ENGRAM_STAGE_DEVICE_DEQUANT", "1"
        ).strip().lower() not in ("0", "false", "no")
        try:
            self._gather_threads = max(
                1, int(os.environ.get("SGLANG_KUNLUN_ENGRAM_STAGE_GATHER_THREADS", 4))
            )
        except ValueError:
            self._gather_threads = 4
        self._in_capture = False
        self._prepared_tokens = 0
        self._ready = False

    def _discover(self, model_runner) -> bool:
        """Find the hasher and engram layers, and remember each slot."""
        if self._layers:
            return True
        model = getattr(model_runner, "model", None)
        inner = getattr(model, "model", None)
        hasher = getattr(inner, "engram_hasher", None)
        layers = getattr(inner, "layers", None)
        if hasher is None or layers is None:
            return False
        found = []
        for layer in layers:
            engram = getattr(layer, "engram", None)
            if engram is None:
                continue
            found.append((int(engram.layer_hash_index), engram.embed))
        if not found:
            return False
        if not all(getattr(embed, "_shared", False) for _, embed in found):
            log_info_on_rank0(
                logger,
                "engram stage: host table is not shared per_node; keeping CPU gather",
            )
            return False
        if not all(
            getattr(embed, "weight_scale", None) is not None for _, embed in found
        ):
            log_info_on_rank0(
                logger,
                "engram stage: table is not channel-wise int8; keeping CPU gather",
            )
            return False
        self._hasher = hasher
        self._layers = found
        self._cols = int(hasher.offsets.shape[1])
        self._dim = int(found[0][1].dim)
        for slot, (_, embed) in enumerate(found):
            embed._stage_slot = slot
        return True

    @property
    def staged(self) -> bool:
        """Whether the stage was discovered and allocated for this model."""
        return self._ready

    def ensure_alloc(self, model_runner, max_tokens: int) -> bool:
        """Allocate the stage before capture, sized for the widest captured graph."""
        if self._ready:
            return int(max_tokens) * self._cols <= self._max_rows
        if not self._discover(model_runner):
            return False
        rows = max(1, int(max_tokens)) * self._cols
        device = next(iter(self._layers))[1].weight.device
        if device.type != "cuda":  # host table: take the device from the ids later
            device = torch.device("cuda", torch.cuda.current_device())
        # Second generation of the int8-row staging.  The per-step H2D is
        # non-blocking, so a layer's next gather can still find the previous
        # copy on the wire; alternating buffers stops the gather from writing
        # the memory the DMA is reading (the WAR the single buffer had).
        pingpong = os.environ.get(
            "SGLANG_KUNLUN_ENGRAM_STAGE_PINGPONG", "1"
        ).strip().lower() not in ("0", "false", "no")
        # Packed tables stage with one random stream per row; all engram layers
        # must agree on the layout and stride or every layer keeps the old path.
        strides = [
            int(getattr(embed, "_packed_stride", 0)) for _, embed in self._layers
        ]
        self._packed = bool(strides) and strides[0] > 0 and len(set(strides)) == 1
        if self._packed and strides[0] != self._dim + 2:
            self._packed = False
        self._packed_stride = strides[0] if self._packed else 0
        if self._packed:
            self._packed_tables = [embed._packed_rows for _, embed in self._layers]
        for _ in self._layers:
            self._stage.append(
                torch.zeros(rows, self._dim, dtype=torch.bfloat16, device=device)
            )
            self._pinned.append(
                torch.zeros(rows, self._dim, dtype=torch.bfloat16).pin_memory()
            )
            self._pin_rows.append(
                torch.zeros(rows, self._dim, dtype=torch.int8).pin_memory()
            )
            self._pin_scales.append(
                torch.zeros(rows, 1, dtype=torch.bfloat16).pin_memory()
            )
            self._dev_rows.append(
                torch.zeros(rows, self._dim, dtype=torch.int8, device=device)
            )
            self._dev_scales.append(
                torch.zeros(rows, 1, dtype=torch.bfloat16, device=device)
            )
            if pingpong:
                self._pin_rows_alt.append(
                    torch.zeros(rows, self._dim, dtype=torch.int8).pin_memory()
                )
                self._pin_scales_alt.append(
                    torch.zeros(rows, 1, dtype=torch.bfloat16).pin_memory()
                )
                self._dev_rows_alt.append(
                    torch.zeros(rows, self._dim, dtype=torch.int8, device=device)
                )
                self._dev_scales_alt.append(
                    torch.zeros(rows, 1, dtype=torch.bfloat16, device=device)
                )
            else:
                self._pin_rows_alt.append(self._pin_rows[-1])
                self._pin_scales_alt.append(self._pin_scales[-1])
                self._dev_rows_alt.append(self._dev_rows[-1])
                self._dev_scales_alt.append(self._dev_scales[-1])
            if self._packed:
                stride = self._packed_stride
                self._pin_packed.append(
                    torch.zeros(rows, stride, dtype=torch.int8).pin_memory()
                )
                self._pin_packed_alt.append(
                    self._pin_packed[-1]
                    if not pingpong
                    else torch.zeros(rows, stride, dtype=torch.int8).pin_memory()
                )
                self._dev_packed.append(
                    torch.zeros(rows, stride, dtype=torch.int8, device=device)
                )
                self._dev_packed_alt.append(
                    self._dev_packed[-1]
                    if not pingpong
                    else torch.zeros(rows, stride, dtype=torch.int8, device=device)
                )
            self._row_gen.append(0)
        self._max_rows = rows
        self._ready = True
        log_info_on_rank0(
            logger,
            f"engram stage: {len(self._layers)} layer(s), {rows}x{self._dim} per layer "
            f"(max_tokens={max_tokens}, cols={self._cols})",
        )
        return True

    def begin_capture(self) -> None:
        """Enable fixed-stage lookups for capture and its eager warmup."""
        self._in_capture = True

    def end_capture(self) -> None:
        """Restore ordinary gathers after capture."""
        self._in_capture = False

    def prepare(self, model_runner, forward_batch) -> bool:
        """Refill every layer stage before authorizing replay of this batch."""
        del model_runner
        self._prepared_tokens = 0
        if not self._ready:
            return False
        ids = getattr(forward_batch, "input_ids", None)
        if ids is None or ids.shape[0] == 0:
            for staged in self._stage:
                staged.zero_()
            return True
        mode = forward_batch.forward_mode
        if mode.is_decode():
            kmode, block = MODE_DECODE, 1
        elif mode.is_target_verify():
            spec_info = getattr(forward_batch, "spec_info", None)
            block = int(getattr(spec_info, "draft_token_num", 0) or 0)
            if block <= 0:
                return False
            kmode = MODE_VERIFY
        else:
            return False
        num_tokens = forward_batch.input_ids.shape[0]
        if (
            num_tokens == 0
            or num_tokens * self._cols > self._max_rows
            or num_tokens != forward_batch.req_pool_indices.shape[0] * block
        ):
            return False
        hash_ids = self._hash_without_commit(forward_batch, kmode, block)
        if hash_ids is None:
            return False
        if (
            hash_ids.ndim != 3
            or hash_ids.shape[0] != num_tokens
            or hash_ids.shape[2] != self._cols
            or any(hidx >= hash_ids.shape[1] for hidx, _ in self._layers)
        ):
            return False
        ids_host = hash_ids.to("cpu", torch.int64, non_blocking=False)
        rows = ids_host.shape[0] * self._cols
        if rows == 0 or rows > self._max_rows:
            return False
        if self._device_dequant and self._stage_all_on_device(ids_host, rows):
            self._prepared_tokens = num_tokens
            return True
        for slot, (hidx, embed) in enumerate(self._layers):
            flat = ids_host[:, hidx, :].reshape(-1)
            if self._device_dequant and self._stage_on_device(slot, embed, flat):
                continue
            self._gather_into_pinned(embed, flat, self._pinned[slot][:rows])
            self._stage[slot][:rows].copy_(self._pinned[slot][:rows], non_blocking=True)
        self._prepared_tokens = num_tokens
        return True

    def _stage_on_device(self, slot: int, embed, flat_rows: torch.Tensor) -> bool:
        """Gather raw int8 rows + bf16 scales on CPU and dequantize on XPU."""
        weight = embed.weight.data
        scale = getattr(embed, "weight_scale", None)
        if scale is None:
            return False
        scale = scale.data
        if weight.dtype is not torch.int8 or scale.dtype is not torch.bfloat16:
            return False
        if weight.device.type != "cpu" or scale.device.type != "cpu":
            return False
        n = flat_rows.numel()
        if n > self._pin_rows[slot].shape[0]:
            return False
        idx = flat_rows.clamp_(0, weight.shape[0] - 1)
        # Alternate generations per layer: this call's gather must not write a
        # buffer the previous call's DMA may still be reading.
        gen = self._row_gen[slot]
        self._row_gen[slot] = gen ^ 1
        pin_rows = (self._pin_rows if gen == 0 else self._pin_rows_alt)[slot][:n]
        pin_scales = (
            self._pin_scales if gen == 0 else self._pin_scales_alt
        )[slot][:n]
        threads = self._gather_threads if n >= 256 * self._gather_threads else 1
        if threads > 1:
            from sglang_kunlun.hooks.models.dsv41_engram_int8 import _gather_pool

            def gather(bound):
                lo, hi = bound
                part = idx[lo:hi]
                torch.index_select(weight, 0, part, out=pin_rows[lo:hi])
                torch.index_select(scale, 0, part, out=pin_scales[lo:hi])

            bounds = [
                (i * n // threads, (i + 1) * n // threads) for i in range(threads)
            ]
            list(_gather_pool(threads).map(gather, bounds))
        else:
            torch.index_select(weight, 0, idx, out=pin_rows)
            torch.index_select(scale, 0, idx, out=pin_scales)
        dev_rows = (self._dev_rows if gen == 0 else self._dev_rows_alt)[slot][:n]
        dev_scales = (
            self._dev_scales if gen == 0 else self._dev_scales_alt
        )[slot][:n]
        dev_rows.copy_(pin_rows, non_blocking=True)
        dev_scales.copy_(pin_scales, non_blocking=True)
        torch.mul(
            dev_rows.to(torch.bfloat16), dev_scales, out=self._stage[slot][:n]
        )
        return True

    def _stage_all_on_device(self, ids_host: torch.Tensor, rows: int) -> bool:
        """Fill every engram layer's stage from one gather submission.

        Both layers' chunks are submitted up front, but they are consumed in
        layer order: once layer 1's chunks are in, its H2D + dequant are issued
        immediately while the workers keep gathering layer 2.  Packed tables
        gather each chunk with one ``index_select`` instead of the weight+scale
        pair.

        Returns:
            True when every stage slot was filled.  False means no buffer was
            touched and the caller must fall back to the per-layer path.
        """
        # Validate first: a False return must leave the ping-pong state alone.
        for _, embed in self._layers:
            scale = getattr(embed, "weight_scale", None)
            weight = embed.weight.data
            if scale is None:
                return False
            if weight.dtype is not torch.int8 or scale.dtype is not torch.bfloat16:
                return False
            if weight.device.type != "cpu" or scale.device.type != "cpu":
                return False
        if rows > self._max_rows:
            return False
        packed = self._packed
        if packed and any(
            getattr(embed, "_packed_stride", 0) != self._packed_stride
            for _, embed in self._layers
        ):
            return False

        gens: List[int] = []
        pins = []
        layer_jobs = []
        threads = self._gather_threads if rows >= 256 * self._gather_threads else 1
        bounds = [
            (i * rows // threads, (i + 1) * rows // threads)
            for i in range(threads)
        ]
        for slot, (hidx, embed) in enumerate(self._layers):
            flat = ids_host[:, hidx, :].reshape(-1)
            idx = flat.clamp_(0, embed.weight.shape[0] - 1)
            gen = self._row_gen[slot]
            self._row_gen[slot] = gen ^ 1
            gens.append(gen)
            if packed:
                buf = (self._pin_packed if gen == 0 else self._pin_packed_alt)[
                    slot
                ][:rows]
                pins.append((idx, buf))
            else:
                buf_w = (self._pin_rows if gen == 0 else self._pin_rows_alt)[slot][
                    :rows
                ]
                buf_s = (
                    self._pin_scales if gen == 0 else self._pin_scales_alt
                )[slot][:rows]
                pins.append((idx, buf_w, buf_s))
            layer_jobs.append([(slot, lo, hi) for lo, hi in bounds])

        def run(job):
            """Gather one chunk of one layer into its pinned generation."""
            slot, lo, hi = job
            if packed:
                idx, buf = pins[slot]
                torch.index_select(
                    self._packed_tables[slot], 0, idx[lo:hi], out=buf[lo:hi]
                )
            else:
                idx, buf_w, buf_s = pins[slot]
                part = idx[lo:hi]
                weight = self._layers[slot][1].weight.data
                scale = self._layers[slot][1].weight_scale.data
                torch.index_select(weight, 0, part, out=buf_w[lo:hi])
                torch.index_select(scale, 0, part, out=buf_s[lo:hi])

        if threads > 1:
            from sglang_kunlun.hooks.models.dsv41_engram_int8 import _gather_pool

            pool = _gather_pool(threads)
            futures = [
                pool.submit(run, job) for jobs in layer_jobs for job in jobs
            ]
            offset = 0
            for slot, jobs in enumerate(layer_jobs):
                for fut in futures[offset : offset + len(jobs)]:
                    fut.result()
                offset += len(jobs)
                self._issue_layer_h2d(slot, gens[slot], rows, pins)
        else:
            for slot, jobs in enumerate(layer_jobs):
                for job in jobs:
                    run(job)
                self._issue_layer_h2d(slot, gens[slot], rows, pins)
        return True

    def _issue_layer_h2d(self, slot: int, gen: int, rows: int, pins) -> None:
        """Async H2D of one layer's pinned generation + device dequant.

        Issued on the current stream; stream order puts it before the graph
        replay, and issuing it before the next layer's gather finishes lets the
        DMA fly under that gather.
        """
        n = rows
        if self._packed:
            buf = (self._pin_packed if gen == 0 else self._pin_packed_alt)[slot][:n]
            dev = (self._dev_packed if gen == 0 else self._dev_packed_alt)[slot][:n]
            dev.copy_(buf, non_blocking=True)
            scales = dev.view(torch.bfloat16)[
                :, self._dim // 2 : self._dim // 2 + 1
            ]
            torch.mul(
                dev[:, : self._dim].to(torch.bfloat16),
                scales,
                out=self._stage[slot][:n],
            )
        else:
            idx, buf_w, buf_s = pins[slot]
            dev_rows = (self._dev_rows if gen == 0 else self._dev_rows_alt)[slot][
                :n
            ]
            dev_scales = (
                self._dev_scales if gen == 0 else self._dev_scales_alt
            )[slot][:n]
            dev_rows.copy_(buf_w, non_blocking=True)
            dev_scales.copy_(buf_s, non_blocking=True)
            torch.mul(
                dev_rows.to(torch.bfloat16),
                dev_scales,
                out=self._stage[slot][:n],
            )

    def _hash_without_commit(
        self, forward_batch, kmode: int, block: int
    ) -> Optional[torch.Tensor]:
        """Re-hash the batch to determine needed rows without mutating history."""
        hasher = self._hasher
        if hasher is None or hasher.history is None:
            return None
        try:
            from sglang.kernels.ops.embeddings.engram_hash import engram_hash_ids

            hash_ids, _tokens = engram_hash_ids(
                forward_batch.input_ids,
                forward_batch.positions,
                mode=kmode,
                history=hasher.history,
                token_map=hasher.token_map,
                multipliers=hasher.multipliers,
                primes=hasher.primes,
                offsets=hasher.offsets,
                pad_id=hasher.pad_id,
                num_real=int(forward_batch.input_ids.shape[0]),
                req_slots=forward_batch.req_pool_indices,
                block=block,
                row=None,
                starts=None,
                image_token_id=hasher.image_token_id,
                mm_pad_shift=MM_PAD_SHIFT_VALUE,
            )
            return hash_ids
        except Exception as e:
            raise RuntimeError("engram stage: pre-replay hash failed; replay denied") from e

    @staticmethod
    def _gather_into_pinned(embed, flat_rows: torch.Tensor, dst: torch.Tensor) -> None:
        """Fallback CPU gather + fp32 dequant into pinned bf16 destination."""
        weight = embed.weight.data
        scale = embed.weight_scale.data
        idx = flat_rows.clamp_(0, weight.shape[0] - 1)
        rows = weight[idx]
        dst.copy_((rows.float() * scale[idx].float()).to(torch.bfloat16))

    def lookup(self, embed, indices: torch.Tensor) -> Optional[torch.Tensor]:
        """Return a view of the fixed HBM stage during graph capture, else None."""
        slot = getattr(embed, "_stage_slot", None)
        if not self._in_capture:
            return None
        if not self._ready or slot is None:
            raise RuntimeError("engram stage: missing capture stage")
        num_tokens = indices.shape[0]
        rows = num_tokens * self._cols
        if rows == 0 or rows > self._max_rows or indices.shape[-1] != self._cols:
            raise RuntimeError("engram stage: unsupported capture lookup shape")
        return self._stage[slot][:rows].view(*indices.shape, self._dim)


_STAGER: Optional[EngramHostStager] = None


def get_stager() -> Optional[EngramHostStager]:
    """Return process-wide EngramHostStager, or None when disabled."""
    global _STAGER
    if not _stage_enabled():
        return None
    if _STAGER is None:
        _STAGER = EngramHostStager()
    return _STAGER


@plugin_hook(f"{_DECODE_RUNNER}.capture", type=HookType.AROUND)
def engram_stage_capture(original_fn, self, *args, **kwargs):
    """Allocate the stage before the first decode graph and record reads of it."""
    stager = get_stager()
    if stager is None:
        return original_fn(self, *args, **kwargs)
    max_tokens = getattr(self, "max_num_token", None)
    if not max_tokens:
        capture_bs = getattr(self, "capture_bs", None) or [1]
        width = int(getattr(self, "captured_req_width", 1) or 1)
        max_tokens = max(capture_bs) * width
    if not stager.ensure_alloc(self.model_runner, max_tokens):
        if not stager.staged:
            return original_fn(self, *args, **kwargs)
        raise RuntimeError("engram stage: cannot allocate capture stage; disable CUDA graph")
    self._kunlun_engram_stager = stager
    stager.begin_capture()
    try:
        return original_fn(self, *args, **kwargs)
    finally:
        stager.end_capture()


@plugin_hook(f"{_DECODE_RUNNER}.execute", type=HookType.AROUND)
def engram_stage_execute(original_fn, self, forward_batch, *args, **kwargs):
    """Refill the stage for this decode step before launching the graph."""
    stager = getattr(self, "_kunlun_engram_stager", None)
    if stager is not None:
        if getattr(self, "ragged_verify_mode", False):
            raise RuntimeError("engram stage: ragged verify replay is unsupported")
        if not stager.prepare(self.model_runner, forward_batch):
            raise RuntimeError("engram stage: batch preparation failed; replay denied")
    return original_fn(self, forward_batch, *args, **kwargs)
