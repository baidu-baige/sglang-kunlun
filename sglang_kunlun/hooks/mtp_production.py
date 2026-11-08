"""Atomic Kunlun MTP token, KV-length, metadata, and graph contract hooks."""

from __future__ import annotations

import contextlib
import logging
import os
import time

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

from sglang_kunlun.hooks.models.mtp_input_correction import (
    BLOCKS_SUFFIX,
    MODEL_ATTR,
    attach_correction,
    corrected_hidden,
    load_blocks_from_checkpoint,
    mtp_input_correction_enabled,
)

logger = logging.getLogger(__name__)


# --- replace-hook sub-probes ----------------------------------------------
# The REPLACE hook below is the implementation decode actually runs; the
# upstream EagleDraftWorker._draft_extend_for_decode is dead code (probes there
# never print). Split the ~15 ms at the four boundaries that matter:
#   inputs   entry -> prepare call (MTP input correction + index bookkeeping)
#   prepare  prepare_for_draft_extend_kunlun (already measured ~3.8 ms)
#   exec     graph execute / eager draft-extend forward
#   post     argmax + next-draft-input construction
_DH_ON = os.environ.get("SGLANG_KUNLUN_PROBE", "0") not in ("", "0")
_DH_ACC = {}
_DH_N = 0
_DH_LAST = {}
_DH_SEGS = (
    ("inputs", "g0", "g1"),
    ("prepare", "g1", "g2"),
    ("exec", "g2", "g3"),
    ("post", "g3", "g4"),
)


def _dh(name):
    if _DH_ON:
        _DH_ACC[name] = time.perf_counter()


def _dh_report():
    global _DH_N
    if not _DH_ON:
        return
    _dh("g4")
    _DH_N += 1
    if _DH_N % 50:
        return
    parts = [
        f"{n}={(_DH_ACC[b] - _DH_ACC[a]) * 1000:.2f}"
        for n, a, b in _DH_SEGS
        if a in _DH_ACC and b in _DH_ACC
    ]
    total = (_DH_ACC["g4"] - _DH_ACC["g0"]) * 1000
    logger.debug(
        "[PROBE_DE3] n=%d total=%.2fms %s | can_graph=%s bs=%s",
        _DH_N,
        total,
        " ".join(parts),
        _DH_LAST.get("can_graph"),
        _DH_LAST.get("bs"),
    )


# ---------------------------------------------------------------------------
# Draft-extend prepare probes (Kunlun hook -- this is the implementation the
# decode actually runs; the upstream `prepare_for_draft_extend` in
# eagle_worker_common is replaced, so probes there never fire).
#
# The accepted-only path does device->host conversions:
#   accept_lens.to("cpu").tolist()      (e1 -> e2)
#   seq_lens.to("cpu").tolist()/sum()   (inside e3)
# Each is a hard sync on whatever the verify forward just enqueued, which is why
# the cost shows up as host time in draft_extend, vanishes under PROBE_SYNC=1,
# and is unaffected by the plan-stream bypass.
# ---------------------------------------------------------------------------
_DE_ON = os.environ.get("SGLANG_KUNLUN_PROBE", "0") not in ("", "0")
_DE_ACC = {}
_DE_N = 0
_DE_LAST = {"accepted_only": None}
_DE_SEGS = (
    ("prep", "e0", "e1"),
    ("d2h", "e1", "e2"),
    ("meta", "e2", "e3"),
    ("attn", "e3", "e4"),
)


def _de(name):
    if _DE_ON:
        _DE_ACC[name] = time.perf_counter()


def _de_report():
    global _DE_N
    if not _DE_ON:
        return
    _de("e4")
    _DE_N += 1
    if _DE_N % 50:
        return
    parts = [
        f"{n}={(_DE_ACC[b] - _DE_ACC[a]) * 1000:.2f}"
        for n, a, b in _DE_SEGS
        if a in _DE_ACC and b in _DE_ACC
    ]
    total = (_DE_ACC["e4"] - _DE_ACC["e0"]) * 1000
    logger.debug(
        "[PROBE_DE] n=%d total=%.2fms %s | accepted_only=%s",
        _DE_N,
        total,
        " ".join(parts),
        _DE_LAST["accepted_only"],
    )


# One-shot state for the MTP input-correction diagnostics.
_MTP_CORRECTION_LOADED = False

def draft_forward_context(draft_model_runner):
    """Bind the ambient ForwardContext to the *draft* runner's attention backend.

    ``ModelRunner._forward_raw`` only publishes a ForwardContext when none is
    active (``if has_forward_context(): ctx_mgr = nullcontext()``). The
    draft-extend-for-decode call runs inside the target worker's forward, so the
    draft model would otherwise resolve ``get_attn_backend()`` -- and through it
    ``get_token_to_kv_pool()`` / the DSA indexer metadata -- to the *target*
    backend, whose ``forward_metadata`` describes a different batch. Overriding
    the single-field context is the documented pattern for exactly this case.
    """
    from sglang.srt.model_executor.forward_context import (
        ForwardContext,
        forward_context,
    )

    return forward_context(ForwardContext(attn_backend=draft_model_runner.attn_backend))


def accepted_prefix_indices(accept_lens, tokens_per_request):
    """Flatten accepted prefixes from fixed-width per-request speculative rows."""
    if accept_lens.numel() == 0:
        # An empty local batch (a DP rank with nothing to decode this step) would
        # build a ``{0, 1}`` comparison, which the XMLIR ``lt`` kernel rejects
        # outright ([INVALID-SHAPE]{0, 1}). Return the empty index directly.
        return accept_lens.new_empty((0,), dtype=torch.int64)
    columns = torch.arange(
        tokens_per_request, device=accept_lens.device, dtype=accept_lens.dtype
    )
    rows = (
        torch.arange(
            accept_lens.numel(), device=accept_lens.device, dtype=accept_lens.dtype
        )
        * tokens_per_request
    )
    return (rows[:, None] + columns)[columns < accept_lens[:, None]].to(torch.int64)


def packed_rows_fit_fixed_width(accepted_lengths, width: int) -> bool:
    """Return whether packed rows exactly match fixed-width graph request slots."""
    return all(length == width for length in accepted_lengths)


def can_run_draft_extend_graph(cuda_graph_runner, forward_batch) -> bool:
    """Reject ragged accepted-only Draft Extend at every graph boundary."""
    return bool(
        cuda_graph_runner
        and not getattr(forward_batch, "_kunlun_ragged_draft_extend", False)
        and cuda_graph_runner.can_run_graph(forward_batch)
    )


def prepare_for_draft_extend_kunlun(
    self,
    draft_extend_input,
    batch,
    predict,
    num_draft_tokens,
    draft_model_runner,
    cuda_graph_runner,
    *,
    iteration_ids=None,
    kv_loc_plan=None,
    write_cols=None,
    iteration_ids=None,
):
    """Build fixed-width graph metadata or correct ragged eager metadata."""
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardBatch,
        ForwardMode,
    )
    from sglang.srt.utils.async_probe import maybe_detect_oob

    try:
        from sglang.srt.utils.common import is_npu
    except ImportError:  # 0.5.23 moved is_npu to utils.device
        from sglang.srt.utils.device import is_npu

    _de("e0")
    batch_size = len(batch.seq_lens)
    accept_lens = draft_extend_input.num_accept_tokens
    accepted_only = accept_lens is not None and (
        predict.shape[0] != batch_size * num_draft_tokens
    )
    if accept_lens is not None and accept_lens.numel() != batch_size:
        # ``extend_seq_lens_cpu`` is taken from accept_lens while seq_lens /
        # req_pool_indices come from the batch, so a length mismatch silently
        # builds self-inconsistent DSA metadata (N extend lengths, batch_size
        # page-table rows) that only explodes later inside the indexer.
        raise RuntimeError(
            "kunlun draft-extend: accept_lens does not match the local batch "
            f"(accept_lens={accept_lens.detach().to('cpu').tolist()}, "
            f"batch_size={batch_size}, predict_rows={predict.shape[0]}, "
            f"num_draft_tokens={num_draft_tokens}, "
            f"forward_mode={batch.forward_mode})"
        )
    batch.spec_info = draft_extend_input
    batch.input_ids = predict
    maybe_detect_oob(
        predict,
        0,
        batch.model_config.vocab_size,
        "v2 prepare_for_draft_extend input_ids",
    )

    _de("e1")
    gpu_only = batch.seq_lens_cpu is None
    accepted_lengths_cpu = None
    if accepted_only:
        accepted_lengths_cpu = (
            accept_lens.detach().to(device="cpu", dtype=torch.int32).tolist()
        )

    _de("e2")
    _DE_LAST["accepted_only"] = accepted_only
    if gpu_only:
        batch.prefix_lens = batch.seq_lens.to(torch.int32)
        batch.extend_lens = (
            accept_lens.to(torch.int32)
            if accepted_only
            else torch.full(
                (batch_size,),
                num_draft_tokens,
                dtype=torch.int32,
                device=batch.seq_lens.device,
            )
        )
    else:
        batch.prefix_lens = batch.seq_lens_cpu.tolist()
        batch.extend_lens = (
            accepted_lengths_cpu
            if accepted_only
            else [num_draft_tokens] * batch_size
        )
    batch.extend_num_tokens = (
        predict.shape[0] if accepted_only else batch_size * num_draft_tokens
    )
    batch.forward_mode = (
        ForwardMode.IDLE
        if batch.forward_mode.is_idle()
        else ForwardMode.DRAFT_EXTEND_V2
    )
    batch.capture_hidden_mode = (
        CaptureHiddenMode.NULL
        if draft_model_runner.spec_algorithm.is_standalone()
        else CaptureHiddenMode.FULL
    )

    plan_kwargs = {}
    resolved_plan = iteration_ids if iteration_ids is not None else kv_loc_plan
    if resolved_plan is not None:
        plan_kwargs["iteration_ids"] = resolved_plan
        plan_kwargs["write_cols"] = write_cols
    # 0.5.23's iteration-ids KV plan; under a plain (non-unified) allocator it is
    # an identity pass-through that just carries ``out_cache_loc`` (no translate /
    # alloc kernel), so thread it through unchanged. If omitted, ``init_new``
    # builds its own, so passing it is purely to honour the caller's plan.
    if iteration_ids is not None:
        plan_kwargs["iteration_ids"] = iteration_ids
    forward_batch = ForwardBatch.init_new(
        batch,
        draft_model_runner,
        capture_hidden_mode=batch.capture_hidden_mode,
        return_hidden_states_before_norm=False,
        **plan_kwargs,
    )
    _de("e3")
    increment = (
        accept_lens.to(forward_batch.seq_lens.dtype)
        if accepted_only
        else num_draft_tokens
    )
    forward_batch.seq_lens = forward_batch.seq_lens + increment
    # The captured graph and DSV4 LoD use exactly num_draft_tokens queries per
    # request, so any shortened accepted-only row must use ragged eager metadata.
    packed_layout_safe = not accepted_only or packed_rows_fit_fixed_width(
        accepted_lengths_cpu, num_draft_tokens
    )
    forward_batch._kunlun_ragged_draft_extend = bool(
        accepted_only and not packed_layout_safe
    )

    if accepted_only:
        forward_batch.extend_seq_lens_cpu = accepted_lengths_cpu
        forward_batch.extend_prefix_lens_cpu = (
            batch.seq_lens.detach().to(device="cpu", dtype=torch.int32).tolist()
            if gpu_only
            else list(batch.prefix_lens)
        )
        draft_extend_input.extend_seq_lens_cpu = list(accepted_lengths_cpu)
        draft_extend_input.extend_seq_lens_tensor = forward_batch.extend_seq_lens

    if gpu_only:
        if accepted_only:
            forward_batch.seq_lens_cpu = forward_batch.seq_lens.detach().to(
                device="cpu", dtype=forward_batch.seq_lens.dtype
            )
            forward_batch.seq_lens_sum = int(forward_batch.seq_lens_cpu.sum())
        else:
            forward_batch.extend_seq_lens_cpu = [num_draft_tokens] * batch_size
    else:
        cpu_increment = (
            torch.tensor(batch.extend_lens, dtype=forward_batch.seq_lens_cpu.dtype)
            if accepted_only
            else num_draft_tokens
        )
        forward_batch.seq_lens_cpu = forward_batch.seq_lens_cpu + cpu_increment
        forward_batch.seq_lens_sum = int(forward_batch.seq_lens_cpu.sum())

    can_graph = can_run_draft_extend_graph(cuda_graph_runner, forward_batch)
    forward_batch._kunlun_can_run_draft_extend_graph = can_graph
    if not batch.forward_mode.is_idle() and not can_graph:
        # The DSA backend derives its per-request rows from ``seq_lens`` /
        # ``req_pool_indices`` but its per-token rows from ``extend_seq_lens``, so
        # any disagreement here produces metadata that does not describe this
        # batch and only fails much later inside the indexer.
        rows = {
            "seq_lens": forward_batch.seq_lens.numel(),
            "seq_lens_cpu": (
                None
                if forward_batch.seq_lens_cpu is None
                else forward_batch.seq_lens_cpu.numel()
            ),
            "req_pool_indices": forward_batch.req_pool_indices.numel(),
            "extend_seq_lens": (
                None
                if forward_batch.extend_seq_lens is None
                else forward_batch.extend_seq_lens.numel()
            ),
            "extend_seq_lens_cpu": (
                None
                if forward_batch.extend_seq_lens_cpu is None
                else len(forward_batch.extend_seq_lens_cpu)
            ),
            "batch_size": forward_batch.batch_size,
        }
        if len({v for v in rows.values() if v is not None}) != 1:
            raise RuntimeError(
                "kunlun draft-extend: inconsistent row counts before building DSA "
                f"metadata: {rows}, batch_seq_lens={len(batch.seq_lens)}, "
                f"accept_lens={accept_lens.detach().to('cpu').tolist()}, "
                f"predict_rows={predict.shape[0]}, accepted_only={accepted_only}, "
                f"num_draft_tokens={num_draft_tokens}, "
                f"seq_lens_cpu_values={forward_batch.seq_lens_cpu}"
            )
        # Build the metadata under the draft backend's own context: the DSA
        # backend resolves the KV pool through ``get_token_to_kv_pool()``, which
        # reads the ambient ForwardContext (still the target worker's here).
        backend = draft_model_runner.attn_backend
        with draft_forward_context(draft_model_runner):
            backend.init_forward_metadata(forward_batch)
        # Provenance for the indexer's alignment check: which backend object was
        # initialized, with which row counts, for which ForwardBatch.
        built = getattr(backend, "forward_metadata", None)
        forward_batch._kunlun_draft_meta_provenance = {
            "backend_id": id(backend),
            "backend_cls": type(backend).__name__,
            "fb_id": id(forward_batch),
            "rows": rows,
            "md_cache_seqlens": (
                None if built is None else built.cache_seqlens_int32.numel()
            ),
            "md_dsa_seqlens_expanded": (
                None if built is None else built.dsa_seqlens_expanded.numel()
            ),
        }
        if not is_npu() or can_graph:
            # ``replan_equivalent=True`` is required, not cosmetic: with DP
            # attention ``prepare_mlp_sync_batch`` pads this batch *after* we
            # pre-plan here (1 real request -> 4 rows of [5,1,1,1] in PD decode),
            # and ``needs_forward_metadata_init()`` only re-plans a marked batch
            # when the mark site declared the re-plan safe. Without the flag the
            # forward runs the padded batch against pre-padding metadata. This
            # site qualifies: it plans with the same backend object the forward
            # path uses and adds no view context.
            forward_batch.mark_forward_metadata_ready(replan_equivalent=True)
    _de_report()
    return forward_batch


@plugin_hook(
    "sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner."
    "EAGLEDraftExtendCudaGraphRunner.can_run_graph",
    type=HookType.AROUND,
)
def reject_ragged_draft_extend_graph_kunlun(original_fn, self, forward_batch):
    """Defensively reject accepted-only ragged rows in the graph runner itself."""
    if getattr(forward_batch, "_kunlun_ragged_draft_extend", False):
        return False
    return original_fn(self, forward_batch)


@plugin_hook(
    "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker._capture_cuda_graphs",
    type=HookType.REPLACE,
)
def capture_cuda_graphs_kunlun(self):
    """Version-pinned graph admission including Kunlun DSV4 without rebinding."""
    import sglang.srt.speculative.eagle_worker_v2 as upstream
    from sglang_kunlun.hooks.layers.attention.kunlun_deepseek_v4_backend import (
        KunlunDeepseekV4AttnBackend,
    )
    from sglang_kunlun.hooks.layers.attention.kunlun_nsa_backend import (
        KunlunDSAAttnBackend,
    )

    self.cuda_graph_runner = None
    self.cuda_graph_runner_for_draft_extend = None
    if upstream.check_cuda_graph_backend(upstream.Phase.DECODE, upstream.Backend.DISABLED):
        return
    if upstream.get_model().model_impl == "mindspore":
        return

    # Upstream's own accounting, which the 0.5.19 transcription dropped:
    # ``graph_memory_usage`` / ``graph_time_usage`` (base_spec_worker.py:82-93)
    # merge these two dicts, and the begin/end lines are the only evidence that
    # the draft graphs were captured at all. Without them the startup report
    # reads 0.00 GB for draft_decode / draft_extend on a server that did
    # capture, which is indistinguishable from capture being off (invariant I2).
    decode_backend = upstream.get_exec().graph.cuda_graph_config.decode.backend
    capture_bs, _ = upstream.get_batch_sizes_to_capture(self.draft_runner)

    device_to_draft_runner = {
        # NPU runners were dropped from eagle_worker_v2's namespace in 0.5.23;
        "npu": getattr(upstream, "EAGLEDraftNpuGraphRunner", None),
        "cuda": upstream.EAGLEDraftCudaGraphRunner,
        "musa": upstream.EAGLEDraftCudaGraphRunner,
    }
    if self.speculative_num_steps > 1:
        tic = upstream.time.perf_counter()
        before_mem = upstream.get_available_gpu_memory(self.device, self.gpu_id)
        upstream.log_info_on_rank0(
            upstream.logger,
            f"Capture draft decode CUDA graph begin. backend={decode_backend}, "
            f"num_tokens_per_req={self.topk}, bs={capture_bs}, "
            f"avail mem={before_mem:.2f} GB",
        )
        self.cuda_graph_runner = device_to_draft_runner[self.target_worker.device](self)
        after_mem = upstream.get_available_gpu_memory(self.device, self.gpu_id)
        capture_time = upstream.time.perf_counter() - tic
        self._specialized_graph_memory_usage["draft_decode"] = (
            self._specialized_graph_memory_usage.get("draft_decode", 0.0)
            + before_mem
            - after_mem
        )
        self._specialized_graph_time_usage["draft_decode"] = (
            self._specialized_graph_time_usage.get("draft_decode", 0.0) + capture_time
        )
        upstream.log_info_on_rank0(
            upstream.logger,
            "Capture draft decode CUDA graph end. "
            f"elapsed={capture_time:.2f} s, "
            f"mem usage={(before_mem - after_mem):.2f} GB, "
            f"avail mem={after_mem:.2f} GB.",
        )

    device_to_extend_runner = {
        "npu": getattr(upstream, "EAGLEDraftExtendNpuGraphRunner", None),
        "cuda": upstream.EAGLEDraftExtendCudaGraphRunner,
        "musa": upstream.EAGLEDraftExtendCudaGraphRunner,
    }
    supports_hip_aiter = False
    if upstream._is_hip:
        from sglang.srt.layers.attention.aiter_backend import AiterMultiStepDraftBackend

        supports_hip_aiter = isinstance(
            self.draft_attn_backend, AiterMultiStepDraftBackend
        )

    supported_backend_classes = tuple(
        backend_class
        for backend_class in (
            getattr(upstream, "TritonAttnBackend", None),
            getattr(upstream, "TRTLLMMLABackend", None),
            getattr(upstream, "TRTLLMHAAttnBackend", None),
            getattr(upstream, "TokenspeedMLABackend", None),
            getattr(upstream, "FlashInferAttnBackend", None),
            KunlunDeepseekV4AttnBackend,
            # GLM-5.3 (and any DSA/NSA model) runs ``KunlunDSAAttnBackend``;
            # without it here the draft-extend graph is never captured, which
            # silently keeps the whole MTP path on the eager branch.
            KunlunDSAAttnBackend,
        )
        if isinstance(backend_class, type)
    )
    supports_cuda_extend = (
        upstream._is_cuda or upstream._is_musa
    ) and isinstance(self.draft_extend_attn_backend, supported_backend_classes)
    if (
        self.draft_extend_attn_backend
        # 0.5.19 and 0.5.23 both gate the extend capture on this upstream
        # switch; the transcription never read it, so the documented way to
        # turn the draft-extend graph off silently did nothing.
        and not upstream.envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.get()
        and (upstream._is_npu or supports_cuda_extend or supports_hip_aiter)
    ):
        tic = upstream.time.perf_counter()
        before_mem = upstream.get_available_gpu_memory(self.device, self.gpu_id)
        upstream.log_info_on_rank0(
            upstream.logger,
            f"Capture draft extend CUDA graph begin. backend={decode_backend}, "
            f"num_tokens_per_req={self.speculative_num_draft_tokens}, "
            f"bs={capture_bs}, avail mem={before_mem:.2f} GB",
        )
        self.cuda_graph_runner_for_draft_extend = device_to_extend_runner[
            self.target_worker.device
        ](self)
        after_mem = upstream.get_available_gpu_memory(self.device, self.gpu_id)
        capture_time = upstream.time.perf_counter() - tic
        self._specialized_graph_memory_usage["draft_extend"] = (
            self._specialized_graph_memory_usage.get("draft_extend", 0.0)
            + before_mem
            - after_mem
        )
        self._specialized_graph_time_usage["draft_extend"] = (
            self._specialized_graph_time_usage.get("draft_extend", 0.0) + capture_time
        )
        upstream.log_info_on_rank0(
            upstream.logger,
            "Capture draft extend CUDA graph end. "
            f"elapsed={capture_time:.2f} s, "
            f"mem usage={(before_mem - after_mem):.2f} GB, "
            f"avail mem={after_mem:.2f} GB.",
        )


@plugin_hook(
    "sglang.srt.speculative.eagle_worker_v2.EAGLEWorkerV2.verify",
    type=HookType.AFTER,
)
def publish_verify_stride_kunlun(
    result, self, batch, pp_proxy_tensors=None, grammar_barrier=None
):
    """Carry the verify-time fixed row width to scheduler result processing."""
    # 0.5.22 inserted ``pp_proxy_tensors`` between ``batch`` and
    # ``grammar_barrier`` in ``EAGLEWorkerV2.verify``; an AFTER hook receives
    # the target's own arguments, so mirror it or the call raises TypeError.
    result.speculative_num_draft_tokens = self.speculative_num_draft_tokens
    return result


def _ensure_draft_input_correction(worker, model) -> None:
    """Attach the checkpoint's MTP input correction to the draft model once.

    The loader hook in ``models/deepseek_v4.py`` is the proper path, but which
    model module actually runs depends on the deployment; reading the tensor
    straight from the draft checkpoint here keeps the fix working regardless.
    """
    global _MTP_CORRECTION_LOADED
    if _MTP_CORRECTION_LOADED:
        return
    _MTP_CORRECTION_LOADED = True
    runner = getattr(worker, "draft_runner", None)
    model_path = getattr(getattr(runner, "model_config", None), "model_path", None)
    if not model_path:
        model_path = getattr(worker.server_args, "speculative_draft_model_path", None) or getattr(
            worker.server_args, "model_path", None
        )
    blocks = load_blocks_from_checkpoint(model_path)
    if blocks is None:
        logger.info(
            "sglang-kunlun: no %s in %s; MTP input correction stays off",
            BLOCKS_SUFFIX,
            model_path,
        )
        return
    attach_correction(model, blocks)
    logger.info(
        "sglang-kunlun: loaded MTP input correction %s from %s",
        tuple(blocks.shape),
        model_path,
    )


def correct_draft_input_hidden(worker, batch_result):
    """Apply the draft's MTP input correction to the target hidden, if any.

    Returns the corrected tensor (or ``None`` when there is nothing to do, so
    the caller leaves the batch result untouched).
    """
    if not mtp_input_correction_enabled():
        return None
    runner = getattr(worker, "draft_runner", None)
    model = getattr(runner, "model", None)
    if model is None:
        return None
    if getattr(model, MODEL_ATTR, None) is None:
        _ensure_draft_input_correction(worker, model)
    if getattr(model, MODEL_ATTR, None) is None:
        return None
    hidden = batch_result.logits_output.hidden_states
    corrected = corrected_hidden(model, hidden)
    if corrected is hidden:
        return None
    return corrected


def _is_ernie55_draft(self) -> bool:
    """True when the draft worker's model is ERNIE 5.5 (NextN)."""
    try:
        runner = getattr(self, "draft_runner", None) or getattr(
            self, "draft_model_runner", None
        )
        arch = runner.model_config.hf_config.architectures[0]
        return "Ernie5_5" in arch
    except Exception:
        return False


@plugin_hook(
    "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker._draft_extend_for_decode",
    type=HookType.REPLACE,
)
def draft_extend_for_decode_kunlun(
    self, batch, batch_result, *, kv_loc_plan=None, iteration_ids=None
):
    """Compact accepted request prefixes for synchronous DSV4 draft extend."""
    _dh("g0")
    import sglang.srt.speculative.eagle_worker_v2 as upstream

    # This REPLACE is DSV4-C128 production MTP machinery (online_c128_mtp,
    # swa_page_size). ERNIE 5.5's NextN draft is HCA + MLA, not C128, so route it
    # to the generic upstream draft-extend instead (matching bmu, which only
    # force-enables attn init and never reimplemented draft-extend). The REPLACE
    # wrapper stores the true upstream fn on ``__wrapped__``; the outer attn-init
    # AROUND is still active here, so the draft forward keeps its init patch.
    if _is_ernie55_draft(self):
        import inspect

        upstream_fn = inspect.unwrap(type(self)._draft_extend_for_decode)
        # Forward only the keyword-only params the genuine upstream accepts:
        # ``kv_loc_plan`` is a Kunlun-REPLACE-only param (not on upstream), so
        # pass it only if upstream has it; ``iteration_ids`` is upstream's own.
        params = inspect.signature(upstream_fn).parameters
        extra = {}
        if "iteration_ids" in params:
            extra["iteration_ids"] = iteration_ids
        if kv_loc_plan is not None and "kv_loc_plan" in params:
            extra["kv_loc_plan"] = kv_loc_plan
        return upstream_fn(self, batch, batch_result, **extra)

    # GLM-5.3's MTP input correction (QuaRot/R1 compensation for the draft's
    # input hidden, ``model.norm.mtp_input_correction.blocks``) is attached to
    # the draft model at load time by ``models/mtp_input_correction.py``. The
    # draft consumes the *target* hidden here (and in the prefill extend), so
    # correct it once per batch before it is compacted / indexed.
    corrected = correct_draft_input_hidden(self, batch_result)
    if corrected is not None:
        batch_result.logits_output.hidden_states = corrected

    if self.server_args.disable_overlap_schedule:
        num_correct_drafts = batch_result.accept_lens - 1
        accepted = accepted_prefix_indices(
            batch_result.accept_lens, self.speculative_num_draft_tokens
        )
        hidden_states = batch_result.logits_output.hidden_states
        hidden_states = (
            hidden_states.index_select(0, accepted)
            if hidden_states is not None
            else None
        )
        out_cache_loc = batch.out_cache_loc.index_select(0, accepted)
        select_index = torch.cumsum(batch_result.accept_lens, dim=0) - 1
        next_token_ids = batch_result.next_token_ids.index_select(0, accepted).to(
            torch.int64
        )
        # 0.5.22's ``kv_loc_plan`` owns the whole verify window; this path packs
        # only the accepted prefix rows, which is exactly what ``write_cols``
        # expresses (a flat index into the ``[bs, num_draft_tokens]`` window),
        # so the plan is bound with the same index the compaction uses.
        write_cols = accepted
    else:
        hidden_states = batch_result.logits_output.hidden_states
        out_cache_loc = batch.out_cache_loc
        # 0.5.23 precomputes the fixed-width extension indices inside the verify
        # path (``prepared_draft_extend_inputs``, an op-kernel path gated on
        # ``topk == 1`` and CUDA tensors) and hands them over ready-made. Use
        # them when present: the triple is exactly
        # ``(num_correct_drafts, select_index, next_token_ids)`` and recomputing
        # it here would drop the kernel's rounding and add a sync.
        prepared = getattr(batch_result, "prepared_draft_extend_inputs", None)
        if prepared is not None:
            num_correct_drafts, select_index, next_token_ids = prepared
        else:
            num_correct_drafts = batch_result.accept_lens - 1
            select_index = (
                torch.arange(len(batch.seq_lens), device=self.device)
                * self.speculative_num_draft_tokens
                + batch_result.accept_lens
                - 1
            )
            next_token_ids = batch_result.next_token_ids.to(torch.int64)
        # Full-width path: this forward writes the plan's whole window.
        write_cols = None

    if resolved_plan is not None:
        window = resolved_plan.write_virtual
        expected = len(batch.seq_lens) * self.speculative_num_draft_tokens
        if window is not None and window.numel() != expected:
            raise RuntimeError(
                "kunlun draft-extend: iteration_ids window does not match the "
                f"verify window (plan={window.numel()}, expected={expected}, "
                f"batch_size={len(batch.seq_lens)}, "
                f"num_draft_tokens={self.speculative_num_draft_tokens})"
            )

    draft_extend_input = upstream.EagleDraftExtendInput(
        hidden_states=hidden_states,
        num_correct_drafts=num_correct_drafts,
        num_accept_tokens=batch_result.accept_lens,
        num_tokens_per_req=self.speculative_num_draft_tokens,
        num_tokens_for_logprob_per_req=self.speculative_num_draft_tokens,
    )
    batch.out_cache_loc = out_cache_loc
    _dh("g1")
    with self.plan_stream_ctx:
        forward_batch = prepare_for_draft_extend_kunlun(
            self,
            draft_extend_input,
            batch,
            next_token_ids,
            self.speculative_num_draft_tokens,
            self.draft_runner,
            self.cuda_graph_runner_for_draft_extend,
            iteration_ids=resolved_plan,
            write_cols=write_cols,
            iteration_ids=iteration_ids,
        )
    _dh("g2")
    if self.plan_stream:
        torch.get_device_module(self.device).current_stream().wait_stream(
            self.plan_stream
        )

    can_graph = getattr(
        forward_batch, "_kunlun_can_run_draft_extend_graph", None
    )
    if can_graph is None:
        can_graph = can_run_draft_extend_graph(
            self.cuda_graph_runner_for_draft_extend, forward_batch
        )
    # GLM-5.2 MTP IndexShare: publish this extend's indexer top-k so the next
    # draft loop can seed its sparse selection instead of re-running the decode
    # indexer. The graph path is already wired by the runner (it hands the
    # captured buffer to spec_info during capture); the eager path owns it here.
    seed_enabled = bool(getattr(self, "seed_dsa_topk_from_draft_extend", False))
    if seed_enabled and not can_graph:
        forward_batch.spec_info.dsa_seed_topk_capture = (
            self._get_dsa_extend_topk_buf(forward_batch.input_ids.shape[0])
        )
    manager = self.draft_runner.canary_manager
    canary_context = (
        upstream.context_tuple(
            manager.with_ops_outside_graph(
                single_forward_indices=[0],
                maybe_inaccurate_forward_batch=forward_batch,
            ),
            manager.with_active_single_forward_manager(0),
        )
        if manager is not None
        else contextlib.nullcontext()
    )
    with draft_forward_context(self.draft_runner), canary_context:
        output = (
            # 0.5.23 moved the per-request row selection *into* the captured
            # graph: ``execute(forward_batch, select_index)`` copies the index
            # into ``buffers.select_index`` (runner:583), binds it on the
            # graph's own ``EagleDraftExtendInput`` (runner:379/423) so lm_head
            # and LAST hidden capture run on those rows only
            # (``num_tokens_for_logprob_per_req=1``), and returns
            # ``next_token_logits[:raw_bs]`` / ``hidden_states[:raw_bs]``
            # (runner:684). The 0.5.19 one-argument call is a TypeError on the
            # first graph-path draft extend.
            self.cuda_graph_runner_for_draft_extend.execute(
                forward_batch, select_index
            )
            if can_graph
            else self.draft_runner.forward(forward_batch).logits_output
        )
    _dh("g3")
    upstream.maybe_detect_nan(
        output.next_token_logits,
        f"draft_extend_for_decode (cuda_graph={can_graph})",
    )
    upstream.maybe_detect_inf(
        output.next_token_logits,
        f"draft_extend_for_decode (cuda_graph={can_graph})",
    )

    if not can_graph:
        # Eager path only. The graph runner already returned the selected
        # ``raw_bs`` rows, so re-indexing them with token-space positions reads
        # out of range. Mirrors upstream eagle_worker_v2.py:1236-1243.
        output.next_token_logits = output.next_token_logits[select_index]
        if output.hidden_states is not None:
            output.hidden_states = output.hidden_states[select_index]
    if self.server_args.speculative_use_rejection_sampling:
        # 0.5.23 replaced the `renorm_draft_probs` + `fast_sample` pair here
        # with `sample_draft_proposal`, which draws X from q and returns
        # (q, q(X), X) together, and threads the per-request sampling seed plus
        # the row positions into the draw. The accept test is only unbiased if
        # the q handed to verify is exactly the distribution X came from, so use
        # upstream's combined helper rather than re-deriving q.
        draft_probs, topk_p, topk_index = upstream.sample_draft_proposal(
            output.next_token_logits,
            batch.sampling_info.temperatures,
            batch.sampling_info.top_ks,
            sampling_seed=batch.sampling_info.sampling_seed,
            positions=batch_result.new_seq_lens,
        )
    elif self.topk == 1 and not upstream._is_hip:
        topk_index = torch.argmax(output.next_token_logits, dim=-1, keepdim=True)
        topk_p = torch.ones_like(topk_index, dtype=torch.float32)
        draft_probs = None
    else:
        probs = upstream.renorm_draft_probs(
            output.next_token_logits,
            batch.sampling_info,
            self.server_args.speculative_use_rejection_sampling,
        )
        topk_p, topk_index = upstream.fast_topk(probs, self.topk, dim=-1)
        draft_probs = None

    next_draft_input = batch_result.next_draft_input
    next_draft_input.topk_p = topk_p
    next_draft_input.topk_index = topk_index
    next_draft_input.hidden_states = output.hidden_states
    if seed_enabled:
        # One index row per request, taken from the last accepted position
        # (``select_index``), which is the position whose context the next draft
        # loop's first query continues from.
        seed_capture = (
            self.cuda_graph_runner_for_draft_extend.buffers.dsa_seed_topk_capture
            if can_graph
            else forward_batch.spec_info.dsa_seed_topk_capture
        )
        if seed_capture is not None:
            next_draft_input.dsa_topk_indices = seed_capture[select_index]
    if self.server_args.speculative_use_rejection_sampling:
        next_draft_input.draft_probs = draft_probs
    # 0.5.23 lets the caller reuse the draft graph only when the next loop's
    # indexer seed exists; leaving this unset forces the eager path every step.
    next_draft_input.cuda_graph_compatible = not (
        seed_enabled and getattr(next_draft_input, "dsa_topk_indices", None) is None
    )
    _DH_LAST["can_graph"] = can_graph
    _DH_LAST["bs"] = len(batch.seq_lens)
    _dh_report()
