# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Split the EAGLE draft decode chain into per-step single-forward graphs.

The upstream ``EAGLEDraftCudaGraphRunner`` captures ``draft_forward`` as a
whole: one graph that replays all ``speculative_num_steps`` draft forwards
back to back.  On Kunlun that graph embeds one DeepEP low-latency round per
step, and replaying several LL rounds inside a single graph is what wedges
every DP rank (each rank's poll loop then waits on peers that are not at the
same point).

This module keeps the chain eager at the Python level but graphs each
*single* draft model forward: one graph per captured batch size, replayed
once per step, with the per-step top-k post-process running between
replays.  Each graph therefore contains exactly one LL round, which is the
same shape the target decode graph already replays safely.

"""

from __future__ import annotations

from copy import copy
from dataclasses import replace

import torch

from sglang.kernels.ops.speculative.topk1 import draft_topk1_postprocess
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
)
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    EAGLEDraftCudaGraphRunner,
)
from sglang.srt.speculative.eagle_utils import per_step_draft_out_cache_loc


class _SingleStepDraftGraphRunner(EAGLEDraftCudaGraphRunner):
    """Capture one draft model forward instead of the whole chain."""

    def __init__(self, eagle_worker, step, **kwargs):
        # Keep the capture callbacks and one-step count private to this runner.
        worker = copy(eagle_worker)
        backend = copy(worker.draft_attn_backend)
        backend.attn_backends = [worker.draft_attn_backend.attn_backends[step]]
        backend.speculative_num_steps = 2
        # Capture with a single step so the buffers and the captured callable
        # cover exactly one forward.
        worker.speculative_num_steps = 1
        step_backend = backend.attn_backends[0]
        model_runner = worker.draft_runner
        reuse_indices = worker.index_share_for_mtp_iteration

        def _model_forward(fb):
            # draft_forward sets input_ids from the top-k index before the model
            # call; the capture batch is built with input_ids=None, so set it
            # here.  topk_index is a view of the static buffer, so the graph
            # captures a stable pointer that replay updates.
            fb.input_ids = fb.spec_info.topk_index.flatten()
            fb.reuse_dsa_topk_indices = reuse_indices
            # The outer capture context carries the multi-step backend, which
            # has no prefill_attention_backend_str; the model layer needs the
            # per-step backend (step 0 for a single-step graph).
            with forward_context(ForwardContext(attn_backend=step_backend)):
                return model_runner.forward(fb)

        # run_once() calls worker.draft_forward; capture the model forward only.
        worker.draft_forward = _model_forward
        super().__init__(
            worker, speculative_num_steps=1, draft_attn_backend=backend, **kwargs
        )

    def _postprocess_output_to_raw_bs(self, out, raw_bs):
        logits = out.logits_output
        return replace(
            out,
            logits_output=replace(
                logits,
                next_token_logits=logits.next_token_logits[:raw_bs],
                hidden_states=None
                if logits.hidden_states is None
                else logits.hidden_states[:raw_bs],
            ),
        )


def _bind_common_metadata(runners):
    # Bind only the two private wrappers after capture, never class-wide.
    from sglang.srt.layers.attention.dsa_backend import (
        DeepseekSparseAttnMultiStepBackend,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if len(runners) != 2:
        return
    a, b = runners
    wrappers = [r.draft_attn_backend for r in runners]
    if not all(
        type(w) is DeepseekSparseAttnMultiStepBackend and len(w.attn_backends) == 1
        for w in wrappers
    ):
        return
    x, y = [w.attn_backends[0] for w in wrappers]
    if (x.speculative_step_id, y.speculative_step_id) != (0, 1) or type(x) is not type(
        y
    ):
        return
    if (
        x.req_to_token.data_ptr() != y.req_to_token.data_ptr()
        or any(
            getattr(x, k) != getattr(y, k)
            for k in ("device", "real_page_size", "dsa_index_topk", "dsa_decode_impl")
        )
        or x.dsa_decode_impl == "flashmla_kv"
        or any(
            getattr(a, k) != getattr(b, k)
            for k in (
                "capture_bs",
                "captured_req_width",
                "seq_len_fill_value",
                "require_mlp_tp_gather",
            )
        )
    ):
        return
    # Identical raw inputs are copied separately by execute, including zero/fill
    # for padded rows. Do not substitute captured inputs or destination pointers.
    safe = set()
    for bs in a.capture_bs:
        m, n = x.decode_cuda_graph_metadata[bs], y.decode_cuda_graph_metadata[bs]
        if all(
            u.shape == v.shape
            and u.dtype == v.dtype
            and u.device == v.device
            and u.data_ptr() != v.data_ptr()
            for u, v in [
                (m.page_table_1, n.page_table_1),
                (m.cache_seqlens_int32, n.cache_seqlens_int32),
            ]
        ):
            safe.add(bs)

    def bind(i, w, backend):
        original = w.init_forward_metadata_out_graph

        def prepare(fb, in_capture=False):
            state = getattr(fb, "_chain_meta", None)
            bs = fb.batch_size
            if in_capture or state is None or bs not in safe:
                return original(fb, in_capture=in_capture)
            if i == 0:
                state[bs] = backend._precompute_replay_metadata(
                    bs=bs,
                    req_pool_indices=fb.req_pool_indices,
                    seq_lens=fb.seq_lens,
                    seq_lens_cpu=fb.seq_lens_cpu,
                    forward_mode=ForwardMode.DECODE,
                )
            elif bs not in state:
                return original(fb)
            backend.init_forward_metadata_replay_cuda_graph_from_precomputed(
                bs=bs, precomputed=state[bs], forward_mode=ForwardMode.DECODE
            )

        w.init_forward_metadata_out_graph = prepare

    bind(0, wrappers[0], x)
    bind(1, wrappers[1], y)


class SplitDraftChainRunner:
    """Drop-in replacement for the chain runner's ``execute``/``can_run_graph``.

    Only constructed for the seeded GLM DSA NextN path by the capture hook.
    """

    def __init__(self, eagle_worker, **kwargs):
        self.eagle_worker = eagle_worker
        self._steps = eagle_worker.speculative_num_steps
        self.runners = [
            _SingleStepDraftGraphRunner(eagle_worker, i, **kwargs)
            for i in range(self._steps - 1)
        ]
        _bind_common_metadata(self.runners)
        self._single = self.runners[0]
        # Attributes other call sites read off the runner.
        self.buffers = self._single.buffers
        self.model_runner = self._single.model_runner
        self.draft_attn_backend = self._single.draft_attn_backend

    def __getattr__(self, name):
        # Delegate anything else (capture_bs, _make_graph_key, ...) to the
        # single-step runner.
        return getattr(self._single, name)

    def can_run_graph(self, forward_batch):
        """Return whether every rank can replay the batch, including idle ranks."""
        ok = all(r.can_run_graph(forward_batch) for r in self.runners)
        idle = forward_batch.forward_mode.is_idle()
        seeded = getattr(forward_batch.spec_info, "dsa_topk_indices", None) is not None
        ok = bool(ok and (idle or seeded))
        group = self.model_runner.tp_group.cpu_group
        flag = torch.tensor(int(ok), dtype=torch.int32, device="cpu")
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=group
        )
        return bool(flag.item())

    def execute(self, forward_batch):
        """Replay the draft steps and return parents, score indices, tokens, and None."""
        worker = self.eagle_worker
        forward_batch = copy(forward_batch)
        spec_info = forward_batch.spec_info = copy(forward_batch.spec_info)
        positions = forward_batch.positions.clone()
        seed = spec_info.dsa_topk_indices
        topk_p = spec_info.topk_p
        topk_index = spec_info.topk_index
        hidden_states = spec_info.hidden_states
        out_cache_loc = (
            forward_batch.out_cache_loc.new_empty((self._steps, 0))
            if forward_batch.batch_size == 0
            else per_step_draft_out_cache_loc(
                forward_batch.out_cache_loc,
                forward_batch.batch_size,
                worker.topk,
                self._steps,
            )
        )
        bs = topk_index.shape[0]

        draft_tokens = torch.empty(
            (bs, self._steps), dtype=topk_index.dtype, device=topk_index.device
        )
        draft_tokens[:, :1].copy_(topk_index)

        forward_batch.reuse_dsa_topk_indices = True
        common = {}  # local to this rank and this execute only
        for i, runner in enumerate(self.runners):
            spec_info.topk_p = topk_p
            spec_info.topk_index = topk_index
            spec_info.hidden_states = hidden_states
            forward_batch.out_cache_loc = out_cache_loc[i]
            step_batch = copy(forward_batch)
            step_batch._chain_meta = common
            step_batch.positions = positions
            spec_info.dsa_topk_indices = seed
            try:
                logits_output = runner.execute(step_batch).logits_output
            finally:
                del step_batch._chain_meta
            topk_p, topk_index = draft_topk1_postprocess(
                logits_output.next_token_logits,
                positions,
                draft_tokens,
                i + 1,
            )
            hidden_states = logits_output.hidden_states

        parent_list = worker._topk1_parents_prealloc[:bs]
        top_scores_index = worker._topk1_score_indices_prealloc[:bs]
        return parent_list, top_scores_index, draft_tokens, None
