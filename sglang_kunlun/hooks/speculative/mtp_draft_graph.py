# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Select the Kunlun EAGLE draft graph policy without changing target graphs."""

import logging
import os

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)


def _draft_graph_mode():
    mode = os.getenv("SGLANG_KUNLUN_DRAFT_GRAPH", "").strip().lower()
    if not mode:
        legacy = os.getenv("SGLANG_KUNLUN_SKIP_DRAFT_GRAPH", "1").strip().lower()
        return "full" if legacy in ("0", "false", "no", "off") else "skip"
    if mode not in ("skip", "extend", "chain", "full"):
        logger.warning("Unknown Kunlun draft graph mode %r; using skip", mode)
        return "skip"
    return mode


def _supports_chain(worker):
    from sglang.srt.layers.attention.dsa_backend import (
        DeepseekSparseAttnMultiStepBackend,
    )

    config = worker.draft_runner.model_config.hf_config
    return (
        getattr(config, "model_type", None) == "glm_moe_dsa"
        and getattr(config, "architectures", None) == ["GlmMoeDsaForCausalLMNextN"]
        and worker.speculative_num_steps == 3
        and worker.topk == 1
        and worker.hot_token_id is None
        and not worker.server_args.speculative_use_rejection_sampling
        and worker.seed_dsa_topk_from_draft_extend
        and type(worker.draft_attn_backend) is DeepseekSparseAttnMultiStepBackend
        and len(worker.draft_attn_backend.attn_backends) == 2
    )


@plugin_hook(
    "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker._capture_cuda_graphs",
    type=HookType.AROUND,
)
def gate_draft_cuda_graphs(original_fn, self, *args, **kwargs):
    """Capture only the selected draft phases, with upstream's real worker shape."""
    mode = _draft_graph_mode()
    if mode == "skip" or self.server_args.disable_cuda_graph:
        self.cuda_graph_runner = self.cuda_graph_runner_for_draft_extend = None
        return

    if mode == "full":
        return original_fn(self, *args, **kwargs)

    from sglang.srt.speculative import eagle_worker_v2 as engine

    self.cuda_graph_runner = self.cuda_graph_runner_for_draft_extend = None
    if (
        engine._is_cpu
        or self.target_worker.device not in ("cuda", "xpu")
        or not (engine._is_cuda or engine._is_xpu)
        or engine.check_cuda_graph_backend(engine.Phase.DECODE, engine.Backend.DISABLED)
        or engine.get_model().model_impl == "mindspore"
    ):
        return

    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    if mode == "chain" and _supports_chain(self):
        from sglang_kunlun.hooks.speculative.draft_chain_split import (
            SplitDraftChainRunner,
        )

        self.cuda_graph_runner = SplitDraftChainRunner(self)

    # Deliberately narrower than upstream: only the DSA extend backend used by
    # this adaptation. Never patch upstream factories or change the step count
    # to trick the upstream capture routine into skipping its decode block.
    if isinstance(self.draft_extend_attn_backend, DeepseekSparseAttnBackend) and not (
        engine.envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.get()
    ):
        self.cuda_graph_runner_for_draft_extend = (
            engine.EAGLEDraftExtendCudaGraphRunner(self)
        )
