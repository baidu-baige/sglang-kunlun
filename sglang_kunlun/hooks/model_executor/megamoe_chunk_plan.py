# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Supply MegaMoE with the current eager batch's padded DP token counts."""

from sglang.srt.distributed.parallel_state import get_moe_ep_group, get_tp_group
from sglang.srt.layers.dp_attention import get_attention_dp_size
from sglang.srt.plugins.hook_registry import HookType, plugin_hook

from sglang_kunlun.hooks.layers.moe.megamoe_cocopod import (
    _env_truthy,
    eager_chunk_plan,
    is_megamoe_enabled_for_w4a8,
    is_megamoe_enabled_for_w8a8,
)


def _get_eager_chunk_plan(model_runner, forward_batch):
    args = model_runner.server_args
    if (
        type(model_runner.model).__name__
        not in ("GlmMoeDsaForCausalLM", "Glm4MoeLiteForCausalLM")
        or model_runner.is_draft_worker
        or not args.enable_dp_attention
        or args.moe_a2a_backend != "deepep"
        or args.pp_size != 1
        or args.attn_cp_size != 1
        or args.dcp_size != 1
        or args.enable_prefill_cp
        or args.enable_two_batch_overlap
        or args.enable_pdmux
        or args.elastic_ep_backend is not None
    ):
        return None, None

    # On this layout attention TP/CP are both 1 and DP rank equals TP rank.
    # Require EP to be the very same group; equal group sizes alone aren't enough.
    tp = get_tp_group()
    if (
        tp.world_size not in (2, 4, 8)
        or get_attention_dp_size() != tp.world_size
        or get_moe_ep_group().device_group is not tp.device_group
    ):
        return None, None

    # ModelRunner has already run prepare_mlp_sync_batch. Use the padded list
    # from this ForwardBatch, not the DP module's sticky last-batch state.
    # Selection depends only on group-wide config and the shared token list;
    # never use this rank's token count to decide whether to enter all_reduce.
    counts = forward_batch.global_num_tokens_cpu
    if (
        not isinstance(counts, (list, tuple))
        or len(counts) != tp.world_size
        or not all(type(n) is int and n >= 0 for n in counts)
    ):
        return None, None
    return tp.device_group, max(counts)


@plugin_hook(
    "sglang.srt.model_executor.runner.eager_runner.EagerRunner.execute",
    type=HookType.AROUND,
)
def _megamoe_eager_chunk_plan(original_fn, self, forward_batch, *args, **kwargs):
    ep_group, max_tokens = None, None
    if not _env_truthy("SGLANG_OPT_MEGA_MOE_PER_LAYER_CHUNK_SYNC") and (
        is_megamoe_enabled_for_w4a8() or is_megamoe_enabled_for_w8a8()
    ):
        ep_group, max_tokens = _get_eager_chunk_plan(self.model_runner, forward_batch)
    with eager_chunk_plan(ep_group, max_tokens):
        return original_fn(self, forward_batch, *args, **kwargs)
