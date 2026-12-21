"""Fused greedy draft step for the ERNIE 5.5 post-Markov activation."""

import logging
from importlib import import_module

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)
# The P800 kernel assigns one input row per active cluster.
_MAX_ROWS = 12
_reported = False

# HookRegistry resolves the callable through its parent package.
import_module("sglang.srt.speculative.dspark_components.dspark_draft")


@plugin_hook(
    "sglang.srt.speculative.dspark_components.dspark_draft._draft_step",
    type=HookType.AROUND,
)
def dspark_post_markov_native(original, markov_head, prev_tokens, base_logits, **kwargs):
    """Return draft tokens and Markov state using native fusion when supported."""
    global _reported

    activation = getattr(markov_head, "step_logits_activation", None)
    if (
        activation is None
        or kwargs["logits_out"] is not None
        or kwargs["sharded_accept"]
        or markov_head.vocab_shard is not None
        or markov_head.step_softcap is not None
        or markov_head.step_vocab_limit is not None
        or not base_logits.is_cuda
        or base_logits.ndim != 2
        or not base_logits.numel()
        or base_logits.shape[1] != markov_head.vocab_size
        or base_logits.dtype not in (torch.float16, torch.float32)
        or base_logits.stride(1) != 1
        or markov_head.step_logits_dtype(base_logits.dtype) != torch.float32
    ):
        if not _reported:
            _reported = True
            logger.info(
                "ERNIE 5.5 native DSpark post-Markov step SKIPPED: "
                "activation=%s logits_out=%s sharded_accept=%s vocab_shard=%s "
                "softcap=%s vocab_limit=%s base=(%s, %s) stride1=%s step_dtype=%s",
                activation is not None,
                kwargs["logits_out"] is not None,
                kwargs["sharded_accept"],
                markov_head.vocab_shard is not None,
                getattr(markov_head, "step_softcap", None) is not None,
                getattr(markov_head, "step_vocab_limit", None) is not None,
                tuple(base_logits.shape), base_logits.dtype,
                base_logits.stride(1) if base_logits.ndim == 2 else None,
                markov_head.step_logits_dtype(base_logits.dtype)
                if base_logits.ndim == 2 and base_logits.numel()
                else None,
            )
        return original(markov_head, prev_tokens, base_logits, **kwargs)

    from sglang.srt.models.ernie55_dspark import Ernie5_5_MoeForCausalLMDSpark

    model = getattr(activation, "__self__", None)
    if (
        not isinstance(model, Ernie5_5_MoeForCausalLMDSpark)
        or model.markov_head is not markov_head
        or getattr(activation, "__func__", None) is not Ernie5_5_MoeForCausalLMDSpark._multimax
    ):
        return original(markov_head, prev_tokens, base_logits, **kwargs)

    from xspeedgate_ops import ops

    native_step = getattr(ops, "dspark_post_markov_multimax_step", None)
    if native_step is None:
        return original(markov_head, prev_tokens, base_logits, **kwargs)
    bias, state = markov_head.step_bias(
        prev_tokens, hidden_states=kwargs["hidden_states"], state=kwargs["state"]
    )
    bias = bias.float().contiguous()
    tokens = torch.empty(base_logits.shape[0], device=base_logits.device, dtype=torch.int64)
    for start in range(0, base_logits.shape[0], _MAX_ROWS):
        rows = slice(start, start + _MAX_ROWS)
        native_step(
            base_logits[rows], bias[rows], model.multimax_ranges, model.multimax_ts,
            token_ids_out=tokens[rows], step=kwargs["step"],
        )
    if not _reported:
        logger.info("ERNIE 5.5 native DSpark post-Markov step returned (rows=%d)", tokens.numel())
        _reported = True
    return tokens, state
