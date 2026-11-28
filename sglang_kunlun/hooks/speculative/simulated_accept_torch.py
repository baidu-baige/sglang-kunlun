"""Torch replacement for simulated_accept Triton kernel on Kunlun XPU."""

from __future__ import annotations

import torch

from sglang_kunlun.kernels.kernel_ops import register_triton_op


@register_triton_op(
    "sglang.kernels.ops.speculative.simulated_accept",
    "simulated_accept",
)
def simulated_accept_kunlun(
    *,
    accept_indices,
    predict_tokens,
    num_correct_drafts,
    candidate_tokens,
    target_tokens,
    width,
    num_accept_tokens,
    real_tokens,
):
    """Force num_accept_tokens accepted drafts per request via pure Torch."""
    bs = accept_indices.shape[0]
    out = torch.full(
        (bs, width), -1, dtype=torch.int32, device=accept_indices.device
    )
    if bs == 0:
        return out
    out[:, :num_accept_tokens] = accept_indices[:, 0].view(-1, 1) + torch.arange(
        num_accept_tokens, device=accept_indices.device
    )
    num_correct_drafts.fill_(num_accept_tokens - 1)

    if not real_tokens:
        predict_tokens.fill_(100)
        return out

    if num_accept_tokens > 1:
        draft_nodes = out[:, : num_accept_tokens - 1].long()
        predict_tokens[draft_nodes] = candidate_tokens[:, 1:num_accept_tokens].to(
            dtype=predict_tokens.dtype
        )
    bonus_nodes = out[:, num_accept_tokens - 1].long()
    predict_tokens[bonus_nodes] = target_tokens[:, num_accept_tokens - 1].to(
        dtype=predict_tokens.dtype
    )
    return out
