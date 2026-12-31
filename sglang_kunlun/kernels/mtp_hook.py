# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun torch replacements for the NextN/MTP draft decode path.

``EAGLEWorkerV2.draft_forward`` takes the fused topk=1 path whenever
``_is_cuda`` is true (Kunlun reports ``device_type = "cuda"``):

    topk_p, topk_index = draft_topk1_postprocess(logits, positions,
                                                 draft_tokens, i + 1)

The upstream implementation is a Triton split-argmax kernel pair
(``sglang.kernels.ops.speculative.topk1``) which has no backend on this
platform (``0 compatible backends for target (cuda)``), so the very first
draft-decode CUDA graph capture fails.  The torch body below performs the same
work: one argmax over the vocab per request, ``topk_p = 1`` (greedy chain),
write the draft-token slot in place, and advance ``positions`` by one.
"""

from __future__ import annotations

import torch

from sglang_kunlun.kernels.kernel_ops import register_triton_op


@register_triton_op(
    "sglang.kernels.ops.speculative.topk1",
    "draft_topk1_postprocess",
    metadata={"call_style": "direct"},
)
def draft_topk1_postprocess(
    next_token_logits: torch.Tensor,
    positions: torch.Tensor,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
):
    """Greedy topk=1 draft postprocess without the Triton split reduction."""

    # The XSpeedGate op is named for the fused MTP path rather than the
    # upstream SGLang replacement point. Import the extension explicitly:
    # torch.ops does not load an unimported custom-op library on its own.
    try:
        import xspeedgate_ops  # noqa: F401

        native = getattr(
            torch.ops.xspeedgate_ops, "fused_mtp_greedy_topk1_postprocess", None
        )
        if native is not None:
            return native(
                next_token_logits, positions, draft_tokens, draft_token_column
            )
    except Exception:  # noqa: BLE001 - retain the existing torch fallback
        pass

    bs, _vocab_size = next_token_logits.shape
    device = next_token_logits.device
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=device)
    topk_index = torch.empty((bs, 1), dtype=torch.int64, device=device)
    if bs == 0:
        return topk_p, topk_index

    vals = next_token_logits.to(torch.float32)
    # Same contract as the kernel: NaNs must not win over the masked tail.
    vals = torch.where(vals == vals, vals, torch.full_like(vals, -1e30))
    index = vals.argmax(dim=-1)

    topk_index[:, 0] = index
    topk_p.fill_(1.0)
    if draft_tokens is not None:
        draft_tokens[:, draft_token_column] = index
    positions.add_(1)
    return topk_p, topk_index


# ---------------------------------------------------------------------------
# Target-verify prep / postprocess (0.5.24 moved these from
# ``sglang.srt.speculative.triton_ops.*`` into ``sglang.kernels.ops.speculative``
# and split each Triton kernel into a ``*_func`` Python wrapper).  None of them
# have an XPU backend, and the verify seam runs eagerly on the first request,
# so each one needs a torch body before the first token comes back.
# ---------------------------------------------------------------------------


@register_triton_op(
    "sglang.kernels.ops.speculative.cache_locs",
    "assign_extend_cache_locs_uniform_func",
    metadata={"call_style": "direct"},
)
def assign_extend_cache_locs_uniform_func(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    start_offset: torch.Tensor,
    batch_size: int,
    draft_token_num: int,
    device,
) -> torch.Tensor:
    """``[bs, draft_token_num]`` contiguous view of each row's verify slots."""

    if batch_size == 0:
        return torch.empty((0,), dtype=torch.int64, device=device)
    rows = req_to_token.index_select(0, req_pool_indices.to(torch.long))
    offs = torch.arange(
        draft_token_num, device=req_to_token.device, dtype=torch.long
    )
    idx = start_offset[:batch_size].to(torch.long).unsqueeze(1) + offs.unsqueeze(0)
    return rows.gather(1, idx).to(torch.int64).reshape(-1)


@register_triton_op(
    "sglang.kernels.ops.speculative.cache_locs",
    "assign_draft_cache_locs_contiguous",
)
def assign_draft_cache_locs_contiguous(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    seq_lens: torch.Tensor,
    out_cache_loc: torch.Tensor,
    pool_len: int,
    topk: int,
    speculative_num_steps: int,
    *,
    grid=None,
) -> None:
    """Draft-decode cache slots for the contiguous (page_size==1 or topk==1) case."""

    bs = int(grid[0]) if grid is not None else int(seq_lens.numel())
    if bs == 0:
        return
    copy_len = int(topk) * int(speculative_num_steps)
    assign = getattr(torch.ops.xspeedgate_ops, "assign_draft_cache_locs_page_size_1", None)
    if (
        assign is not None
        and req_to_token.is_cuda
        and req_to_token.ndim == 2
        and req_to_token.size(1) == pool_len
        and req_to_token.dtype in (torch.int32, torch.int64)
        and out_cache_loc.dtype in (torch.int32, torch.int64)
        and req_pool_indices.device == seq_lens.device == out_cache_loc.device == req_to_token.device
        and req_to_token.is_contiguous()
        and out_cache_loc.is_contiguous()
        and req_pool_indices.ndim == seq_lens.ndim == out_cache_loc.ndim == 1
        and req_pool_indices.dtype in (torch.int32, torch.int64)
        and seq_lens.dtype in (torch.int32, torch.int64)
        and topk > 0 and speculative_num_steps > 0
        and 0 < bs <= min(req_pool_indices.numel(), seq_lens.numel())
        and out_cache_loc.numel() >= bs * copy_len
    ):
        # Slice to the launch grid, including for wheels without a bs argument.
        # The output slice directly aliases the caller's int64 or int32 buffer.
        assign(
            req_pool_indices[:bs].to(torch.int64).contiguous(),
            req_to_token,
            seq_lens[:bs].to(torch.int64).contiguous(),
            out_cache_loc[: bs * copy_len],
            pool_len,
            topk,
            speculative_num_steps,
        )
        return
    rows = req_to_token.index_select(0, req_pool_indices[:bs].to(torch.long))
    offs = torch.arange(copy_len, device=req_to_token.device, dtype=torch.long)
    idx = seq_lens[:bs].to(torch.long).unsqueeze(1) + offs.unsqueeze(0)
    out_cache_loc[: bs * copy_len].copy_(rows.gather(1, idx).reshape(-1))


@register_triton_op(
    "sglang.kernels.ops.speculative.eagle",
    "fill_bonus_tokens_func",
    metadata={"call_style": "direct"},
)
def fill_bonus_tokens_func(
    accept_tokens: torch.Tensor,
    accept_lens: torch.Tensor,
    bonus_tokens: torch.Tensor,
    accept_stride: int,
    batch_size: int,
) -> None:
    """Write the last accepted token per request into ``bonus_tokens``."""
    torch.ops.xspeedgate_ops.fill_bonus_tokens(
        accept_tokens, accept_lens, bonus_tokens, accept_stride, batch_size
    )


@register_triton_op(
    "sglang.kernels.ops.speculative.eagle",
    "fill_accept_out_cache_loc_func",
    metadata={"call_style": "direct"},
)
def fill_accept_out_cache_loc_func(
    accept_index: torch.Tensor,
    out_cache_loc: torch.Tensor,
    accept_out_cache_loc: torch.Tensor,
    size: int,
) -> None:
    """Compact ``out_cache_loc[accept_index]`` over the non ``-1`` entries."""

    if size == 0:
        return
    flat = accept_index.reshape(-1)[:size].to(torch.long)
    valid = flat != -1
    dst = torch.cumsum(valid.to(torch.int64), dim=0) - 1
    accept_out_cache_loc.index_put_((dst[valid],), out_cache_loc[flat[valid]])
