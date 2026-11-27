"""Prefill-CP engram lookup: replace AllReduce + slice with ReduceScatter."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.layers.dp_attention import attn_cp_all_gather_into_tensor
from sglang.srt.runtime_context import get_parallel


def _cp_tp_groups_match(parallel) -> bool:
    """Return True when CP and TP groups share identical ordered ranks."""
    cp, tp = parallel.attn_cp_group, parallel.tp_group
    n, r = parallel.attn_cp_size, parallel.attn_cp_rank
    return (
        n > 1
        and parallel.tp_size == n
        and parallel.tp_rank == r
        and cp is not None
        and tp is not None
        and cp.world_size == tp.world_size == n
        and cp.rank_in_group == tp.rank_in_group == r
        and len(cp.ranks) == len(tp.ranks) == n
        and tuple(cp.ranks) == tuple(tp.ranks)
        and len(set(cp.ranks)) == n
        and 0 <= r < n
        and callable(getattr(tp, "reduce_scatter_tensor", None))
    )


def _reduce_scatter_rows(parallel, values: torch.Tensor, local_rows: int):
    """Sum values across TP group and keep this rank's row chunk."""
    n = parallel.attn_cp_size
    if values.shape[0] != n * local_rows or local_rows <= 0:
        return None
    if values.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    if values.numel() == 0:
        return None
    tail = values.shape[1:]
    flat = values.reshape(values.shape[0], -1)
    out = flat.new_empty((local_rows, flat.shape[1]))
    parallel.tp_group.reduce_scatter_tensor(out, flat.contiguous())
    return out.view(local_rows, *tail)


def cp_lookup(
    embed, indices: torch.Tensor, cp_all_tokens: bool
) -> Optional[torch.Tensor]:
    """Run prefill-CP engram lookup via AllGather + ReduceScatter, or return None."""
    if not cp_all_tokens or getattr(embed, "tp_size", 1) <= 1:
        return None
    local_rows = int(indices.shape[0])
    if local_rows <= 0:
        return None
    parallel = get_parallel()
    if not _cp_tp_groups_match(parallel):
        return None

    n = parallel.attn_cp_size
    all_indices = indices.new_empty((n * local_rows, *indices.shape[1:]))
    attn_cp_all_gather_into_tensor(all_indices, indices.contiguous())
    values = embed._owned_rows(all_indices)

    fast = _reduce_scatter_rows(parallel, values, local_rows)
    if fast is not None:
        return fast
    start = parallel.attn_cp_rank * local_rows
    return embed._reduce_owned_rows(values)[start : start + local_rows].contiguous()
