"""Prefill-CP engram lookup: replace AllReduce + slice with ReduceScatter.

Upstream ``EngramEmbedding.forward`` handles prefill CP like this
(``sglang/srt/layers/engram.py:843``)::

    all_indices = <AllGather of this rank's hash ids>      # [cp * local, cols]
    start = cp_rank * local_rows
    return self._lookup(all_indices)[start : start + local_rows]

``_lookup`` gathers the rows this shard owns (zero elsewhere) and then calls
``_reduce_owned_rows`` -> ``tensor_model_parallel_all_reduce`` over the **whole**
``cp * local`` row range, after which the caller throws away ``(cp - 1) / cp`` of
the result. With ``cp_size == 8`` that is 7/8 of an all-reduced tensor discarded.

``AllReduce`` followed by a rank-major equal-chunk slice *is* ``ReduceScatter``,
so the collective can be swapped one-for-one. Three properties make the two
bit-identical here rather than merely numerically close:

* ``all_gather_into_tensor`` lays the output out rank-major, so chunk ``r`` of
  ``all_indices`` is exactly rank ``r``'s contribution -- the same chunk the
  upstream slice ``[r * local : (r + 1) * local]`` takes.
* The row count is ``cp_size * local_rows`` by construction, so it always
  divides evenly into per-rank chunks.
* Every table row is owned by exactly one rank (``_owned_rows`` zeroes the
  rest), which upstream relies on too -- see the integer-addition remark in
  ``EngramEmbedding._reduce_owned_rows``. The reduction therefore selects rather
  than accumulates, and no summation order can change the result.

Ring traffic per rank drops from ``2 (N-1)/N * S`` to ``(N-1)/N * S``, i.e. half,
on a tensor that is ``cp_size * local_rows * cols * dim`` bf16 (402.7 MB for the
32k chunk at ``cp=8``). Measured on the P800 prefill node this is the single
largest non-main-loop collective in the step.

Env:
    ``SGLANG_KUNLUN_ENGRAM_CP_RS``        1 (default) enables the fast path.
    ``SGLANG_KUNLUN_ENGRAM_CP_RS_VERIFY`` 1 also runs the upstream path and
                                          asserts bit-exactness (debug only;
                                          costs both collectives).
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

from sglang.srt.layers.dp_attention import attn_cp_all_gather_into_tensor
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

ENABLE_ENV = "SGLANG_KUNLUN_ENGRAM_CP_RS"
VERIFY_ENV = "SGLANG_KUNLUN_ENGRAM_CP_RS_VERIFY"

_FALSEY = ("0", "false", "no", "off")
_VERIFIED: set = set()


def _env_on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in _FALSEY


def _cp_tp_groups_match(parallel) -> bool:
    """Whether the CP group and the TP group are the same ordered rank group.

    The AllGather runs on ``attn_cp_group`` while the AllReduce it replaces runs
    on ``tp_group``; fusing them into one ReduceScatter is only valid when the
    two describe the same ranks in the same order. Same predicate as
    ``hooks/model_executor/cp_reduce_scatter._same_ordered_group``, duplicated
    here so this module keeps no import-order coupling to that hook.
    """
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
    """Sum ``values`` across the TP group and keep this rank's row chunk.

    ``values`` is ``[cp * local_rows, *tail]``; the result is
    ``[local_rows, *tail]``. Returns None when the shape or dtype is outside
    what ``reduce_scatter_tensor`` accepts, so the caller can fall back.
    """
    n = parallel.attn_cp_size
    if values.shape[0] != n * local_rows or local_rows <= 0:
        return None
    if values.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    if values.numel() == 0:
        return None
    tail = values.shape[1:]
    # Contiguous [rows, *tail] -> [rows, prod(tail)] is a view, not a copy.
    flat = values.reshape(values.shape[0], -1)
    out = flat.new_empty((local_rows, flat.shape[1]))
    parallel.tp_group.reduce_scatter_tensor(out, flat.contiguous())
    return out.view(local_rows, *tail)


def cp_lookup(embed, indices: torch.Tensor, cp_all_tokens: bool) -> Optional[torch.Tensor]:
    """Prefill-CP engram lookup via AllGather + ReduceScatter.

    Returns None when this configuration is not covered, in which case the
    caller must fall back to ``EngramEmbedding.forward``'s own CP branch.

    Args:
        embed: The ``EngramEmbedding`` (or Kunlun subclass) doing the lookup.
        indices: This rank's hash ids, ``[local_rows, cols]``.
        cp_all_tokens: The upstream flag marking the prefill-CP call site.

    Returns:
        ``[local_rows, cols, dim]`` bf16 embeddings, or None to fall back.
    """
    if not cp_all_tokens or getattr(embed, "tp_size", 1) <= 1:
        return None
    if not _env_on(ENABLE_ENV):
        return None
    local_rows = int(indices.shape[0])
    if local_rows <= 0:
        # Upstream returns an empty lookup without any collective; keep that.
        return None
    parallel = get_parallel()
    if not _cp_tp_groups_match(parallel):
        return None

    n = parallel.attn_cp_size
    all_indices = indices.new_empty((n * local_rows, *indices.shape[1:]))
    attn_cp_all_gather_into_tensor(all_indices, indices.contiguous())
    values = embed._owned_rows(all_indices)

    verify = _env_on(VERIFY_ENV, "0")
    if verify:
        # Debug: run both collectives and compare. The upstream result is the
        # one returned, so a mismatch cannot corrupt the forward pass.
        fast = _reduce_scatter_rows(parallel, values.clone(), local_rows)
        start = parallel.attn_cp_rank * local_rows
        ref = embed._reduce_owned_rows(values)[start : start + local_rows]
        _log_verify(embed, fast, ref)
        return ref.contiguous()

    fast = _reduce_scatter_rows(parallel, values, local_rows)
    if fast is not None:
        return fast
    # Shape/dtype outside reduce_scatter's contract: finish with the upstream
    # collective rather than re-running the AllGather.
    start = parallel.attn_cp_rank * local_rows
    return embed._reduce_owned_rows(values)[start : start + local_rows].contiguous()


def _log_verify(embed, fast, ref) -> None:
    """Report bit-exactness of the ReduceScatter path, once per layer."""
    key = id(embed)
    tag = f"engram_cp_rs[{getattr(embed, 'row_start', '?')}]"
    if fast is None:
        logger.warning("%s VERIFY: fast path declined (shape/dtype)", tag)
        return
    exact = bool(torch.equal(fast, ref))
    if not exact:
        diff = (fast.float() - ref.float()).abs()
        logger.error(
            "%s VERIFY MISMATCH: shape=%s dtype=%s max_abs=%.6g mismatched=%d/%d",
            tag,
            tuple(ref.shape),
            ref.dtype,
            float(diff.max()),
            int((fast != ref).sum()),
            ref.numel(),
        )
        return
    if key not in _VERIFIED:
        _VERIFIED.add(key)
        logger.info(
            "%s VERIFY OK: bit-exact vs AllReduce+slice, shape=%s dtype=%s",
            tag,
            tuple(ref.shape),
            ref.dtype,
        )
