"""Share eager prefill geometry and fused prefill top-k across V4.1 indexer layers."""

from __future__ import annotations

import logging
import os
from contextvars import ContextVar

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

_BACKEND = "sglang.srt.layers.attention.deepseek_v4_backend.DeepseekV4AttnBackend."
_DENSE = "sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks.DenseBlocksBackend."
_ACTIVE_BACKEND = ContextVar("kunlun_prefill_indexer_backend", default=None)
_CACHE_ATTR = "_kunlun_lri_prep"
_GEO_CACHE_ATTR = "_kunlun_lri_geo"
logger = logging.getLogger(__name__)
_LOGGED_FUSED_PREFILL = False
# DSV4_INDEXER_FUSED_CONSUME=0 restores the upstream per-request consume fallback.
_FUSED_CONSUME = os.environ.get("DSV4_INDEXER_FUSED_CONSUME", "1") == "1"
# DSV4_INDEXER_FUSED_LOGITS_BUDGET_BYTES caps the whole-forward flat fp32 logits
# (sum over requests of rows*length, 4 bytes/element). Above it the fused path
# falls back to the upstream torch chunked path instead of materializing a
# multi-GB score matrix (1M context would be ~8 GB per rank).
_FUSED_LOGITS_BUDGET = int(
    os.environ.get("DSV4_INDEXER_FUSED_LOGITS_BUDGET_BYTES", str(2 * 2**30))
)
# DSV4_INDEXER_GEO_CACHE=0 rebuilds the request geometry for every index-source
# layer (pre-optimization behavior): identical host crossings, but one set per
# layer instead of one per forward.
_GEO_CACHE = os.environ.get("DSV4_INDEXER_GEO_CACHE", "1") == "1"

# DSV4_INDEXER_GEO_DEBUG_COMPARE=1 forces the device fold (a d2h readback) on
# every host-derived build and logs when the host derivation disagrees with it.
# Debug-only: it reintroduces the host crossing the host path exists to avoid.
_GEO_DEBUG_COMPARE = (os.environ.get("DSV4_INDEXER_GEO_DEBUG_COMPARE", "0") == "1" or
                     os.environ.get("SGLANG_KUNLUN_DEBUG_INDEXER", "0") == "1")
_GEO_DEBUG_STRICT = os.environ.get("SGLANG_KUNLUN_DEBUG_STRICT", "0") == "1"
_GEO_DEBUG_ANNOUNCED = False


@plugin_hook(
    "sglang.srt.layers.attention.dsv4.v41_indexer.has_dense_fp4_indexer",
    type=HookType.AROUND,
)
def dense_fp4_indexer_layout_guard(original_fn):
    """Prevent int8 low-ratio index-K rows from entering a packed FP4 reader."""
    from sglang_kunlun.hooks.mem_cache.common import low_ratio_index_k_int8_enabled

    return False if low_ratio_index_k_int8_enabled() else original_fn()


@plugin_hook(
    "sglang.kernels.ops.attention.dsv4.candidate_scores.can_use_candidate_scores",
    type=HookType.AROUND,
)
@plugin_hook(
    "sglang.srt.layers.attention.dsv4.v41_indexer.scoring.can_use_candidate_scores",
    type=HookType.AROUND,
)
def disable_triton_candidate_scores_kunlun(original_fn, *args, **kwargs):
    """Disable Triton ``candidate_scores`` on Kunlun so >128K fallback uses Kunlun scores."""
    del original_fn, args, kwargs
    return False


@plugin_hook(
    "sglang.srt.layers.attention.dsv4.v41_indexer.full_topk.FullTopKIndexer.topk_prefill",
    type=HookType.AROUND,
)
def full_topk_prefill_fused_kunlun(original_fn, self, inputs):
    """Run fused logits + top-k at the FullTopKIndexer prefill boundary."""
    if _full_topk_prefill_fused(self, inputs):
        return None
    return original_fn(self, inputs)


def _full_topk_prefill_fused(self, inputs) -> bool:
    if os.environ.get("SGLANG_KUNLUN_DSV41_FUSED_PREFILL_TOPK", "0") != "1":
        return False
    if not hasattr(torch.ops.xspeedgate_ops, "dsv4_low_ratio_index_topk_prefill"):
        return False
    indexer = inputs.indexer
    if indexer.is_candidate_source or indexer.uses_candidates:
        return False
    geo = _build_prefill_geometry(self, inputs)
    if geo is None:
        return False
    inputs.reset_outputs()
    if geo["empty"]:
        return True
    page, raw = _geometry_topk(geo)
    rows, topk = geo["rows"], geo["topk"]
    inputs.out_raw_indices[:rows, :topk] = raw
    if inputs.out_page_indices is not None:
        inputs.out_page_indices[:rows, :topk] = page
    global _LOGGED_FUSED_PREFILL
    if not _LOGGED_FUSED_PREFILL:
        from sglang.srt.utils import log_info_on_rank0

        _LOGGED_FUSED_PREFILL = True
        log_info_on_rank0(
            logger,
            f"Low-ratio prefill: fused logits + top-k ({len(geo['req_ids'])} reqs, {rows} rows)",
        )
    return True


def _fused_candidates_usable() -> bool:
    return hasattr(
        torch.ops.xspeedgate_ops, "dsv4_low_ratio_index_topk_prefill"
    ) and os.environ.get("SGLANG_KUNLUN_DSV41_FUSED_PREFILL_TOPK", "1") == "1"


def _candidates_unconstrained(backend, inputs) -> bool:
    """Return True when candidate topk_blocks covers every visible block."""
    bs = int(getattr(backend, "block_size", 0) or 0)
    topk_blocks = int(getattr(backend, "topk_blocks", 0) or 0)
    if bs < 1 or topk_blocks < 1 or not inputs.seq_lens_cpu:
        return False
    ratio = int(inputs.compress_ratio)
    lc_max = max((int(n) + 1) // ratio for n in inputs.seq_lens_cpu)
    return -(-lc_max // bs) <= topk_blocks


@plugin_hook(_DENSE + "publish_prefill", type=HookType.AROUND)
def publish_prefill_fused_kunlun(original_fn, self, inputs):
    """Run whole-forward fused logits + top-k and block selection for candidate source."""
    if not _fused_candidates_usable():
        return original_fn(self, inputs)
    geo = _build_prefill_geometry(self, inputs)
    if geo is None:
        return original_fn(self, inputs)
    from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
        select_candidate_block_ids,
    )
    from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import BlockIds

    inputs.reset_outputs()
    dev = inputs.positions.device
    rows_total = inputs.positions.shape[0]
    if geo["empty"]:
        return BlockIds(
            blocks=torch.zeros((rows_total, 0), dtype=torch.int32, device=dev),
            rows_per_request=inputs.rows_per_request,
        )
    page, raw = _geometry_topk(geo)
    rows, topk = geo["rows"], geo["topk"]
    inputs.out_raw_indices[:rows, :topk] = raw
    if inputs.out_page_indices is not None:
        inputs.out_page_indices[:rows, :topk] = page

    lo = geo["lo_cpu"]
    picked, width, start = [], 0, 0
    for i, (cnt, length) in enumerate(zip(geo["row_counts"], geo["lengths"])):
        if length:
            view = geo["logits"][lo[i] : lo[i] + cnt * length].view(cnt, length)
            lens_i = geo["visible"][start : start + cnt].to(torch.int64)[:, None]
            cols = torch.arange(length, device=dev)
            view.masked_fill_(cols[None, :] >= lens_i, float("-inf"))
            ids = select_candidate_block_ids(
                view,
                lens_i,
                topk_blocks=self.topk_blocks,
                block_size=self.block_size,
            )
            width = max(width, ids.shape[1])
            picked.append((start, cnt, ids))
        start += cnt
    blocks = torch.full((rows_total, width), -1, dtype=torch.int32, device=dev)
    for start, cnt, ids in picked:
        blocks[start : start + cnt, : ids.shape[1]] = ids
    return BlockIds(blocks=blocks, rows_per_request=inputs.rows_per_request)


@plugin_hook(_DENSE + "consume_prefill", type=HookType.AROUND)
def consume_prefill_fused_kunlun(original_fn, self, inputs, published):
    """Candidate consumer: one whole-forward geometry/score pass, then either
    the fused full top-k (when candidates cover every block) or the upstream
    block-restricted top-k per request over the same flat fp32 logits.
    """
    if not _fused_candidates_usable() or published is None:
        return original_fn(self, inputs, published)
    unconstrained = _candidates_unconstrained(self, inputs)
    if not unconstrained and not _FUSED_CONSUME:
        return original_fn(self, inputs, published)
    geo = _build_prefill_geometry(self, inputs)
    if geo is None:
        return original_fn(self, inputs, published)
    if not unconstrained and (
        published.blocks is None or published.blocks.shape[0] < geo["rows"]
    ):
        return original_fn(self, inputs, published)
    inputs.reset_outputs()
    if geo["empty"]:
        return None
    if unconstrained:
        page, raw = _geometry_topk(geo)
        rows, topk = geo["rows"], geo["topk"]
        inputs.out_raw_indices[:rows, :topk] = raw
        if inputs.out_page_indices is not None:
            inputs.out_page_indices[:rows, :topk] = page
        return None
    _consume_prefill_with_blocks(self, inputs, published, geo)
    return None


def _consume_prefill_with_blocks(backend, inputs, published, geo):
    """Block-restricted top-k on the whole-forward flat logits.

    Same selection and write-back as upstream ``_torch_consume_prefill``
    (``topk_among_blocks`` + ``write_prefill``), but scoring/dequant/q/weights
    run once for the whole batch instead of per request and per layer.
    """
    from sglang.kernels.ops.attention.dsv4.candidate_blocks import topk_among_blocks

    block_size = backend.block_size
    blocks = published.blocks
    visible = geo["visible"]
    slots = geo["slots"]
    row_start = logit_start = slot_start = 0
    for cnt, length in zip(geo["row_counts"], geo["lengths"]):
        if length and cnt:
            k = min(geo["topk"], length)
            lens_i = visible[row_start : row_start + cnt].to(torch.int64)
            view = geo["logits"][logit_start : logit_start + cnt * length].view(
                cnt, length
            )
            idx = topk_among_blocks(
                view,
                lens_i,
                blocks[row_start : row_start + cnt],
                k,
                block_size=block_size,
            )
            idx = idx.masked_fill(idx < 0, length).sort(dim=-1).values
            reach = idx < lens_i[:, None]
            if inputs.out_page_indices is not None:
                slots_i = slots[slot_start : slot_start + length]
                inputs.out_page_indices[row_start : row_start + cnt, :k] = torch.where(
                    reach, slots_i[idx.clamp_max(length - 1)], -1
                ).to(torch.int32)
            inputs.out_raw_indices[row_start : row_start + cnt, :k] = torch.where(
                reach, idx, -1
            ).to(torch.int32)
        row_start += cnt
        logit_start += cnt * length
        slot_start += length


@plugin_hook(_BACKEND + "_low_ratio_index_topk", type=HookType.AROUND)
def index_topk_context(original_fn, self, *args, **kwargs):
    """Expose the active backend during top-k selection and restore it afterward."""
    token = _ACTIVE_BACKEND.set(self)
    try:
        return original_fn(self, *args, **kwargs)
    finally:
        _ACTIVE_BACKEND.reset(token)


def _reset(original_fn, self, *args, **kwargs):
    result = original_fn(self, *args, **kwargs)
    self._kunlun_lri_prep = {}
    # One generation per forward: enters/exits of the late-layer tail swap
    # forward_metadata between two metadata objects of the same forward, so the
    # index-K geometry/K cache is keyed on this counter, not on metadata identity.
    self._kunlun_lri_forward_gen = getattr(self, "_kunlun_lri_forward_gen", 0) + 1
    self._kunlun_lri_slots_cache = {}
    self._kunlun_lri_slots_cache_gen = self._kunlun_lri_forward_gen
    self._kunlun_lri_k_dequant_cache = {}
    self._kunlun_lri_k_dequant_cache_gen = self._kunlun_lri_forward_gen
    self._kunlun_lri_geo = {}
    return result


@plugin_hook(_BACKEND + "init_forward_metadata_prefill", type=HookType.AROUND)
def _reset_prefill(original_fn, self, *args, **kwargs):
    return _reset(original_fn, self, *args, **kwargs)


@plugin_hook(_BACKEND + "init_forward_metadata_decode", type=HookType.AROUND)
def _reset_decode(original_fn, self, *args, **kwargs):
    return _reset(original_fn, self, *args, **kwargs)


@plugin_hook(_BACKEND + "init_forward_metadata_target_verify", type=HookType.AROUND)
def _reset_verify(original_fn, self, *args, **kwargs):
    return _reset(original_fn, self, *args, **kwargs)


def _prep(backend, inputs, req_to_token):
    req, pos, ratio = inputs.req_rows, inputs.positions, inputs.compress_ratio
    meta = backend.forward_metadata
    cache = getattr(backend, _CACHE_ATTR, None)
    if cache is None:
        cache = {}
        backend.__dict__[_CACHE_ATTR] = cache
    hit = cache.get(ratio)
    key = (req._version, pos._version, req_to_token._version)
    if hit is not None and hit[0] is meta and hit[1] is req and hit[2] is pos:
        if hit[3] is req_to_token and hit[4] == key:
            return hit[5]
    lens_all = (pos + 1) // ratio
    geometry = []
    for r in torch.unique_consecutive(req).tolist():
        tok = (req == r).nonzero().squeeze(1)
        lens = lens_all[tok]
        lc = int(lens.max().item())
        if lc == 0:
            continue
        columns = torch.arange(lc, device=pos.device)
        slots = req_to_token[r, columns * ratio].to(torch.int64) // ratio
        geometry.append((lc, columns, tok, lens, slots))
    cache[ratio] = (meta, req, pos, req_to_token, key, geometry)
    return geometry


def _scoring_fwd_kwargs(
    original_fn, req_to_token, candidate_blocks, candidate_block_size
):
    """Forward optional kwargs accepted by upstream prefill_requests."""
    import inspect

    try:
        params = inspect.signature(original_fn).parameters
    except (TypeError, ValueError):
        params = {}
    out = {}
    if "req_to_token" in params and req_to_token is not None:
        out["req_to_token"] = req_to_token
    if "candidate_blocks" in params and candidate_blocks is not None:
        out["candidate_blocks"] = candidate_blocks
    if "candidate_block_size" in params and candidate_block_size is not None:
        out["candidate_block_size"] = candidate_block_size
    return out


@plugin_hook(
    "sglang.srt.layers.attention.dsv4.v41_indexer.scoring.prefill_requests",
    type=HookType.AROUND,
)
def prefill_requests_kunlun(
    original_fn,
    *,
    inputs,
    token_to_kv_pool,
    req_to_token=None,
    candidate_blocks=None,
    candidate_block_size=None,
):
    """Reuse eligible prefill request geometry while computing fresh layer scores."""
    from sglang_kunlun.kernels.dsv41_low_ratio import indexer_prefill_bf16_native

    fwd_kwargs = _scoring_fwd_kwargs(
        original_fn, req_to_token, candidate_blocks, candidate_block_size
    )
    if inputs.req_rows is None:
        from msgspec.structs import replace

        counts = inputs.rows_per_request
        if (
            counts is None
            or len(counts) != inputs.req_pool_indices.numel()
            or any(n < 0 for n in counts)
            or sum(counts) != inputs.positions.numel()
        ):
            raise ValueError("CP indexer requires per-request counts matching local rows")
        # Same map (and the same single host->device copy) the fused geometry
        # spec builds for this forward; no per-layer counts upload.
        backend = _ACTIVE_BACKEND.get()
        req_rows = (
            _rows_from_counts(backend, inputs, counts)
            if backend is not None
            else torch.repeat_interleave(
                inputs.req_pool_indices,
                torch.tensor(
                    counts, dtype=torch.int64, device=inputs.req_pool_indices.device
                ),
                output_size=inputs.positions.numel(),
            )
        )
        with indexer_prefill_bf16_native():
            yield from original_fn(
                inputs=replace(inputs, req_rows=req_rows),
                token_to_kv_pool=token_to_kv_pool,
                **fwd_kwargs,
            )
        return
    backend = _ACTIVE_BACKEND.get()
    if req_to_token is None and backend is not None:
        req_to_token = getattr(backend, "req_to_token", None)
    if (
        os.environ.get("DSV4_LRI_TORCH_PREP_CACHE", "0") != "1"
        or backend is None
        or inputs.req_rows is None
        or req_to_token is None
        or candidate_blocks is not None
        or torch.is_inference(inputs.req_rows)
        or torch.is_inference(inputs.positions)
        or torch.is_inference(req_to_token)
    ):
        with indexer_prefill_bf16_native():
            yield from original_fn(
                inputs=inputs,
                token_to_kv_pool=token_to_kv_pool,
                **fwd_kwargs,
            )
        return
    from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import (
        RequestScores,
        _score_chunks,
    )

    inputs.reset_outputs()
    indexer = inputs.indexer
    with indexer_prefill_bf16_native():
        q = indexer.queries(inputs.q_lora, inputs.freqs_cis[inputs.positions])
        weights = indexer.head_weights(inputs.x)
    for lc, columns, tok, lens, slots in _prep(backend, inputs, req_to_token):
        request = RequestScores(
            lc=lc, k=min(indexer.index_topk, lc), columns=columns,
            tok=tok, lens=lens, slots=slots,
        )
        keys = token_to_kv_pool.get_low_ratio_index_k_dequant(inputs.layer_id, slots)
        yield request, _score_chunks(
            indexer=indexer, q=q, weights=weights, index_k=keys, request=request
        )


def _build_prefill_geometry(backend, inputs):
    """Whole-forward geometry for the fused prefill ops, or None when uncovered.

    One flat fp32 logits buffer covering every row of every request, plus the
    offset vectors the fused ops index it with. Batching is the point: the
    upstream torch path scores and top-k's per request (R calls of each), while
    here one batched scoring + one batched fused top-k covers all rows at once --
    that batching is where the short-context win comes from.

    The flat buffer is capped by DSV4_INDEXER_FUSED_LOGITS_BUDGET_BYTES (default
    2 GiB): above it the fused path would materialize a multi-GB score matrix
    (1M context -> ~8 GB per rank), so those fall back to the upstream torch
    chunked path.

    The request geometry (row ids, per-request row counts and visible lengths,
    kv slots, offsets) is host-sync heavy but layer independent, so it is built
    once per forward and reused by every index-source layer; only the queries,
    keys, weights and logits are per layer.
    """
    spec = _prefill_geometry_spec(backend, inputs)
    if spec is None or spec.get("empty"):
        return spec
    indexer = inputs.indexer
    pos = inputs.positions
    # Per-layer: the low-ratio keys of this layer, the projections of this layer's
    # activations, and the scores they produce.
    keys = backend.token_to_kv_pool.get_low_ratio_index_k_dequant(
        inputs.layer_id, spec["slots"]
    )
    from sglang_kunlun.kernels.dsv41_low_ratio import indexer_prefill_bf16_native

    with indexer_prefill_bf16_native():
        q = indexer.queries(inputs.q_lora, inputs.freqs_cis[pos])
        weights = indexer.head_weights(inputs.x)
    from sglang_kunlun.hooks.layers.attention.dsv41_sparse import _fused_logits_usable

    if not _fused_logits_usable(q, keys, weights):
        return None
    logits = torch.empty(spec["size_total"], device=pos.device, dtype=torch.float32)
    w_op = (
        weights if weights.dtype in (torch.bfloat16, torch.float32) else weights.float()
    )
    torch.ops.xdll_ops.dsv4_low_ratio_index_logits(
        q.to(torch.bfloat16).contiguous(),
        keys.to(torch.bfloat16).contiguous(),
        w_op.contiguous(),
        spec["qo"],
        spec["ko"],
        spec["visible"],
        logits,
        spec["lo"],
    )
    return {**spec, "logits": logits}


def _geo_owner(backend):
    """The per-forward cache lives on the attention backend that `_reset` clears.

    The fused call sites receive the indexer (FullTopKIndexer / DenseBlocksBackend),
    which has no forward metadata; the active backend is set around every top-k
    call, so its hooks and the cache share one lifetime.
    """
    return _ACTIVE_BACKEND.get() or backend


def _geo_cache(backend):
    owner = _geo_owner(backend)
    cache = getattr(owner, _GEO_CACHE_ATTR, None)
    if cache is None:
        cache = {}
        setattr(owner, _GEO_CACHE_ATTR, cache)
    return cache


def _offsets_host(counts):
    values = [0]
    for count in counts:
        values.append(values[-1] + count)
    return values


def _device_offsets(*vectors):
    """`[0, v0, v0+v1, ...]` int32 for each vector, on the device, sync free."""
    zero = torch.zeros(1, dtype=torch.int32, device=vectors[0].device)
    return [
        torch.cat([zero, v.to(torch.int64).cumsum(0).to(torch.int32)]) for v in vectors
    ]


def _segment_max(values, seg, n):
    """Per-segment max on the device (`seg` holds one segment id per row).

    Keeps the packed read-back at 3*n ints instead of one value per row: on P800
    a build costs ~0.7 ms either way, but the tail of the read is what a long
    prefill queue makes expensive.
    """
    out = torch.full((n,), -1, dtype=values.dtype, device=values.device)
    out.scatter_reduce_(0, seg, values, reduce="amax", include_self=True)
    return out


def _geo_debug_allowed() -> bool:
    """Whether eager-only geometry debug comparisons may run now."""
    if not _GEO_DEBUG_COMPARE:
        return False
    try:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
            is_in_breakable_cuda_graph,
        )
        return not is_in_breakable_cuda_graph()
    except Exception:
        return True


def _geo_debug_compare_specs(cached, fresh) -> bool:
    """Compare a cached geometry spec with a freshly rebuilt one."""
    if cached is None or fresh is None:
        if cached is not fresh:
            logger.warning("[geo-debug] cached/fresh spec mismatch: cached=%s fresh=%s", cached, fresh)
        return cached is not fresh
    mismatches = {}
    if cached.get("empty") != fresh.get("empty"):
        mismatches["empty"] = (cached.get("empty"), fresh.get("empty"))
    elif not cached.get("empty"):
        for field in ("rows", "topk", "size_total", "req_ids", "row_counts", "lengths", "lo_cpu"):
            if cached.get(field) != fresh.get(field):
                mismatches[field] = (cached.get(field), fresh.get(field))
        for field in ("visible", "slots", "qo", "ko", "lo"):
            lhs, rhs = cached.get(field), fresh.get(field)
            if lhs is None or rhs is None or lhs.shape != rhs.shape or not torch.equal(lhs, rhs):
                mismatches[field] = (
                    None if lhs is None else tuple(lhs.shape),
                    None if rhs is None else tuple(rhs.shape),
                )
    if mismatches:
        logger.warning("[geo-debug] cached geometry mismatch: %s", mismatches)
    return bool(mismatches)


def _rows_from_counts(backend, inputs, row_counts):
    """`row -> request id` map from the scheduler's per-request row counts.

    One device tensor per forward at most: every index-source layer needs the
    same map. `rows_per_request_device` (already uploaded by the backend) is used
    when it matches, so the common path never touches the host.
    """
    cache = _geo_cache(backend)
    rig = inputs.req_pool_indices
    hit = cache.get("rows")
    if hit is not None and hit[0] is rig and hit[1] == tuple(row_counts):
        return hit[2]
    n = len(row_counts)
    counts_dev = getattr(inputs, "rows_per_request_device", None)
    if (
        counts_dev is None
        or counts_dev.numel() != n
        or counts_dev.device != rig.device
    ):
        if n and all(c == row_counts[0] for c in row_counts):
            counts_dev = torch.full(
                (n,), row_counts[0], dtype=torch.int64, device=rig.device
            )
        else:
            counts_dev = torch.tensor(row_counts, dtype=torch.int64, device=rig.device)
    req_rows = torch.repeat_interleave(
        rig, counts_dev.to(torch.int64), output_size=sum(row_counts)
    )
    _debug_allowed = globals().get("_geo_debug_allowed")
    if _debug_allowed is not None and _debug_allowed():
        expected = torch.repeat_interleave(
            rig,
            torch.tensor(row_counts, dtype=torch.int64, device=rig.device),
            output_size=sum(row_counts),
        )
        if not torch.equal(req_rows, expected):
            diff = (req_rows != expected).nonzero(as_tuple=False).flatten()[:8].tolist()
            logger.warning(
                "[geo-debug] rows-from-counts mismatch: counts=%s diff_positions=%s cached=%s expected=%s",
                tuple(row_counts), diff,
                [int(req_rows[i]) for i in diff] if diff else None,
                [int(expected[i]) for i in diff] if diff else None,
            )
    if _GEO_CACHE and not torch.is_inference(rig):
        cache["rows"] = (rig, tuple(row_counts), req_rows)
    return req_rows


def _prefill_geometry_spec(backend, inputs, _skip_cache: bool = False):
    """Layer-independent prefill geometry for the fused indexer path.

    Only the scores depend on the layer, so the host crossings are collapsed to a
    single packed read-back of (request ids, row counts, visible lengths) plus one
    packed write of the offsets, and the result is reused by every index-source
    layer of the forward. `lo_cpu` carries the score offsets the candidate
    publisher needs, so it never reads `lo` back.
    """
    rows = inputs.x.shape[0]
    topk = int(inputs.indexer.index_topk)
    if rows == 0 or topk <= 0 or inputs.positions.numel() != rows:
        return None
    raw_buf, page_buf = inputs.out_raw_indices, inputs.out_page_indices
    if raw_buf.shape[0] < rows or raw_buf.shape[1] < topk:
        return None
    if page_buf is not None and (page_buf.shape[0] < rows or page_buf.shape[1] < topk):
        return None

    req, pos, ratio = inputs.req_rows, inputs.positions, inputs.compress_ratio
    # A real CP forward hands over per-request row counts instead of a row map
    # (`req_rows` is None); remember it before `req` is rebuilt below, since the
    # rebuilt map is non-None on both paths.
    is_cp = req is None
    req_to_token = backend.req_to_token
    cache = _geo_cache(backend)
    # CP hands over per-request row counts instead of a row map: resolve it first
    # so both paths share one cache key.
    counts = None
    if req is None:
        counts = inputs.rows_per_request
        if (
            counts is None
            or len(counts) != inputs.req_pool_indices.numel()
            or any(n < 0 for n in counts)
            or sum(counts) != rows
        ):
            return None
        req = _rows_from_counts(backend, inputs, counts)
    if req.numel() != rows:
        return None
    # The row map is rebuilt per call on some paths, so the key must not depend on
    # its identity: the scheduler's per-request counts describe the layout exactly,
    # and the positions/table identities plus their versions guard staleness. The
    # cache holds the keyed tensors, so their storage cannot be recycled into a
    # same-address hit.
    row_key = tuple(counts) if counts is not None else (req.data_ptr(), req._version)
    owner = _geo_owner(backend)
    metadata = getattr(owner, "forward_metadata", None)
    # Key on the per-forward generation, NOT `id(forward_metadata)`: the late-layer
    # tail swap exchanges `forward_metadata` between two objects of the SAME forward,
    # so metadata identity changed mid-forward and every index-source layer rebuilt
    # the geometry (40 drains/step, ~2.3 s/step on the cache-hit 13k extend step).
    # The generation is bumped once per forward by `_reset`, exactly like the
    # index-K slots / dequant caches above; the tensor identities and versions below
    # still guard against a reused buffer within one forward.
    gen = getattr(owner, "_kunlun_lri_forward_gen", None)
    key = (
        gen,
        pos.data_ptr(),
        pos._version,
        req_to_token.data_ptr(),
        req_to_token._version,
        (rows, topk, ratio),
        row_key,
    )
    # Inference tensors cannot be reused outside the mode that made them, so they
    # are never cached (same guard as the eager `_prep` cache).
    cacheable = (
        _GEO_CACHE and not _skip_cache and not torch.is_inference(req) and not torch.is_inference(pos)
    )
    if cacheable:
        hit = cache.get("spec")
        if hit is not None and hit[0] == key:
            cached = hit[1]
            _debug_allowed = globals().get("_geo_debug_allowed")
            if _debug_allowed is not None and _debug_allowed():
                fresh = _prefill_geometry_spec(backend, inputs, _skip_cache=True)
                if _geo_debug_compare_specs(cached, fresh) and _GEO_DEBUG_STRICT:
                    return None
            return cached

    # The scheduler already knows the per-request row counts; use them instead of
    # a device-side `unique_consecutive(..., return_counts=True)`, which costs one
    # stream drain per call just to report the run lengths. Only the request pool
    # ids still come back to the host, as one small read.
    counts = inputs.rows_per_request
    use_host_counts = (
        counts is not None
        and len(counts) == inputs.req_pool_indices.numel()
        and sum(counts) == rows
    )
    visible = ((pos + 1) // ratio).to(torch.int32)
    if use_host_counts:
        # The backend already uploaded these counts once for the forward; reuse that
        # tensor instead of a pageable host->device copy on every build.
        live = [int(c) for c in counts if c]
        dev_counts = getattr(inputs, "rows_per_request_device", None)
        if (
            dev_counts is not None
            and dev_counts.numel() == len(counts)
            and dev_counts.device == pos.device
            and len(live) == len(counts)
        ):
            seg_counts = dev_counts.to(torch.int64)
        else:
            seg_counts = torch.tensor(live, dtype=torch.int64, device=pos.device)
        n = int(seg_counts.numel())
    else:
        _, seg_counts = torch.unique_consecutive(req, return_counts=True)
        n = int(seg_counts.numel())
    if n == 0 or n > 64:
        return None
    seg = torch.repeat_interleave(
        torch.arange(n, device=pos.device), seg_counts, output_size=rows
    )
    lengths_dev = _segment_max(visible.to(torch.int64), seg, n)
    # Preferred path: every value the geometry needs is already on the host.
    #
    # `seq_lens_cpu` is the per-request visible context at its newest row, the same
    # quantity the packed read-back below folds on the device, and the scheduler
    # hands it over as a plain list. Deriving (req_ids, row_counts, lengths) from
    # it takes ZERO host crossings, so the whole spec is built without draining the
    # stream; the device tensors (qo/ko/lo/visible/slots) are still produced the
    # same way. Falls back to the packed read-back when either list is missing or
    # does not describe this batch (a sharded row order, a TBO sub-batch, ...).
    host_req_ids = None
    host_lengths = None
    seq_lens = getattr(inputs, "seq_lens_cpu", None)
    pool_ids = inputs.req_pool_indices
    if (
        use_host_counts
        and seq_lens
        and len(seq_lens) == len(counts) == pool_ids.numel()
    ):
        # A row's visible compressed count is (pos + 1) // ratio, and the
        # per-request maximum is (max_pos + 1) // ratio.  Under prefill CP the
        # rank's rows are an interleaved subset (`i -> rank i % cp_size` over the
        # concatenated extend sequence), so the request's newest row on THIS rank
        # is seq_len - 1 - delta, where delta counts the request's tail tokens
        # that fell on other ranks.  Derive delta from the prefix lengths (which
        # give each request's extend length and thus the interleave phase); with
        # cp_size == 1 this collapses to seq_len // ratio, the original formula.
        prefix_lens = getattr(inputs, "extend_prefix_lens_cpu", None)
        from sglang.srt.runtime_context import get_parallel

        cp_rank = int(get_parallel().attn_cp_rank)
        cp_size = int(get_parallel().attn_cp_size)
        # Only a real CP forward (is_cp: the rank's rows are an interleaved subset
        # described by the per-request counts) needs the interleave-phase delta.
        # A non-CP batch still carries rows_per_request (the flat extend lengths),
        # but its rows are contiguous, so seq_len // ratio is exact and the
        # interleave delta must NOT be applied.
        if is_cp and cp_size > 1 and prefix_lens and len(prefix_lens) == len(seq_lens):
            host_lengths = []
            acc = 0  # cumulative extend length across requests (interleave base)
            for s, p in zip(seq_lens, prefix_lens):
                acc += int(s) - int(p)
                delta = (acc - 1 - cp_rank) % cp_size
                host_lengths.append(max(0, int(s) - delta) // ratio)
        else:
            host_lengths = [max(0, int(s)) // ratio for s in seq_lens]
        # The batch's request-pool ids also exist on the host (`PrefillInputs`
        # carries the scheduler's mirror). Reading the device tensor with
        # `.tolist()` is a d2h readback that drains the stream -- the one host
        # crossing left in this function -- so prefer the host mirror; fall back
        # to `.tolist()` only when the caller did not provide one.
        host_pool = getattr(inputs, "req_pool_indices_cpu", None)
        if host_pool is not None and len(host_pool) == pool_ids.numel():
            host_req_ids = [int(r) for r in host_pool]
        else:
            host_req_ids = pool_ids.tolist()
        _debug_allowed = globals().get("_geo_debug_allowed")
        if _debug_allowed is not None and _debug_allowed():
            # Debug-only: force the device fold (a d2h readback) and compare it
            # against the host derivation, on the live (non-padding) requests.
            dev_live = [int(v) for v in lengths_dev.tolist()]
            host_live = [int(v) for v, c in zip(host_lengths, counts) if c]
            dev_pool = [int(v) for v in pool_ids.tolist()]
            host_req_live = [int(r) for r, c in zip(host_req_ids, counts) if c]
            dev_req_live = [int(r) for r, c in zip(dev_pool, counts) if c]
            host_counts_live = [int(c) for c in counts if c]
            dev_counts_live = [int(v) for v in seg_counts.tolist()]
            mismatches = {}
            if host_live != dev_live:
                mismatches["lengths"] = (host_live, dev_live)
            if host_req_live != dev_req_live:
                mismatches["req_ids"] = (host_req_live, dev_req_live)
            if host_counts_live != dev_counts_live:
                mismatches["row_counts"] = (host_counts_live, dev_counts_live)
            if mismatches:
                logger.warning(
                    "[geo-debug] host/device geometry mismatch: %s counts=%s "
                    "seq_lens=%s prefix=%s cp=%d/%d",
                    mismatches, list(counts), list(seq_lens),
                    list(prefix_lens) if prefix_lens else None, cp_rank, cp_size,
                )
                if _GEO_DEBUG_STRICT:
                    return None
            elif not globals().get("_GEO_DEBUG_ANNOUNCED", False):
                globals()["_GEO_DEBUG_ANNOUNCED"] = True
                logger.info(
                    "[geo-debug] host/device geometry match: counts=%s lengths=%s cp=%d/%d",
                    list(counts), host_live, cp_rank, cp_size,
                )
    if host_lengths is not None:
        req_ids = [int(r) for r, c in zip(host_req_ids, counts) if c]
        row_counts = [int(c) for c in counts if c]
        lengths = [int(v) for v, c in zip(host_lengths, counts) if c]
    elif use_host_counts:
        # One packed read-back: the request pool ids (when the scheduler supplied the
        # counts) plus the per-request visible lengths folded on the device.
        packed = torch.cat(
            [inputs.req_pool_indices.to(torch.int64), lengths_dev]
        ).tolist()
        pool = len(counts)
        req_ids = [int(r) for r, c in zip(packed[:pool], counts) if c]
        row_counts = [int(c) for c in counts if c]
        lengths = [int(v) for v, c in zip(packed[pool:], counts) if c]
    else:
        ids = torch.unique_consecutive(req)
        packed = torch.cat([ids, lengths_dev]).tolist()
        req_ids = [int(v) for v in packed[:n]]
        row_counts = [int(v) for v in seg_counts.tolist()]
        lengths = [int(v) for v in packed[n:]]
    if len(set(req_ids)) != len(req_ids):
        return None

    slots = []
    for request, length in zip(req_ids, lengths):
        if length < 0 or length * ratio > req_to_token.shape[1]:
            return None
        if length:
            columns = torch.arange(length, device=pos.device)
            slot = req_to_token[request, columns * ratio].to(torch.int64) // ratio
            slots.append(slot)
    if not slots:
        return {"empty": True}

    sizes = [count * length for count, length in zip(row_counts, lengths)]
    # The flat fp32 logits is the one big buffer this path materializes; cap it
    # so long contexts fall back to the upstream torch chunked path instead of
    # allocating a multi-GB score matrix. The int32 bound is the vendor kernels'
    # offset limit (a hard ceiling independent of the tunable budget).
    if sum(sizes) * 4 > _FUSED_LOGITS_BUDGET or sum(sizes) > 2**31 - 1:
        return None

    segments = seg_counts.to(torch.int64)
    qo, ko, lo = _device_offsets(segments, lengths_dev, segments * lengths_dev)
    spec = {
        "empty": False,
        "qo": qo,
        "ko": ko,
        "lo": lo,
        "lo_cpu": _offsets_host(sizes),
        "visible": visible.contiguous(),
        "slots": torch.cat(slots).contiguous(),
        "req_ids": req_ids,
        "row_counts": row_counts,
        "lengths": lengths,
        "sizes": sizes,
        "size_total": sum(sizes),
        "rows": rows,
        "topk": topk,
    }
    if cacheable:
        # Hold the keyed objects: their ids/data_ptrs cannot be recycled while
        # the entry lives, which is what makes the scalar key safe.
        cache["spec"] = (key, spec, (metadata, req, pos, req_to_token))
    return spec


def _geometry_topk(geo):
    return torch.ops.xspeedgate_ops.dsv4_low_ratio_index_topk_prefill(
        geo["logits"],
        geo["lo"],
        geo["qo"],
        geo["ko"],
        geo["visible"],
        geo["slots"],
        geo["topk"],
    )
