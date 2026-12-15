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
logger = logging.getLogger(__name__)
_LOGGED_FUSED_PREFILL = False
# DSV4_INDEXER_FUSED_CONSUME=0 restores the upstream per-request consume fallback.
_FUSED_CONSUME = os.environ.get("DSV4_INDEXER_FUSED_CONSUME", "1") == "1"


@plugin_hook(
    "sglang.srt.layers.attention.dsv4.v41_indexer.has_dense_fp4_indexer",
    type=HookType.AROUND,
)
def dense_fp4_indexer_layout_guard(original_fn):
    """Prevent int8 low-ratio index-K rows from entering a packed FP4 reader."""
    from sglang_kunlun.hooks.mem_cache.common import low_ratio_index_k_int8_enabled

    return False if low_ratio_index_k_int8_enabled() else original_fn()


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

    lo = geo["lo"].tolist()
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
        req_rows = torch.repeat_interleave(
            inputs.req_pool_indices,
            torch.tensor(
                counts, dtype=torch.int64, device=inputs.req_pool_indices.device
            ),
            output_size=inputs.positions.numel(),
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


def _prefill_geometry_slots(backend, req_ids, lengths, ratio, pos):
    """Index-K slots for the request lengths, shared across layers of a forward.

    Layers 24/28/32/36 consume the same K rows as layer 20, so reusing the exact
    same slots tensor lets the pool's dequant hook cache the dequantized K.
    The per-forward metadata lives on ``_ACTIVE_BACKEND`` (the attention
    backend whose ``_low_ratio_index_topk`` is running), not on the
    FullTopKIndexer / DenseBlocksBackend passed as ``backend``.
    """
    owner = _ACTIVE_BACKEND.get() or backend
    gen = getattr(owner, "_kunlun_lri_forward_gen", None)
    cache = getattr(owner, "_kunlun_lri_slots_cache", None)
    if (
        cache is None
        or gen is None
        or getattr(owner, "_kunlun_lri_slots_cache_gen", None) != gen
    ):
        cache = {}
        setattr(owner, "_kunlun_lri_slots_cache", cache)
        setattr(owner, "_kunlun_lri_slots_cache_gen", gen)
    req_to_token = backend.req_to_token
    key = (ratio, tuple(req_ids), tuple(lengths))
    hit = cache.get(key)
    if (
        hit is not None
        and hit[0] is req_to_token
        and hit[1] == req_to_token._version
    ):
        return hit[2]
    slots_list = []
    for request, length in zip(req_ids, lengths):
        if length:
            columns = torch.arange(length, device=pos.device)
            slots_list.append(
                req_to_token[request, columns * ratio].to(torch.int64) // ratio
            )
    slots = torch.cat(slots_list)
    cache[key] = (req_to_token, req_to_token._version, slots)
    return slots


def _build_prefill_geometry(backend, inputs):
    """Build flat whole-forward geometry for fused prefill logits + top-k, or None."""
    indexer = inputs.indexer
    rows = inputs.x.shape[0]
    topk = int(indexer.index_topk)
    if rows == 0 or topk <= 0 or inputs.positions.numel() != rows:
        return None
    raw_buf, page_buf = inputs.out_raw_indices, inputs.out_page_indices
    if raw_buf.shape[0] < rows or raw_buf.shape[1] < topk:
        return None
    if page_buf is not None and (page_buf.shape[0] < rows or page_buf.shape[1] < topk):
        return None

    req = inputs.req_rows
    if req is None:
        counts = inputs.rows_per_request
        if (
            counts is None
            or len(counts) != inputs.req_pool_indices.numel()
            or any(n < 0 for n in counts)
            or sum(counts) != rows
        ):
            return None
        pairs = [(r, n) for r, n in zip(inputs.req_pool_indices.tolist(), counts) if n]
        req_ids, row_counts = [r for r, _ in pairs], [n for _, n in pairs]
    else:
        if req.numel() != rows:
            return None
        ids, counts = torch.unique_consecutive(req, return_counts=True)
        req_ids, row_counts = ids.tolist(), counts.tolist()
        if len(set(req_ids)) != len(req_ids):
            return None
    if not req_ids or len(req_ids) > 64:
        return None

    ratio = inputs.compress_ratio
    pos = inputs.positions
    visible = ((pos + 1) // ratio).to(torch.int32)
    lengths, start = [], 0
    for request, count in zip(req_ids, row_counts):
        length = int(visible[start : start + count].max().item())
        if length < 0 or length * ratio > backend.req_to_token.shape[1]:
            return None
        lengths.append(length)
        start += count
    if not any(lengths):
        return {"empty": True}

    sizes = [n * length for n, length in zip(row_counts, lengths)]
    if sum(sizes) * 4 > (2 * 2**30) or sum(sizes) > 2**31 - 1:
        return None

    slots = _prefill_geometry_slots(backend, req_ids, lengths, ratio, pos)
    keys = backend.token_to_kv_pool.get_low_ratio_index_k_dequant(
        inputs.layer_id, slots
    )
    from sglang_kunlun.kernels.dsv41_low_ratio import indexer_prefill_bf16_native

    with indexer_prefill_bf16_native():
        q = indexer.queries(inputs.q_lora, inputs.freqs_cis[pos])
        weights = indexer.head_weights(inputs.x)
    from sglang_kunlun.hooks.layers.attention.dsv41_sparse import _fused_logits_usable

    if not _fused_logits_usable(q, keys, weights):
        return None

    def offsets(counts):
        values = [0]
        for count in counts:
            values.append(values[-1] + count)
        return torch.tensor(values, device=pos.device, dtype=torch.int32)

    qo, ko, lo = offsets(row_counts), offsets(lengths), offsets(sizes)
    logits = torch.empty(sum(sizes), device=pos.device, dtype=torch.float32)
    w_op = (
        weights if weights.dtype in (torch.bfloat16, torch.float32) else weights.float()
    )
    torch.ops.xdll_ops.dsv4_low_ratio_index_logits(
        q.to(torch.bfloat16).contiguous(),
        keys.to(torch.bfloat16).contiguous(),
        w_op.contiguous(),
        qo,
        ko,
        visible.contiguous(),
        logits,
        lo,
    )
    return {
        "empty": False,
        "logits": logits,
        "qo": qo,
        "ko": ko,
        "lo": lo,
        "visible": visible.contiguous(),
        "slots": slots.contiguous(),
        "req_ids": req_ids,
        "row_counts": row_counts,
        "lengths": lengths,
        "rows": rows,
        "topk": topk,
    }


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
