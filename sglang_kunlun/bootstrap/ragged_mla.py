# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Automatic GLM-5.3 INT8 sparse EXTEND routing. No changes to the engine ABI."""

from contextvars import ContextVar
from functools import cache, wraps
from typing import Any

import torch

# Scoped to the original forward_extend; never cache KV or indices across batches.
_extend: ContextVar[tuple[torch.dtype, Any, Any] | None] = ContextVar(
    "kunlun_int8_ragged_extend", default=None
)


def gather_paged_rows(kv_cache, page_table, rank, rope):
    """Gather INT8 KV rows and expand them only if sparse attention needs it."""
    from sglang_kunlun.hooks.mem_cache.int8_kv import (
        dequant_sparse_rows,
        gather_dequant,
    )

    ctx = _extend.get()
    if ctx is None:
        return gather_dequant(kv_cache, page_table, rank, rope, torch.bfloat16)
    flat = kv_cache.reshape(-1, kv_cache.shape[-1])
    slots = page_table.reshape(-1).long().clamp(0, flat.shape[0] - 1)
    rows = flat.index_select(0, slots)
    if ctx[0] == torch.float16:
        return rows
    return dequant_sparse_rows(rows, ctx[0])


def install(module):
    """Install RAGGED routing and forward-scoped metadata on supported backends."""
    backend = module.DeepseekSparseAttnBackend
    # Older engine layouts keep their existing INT8 reader and routing.
    try:
        get_method = backend.get_topk_transform_method
        extend = backend.forward_extend
        sparse = backend._forward_flashmla_sparse
        mode_extend = module.ForwardMode.EXTEND
        ragged = module.TopkTransformMethod.RAGGED
    except AttributeError:
        return
    if not hasattr(module, "is_dsa_prefill_cp_in_seq_split"):
        return

    @cache
    def has_ragged_topk():
        # Probe on first eligible forward, not during import: the native wheel
        # registers ops at startup. Keep producer and consumer on the same ABI.
        return callable(
            getattr(torch.ops.xspeedgate_ops, "topk_transform_ragged_v2", None)
        )

    @wraps(get_method)
    def method(self, forward_mode=None):
        if (
            forward_mode == mode_extend
            and getattr(self, "dsa_prefill_impl", None) == "flashmla_sparse"
            and getattr(self, "use_fused_topk", False)
            and getattr(getattr(self, "token_to_kv_pool", None), "mixed_int8_kv", False)
            and getattr(self, "hisparse_coordinator", False) is None
            and getattr(self, "kv_lora_rank", None) == 512
            and getattr(self, "qk_rope_head_dim", None) == 64
            and getattr(self, "dsa_index_topk", None) == 2048
            and not module.is_dsa_prefill_cp_in_seq_split()
            and has_ragged_topk()
        ):
            return ragged
        return get_method(self, forward_mode)

    @wraps(extend)
    def forward(self, q, k, v, layer, forward_batch, *args, **kwargs):
        # EXTEND metadata has per-query offsets iff the engine selected RAGGED.
        # Read that decision instead of probing the full route a second time.
        if not (
            forward_batch.forward_mode == mode_extend
            and getattr(self.token_to_kv_pool, "mixed_int8_kv", False)
            and getattr(self.forward_metadata, "topk_indices_offset", None) is not None
        ):
            return extend(self, q, k, v, layer, forward_batch, *args, **kwargs)
        token = _extend.set((q.dtype, layer, forward_batch))
        try:
            return extend(self, q, k, v, layer, forward_batch, *args, **kwargs)
        finally:
            _extend.reset(token)

    @wraps(sparse)
    def forward_sparse(self, q_all, kv_cache, v_head_dim, page_table_1, sm_scale):
        ctx = _extend.get()
        if ctx is not None:
            _, layer, batch = ctx
            meta = self.forward_metadata
            real_q = meta.dsa_seqlens_expanded.numel()
            # With interleaved CP this rank may have no Q for one request.
            # The no-prefix K gathered by the engine still includes that
            # request, whereas ragged offsets count only retained requests.
            lens = meta.indexer_seq_lens_cpu
            if (
                len(lens) != len(batch.extend_prefix_lens_cpu)
                and real_q
                and meta.page_table_1_flattened is None
            ):
                flat_pt = torch.cat(
                    [meta.page_table_1[i, :n] for i, n in enumerate(lens.tolist())]
                )
                kv_cache = module.dequantize_k_cache_paged(
                    self.token_to_kv_pool.get_key_buffer(layer.layer_id), flat_pt
                )

            # Only our packed-prefix producer can waive bounds/holes checks.
            # Copies from other producers, padded replacements or stale metadata
            # deliberately lose the fast path, not the correctness fallback.
            if getattr(
                page_table_1, "_kunlun_packed_for", None
            ) is meta and page_table_1.shape == (q_all.shape[0], self.dsa_index_topk):
                from sglang_kunlun.kernels.flash_mla_shim import sparse_fwd_fast_meta

                lengths = meta.dsa_cache_seqlens_int32[: q_all.shape[0]]
                with sparse_fwd_fast_meta(lengths, real_q):
                    return sparse(
                        self, q_all, kv_cache, v_head_dim, page_table_1, sm_scale
                    )
        return sparse(self, q_all, kv_cache, v_head_dim, page_table_1, sm_scale)

    backend.get_topk_transform_method = method
    backend.forward_extend = forward
    backend._forward_flashmla_sparse = forward_sparse
