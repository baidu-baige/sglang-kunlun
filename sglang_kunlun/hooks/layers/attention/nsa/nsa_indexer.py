# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun overrides for ``sglang.srt.layers.attention.nsa.nsa_indexer``.

Source: kunlun-0.5.10-mimo: sgl-kernel/.../patch/layers/attention/nsa/nsa_indexer.py

This module replaces seven Indexer methods with Kunlun-specific implementations
that route through ``kunlun_ops`` and ``xspeedgate_ops``. Heavy quantization
math is expressed via ``torch.compile(dynamic=True)`` to mirror mimo.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch
from einops import rearrange

from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.plugins.hook_registry import HookType, plugin_hook

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import NSATokenToKVPool

logger = logging.getLogger(__name__)

def _resolve_act_quant():
    """Return the indexer's fp8 ``act_quant`` helper for this engine layout.

    The helper moved with the DSA kernel package: this stack keeps it in
    ``sglang.kernels.ops.attention.dsa.triton_kernel`` (aliased as
    ``sglang.srt.layers.attention.dsa.triton_kernel``), while the older
    Kimi-K3 layout had ``sglang.srt.layers.attention.nsa.triton_kernel``.
    Resolve at call time so either engine works.
    """
    last_error = None
    for module_path in (
        "sglang.kernels.ops.attention.dsa.triton_kernel",
        "sglang.srt.layers.attention.dsa.triton_kernel",
        "sglang.srt.layers.attention.nsa.triton_kernel",
    ):
        try:
            module = __import__(module_path, fromlist=["act_quant"])
            return module.act_quant
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise ImportError(f"act_quant is unavailable in this engine: {last_error}")


def _can_fuse_mqa_topk(indexer, q):
    return (
        q.dtype == torch.int8
        and q.shape[-2:] == (32, 128)
        and indexer.index_topk in (512, 1024, 2048)
        and getattr(indexer, "num_init_tokens", 0) == 0
        and getattr(indexer, "num_local_tokens", 0) == 0
    )


def _is_draft_extend_v2(forward_mode) -> bool:
    """``ForwardMode.is_draft_extend(include_v2=True)`` across engine versions.

    This engine renamed the predicate to ``is_draft_extend_v2`` (the plain
    ``is_draft_extend`` no longer takes ``include_v2``), so the direct call
    raised ``AttributeError: 'ForwardMode' object has no attribute
    'is_draft_extend'`` on the first warmup prefill.
    """
    fn = getattr(forward_mode, "is_draft_extend_v2", None)
    if fn is not None:
        return bool(fn())
    return bool(forward_mode.is_draft_extend(include_v2=True))


def _prefill_cp_enabled(indexer) -> bool:
    """Return whether prefill context-parallel is active for this indexer.

    The DSA ``dsa_indexer.Indexer`` names the flag ``dsa_enable_prefill_cp``;
    the Kimi-K3 NSA spelling is ``nsa_enable_prefill_cp``.  Read whichever the
    engine exposes instead of assuming one (the direct attribute access raised
    ``AttributeError: 'Indexer' object has no attribute
    'nsa_enable_prefill_cp'`` on the warmup prefill).
    """
    for attr in ("dsa_enable_prefill_cp", "nsa_enable_prefill_cp"):
        if hasattr(indexer, attr):
            return bool(getattr(indexer, attr))
    return False


def _is_prefill_cp_in_seq_split() -> bool:
    """``is_(d|n)sa_prefill_cp_in_seq_split`` for whichever layout exists."""
    try:
        from sglang.srt.layers.attention.dsa.utils import (
            is_dsa_prefill_cp_in_seq_split,
        )

        return bool(is_dsa_prefill_cp_in_seq_split())
    except Exception:  # noqa: BLE001 - older Kimi-K3 layout
        from sglang.srt.layers.attention.nsa.utils import (
            is_nsa_prefill_cp_in_seq_split,
        )

        return bool(is_nsa_prefill_cp_in_seq_split())


def _kv_pool(forward_batch):
    """Return the token->KV pool for this forward.

    Current engines publish it through
    ``sglang.srt.model_executor.forward_context.get_token_to_kv_pool()`` and no
    longer store it on ``ForwardBatch`` (direct access raised
    ``AttributeError: 'ForwardBatch' object has no attribute
    'token_to_kv_pool'``).  Fall back to the legacy attribute.
    """
    try:
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

        return get_token_to_kv_pool()
    except Exception:  # noqa: BLE001 - older engine without the accessor
        return forward_batch.token_to_kv_pool


def _indexer_attn_backend(forward_batch):
    """Return the attention backend that owns ``get_indexer_metadata``.

    Older engines hung the backend off ``ForwardBatch.attn_backend``; current
    ones publish it through ``sglang.srt.model_executor.forward_context``
    (``ForwardBatch`` no longer carries the attribute, so the direct access
    raised ``AttributeError: 'ForwardBatch' object has no attribute
    'attn_backend'`` on the very first warmup prefill).  Prefer the context
    accessor and fall back to the legacy attribute.
    """
    try:
        from sglang.srt.model_executor.forward_context import get_attn_backend

        return get_attn_backend()
    except Exception:  # noqa: BLE001 - older engine without the accessor
        return forward_batch.attn_backend



def _shape_meta(tensor):
    if tensor is None:
        return None
    if isinstance(tensor, torch.Tensor):
        return {
            "shape": tuple(tensor.shape),
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
            "contiguous": tensor.is_contiguous(),
        }
    if isinstance(tensor, (list, tuple)):
        return [_shape_meta(item) for item in tensor]
    return tensor


def _small_cpu_list(tensor, limit: int = 16):
    if tensor is None:
        return None
    if isinstance(tensor, torch.Tensor):
        flat = tensor.detach().flatten()
        return flat[:limit].cpu().tolist()
    return tensor


def _make_cu_seqlens_from_lens(seq_lens_cpu: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor]:
    cu_cpu = torch.nn.functional.pad(
        torch.cumsum(seq_lens_cpu.to(torch.int32), dim=0, dtype=torch.int32), (1, 0)
    )
    # NOTE: pageable-host -> XPU copies must be synchronous. The XPU runtime
    # enqueues an async DMA from the (temporary, unpinned) host buffer, so with
    # non_blocking=True the sparse-attention/indexer kernels can consume stale
    # cu_seqlens and index out of bounds (illegal memory access / NaN rows).
    cu_xpu = cu_cpu.to(device=device)
    return cu_cpu, cu_xpu


# --------------------------------------------------------------------------
# Per-forward host mirrors of the indexer cu_seqlens.
# --------------------------------------------------------------------------

# ``kunlun_ops.I8_mqa_logits`` takes ``context_q_lens`` / ``context_k_lens`` as
# (cpu, xpu) pairs, so a host copy is mandatory. Both source tensors live in the
# per-forward attention metadata and are shared by every indexer layer of that
# forward, yet ``_get_topk_ragged`` rebuilt them once per layer (21 layers per
# step): a synchronous D2H (``cu_seqlens_q.cpu()``) plus a CPU cumsum and a
# synchronous H2D (``cu_cpu.to(device)``, see the note above on pageable host
# buffers) that carry no new information after the first layer.
#
# The cache keeps a strong reference to the per-forward ``ForwardBatch`` and to
# the source tensor, so neither ``id()`` can be recycled while the entry is
# live. The owner is part of the key, not just the tensor: ``ForwardBatch`` is
# built once per forward and shared by every indexer layer of that forward, so
# an entry can only ever be reused *inside* one forward and a later forward can
# never be served a stale mirror. ``_version`` alone would not be enough —
# under ``torch.inference_mode()`` an in-place rewrite does not bump it — hence
# both the owner identity and the source identity are compared. Two entries
# (one per kind) bound the retention to the last forward only.
_HOST_CU_CACHE = {}


def _cached_host_mirror(kind, owner, source, build):
    """Return ``build(source)``, memoised for the lifetime of one forward."""
    if source is None:
        return None
    entry = _HOST_CU_CACHE.get(kind)
    if (
        entry is not None
        and entry[0] is owner
        and entry[1] is source
        and entry[2] == source._version
    ):
        return entry[3]
    value = build(source)
    _HOST_CU_CACHE[kind] = (owner, source, source._version, value)
    return value


def _context_q_lens_cpu(forward_batch, metadata, cu_seqlens_q):
    """Host mirror of the query cu_seqlens handed to ``I8_mqa_logits``.

    Reuse a host copy the metadata already publishes when this engine has one
    (the Kimi-K3 ``NSAMetadata.__post_init__`` derives ``cu_seqlens_q_cpu``).
    ``DSAMetadata`` is a frozen dataclass without that field, and its
    ``cu_seqlens_q`` is rebuilt on every forward, so build the mirror once per
    forward and reuse it for all indexer layers instead of calling ``.cpu()``
    (a stream synchronisation) once per layer.

    ``nsa_cu_seqlens_q_cpu`` is deliberately *not* used: it is a different
    tensor, the round-robin-split lod used by the NSA backend, not a mirror of
    ``cu_seqlens_q``. Feeding it here would silently corrupt ``context_q_lens``.
    """
    accessor = getattr(metadata, "get_cu_seqlens_q_cpu", None)
    if accessor is not None:
        try:
            published = accessor()
        except AttributeError:
            published = None
        if published is not None:
            return published
    inner = getattr(metadata, "attn_metadata", None)
    published = getattr(inner, "cu_seqlens_q_cpu", None)
    if published is not None:
        return published
    return _cached_host_mirror("q", forward_batch, cu_seqlens_q, lambda t: t.cpu())


def _fused_kv_cache(k_fp8: torch.Tensor, k_scale: torch.Tensor):
    """Prepare the contiguous K/scale pair required by ``I8_mqa_logits``."""
    if not k_fp8.is_contiguous():
        k_fp8 = k_fp8.contiguous()
    if not k_scale.is_contiguous():
        k_scale = k_scale.contiguous()
    return (k_fp8, k_scale)


# --------------------------------------------------------------------------
# Helpers (free functions — used by the patched methods below).
# --------------------------------------------------------------------------


def chunk_cu_seqlens(
    cu_seqlens: torch.Tensor,
    chunk_size: int,
):
    """topk 按照 chunk_size 切分原始 sequence 区间."""
    cu = cu_seqlens.squeeze(0)
    total_len = cu[-1].item()
    seg_starts = cu[:-1]
    seg_ends = cu[1:]
    results = []
    for chunk_start in range(0, total_len, chunk_size):
        chunk_end = min(chunk_start + chunk_size, total_len)
        inter_starts = torch.clamp(seg_starts, min=chunk_start)
        inter_ends = torch.clamp(seg_ends, max=chunk_end)
        valid_mask = inter_starts < inter_ends
        valid_inter_starts = inter_starts[valid_mask]
        valid_inter_ends = inter_ends[valid_mask]
        inter_lens = valid_inter_ends - valid_inter_starts
        new_cu_seqlens = torch.nn.functional.pad(
            torch.cumsum(inter_lens, dim=0, dtype=torch.int32), (1, 0)
        )
        interval_bounds = torch.cat([valid_inter_starts[:1], valid_inter_ends])
        chunk_range = torch.tensor(
            [valid_inter_starts[0].item(), valid_inter_ends[-1].item()],
            dtype=torch.int32,
        )
        results.append((new_cu_seqlens, interval_bounds, chunk_range))
    return results


def _hadamard_transform(x: torch.Tensor, scale: float = None) -> torch.Tensor:
    if scale is None:
        return torch.ops.xspeedgate_ops.hadamard_transform(x)
    return torch.ops.xspeedgate_ops.hadamard_transform(x, scale)


def _rotate_activation(x: torch.Tensor) -> torch.Tensor:
    """Preserve BF16 rotation semantics and return the caller's dtype."""
    hidden_size = x.size(-1)
    assert (
        hidden_size & (hidden_size - 1)
    ) == 0, "Hidden size must be a power of 2 for Hadamard transform."
    if (
        x.is_cuda and x.dtype == torch.float16 and hidden_size == 128
        and x.is_contiguous()
    ):
        op = torch.ops.xspeedgate_ops.hadamard_transform
        if any(arg.name == "bf16_compute" for arg in op.default._schema.arguments):
            return op(x, bf16_compute=True)
    compute = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    out = _hadamard_transform(compute, hidden_size**-0.5)
    if out.dtype != x.dtype:
        out = out.to(x.dtype)
    return out


# --------------------------------------------------------------------------
# Indexer method replacements (plugin_hook REPLACE).
# --------------------------------------------------------------------------


@plugin_hook(
    target="sglang.srt.layers.attention.dsa.dsa_indexer.Indexer._project_and_scale_head_gates",
    type=HookType.REPLACE,
)
@torch.compile(dynamic=True)
def _project_and_scale_head_gates(self, x: torch.Tensor):
    weights, _ = self.weights_proj(x.to(self.weights_proj.weight.dtype))
    weights = weights.float()
    weights = weights * self.n_heads**-0.5
    return weights


@plugin_hook(
    target="sglang.srt.layers.attention.dsa.dsa_indexer.Indexer._get_logits_head_gate",
    type=HookType.REPLACE,
)
@torch.compile(dynamic=True)
def _get_logits_head_gate(self, x: torch.Tensor, q_scale: torch.Tensor):
    weights, _ = self.weights_proj(x.to(self.weights_proj.weight.dtype))
    weights = weights.float()
    weights = weights * self.n_heads**-0.5
    weights = weights * q_scale * self.softmax_scale
    return weights


@plugin_hook(
    target="sglang.srt.layers.attention.dsa.dsa_indexer.Indexer._get_topk_paged",
    type=HookType.REPLACE,
)
def _get_topk_paged(
    self,
    forward_batch: ForwardBatch,
    layer_id: int,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    metadata,
) -> torch.Tensor:
    """_get_topk_paged Kunlun replacement."""
    import kunlun_ops

    if TYPE_CHECKING:
        assert isinstance(_kv_pool(forward_batch), NSATokenToKVPool)

    pool = _kv_pool(forward_batch)
    page_size = pool.page_size
    assert page_size == 64, "only support page size 64"
    head_dim = pool.index_head_dim
    block_tables = metadata.get_page_table_64()
    kv_cache_fp8 = pool.get_index_k_with_scale_buffer(layer_id=layer_id)

    expanded = forward_batch.forward_mode.is_target_verify() or _is_draft_extend_v2(
        forward_batch.forward_mode
    )
    seqlens_32 = (
        metadata.get_seqlens_expanded() if expanded else metadata.get_seqlens_int32()
    )

    assert len(q_fp8.shape) == 3, f"q_fp8.shape: {q_fp8.shape}"
    q_fp8 = q_fp8.unsqueeze(1)

    if len(weights.shape) == 2:
        weights = weights.unsqueeze(1)

    # metadata is owned by whichever backend is installed; the DSA backend
    # spells this accessor get_dsa_extend_len_cpu, the Kimi-K3 NSA one
    # get_nsa_extend_len_cpu.
    _extend_len_fn = getattr(metadata, "get_nsa_extend_len_cpu", None) or getattr(
        metadata, "get_dsa_extend_len_cpu"
    )
    q_offset = sum(_extend_len_fn())

    page_table = metadata.get_page_table_1()
    # Draft extend can defer the page-table transform to the attention
    # backend. It still accepts fused MQA + top-k, but needs logical indices.
    logical_only = getattr(metadata, "force_unfused_topk", False)
    if (
        0 < q_offset <= 1024
        and q_offset == len(seqlens_32) == len(block_tables)
        and page_table is not None
        and (not logical_only or _is_draft_extend_v2(forward_batch.forward_mode))
        and _can_fuse_mqa_topk(self, q_fp8)
    ):
        indices, _ = torch.ops.xspeedgate_ops.glm53_fused_mqa_logits_topk_decode(
            q_fp8[:q_offset],
            weights[:q_offset],
            kv_cache_fp8,
            block_tables.contiguous(),
            seqlens_32.contiguous(),
            self.index_topk,
            page_size,
            page_size * head_dim,
        )
        if logical_only:
            if q_offset == q_fp8.shape[0]:
                return indices
            return torch.nn.functional.pad(
                indices, (0, 0, 0, q_fp8.shape[0] - q_offset), value=-1
            )
        # Map logical positions to KV slots before padding the query rows.
        topk_result = indices.new_empty((q_fp8.shape[0], self.index_topk))
        torch.ops.xspeedgate_ops.transform_index_page_table_decode(
            page_table, indices, topk_result[:q_offset]
        )
        if q_offset < q_fp8.shape[0]:
            topk_result[q_offset:].fill_(-1)
        return topk_result

    # Only legacy MQA needs a host mirror. Verify/draft rows are per token.
    get_cpu = getattr(
        metadata, "get_seqlens_expanded_cpu" if expanded else "get_seqlens_int32_cpu", None
    )
    seqlens_32_cpu = get_cpu() if get_cpu is not None else seqlens_32.cpu()
    max_seq_len = block_tables.shape[1] * page_size
    k_fp8 = (
        kv_cache_fp8[:, : page_size * head_dim]
        .view(kv_cache_fp8.shape[0], page_size, 1, head_dim)
        .to(torch.int8)
    )
    k_scale = torch.ops.xspeedgate_ops.gather_paged_scale(
        kv_cache=kv_cache_fp8,
        block_tables=block_tables,
        page_size=page_size,
        head_dim=head_dim,
        max_seq_len=max_seq_len,
        scale_offset=page_size * head_dim,
        context_lens=seqlens_32,
        q_is_int8=(q_fp8.dtype == torch.int8),
    )

    fused_kv_cache = [k_fp8.contiguous(), k_scale.contiguous()]
    logits = torch.empty(
        (q_offset, q_fp8.shape[1], max_seq_len),
        dtype=torch.float32,
        device=q_fp8.device,
    )

    kunlun_ops.I8_paged_mqa_logits(
        q=q_fp8[:q_offset],
        fused_kv_cache=fused_kv_cache,
        weights=weights[:q_offset],
        context_lens=[seqlens_32_cpu, seqlens_32],
        block_table=block_tables,
        max_context_len=max_seq_len,
        clean_logits=False,
        out=logits,
        use_xfa_boost=False,
    )

    logits = logits.reshape(-1, max_seq_len)
    topk_result = metadata.topk_transform(logits, self.index_topk)
    if q_offset < q_fp8.shape[0]:
        pad_len = q_fp8.shape[0] - q_offset
        padding = torch.full(
            (pad_len, topk_result.shape[1]),
            -1,
            dtype=topk_result.dtype,
            device=topk_result.device,
        )
        topk_result = torch.cat([topk_result, padding], dim=0)
    del logits
    return topk_result


def _write_ragged_topk(scores, lengths, out, offsets, row_starts=None):
    """Emit logical workspace indices, not physical KV slots. Tail is -1."""
    torch.ops.xspeedgate_ops.topk_transform_ragged_v2(
        scores,
        lengths.int().contiguous(),
        out,
        offsets.int().contiguous(),
        None if row_starts is None else row_starts.int().contiguous(),
    )


@plugin_hook(
    target="sglang.srt.layers.attention.dsa.dsa_indexer.Indexer._get_topk_ragged",
    type=HookType.REPLACE,
)
def _get_topk_ragged(
    self,
    forward_batch: ForwardBatch,
    layer_id: int,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    metadata,
) -> torch.Tensor:
    """_get_topk_ragged Kunlun replacement."""
    import kunlun_ops

    if TYPE_CHECKING:
        assert isinstance(_kv_pool(forward_batch), NSATokenToKVPool)
    assert forward_batch.forward_mode.is_extend_without_speculative()

    pool = _kv_pool(forward_batch)
    page_size = pool.page_size
    assert page_size == 64, "only support page size 64"
    if len(weights.shape) == 3:
        weights = weights.squeeze(-1)
    block_tables = metadata.get_page_table_64()

    assert (
        forward_batch.seq_lens_cpu is not None
        and forward_batch.extend_seq_lens_cpu is not None
    )

    batch_size = len(block_tables)
    token_nums, _, _ = q_fp8.shape
    device = q_fp8.device
    topk_result = torch.full(
        (token_nums, self.index_topk), -1, device=device, dtype=torch.int32
    )
    if batch_size == 0:
        return topk_result

    indexer_seq_lens_cpu = metadata.get_indexer_seq_len_cpu()
    assert len(indexer_seq_lens_cpu) == batch_size
    lengths = indexer_seq_lens_cpu.tolist()
    max_k = max(lengths)
    buf = pool.get_index_k_with_scale_buffer(layer_id)
    # get_k_and_s transfers bytes; MQA consumes keys in the cache's original dtype.
    k_fp8, k_scale = torch.ops.xspeedgate_ops.get_k_and_s(
        buf.view(torch.uint8),
        block_tables.to(torch.int32).contiguous(),
        metadata.get_indexer_seq_len().to(torch.int64).contiguous(),
        sum(lengths),
        max_k,
        page_size,
        pool.index_head_dim,
    )
    k_fp8 = k_fp8.view(buf.dtype)
    k_scale = k_scale.view(torch.float32).squeeze(-1)
    is_int8 = q_fp8.dtype == torch.int8
    if is_int8:
        k_scale /= 127
    ks, ke = metadata.get_indexer_kvcache_range()
    seq_lens_expanded = metadata.get_seqlens_expanded()
    q_offset = ks.shape[0]
    context_q_lens_xpu = metadata.attn_metadata.cu_seqlens_q
    topk_method = getattr(metadata, "topk_transform_method", None)
    is_ragged = (
        getattr(pool, "mixed_int8_kv", False)
        and not getattr(metadata, "force_unfused_topk", False)
        and getattr(topk_method, "name", None) == "RAGGED"
    )
    assert seq_lens_expanded.shape[0] == q_offset
    global_topk_offset = getattr(metadata.attn_metadata, "topk_indices_offset", None)
    if is_ragged:
        if (
            global_topk_offset is None
            or global_topk_offset.ndim != 1
            or global_topk_offset.shape[0] < q_offset
            or token_nums < q_offset
        ):
            raise ValueError("RAGGED top-k requires an offset and output row for each query")
        # Check the native lengths ABI once for this table, not in each shared
        # layer. Only this exact tensor, returned after all rows are written,
        # may bypass the generic bounds/holes scan.
        cache_lens = metadata.attn_metadata.dsa_cache_seqlens_int32
        if (
            cache_lens.dtype == torch.int32
            and cache_lens.ndim == 1
            and cache_lens.numel() >= token_nums
        ):
            topk_result._kunlun_packed_for = metadata.attn_metadata
        if q_offset and batch_size <= 4096 and _can_fuse_mqa_topk(self, q_fp8):
            # The backend builds both the packed K offsets and cu_seqlens_k
            # from the same request lengths, including after CP sharding.
            torch.ops.xspeedgate_ops.glm53_fused_mqa_logits_topk_prefill(
                q_fp8[:q_offset],
                weights[:q_offset],
                k_fp8,
                k_scale,
                context_q_lens_xpu,
                metadata.attn_metadata.cu_seqlens_k,
                seq_lens_expanded.contiguous(),
                global_topk_offset[:q_offset].contiguous(),
                self.index_topk,
                max_k,
                out=topk_result[:q_offset],
            )
            return topk_result

    # Only the unfused path materializes logits and needs host cu_seqlens.
    k_offset = k_fp8.shape[0]
    need_chunk, free_mem = self._should_chunk_mqa_logits(q_offset, k_offset, device)
    if not is_ragged and need_chunk and global_topk_offset is not None:
        assert global_topk_offset.shape[0] >= q_offset
    fused_kv_cache = _fused_kv_cache(k_fp8, k_scale)
    context_q_lens_cpu = _context_q_lens_cpu(
        forward_batch, metadata, context_q_lens_xpu
    )
    context_k_lens_cpu, context_k_lens_xpu = _cached_host_mirror(
        "k",
        forward_batch,
        indexer_seq_lens_cpu,
        lambda lens: _make_cu_seqlens_from_lens(lens, device),
    )

    if not need_chunk:
        assert q_fp8[:q_offset].shape[0] != 0

        logits = torch.empty(
            (q_offset, max_k), dtype=torch.float32, device=q_fp8.device
        )
        kunlun_ops.I8_mqa_logits(
            q=q_fp8[:q_offset],
            fused_kv_cache=fused_kv_cache,
            weights=weights[:q_offset],
            context_q_lens=(context_q_lens_cpu, context_q_lens_xpu),
            context_k_lens=(context_k_lens_cpu, context_k_lens_xpu),
            logits=logits,
            clean_logits=True,
            # Wider head groups can be slower with XFA (e.g. 64 heads on P800).
            use_xfa_boost=is_int8 and q_fp8.size(1) <= 32,
        )

        if is_ragged:
            _write_ragged_topk(
                logits,
                seq_lens_expanded,
                topk_result[:q_offset],
                global_topk_offset[:q_offset],
            )
        else:
            page_table_1 = metadata.get_page_table_1()
            cu_seqlens_q_topk = metadata.attn_metadata.cu_seqlens_q
            # Short rows leave their tail untouched; reuse the -1 initialized output.
            torch.ops.xspeedgate_ops.topk_transform(
                score=logits.contiguous(),
                lengths=seq_lens_expanded.contiguous(),
                src_page_table=page_table_1.contiguous(),
                dst_page_table=topk_result[:q_offset],
                topk=self.index_topk,
                cu_seqlens_q=cu_seqlens_q_topk.contiguous(),
            )
        del logits
        del ks, q_fp8, k_fp8, k_scale
        return topk_result

    bytes_per_elem = 4
    bytes_per_row = k_offset * bytes_per_elem
    max_rows = max(1, int((free_mem * 0.5) // max(bytes_per_row, 1)))
    max_rows = min(max_rows, q_offset)

    q_interval_cpu = chunk_cu_seqlens(context_q_lens_cpu, chunk_size=max_rows)
    q_interval_xpu = chunk_cu_seqlens(context_q_lens_xpu, chunk_size=max_rows)
    for i in range(0, len(q_interval_cpu)):
        chunk_context_q_lens_cpu, _, chunk_range = q_interval_cpu[i]
        start = chunk_range[0].item()
        end = chunk_range[1].item()
        chunk_context_q_lens_cpu = chunk_context_q_lens_cpu - chunk_context_q_lens_cpu[0]

        logits_chunk = torch.full(
            (end - start, k_fp8.shape[0]),
            -1.0,
            dtype=torch.float32,
            device=q_fp8.device,
        )
        chunk_context_q_lens_xpu, _, _ = q_interval_xpu[i]
        chunk_context_q_lens_xpu = chunk_context_q_lens_xpu - chunk_context_q_lens_xpu[0]
        kunlun_ops.I8_mqa_logits(
            q=q_fp8[start:end],
            fused_kv_cache=fused_kv_cache,
            weights=weights[start:end],
            context_q_lens=(chunk_context_q_lens_cpu, chunk_context_q_lens_xpu),
            context_k_lens=(context_k_lens_cpu, context_k_lens_xpu),
            logits=logits_chunk,
            clean_logits=True,
            use_xfa_boost=False,
        )

        if is_ragged:
            # Chunked logits use concatenated KV columns. The native top-k
            # already restricts each row to [ks, ks + length); no mask pass.
            _write_ragged_topk(
                logits_chunk,
                seq_lens_expanded[start:end],
                topk_result[start:end],
                global_topk_offset[start:end],
                ks[start:end],
            )
            del logits_chunk
            continue

        torch.ops.xspeedgate_ops.mask_for_I8_mqa_logits(
            seq_len_kv=k_fp8.shape[0],
            cu_seqlen_ks=ks[start:end],
            cu_seqlen_ke=ke[start:end],
            logits=logits_chunk,
        )

        if global_topk_offset is not None:
            topk_offset_chunk = global_topk_offset[start:end]
            cu_seqlens_q_chunk = None
            batch_idx_chunk = None
        else:
            topk_offset_chunk = None
            B_chunk = logits_chunk.shape[0]
            cu_seqlens_q_chunk = torch.ones(
                B_chunk, dtype=torch.int32, device=device
            )
            batch_idx_chunk = metadata.get_token_to_batch_idx()[start:end]

        raw_topk_chunk = metadata.topk_transform(
            logits_chunk,
            self.index_topk,
            ks=ks[start:end],
            cu_seqlens_q=cu_seqlens_q_chunk,
            ke_offset=ke[start:end],
            batch_idx_list=batch_idx_chunk,
            topk_indices_offset_override=topk_offset_chunk,
        )
        del logits_chunk
        topk_result[start:end] = raw_topk_chunk
    return topk_result


@plugin_hook(
    target="sglang.srt.layers.attention.dsa.dsa_indexer.Indexer._get_topk_ragged_with_cp",
    type=HookType.REPLACE,
)
def _get_topk_ragged_with_cp(
    self,
    forward_batch: ForwardBatch,
    layer_id: int,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    metadata,
    kv_len: int,
    actual_seq_q: int,
    cp_index: List[Tuple[int, int, int]] = None,
) -> torch.Tensor:
    """_get_topk_ragged_with_cp Kunlun replacement."""
    import kunlun_ops

    if TYPE_CHECKING:
        assert isinstance(_kv_pool(forward_batch), NSATokenToKVPool)
    page_size = _kv_pool(forward_batch).page_size
    assert page_size == 64, "only support page size 64"
    if len(weights.shape) == 3:
        weights = weights.squeeze(-1)
    k_fp8_list = []
    k_scale_list = []
    ks_list = []
    ke_offset_list = []
    offset = 0
    actual_seq_q_list = []
    batch_idx_list = []

    block_tables = metadata.get_page_table_64()
    assert (
        forward_batch.seq_lens_cpu is not None
        and forward_batch.extend_seq_lens_cpu is not None
    )
    if cp_index is not None:
        for batch_idx, start_seq_position, end_seq_position in cp_index:
            pre_chunk_offset = (
                forward_batch.seq_lens_cpu[batch_idx].item()
                - forward_batch.extend_seq_lens_cpu[batch_idx]
            )
            start_seq_position += pre_chunk_offset
            end_seq_position += pre_chunk_offset
            if offset == 0 and batch_idx != 0:
                offset += forward_batch.extend_seq_lens_cpu[batch_idx - 1]
            k_fp8 = _kv_pool(forward_batch).get_index_k_continuous(
                layer_id, end_seq_position, block_tables[batch_idx]
            )
            k_scale = _kv_pool(forward_batch).get_index_k_scale_continuous(
                layer_id, end_seq_position, block_tables[batch_idx]
            )
            extend_seq_len = end_seq_position - start_seq_position
            ks = torch.full(
                (extend_seq_len,), offset, dtype=torch.int32, device="cuda"
            )
            k_fp8_list.append(k_fp8)
            k_scale_list.append(k_scale)
            ks_list.append(ks)
            ke_offset = torch.arange(
                start_seq_position + 1,
                end_seq_position + 1,
                dtype=torch.int32,
                device="cuda",
            )
            ke_offset_list.append(ke_offset)
            actual_seq_q_t = torch.tensor(
                [extend_seq_len], dtype=torch.int32, device="cuda"
            )
            actual_seq_q_list.append(actual_seq_q_t)
            batch_idx_list.append(batch_idx)

        k_fp8 = torch.cat(k_fp8_list, dim=0)
        k_scale = torch.cat(k_scale_list, dim=0).view(torch.float32).squeeze(-1)
        k_scale /= 127
        ks = torch.cat(ks_list, dim=0)
        ke_offset = torch.cat(ke_offset_list, dim=0)
        actual_seq_q = torch.cat(actual_seq_q_list, dim=0)

        context_q_lens_xpu = torch.tensor(
            [0, q_fp8.shape[0]], dtype=torch.int32, device="cuda"
        )
        context_q_lens_cpu = torch.tensor(
            [0, q_fp8.shape[0]], dtype=torch.int32, device="cpu"
        )
        context_k_lens_xpu = torch.tensor(
            [0, k_fp8.shape[0]], dtype=torch.int32, device="cuda"
        )
        context_k_lens_cpu = torch.tensor(
            [0, k_fp8.shape[0]], dtype=torch.int32, device="cpu"
        )
        logits = torch.zeros(
            (q_fp8.shape[0], k_fp8.shape[0]), dtype=torch.float32, device=q_fp8.device
        )
        kunlun_ops.I8_mqa_logits(
            q=q_fp8,
            fused_kv_cache=(k_fp8.contiguous(), k_scale.contiguous()),
            weights=weights,
            context_q_lens=(context_q_lens_cpu, context_q_lens_xpu),
            context_k_lens=(context_k_lens_cpu, context_k_lens_xpu),
            logits=logits,
            clean_logits=True,
            use_xfa_boost=False,
        )
        topk_result = metadata.topk_transform(
            logits,
            self.index_topk,
            ks=ks,
            cu_seqlens_q=actual_seq_q,
            ke_offset=ke_offset,
            batch_idx_list=batch_idx_list,
        )
    else:
        kv_len = (
            forward_batch.seq_lens_cpu[0].item()
            - forward_batch.extend_seq_lens_cpu[0]
            + kv_len
        )
        k_fp8 = _kv_pool(forward_batch).get_index_k_continuous(
            layer_id, kv_len, block_tables[0]
        )
        k_scale = _kv_pool(forward_batch).get_index_k_scale_continuous(
            layer_id, kv_len, block_tables[0]
        )
        k_scale = k_scale.view(torch.float32).squeeze(-1)
        ks = torch.full((actual_seq_q,), offset, dtype=torch.int32, device="cuda")
        ke_offset = torch.arange(
            (kv_len - actual_seq_q) + 1,
            kv_len + 1,
            dtype=torch.int32,
            device="cuda",
        )
        context_q_lens_xpu = torch.tensor(
            [0, q_fp8.shape[0]], dtype=torch.int32, device="cuda"
        )
        context_q_lens_cpu = torch.tensor(
            [0, q_fp8.shape[0]], dtype=torch.int32, device="cpu"
        )
        context_k_lens_xpu = torch.tensor(
            [0, k_fp8.shape[0]], dtype=torch.int32, device="cuda"
        )
        context_k_lens_cpu = torch.tensor(
            [0, k_fp8.shape[0]], dtype=torch.int32, device="cpu"
        )
        logits = torch.zeros(
            (q_fp8.shape[0], k_fp8.shape[0]), dtype=torch.float32, device=q_fp8.device
        )
        kunlun_ops.I8_mqa_logits(
            q=q_fp8,
            fused_kv_cache=(k_fp8.contiguous(), k_scale.contiguous()),
            weights=weights,
            context_q_lens=(context_q_lens_cpu, context_q_lens_xpu),
            context_k_lens=(context_k_lens_cpu, context_k_lens_xpu),
            logits=logits,
            clean_logits=True,
            use_xfa_boost=False,
        )
        # Synchronous H2D: see _make_cu_seqlens_from_lens for why non_blocking
        # copies of temporary host tensors are unsafe here.
        actual_seq_q = torch.tensor([actual_seq_q], dtype=torch.int32).to(
            device="cuda"
        )
        topk_result = metadata.topk_transform(
            logits,
            self.index_topk,
            ks=ks,
            cu_seqlens_q=actual_seq_q,
            ke_offset=ke_offset,
        )
    return topk_result


@plugin_hook(
    target="sglang.srt.layers.attention.dsa.dsa_indexer.Indexer._get_q_k_bf16",
    type=HookType.REPLACE,
)
def _get_q_k_bf16(
    self,
    q_lora: torch.Tensor,
    x: torch.Tensor,
    positions: torch.Tensor,
    enable_dual_stream: bool,
    forward_batch: ForwardBatch,
):
    """_get_q_k_bf16 Kunlun replacement."""
    import kunlun_ops
    from sglang.srt.layers.layernorm import LayerNorm
    from sglang.srt.layers.rotary_embedding import RotaryEmbedding

    if enable_dual_stream:
        current_stream = torch.cuda.current_stream()
        self.alt_stream.wait_stream(current_stream)
    query, _ = self.wq_b(q_lora)
    query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)
    with torch.cuda.stream(self.alt_stream if enable_dual_stream else None):
        key, _ = self.wk(x)
        norm = self.k_norm
        # Indexer constructs an affine LayerNorm or an RMSNorm. Normalize local
        # keys before CP gather, preserving the module's chosen compute dtype.
        if (
            type(norm) is LayerNorm
            and norm.elementwise_affine
            and norm.dtype == norm.weight.dtype == norm.bias.dtype == torch.float32
            and key.size(0) >= 2048
            and not torch.is_grad_enabled()
        ):
            src = key.float().contiguous()
            out = torch.empty_like(src)
            rc = kunlun_ops.layernorm(
                src, norm.weight, out, norm.variance_epsilon,
                bias=norm.bias if norm.use_bias else None,
            )
            if rc != 0:
                raise RuntimeError(f"Indexer K layernorm returned {rc}")
            key = out.to(key.dtype)
        else:
            key = norm(key)
    if enable_dual_stream:
        current_stream.wait_stream(self.alt_stream)

    rope = self.rotary_emb
    if type(rope) is RotaryEmbedding and rope._forward_method == rope.forward_cuda:
        torch.ops.xspeedgate_ops.flashinfer_rotary_embedding(
            positions=positions.flatten(), rotary_dim=rope.rotary_dim,
            head_size=self.head_dim, cos_sin_cache=rope.cos_sin_cache,
            is_neox_style=rope.is_neox_style, query=query,
            key=key.unsqueeze(1), offsets=None,
        )
    else:
        q_rope = query[..., :self.rope_head_dim]
        k_rope = key[..., :self.rope_head_dim]
        q_rot, k_rot = rope(positions, q_rope, k_rope)
        q_rope.copy_(q_rot)
        k_rope.copy_(k_rot)

    if enable_dual_stream:
        current_stream = torch.cuda.current_stream()
        self.alt_stream.wait_stream(current_stream)
        query = _rotate_activation(query)
        with torch.cuda.stream(self.alt_stream):
            key = _rotate_activation(key)
        current_stream.wait_stream(self.alt_stream)
    else:
        query = _rotate_activation(query)
        key = _rotate_activation(key)

    if forward_batch.attn_cp_metadata is not None and _prefill_cp_enabled(self):
        from sglang.srt.layers.utils.cp_utils import cp_all_gather_rerange_output

        key = cp_all_gather_rerange_output(
            key.contiguous(),
            self.cp_size,
            forward_batch,
            torch.cuda.current_stream(),
        )
    return query, key


@plugin_hook(
    target="sglang.srt.layers.attention.dsa.dsa_indexer.Indexer._forward_cuda_k_only",
    type=HookType.REPLACE,
)
def _forward_cuda_k_only(
    self,
    x: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: ForwardBatch,
    layer_id: int,
    act_quant,
    enable_dual_stream: bool,
    metadata,
    return_indices: bool = True,
):
    """_forward_cuda_k_only Kunlun replacement."""
    import kunlun_ops

    assert forward_batch.forward_mode.is_extend_without_speculative()
    x_meta = x[0] if isinstance(x, tuple) else x

    key = self._get_k_bf16(x, positions, enable_dual_stream)
    key_shape = key.shape
    key = key.view(-1, self.block_size)
    k_fp8 = torch.empty(key.shape, device=key.device, dtype=torch.int8)
    k_scale = torch.empty(
        [key.shape[0], 1], device=key.device, dtype=torch.float32
    )
    kunlun_ops.quant2d(key, k_fp8, k_scale, force_sdnn=True)
    k_fp8 = k_fp8.view(key_shape)
    k_scale = k_scale.view(key_shape[0], -1)

    loc = forward_batch.out_cache_loc
    # NSA prefill CP pads each rank's local token stream up to a common
    # physical length (cp/padding.py: pad_local_rows), and the K all-gather
    # (cp_utils.cp_all_gather_rerange_output) returns
    # ``per_rank_actual * cp_size`` rows: the real tokens first, in global
    # order, then the padding rows. ``out_cache_loc`` still lists exactly the
    # real tokens, so write index-K at the full destination list and only drop
    # the trailing gathered pad rows. Sharding the destination list instead
    # (as the 211216 image does) makes every rank write global token 0's K.
    if k_fp8.shape[0] > loc.numel():
        n = int(loc.numel())
        k_fp8 = k_fp8[:n]
        k_scale = k_scale[:n]
    if not loc.is_contiguous():
        loc = loc.contiguous()
    _kv_pool(forward_batch).set_index_k_scale_buffer(
        layer_id=layer_id,
        loc=loc,
        index_k=k_fp8,
        index_k_scale=k_scale,
    )

    if not return_indices:
        return None

    seq_lens_expanded = metadata.get_seqlens_expanded()
    dummy_logits = torch.zeros(
        seq_lens_expanded.shape[0],
        self.index_topk,
        dtype=torch.float32,
        device=x_meta.device,
    )
    return metadata.topk_transform(dummy_logits, self.index_topk)


@plugin_hook(
    target="sglang.srt.layers.attention.dsa.dsa_indexer.Indexer.forward_cuda",
    type=HookType.REPLACE,
)
def forward_cuda(
    self,
    x: torch.Tensor,
    q_lora: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: ForwardBatch,
    layer_id: int,
    return_indices: bool = True,
) -> Optional[torch.Tensor]:
    """forward_cuda Kunlun replacement."""
    import kunlun_ops

    act_quant = _resolve_act_quant()

    if TYPE_CHECKING:
        assert isinstance(_kv_pool(forward_batch), NSATokenToKVPool)
    x_meta = x[0] if isinstance(x, tuple) else x
    # Idle (unpadded) batches carry no tokens: the attention backend drops its
    # forward_metadata for them (eager_runner._execute_idle), so there is
    # nothing to build metadata from. MTP runs the draft for idle DP ranks too,
    # so return the empty topk tensor instead of touching the backend.
    if forward_batch.forward_mode.is_idle() or x_meta.shape[0] == 0:
        return torch.empty(
            (x_meta.shape[0], self.index_topk),
            dtype=torch.int,
            device=x_meta.device,
        )
    metadata = _indexer_attn_backend(forward_batch).get_indexer_metadata(
        layer_id, forward_batch
    )
    enable_dual_stream = False

    if metadata is None:
        return None

    skip_logits_computation = False
    if forward_batch.forward_mode.is_extend_without_speculative():
        if forward_batch.seq_lens_cpu is not None:
            max_kv_len = forward_batch.seq_lens_cpu.max().item()
            skip_logits_computation = max_kv_len <= self.index_topk

    if skip_logits_computation and (not _prefill_cp_enabled(self)):
        return self._forward_cuda_k_only(
            x,
            positions,
            forward_batch,
            layer_id,
            act_quant,
            enable_dual_stream,
            metadata,
            return_indices,
        )

    if enable_dual_stream and forward_batch.forward_mode.is_decode_or_idle():
        current_stream = torch.cuda.current_stream()
        self.alt_stream.wait_stream(current_stream)
        weights = self._project_and_scale_head_gates(x)
        query, key = self._get_q_k_bf16(
            q_lora, x, positions, enable_dual_stream, forward_batch=forward_batch
        )
        q_fp8, q_scale = act_quant(query, self.block_size, self.scale_fmt)
        with torch.cuda.stream(self.alt_stream):
            k_fp8, k_scale = act_quant(key, self.block_size, self.scale_fmt)
        current_stream.wait_stream(self.alt_stream)
        weights = weights.unsqueeze(-1) * q_scale * self.softmax_scale
    else:
        query, key = self._get_q_k_bf16(
            q_lora, x, positions, enable_dual_stream, forward_batch=forward_batch
        )
        query_shape = query.shape
        key_shape = key.shape
        query = query.view(-1, self.block_size)
        key = key.view(-1, self.block_size)
        q_fp8 = torch.empty(query.shape, device=query.device, dtype=torch.int8)
        q_scale = torch.empty(
            [query.shape[0], 1], device=query.device, dtype=torch.float32
        )
        k_fp8 = torch.empty(key.shape, device=key.device, dtype=torch.int8)
        k_scale = torch.empty(
            [key.shape[0], 1], device=key.device, dtype=torch.float32
        )

        kunlun_ops.quant2d(query, q_fp8, q_scale, force_sdnn=True)
        q_fp8 = q_fp8.view(query_shape)
        q_scale = q_scale.view(query_shape[0], -1)
        kunlun_ops.quant2d(key, k_fp8, k_scale, force_sdnn=True)
        k_fp8 = k_fp8.view(key_shape)
        k_scale = k_scale.view(key_shape[0], -1)

        if isinstance(x, tuple):
            assert len(x) in (2, 3)
            x_q, x_s = x[0], x[1]
            if (
                x_s is not None
                and x_q.dim() == 2
                and x_s.dim() == 2
                and x_q.shape[0] == x_s.shape[0]
            ):
                m, n = x_q.shape
                ng = x_s.shape[1]
                if ng > 0 and n % ng == 0:
                    group = n // ng
                    x_for_gate = (
                        x_q.to(torch.float32)
                        .view(m, ng, group)
                        .mul_(x_s.to(torch.float32).unsqueeze(-1))
                        .view(m, n)
                        .to(torch.bfloat16)
                    )
                else:
                    x_for_gate = x_q.to(torch.bfloat16)
            else:
                x_for_gate = x_q.to(torch.bfloat16)
        else:
            x_for_gate = x
        if forward_batch.forward_mode.is_extend_without_speculative():
            # The unfused Indexer gate is an unquantized, bias-free projection.
            w = self.weights_proj.weight
            hidden = x_for_gate.to(w.dtype).contiguous()
            gate = hidden.new_empty((hidden.shape[0], w.shape[0]))
            rc = kunlun_ops.matmul(hidden, w, gate, False, True)
            if rc != 0:
                raise RuntimeError(f"Indexer head-gate matmul returned {rc}")
            weights = gate.float() * self.n_heads**-0.5 * q_scale * self.softmax_scale
        else:
            weights = self._get_logits_head_gate(x_for_gate, q_scale)

    loc = forward_batch.out_cache_loc
    # NSA prefill CP pads each rank's local token stream up to a common
    # physical length (cp/padding.py: pad_local_rows), and the K all-gather
    # (cp_utils.cp_all_gather_rerange_output) returns
    # ``per_rank_actual * cp_size`` rows: the real tokens first, in global
    # order, then the padding rows. ``out_cache_loc`` still lists exactly the
    # real tokens, so write index-K at the full destination list and only drop
    # the trailing gathered pad rows. Sharding the destination list instead
    # (as the 211216 image does) makes every rank write global token 0's K.
    if k_fp8.shape[0] > loc.numel():
        n = int(loc.numel())
        k_fp8 = k_fp8[:n]
        k_scale = k_scale[:n]
    if not loc.is_contiguous():
        loc = loc.contiguous()
    _kv_pool(forward_batch).set_index_k_scale_buffer(
        layer_id=layer_id,
        loc=loc,
        index_k=k_fp8,
        index_k_scale=k_scale,
    )
    if q_fp8.dtype is torch.int8:
        weights /= 127

    # The draft (MTP) worker builds its decode ForwardBatch without
    # seq_lens_cpu, so only the "no requests" fast path needs it; a batch that
    # reaches here has at least one request (q_fp8 was built for its tokens).
    if forward_batch.seq_lens_cpu is not None and len(forward_batch.seq_lens_cpu) == 0:
        return torch.full(
            (x_meta.shape[0], self.index_topk),
            -1,
            dtype=torch.int,
            device=x_meta.device,
        )

    if (
        forward_batch.forward_mode.is_decode_or_idle()
        or forward_batch.forward_mode.is_target_verify()
        or _is_draft_extend_v2(forward_batch.forward_mode)
    ):
        return self._get_topk_paged(forward_batch, layer_id, q_fp8, weights, metadata)

    is_nsa_prefill_cp_in_seq_split = _is_prefill_cp_in_seq_split

    if (
        forward_batch.attn_cp_metadata is not None
        and is_nsa_prefill_cp_in_seq_split()
    ):
        kv_len_prev = forward_batch.attn_cp_metadata.kv_len_prev
        kv_len_next = forward_batch.attn_cp_metadata.kv_len_next
        actual_seq_q_prev = forward_batch.attn_cp_metadata.actual_seq_q_prev
        actual_seq_q_next = forward_batch.attn_cp_metadata.actual_seq_q_next
        q_fp8_prev, q_fp8_next = torch.split(
            q_fp8, (q_fp8.shape[0] + 1) // 2, dim=0
        )
        weights_prev, weights_next = torch.split(
            weights, (weights.shape[0] + 1) // 2, dim=0
        )
        topk_result_prev = self._get_topk_ragged_with_cp(
            forward_batch,
            layer_id,
            q_fp8_prev,
            weights_prev,
            metadata,
            kv_len_prev,
            actual_seq_q_prev,
        )
        topk_result_next = self._get_topk_ragged_with_cp(
            forward_batch,
            layer_id,
            q_fp8_next,
            weights_next,
            metadata,
            kv_len_next,
            actual_seq_q_next,
        )
        return torch.cat([topk_result_prev, topk_result_next], dim=0)

    return self._get_topk_ragged(forward_batch, layer_id, q_fp8, weights, metadata)
