# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Attention shims: ``flash_mla_sparse_fwd``, ``flash_attn_with_kvcache``,
``_dequantize_k_cache_paged_kernel``.

All three are absorbed-MLA (DeepSeek-style) attention pieces that the CUDA
``sgl_kernel`` build supplies and P800 does not:

``flash_mla_sparse_fwd`` (``dsa_backend.py:2460``, sparse MLA *prefill*)
    ``out[t, h, :] = softmax_{k in indices[t]}(q[t, h, :] . kv[k, :] * sm_scale) @ kv[k, :]``
    truncated to ``v_head_dim``.  ``-1`` is the invalid sentinel.  The plugin
    supplies one direct xspeedgate adapter in ``kernels/flash_mla_shim.py``;
    this module imports the same function object and only handles installation.

``flash_attn_with_kvcache`` (``dsa_backend.py:2407``, absorbed-MLA *decode*)
    The FA3 signature with ``qv``: the score is
    ``q_rope . k_rope + q_nope . c_kv`` and the value is ``c_kv`` itself
    (absorbed MLA), over the ``page_size=1`` slots listed in ``page_table``.
    ``softcap`` (``logit_cap``) applies FA's ``softcap * tanh(s / softcap)``
    squashing before the softmax.  Rows are processed in chunks because the
    ``[B, topk, 256]`` fp32 score slab is ~0.5 GiB at B=256/topk=2048.

``_dequantize_k_cache_paged_kernel`` (``dequant_k_cache.py:255``, prefix prefill)
    Gather ``page_size``-paged fp8 KV rows and dequantise them to a dense
    ``[N, 576]`` bf16 workspace: 512 nope values scaled by 4 per-128-tile fp32
    scales, then 64 rope values copied as bf16.  The sibling
    ``_dequantize_k_cache_paged_tiled_kernel`` (used from 4096 tokens up) is the
    same operator with a different launch shape, so it is installed from the
    same body — otherwise a long prefix would still hit the unshimmed kernel.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch

from sglang_kunlun.shims import _common

logger = logging.getLogger(__name__)

KERNEL_SPARSE_FWD = "flash_mla_sparse_fwd"
KERNEL_FA3 = "flash_attn_with_kvcache"
KERNEL_DEQUANT_PAGED = "_dequantize_k_cache_paged_kernel"

DIM_NOPE = 512
DIM_ROPE = 64
DECODE_SCORE_BUDGET = 64 << 20  # fp32 bytes of the score slab per chunk


# ---------------------------------------------------------------------------
# flash_mla_sparse_fwd
# ---------------------------------------------------------------------------
# Installation alias only: no extra function call or sparse dispatcher.
from sglang_kunlun.kernels.flash_mla_shim import flash_mla_sparse_fwd


def _install_sparse_fwd() -> bool:
    """Re-bind ``sgl_kernel.flash_mla.flash_mla_sparse_fwd`` to the shared sparse adapter."""
    # ``sgl_kernel.flash_mla`` is the definition site; ``dsa_backend`` imports it
    # inside the function, so the module attribute is what gets called.
    return _common.patch_symbol_for(
        KERNEL_SPARSE_FWD,
        ("sgl_kernel.flash_mla",),
        "flash_mla_sparse_fwd",
        lambda _original: flash_mla_sparse_fwd,
    )


# ---------------------------------------------------------------------------
# flash_attn_with_kvcache (absorbed-MLA decode)
# ---------------------------------------------------------------------------
def _softcap(scores: torch.Tensor, cap: float) -> torch.Tensor:
    """FA's softcapping: ``cap * tanh(s / cap)`` (identity when ``cap <= 0``)."""
    if cap is None or float(cap) <= 0.0:
        return scores
    cap = float(cap)
    return cap * torch.tanh(scores / cap)


def _fused_absorbed_kv(
    k_cache: torch.Tensor, v_cache: torch.Tensor
) -> Optional[torch.Tensor]:
    """Zero-copy ``[c_kv | k_rope]`` row view of the two absorbed-MLA halves.

    ``dsa_backend._forward_fa3`` splits ONE packed paged buffer into
    ``c_kv = kv_cache[..., :v_head_dim]`` and ``k_rope = kv_cache[..., v_head_dim:]``
    and hands the two halves to ``flash_attn_with_kvcache``.  The delivered native
    op consumes the *fused* row (``[c_kv(256) | k_rope(64)]``, exactly upstream's
    layout), so the fused tensor is reconstructed as an ``as_strided`` metadata
    view — no copy, no gather, no extra device memory.

    Returns ``None`` whenever the two halves are not provably slices of the same
    row-contiguous buffer; the caller then keeps the torch body.
    """
    if k_cache is None or v_cache is None:
        return None
    if k_cache.dim() != v_cache.dim() or k_cache.dim() < 2:
        return None
    nope = int(v_cache.shape[-1])
    rope = int(k_cache.shape[-1])
    row = nope + rope
    if v_cache.shape[-1] != nope or k_cache.shape[:-1] != v_cache.shape[:-1]:
        return None
    if v_cache.stride(-1) != 1 or k_cache.stride(-1) != 1:
        return None
    if v_cache.stride(0) != row or k_cache.stride(0) != row:
        return None
    if v_cache.storage_offset() != 0 or k_cache.storage_offset() != nope:
        return None
    try:
        same_storage = (
            v_cache.untyped_storage().data_ptr()
            == k_cache.untyped_storage().data_ptr()
        )
    except Exception:  # noqa: BLE001 - older torch without untyped_storage
        same_storage = False
    if not same_storage:
        return None
    slots = int(v_cache.shape[0])
    return torch.as_strided(
        v_cache, (slots, 1, 1, row), (row, row, row, 1), v_cache.storage_offset()
    )


def _match_kv_dtype(q, qv, fused_kv):
    """Return ``(q, qv, note)`` in the KV cache dtype, or ``(None, None, why)``.

    ``flash_attn_with_kvcache`` (delivered) requires ``kv_cache.dtype ==
    q.dtype``; this deployment is bf16 activations over an fp16 KV cache.  A bf16
    value is exactly representable in fp16 whenever it is normal there, so the
    cast below does not change the numbers the op multiplies — it only matches
    the declared ABI.  Anything else (fp8 KV, fp32 q, ...) is declined.
    """
    if fused_kv is None:
        return None, None, "kv_cache is not the fused [c_kv|k_rope] row of one buffer"
    kv_dtype = fused_kv.dtype
    if q.dtype == kv_dtype and (qv is None or qv.dtype == kv_dtype):
        return q, qv, ""
    if q.dtype == torch.bfloat16 and kv_dtype == torch.float16 and (
        qv is None or qv.dtype == torch.bfloat16
    ):
        return (
            q.to(torch.float16).contiguous(),
            None if qv is None else qv.to(torch.float16).contiguous(),
            "q cast bf16->fp16 to match the float16 KV cache (exact for normal-range bf16 values)",
        )
    return None, None, f"q dtype {q.dtype} cannot be matched to the {kv_dtype} cache"


def flash_attn_with_kvcache_mla_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    qv: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    softcap: float = 0.0,
    return_softmax_lse: bool = False,
    **_ignored,
):
    """Absorbed-MLA paged decode with ``page_size = 1`` slots (pure torch).

    Shapes (see ``_forward_fa3``): ``q``/``k_cache`` are the rope halves,
    ``v_cache``/``qv`` the latent halves.  FlashAttention's varlen form passes
    ``q`` as ``[total_q, Hq, rope_dim]`` (this engine does — the 4-D
    ``[B, Sq, Hq, d]`` unpack raised ``ValueError: not enough values to unpack
    (expected 4, got 3)`` on the first decode step), so normalise to 4-D here and
    return the rank the caller passed in.
    """
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    q_rank = q.dim()
    if q_rank == 3:
        total_q, heads, rope_dim = q.shape
        if cache_seqlens is not None:
            batch = int(cache_seqlens.reshape(-1).shape[0])
        elif page_table is not None:
            batch = int(page_table.shape[0])
        else:
            batch = total_q
        if batch <= 0 or total_q % batch != 0:
            raise NotImplementedError(
                "glm53 flash_attn_with_kvcache shim: cannot infer a uniform "
                f"decode shape from total_q={total_q}, batch={batch}"
            )
        seq_q = total_q // batch
        q = q.reshape(batch, seq_q, heads, rope_dim)
        if qv is not None:
            qv = qv.reshape(batch, seq_q, heads, qv.shape[-1])
    elif q_rank == 4:
        batch, seq_q, heads, rope_dim = q.shape
    else:
        raise NotImplementedError(
            f"glm53 flash_attn_with_kvcache shim: unsupported q rank {q_rank}"
        )
    # --- native rung: xspeedgate_ops.flash_attn_with_kvcache -----------------
    # Same absorbed-MLA semantics as the torch body below (score = q_rope·k_rope
    # + q_nope·c_kv, value = c_kv[:v_head_dim], softcap squashing), executed by
    # the skm-003 delivered op over the fused KV row.  Only the shapes the op
    # declares are attempted (4-D q, page_size 1, fp16/bf16); everything else —
    # and any failure — stays on the torch body so a decode step can never be
    # lost to the swap.
    int8_kv = k_cache.dtype == torch.int8 or v_cache.dtype == torch.int8
    if int8_kv and (
        k_cache.dtype != torch.int8
        or v_cache.dtype != torch.int8
        or v_cache.shape[-1] != 512
        or k_cache.shape[-1] != 64
    ):
        raise ValueError("int8 MLA requires 512 int8 nope + 64 int8 rope")
    # --- xspeedgate rung: mla_decode_compact_indices --------------------------
    # One call serves both KV dtypes.  The delivered op takes the fused
    # ``[c_kv | k_rope]`` row (``_fused_absorbed_kv`` is the zero-copy view of
    # the two halves ``_forward_fa3`` split) and accepts float16 and int8
    # caches; the int8 contract reads the codes as values, so no dequant and no
    # cast of the cache.  Only the query is narrowed: a bf16 q over an fp16
    # cache is cast to fp16 (exact for every bf16 value that is normal there),
    # an int8 cache keeps q as it arrived.  Output is cast back to q.dtype.
    # softcap and seq_q != 1 stay on the torch body below.
    if (
        seq_q == 1
        and page_table is not None
        and cache_seqlens is not None
        and qv is not None
        and float(softcap or 0.0) == 0.0
        and (
            int8_kv
            or (
                k_cache.dtype == torch.float16
                and v_cache.dtype == torch.float16
                and q.dtype in (torch.float16, torch.bfloat16)
            )
        )
    ):
        fused_kv = _fused_absorbed_kv(k_cache, v_cache)
        if fused_kv is not None and fused_kv.is_contiguous():
            try:
                q_in = q.reshape(batch, seq_q, heads, rope_dim)
                qv_in = qv.reshape(batch, seq_q, heads, qv.shape[-1])
                if not int8_kv:
                    q_in = q_in.to(torch.float16)
                    qv_in = qv_in.to(torch.float16)
                out_x = torch.ops.xspeedgate_ops.mla_decode_compact_indices(
                    q_in.contiguous(),
                    qv_in.contiguous(),
                    fused_kv,
                    page_table.to(torch.int32).contiguous(),
                    cache_seqlens.reshape(-1).to(torch.int32).contiguous(),
                    float(softmax_scale),
                    int(qv.shape[-1]),
                )
                result = out_x.to(q.dtype)
                if q_rank == 3:
                    result = result.reshape(batch * seq_q, heads, result.shape[-1])
                if return_softmax_lse:
                    return result, None
                return result
            except Exception as exc:  # noqa: BLE001 - torch body below
                _common.native_failed(
                    KERNEL_FA3, "mla_decode_compact_indices", exc
                )
    native = (
        None if int8_kv
        else _common.native_op(KERNEL_FA3, "flash_attn_with_kvcache")
    )
    fused_kv = _fused_absorbed_kv(k_cache, v_cache) if native is not None else None
    # This deployment runs bf16 activations over a float16 KV cache
    # (--dtype bfloat16 --kv-cache-dtype float16) while the op requires the query
    # dtype to equal the cache dtype.  Casting q to the cache dtype is exact for
    # every bf16 value that is normal in fp16 (11 mantissa bits vs bf16's 8), so
    # the op still sees the same numbers; the output is cast back to q.dtype, like
    # the torch body's own ``.to(q.dtype)``.
    q_native, qv_native, cast_note = _match_kv_dtype(q, qv, fused_kv)
    if (
        native is not None
        and fused_kv is not None
        and q_native is not None
        and seq_q == 1
        and page_table is not None
        and cache_seqlens is not None
        and not return_softmax_lse
        and q_native.is_contiguous()
        and (qv_native is not None and qv_native.is_contiguous())
    ):
        try:
            _common.note_native(KERNEL_FA3, "flash_attn_with_kvcache")
            if cast_note:
                _common.native_skip(KERNEL_FA3, "flash_attn_with_kvcache", cast_note)
            out_native = native(
                q_native.reshape(batch, 1, heads, rope_dim),
                qv_native.reshape(batch, 1, heads, qv_native.shape[-1]),
                fused_kv,
                page_table.to(torch.int32).contiguous(),
                cache_seqlens.reshape(-1).to(torch.int32).contiguous(),
                float(softmax_scale),
                int(qv_native.shape[-1]),
                0.0,
            )
            result = out_native.reshape(batch, 1, heads, out_native.shape[-1])
            result = result.to(q.dtype)
            if q_rank == 3:
                result = result.reshape(batch * seq_q, heads, result.shape[-1])
            return result
        except Exception as exc:  # noqa: BLE001 - torch body below
            _common.native_failed(KERNEL_FA3, "flash_attn_with_kvcache", exc)

    kv_rope = k_cache.reshape(-1, k_cache.shape[-1])
    kv_lat = v_cache.reshape(-1, v_cache.shape[-1])
    num_slots = kv_rope.shape[0]

    if page_table is None:
        # no paging: contiguous KV, positions [0, cache_seqlens)
        max_kv = num_slots if cache_seqlens is None else int(cache_seqlens.max())
        slots = (
            torch.arange(max_kv, device=q.device)
            .unsqueeze(0)
            .expand(batch, max_kv)
        )
    else:
        slots = page_table
    topk = int(slots.shape[1])
    lengths = (
        cache_seqlens.to(torch.int64).reshape(-1)
        if cache_seqlens is not None
        else torch.full((batch,), topk, dtype=torch.int64, device=q.device)
    )

    # Memory safety first, then numerical masking (accuracy-debug §5.2).
    valid = _common.simulate_negative_index_mask(slots, num_slots) & (
        torch.arange(topk, device=q.device).unsqueeze(0) < lengths.unsqueeze(1)
    )
    safe_slots = torch.where(valid, slots, torch.zeros_like(slots))
    safe_slots = safe_slots.clamp(0, max(num_slots - 1, 0))

    out = torch.empty(
        (batch, seq_q, heads, kv_lat.shape[-1]), dtype=q.dtype, device=q.device
    )
    q_rope = q.to(torch.float32).reshape(batch, seq_q * heads, rope_dim)
    q_lat = (
        qv.to(torch.float32).reshape(batch, seq_q * heads, -1)
        if qv is not None
        else None
    )
    if q_lat is None:
        raise NotImplementedError(
            "glm53 flash_attn_with_kvcache shim needs qv (absorbed MLA decode)"
        )

    # chunk the batch so the [rows, Hq*seq_q, topk] fp32 slab stays bounded
    rows_per_chunk = max(
        1, DECODE_SCORE_BUDGET // max(1, heads * seq_q * topk * 4)
    )
    neg_inf = torch.finfo(torch.float32).min
    for start in range(0, batch, rows_per_chunk):
        stop = min(start + rows_per_chunk, batch)
        chunk_slots = safe_slots[start:stop]
        chunk_valid = valid[start:stop]
        k_rope = kv_rope[chunk_slots.reshape(-1)].to(torch.float32).reshape(stop - start, topk, rope_dim)
        k_lat = kv_lat[chunk_slots.reshape(-1)].to(torch.float32).reshape(
            stop - start, topk, kv_lat.shape[-1]
        )
        scores = (
            torch.einsum("bhd,bkd->bhk", q_rope[start:stop], k_rope)
            + torch.einsum("bhd,bkd->bhk", q_lat[start:stop], k_lat)
        ) * float(softmax_scale)
        scores = _softcap(scores, softcap)
        scores = scores.masked_fill(
            ~chunk_valid.unsqueeze(1).expand(-1, heads * seq_q, -1), neg_inf
        )
        probs = torch.softmax(scores, dim=-1)
        # rows with no valid slot produce NaN above; zero them explicitly
        any_valid = chunk_valid.any(dim=1).to(probs.dtype)
        probs = probs * any_valid.view(-1, 1, 1)
        chunk_out = torch.einsum("bhk,bkd->bhd", probs, k_lat)
        out[start:stop] = chunk_out.reshape(
            stop - start, seq_q, heads, kv_lat.shape[-1]
        ).to(q.dtype)

    if q_rank == 3:
        out = out.reshape(batch * seq_q, heads, out.shape[-1])
    if return_softmax_lse:
        return out, None
    return out


def _install_fa3() -> bool:
    """Wrap ``sglang.kernels.ops.attention.flash_attention.flash_attn_with_kvcache``."""
    try:
        from sglang.kernels.ops.attention import flash_attention as _fa
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "sglang-kunlun glm53 shims: %s unavailable (%s: %s)",
            KERNEL_FA3,
            type(exc).__name__,
            exc,
        )
        return False

    original = _fa.flash_attn_with_kvcache

    def flash_attn_with_kvcache(*args, **kwargs):
        qv = kwargs.get("qv")
        if qv is None and len(args) > 5:
            qv = args[5]
        page_table = kwargs.get("page_table")
        if page_table is None and len(args) > 10:
            page_table = args[10]
        # Only the absorbed-MLA (qv) decode shape is shimmed; everything else
        # keeps the upstream behaviour (and therefore still fails loudly on
        # P800 instead of silently returning wrong numbers).
        if qv is None:
            return original(*args, **kwargs)
        _common.note(KERNEL_FA3)
        merged = dict(kwargs)
        if args:
            names = (
                "q",
                "k_cache",
                "v_cache",
            )
            merged.update(dict(zip(names, args)))
        return flash_attn_with_kvcache_mla_decode(**merged)

    flash_attn_with_kvcache.__name__ = "flash_attn_with_kvcache"
    return _common.patch_symbol_for(
        KERNEL_FA3,
        ("sglang.kernels.ops.attention.flash_attention",),
        "flash_attn_with_kvcache",
        lambda _original: flash_attn_with_kvcache,
    )


# ---------------------------------------------------------------------------
# _dequantize_k_cache_paged_kernel
# ---------------------------------------------------------------------------
def _dequant_paged_kv_body(
    output_ptr: torch.Tensor,
    input_nope_q_ptr: torch.Tensor,
    input_nope_s_ptr: torch.Tensor,
    input_rope_ptr: torch.Tensor,
    page_table_1_ptr: torch.Tensor,
    *,
    group_size: int = 128,
    dim_nope: int = DIM_NOPE,
    dim_rope: int = DIM_ROPE,
    num_tokens: Optional[int] = None,
    **_ignored,
) -> None:
    """Gather + dequantise paged fp8 KV rows into ``output_ptr`` (bf16 in place).

    ``input_nope_q`` is ``[rows, 512]`` e4m3, ``input_nope_s`` is
    ``[rows, 4]`` fp32 (one scale per 128-wide tile), ``input_rope`` is
    ``[rows, 64]`` bf16.  ``page_table_1`` holds the *source row* of each output
    token, so the whole body is one gather plus a broadcast multiply.

    NOTE (skm-008): the delivered ``xspeedgate_ops.dequantize_k_cache_paged`` is
    NOT wired, and this is a recorded `out_of_scope` disposition: its input domain
    is the packed DeepSeek-V4 page (``kv_cache`` rows of ``page_size * 132`` bytes
    = 448 B fp8 nope + 64 B bf16 rope + 8 B ue8m0 scale, indexed by
    ``page_indices`` + ``page_size``), while this deployment runs
    ``--kv-cache-dtype float16`` (DSV4 quantisation off) and the Triton kernel is
    launched with the three *already split* halves (``input_nope_q`` /
    ``input_nope_s`` / ``input_rope``) and a per-token row map.  The two input
    domains are disjoint (feeding the shim's byte layout to the packed-page op is
    not a reinterpretation of the same buffer, it is a different page format), so
    the torch gather+dequant stays on the serving path and the native op is left
    for a run that actually enables the int8/packed KV cache.
    """
    _common.note(KERNEL_DEQUANT_PAGED)
    rows = page_table_1_ptr.reshape(-1).to(torch.int64)
    if num_tokens is not None:
        rows = rows[: int(num_tokens)]
    total = rows.shape[0]
    if total == 0:
        return
    source = rows.clamp(0, input_nope_q_ptr.shape[0] - 1)

    num_tiles = dim_nope // group_size
    # Index the raw bytes: device indexing of an fp8 tensor is not implemented
    # everywhere (and never on CPU), while uint8 indexing always works.
    nope_bytes = (
        input_nope_q_ptr
        if input_nope_q_ptr.dtype == torch.uint8
        else input_nope_q_ptr.view(torch.uint8)
    )
    nope = _common.e4m3_decode(nope_bytes[source])  # [N, 512] fp32
    scales = input_nope_s_ptr[source].reshape(total, num_tiles).to(torch.float32)
    scaled = (nope.reshape(total, num_tiles, group_size) * scales.unsqueeze(-1)).reshape(
        total, dim_nope
    )
    rope = input_rope_ptr[source].to(torch.bfloat16)

    out = output_ptr
    out_2d = out.reshape(total, -1) if out.dim() != 2 else out
    out_2d[:, :dim_nope] = scaled.to(torch.bfloat16)
    out_2d[:, dim_nope : dim_nope + dim_rope] = rope


def _install_dequant_paged() -> bool:
    module_paths = (
        "sglang.kernels.ops.attention.dsa.dequant_k_cache",
        "sglang.srt.layers.attention.dsa.dequant_k_cache",
    )

    def factory(_original):
        return _common.kernel_launcher(KERNEL_DEQUANT_PAGED, _dequant_paged_kv_body)

    ok = _common.patch_symbol_for(
        KERNEL_DEQUANT_PAGED,
        module_paths,
        KERNEL_DEQUANT_PAGED,
        factory,
    )
    # The tiled sibling (>= 4096 tokens) is the same operator with a different
    # launch shape; leaving it unshimmed would break long-prefix prefill.
    try:
        _common.patch_symbol(
            KERNEL_DEQUANT_PAGED,
            module_paths,
            "_dequantize_k_cache_paged_tiled_kernel",
            factory,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "sglang-kunlun glm53 shims: tiled dequant sibling not bound: %s", exc
        )
    return ok


def install() -> bool:
    """Install the three attention shims (idempotent, independently switchable)."""
    installed = False
    for kernel, installer in (
        (KERNEL_SPARSE_FWD, _install_sparse_fwd),
        (KERNEL_FA3, _install_fa3),
        (KERNEL_DEQUANT_PAGED, _install_dequant_paged),
    ):
        if not _common.enabled(kernel):
            logger.info(
                "sglang-kunlun glm53 shims: %s disabled by %s",
                kernel,
                _common.switch_name(kernel),
            )
            continue
        try:
            installed |= bool(installer())
        except Exception as exc:  # noqa: BLE001 - one shim must not take the batch down
            logger.warning(
                "sglang-kunlun glm53 shims: %s install failed: %s: %s",
                kernel,
                type(exc).__name__,
                exc,
            )
    return installed
