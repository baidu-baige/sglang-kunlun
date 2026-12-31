# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Small-element shims: ``clamp_position``, ``_vocab_parallel_embedding_kernel``
and the three grammar/token-filter kernels.

``clamp_position`` (``attention/clamp_position.py:34``)
    ``positions = clamp(seq_lens - 1, min=0)`` as int64, once per decode step.
    Trivial maths, but it runs inside the captured decode graph, so it must stay
    a single branch-free device op (no ``.item()``, no host sync).

``_vocab_parallel_embedding_kernel`` (``embeddings/vocab_parallel_embedding.py:9``)
    Masked lookup against the local vocab shard: ``local_id = token - org_start``
    inside the org window, ``token - (added_start - org_size - padding)`` inside
    the added window, whole row zero outside.  XSpeedGate ships this op natively
    (``xspeedgate_ops.vocab_parallel_embedding``) with the identical signature,
    so the shim wires the native op and keeps a torch body as the oracle — the
    gap report's disposition is explicit that this one only needs wiring.

``apply_token_bitmask_inplace_kernel`` (``grammar/bitmask_ops.py:14``)
    ``logits[row, j] = -inf`` wherever bit ``j`` of the row's bitmask is 0, over
    the first ``vocab_size`` columns.  ``indices`` selects the constrained rows.
    No native equivalent exists on P800 (XSpeedGate's ``apply_grammar_bitmask``
    has a different, ``cu_num_logits``-grouped ABI), so this is a declared torch
    fallback: a word-level bit expand plus ``masked_fill_``.

``reset_vocab_mask_kernel`` / ``set_token_filter_batch_kernel``
    (``grammar/token_filter_ops.py:27/:58``)
    Fill one batch row with ``reset_value``, and set/clear individual token bits
    of one batch row.  The Triton versions use atomics; the torch versions build
    the same integer masks vectorially (a ``[num_words, 32]`` bit matrix reduced
    with a shift-and-sum, which is OR-equivalent because each bit appears once).
"""

from __future__ import annotations

import logging
from typing import List, Optional

import torch

from sglang_kunlun.shims import _common

logger = logging.getLogger(__name__)

KERNEL_CLAMP = "clamp_position"
KERNEL_VOCAB = "_vocab_parallel_embedding_kernel"
KERNEL_BITMASK = "apply_token_bitmask_inplace_kernel"
KERNEL_RESET_MASK = "reset_vocab_mask_kernel"
KERNEL_SET_FILTER = "set_token_filter_batch_kernel"
KERNEL_CONCAT_MLA = "concat_mla_absorb_q_general"

CLAMP_PATHS = (
    "sglang.srt.model_executor.forward_batch_info",
    "sglang.kernels.ops.attention.clamp_position",
)
VOCAB_PATHS = (
    "sglang.kernels.ops.embeddings.vocab_parallel_embedding",
)
BITMASK_PATHS = ("sglang.kernels.ops.grammar.bitmask_ops",)
TOKEN_FILTER_PATHS = ("sglang.kernels.ops.grammar.token_filter_ops",)
CONCAT_MLA_PATHS = (
    "sglang.kernels.ops.attention.utils",
    "sglang.srt.layers.attention.utils",
)

BITS_PER_WORD = 32


# ---------------------------------------------------------------------------
# clamp_position
# ---------------------------------------------------------------------------
def clamp_position(seq_lens: torch.Tensor) -> torch.Tensor:
    """``positions = clamp(seq_lens - 1, min=0)`` as int64.

    Native first: the skm-003 delivered ``xspeedgate_ops.clamp_position`` takes
    exactly this one tensor and is int32/int64 in, int64 out — same contract as
    the Triton kernel, one launch, capture-safe (it allocates its own output on
    the current stream, no host sync).
    """
    _common.note(KERNEL_CLAMP)
    op = _common.native_op(KERNEL_CLAMP, "clamp_position")
    if (
        op is not None
        and _common.on_device(seq_lens)
        and seq_lens.dim() == 1
        and seq_lens.dtype in (torch.int32, torch.int64)
        and seq_lens.is_contiguous()
    ):
        try:
            _common.note_native(KERNEL_CLAMP, "clamp_position")
            return op(seq_lens)
        except Exception as exc:  # noqa: BLE001 - torch body below
            _common.native_failed(KERNEL_CLAMP, "clamp_position", exc)
    return torch.clamp(seq_lens.to(torch.int64) - 1, min=0)


def _install_clamp() -> bool:
    ok = _common.patch_symbol_for(
        KERNEL_CLAMP,
        CLAMP_PATHS,
        "clamp_position",
        lambda _original: clamp_position,
    )
    # The JIT helper that owns the tvm-ffi launch is called by name as well.
    try:
        _common.patch_symbol(
            KERNEL_CLAMP,
            CLAMP_PATHS,
            "clamp_position_cuda",
            lambda _original: clamp_position,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("sglang-kunlun glm53 shims: clamp_position_cuda: %s", exc)
    return ok


# ---------------------------------------------------------------------------
# _vocab_parallel_embedding_kernel
# ---------------------------------------------------------------------------
def vocab_parallel_embedding_torch(
    input_: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> None:
    """Masked gather into ``out`` (torch oracle of the Triton body)."""
    tokens = input_.reshape(-1).to(torch.int64)
    org_mask = (tokens >= int(org_vocab_start_index)) & (
        tokens < int(org_vocab_end_index)
    )
    added_mask = (tokens >= int(added_vocab_start_index)) & (
        tokens < int(added_vocab_end_index)
    )
    valid = org_mask | added_mask
    added_offset = (
        int(added_vocab_start_index)
        - (int(org_vocab_end_index) - int(org_vocab_start_index))
        - int(num_org_vocab_padding)
    )
    local_ids = torch.where(org_mask, tokens - int(org_vocab_start_index),
                            tokens - added_offset)
    local_ids = torch.where(valid, local_ids, torch.zeros_like(local_ids))
    local_ids = local_ids.clamp(0, weight.shape[0] - 1)
    rows = weight[local_ids]
    rows = rows.masked_fill(~valid.unsqueeze(-1), 0)
    out.reshape(-1, weight.shape[1]).copy_(rows.to(out.dtype))


def _vocab_parallel_embedding_kernel(
    input_: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    hidden_dim: int = 0,
    weight_stride0: int = 0,
    org_vocab_start_index: int = 0,
    org_vocab_end_index: int = 0,
    num_org_vocab_padding: int = 0,
    added_vocab_start_index: int = 0,
    added_vocab_end_index: int = 0,
    **_ignored,
) -> None:
    """Native XSpeedGate lookup when available, torch oracle otherwise."""
    _common.note(KERNEL_VOCAB)
    tokens = input_.reshape(-1)
    ids = tokens if tokens.dtype in (torch.int32, torch.int64) else tokens.to(torch.int64)
    if not _common.on_device(weight):
        # native op is device-only; CPU runs the oracle directly
        vocab_parallel_embedding_torch(
            input_,
            weight,
            out,
            org_vocab_start_index,
            org_vocab_end_index,
            num_org_vocab_padding,
            added_vocab_start_index,
            added_vocab_end_index,
        )
        return
    op = _common.native_op(KERNEL_VOCAB, "vocab_parallel_embedding")
    if op is None:
        vocab_parallel_embedding_torch(
            input_,
            weight,
            out,
            org_vocab_start_index,
            org_vocab_end_index,
            num_org_vocab_padding,
            added_vocab_start_index,
            added_vocab_end_index,
        )
        return
    try:
        _common.note_native(KERNEL_VOCAB, "vocab_parallel_embedding")
        native = op(
            ids.contiguous(),
            weight.contiguous(),
            int(org_vocab_start_index),
            int(org_vocab_end_index),
            int(num_org_vocab_padding),
            int(added_vocab_start_index),
            int(added_vocab_end_index),
        )
        out.reshape(-1, out.shape[-1]).copy_(native.reshape(-1, out.shape[-1]))
        return
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "sglang-kunlun glm53 shims: native vocab_parallel_embedding failed "
            "(%s: %s); using the torch gather",
            type(exc).__name__,
            exc,
        )
    vocab_parallel_embedding_torch(
        input_,
        weight,
        out,
        org_vocab_start_index,
        org_vocab_end_index,
        num_org_vocab_padding,
        added_vocab_start_index,
        added_vocab_end_index,
    )


def _install_vocab() -> bool:
    return _common.patch_symbol_for(
        KERNEL_VOCAB,
        VOCAB_PATHS,
        KERNEL_VOCAB,
        lambda _original: _common.kernel_launcher(
            KERNEL_VOCAB, _vocab_parallel_embedding_kernel
        ),
    )


# ---------------------------------------------------------------------------
# apply_token_bitmask_inplace_kernel
# ---------------------------------------------------------------------------
def apply_token_bitmask_inplace_kernel(
    logits_ptr: torch.Tensor,
    bitmask_ptr: torch.Tensor,
    indices_ptr: Optional[torch.Tensor],
    num_rows: int,
    vocab_size: int,
    logits_strides: int,
    bitmask_strides: int,
    NUM_SMS: int = 0,
    BLOCK_SIZE: int = 4096,
    **_ignored,
) -> None:
    """Mask ``logits`` in place with the packed 0/1 bitmask (1 == allowed).

    NOTE (skm-008): the delivered ``xspeedgate_ops.apply_grammar_bitmask`` is NOT
    wired.  Its ABI is the ``cu_num_logits``/``mask_stride`` grouped-input form
    (``apply_grammar_bitmask(logits, grammar_bitmask, logits_indices,
    cu_num_logits, mask_stride)``) — it walks one bitmask row per *request* and
    indexes ``logits`` through ``logits_indices``, whereas this Triton kernel is
    called with an explicit per-row ``indices`` map, a flat ``vocab_size`` and a
    ``num_rows`` count.  The two only coincide when ``cu_num_logits`` is exactly
    the per-row fan-out this deployment's grammar path never builds (constrained
    decoding is off in this run), so the mapping is not provable today and is
    recorded as an `out_of_scope` disposition with the torch body retained.
    """
    _common.note(KERNEL_BITMASK)
    logits2d = logits_ptr if logits_ptr.dim() == 2 else logits_ptr.view(1, -1)
    bitmask2d = (
        bitmask_ptr if bitmask_ptr.dim() == 2 else bitmask_ptr.view(1, -1)
    )
    rows = int(num_rows)
    if rows == 0:
        return
    if indices_ptr is None:
        batch_ids = torch.arange(rows, device=logits2d.device)
    else:
        batch_ids = indices_ptr.reshape(-1)[:rows].to(torch.int64)

    words = bitmask2d[batch_ids, : int(bitmask_strides)]
    bits = (
        words.unsqueeze(-1) >> torch.arange(
            BITS_PER_WORD, device=words.device, dtype=words.dtype
        )
    ) & 1
    width = int(vocab_size)
    allowed = bits.reshape(rows, -1)[:, :width].to(torch.bool)
    target = logits2d[batch_ids, :width]
    logits2d[batch_ids, :width] = torch.where(
        allowed, target, torch.full_like(target, float("-inf"))
    )


def _install_bitmask() -> bool:
    return _common.patch_symbol_for(
        KERNEL_BITMASK,
        BITMASK_PATHS,
        "apply_token_bitmask_inplace_kernel",
        lambda _original: _common.kernel_launcher(
            KERNEL_BITMASK, apply_token_bitmask_inplace_kernel
        ),
    )


# ---------------------------------------------------------------------------
# token filter kernels
# ---------------------------------------------------------------------------
def reset_vocab_mask_kernel(
    vocab_mask_ptr: torch.Tensor,
    batch_idx: int,
    num_elements: int,
    reset_value: int = 0,
    **_ignored,
) -> None:
    """Fill one batch row of the vocab bitmask with ``reset_value``.

    Native first: the delivered ``xspeedgate_ops.reset_vocab_mask`` fills the
    whole row it is handed, so it is used only when the caller asks for the full
    row width; a narrower request keeps the torch body.
    """
    _common.note(KERNEL_RESET_MASK)
    op = _common.native_op(KERNEL_RESET_MASK, "reset_vocab_mask")
    full_row = int(num_elements) == int(vocab_mask_ptr.shape[-1])
    if (
        op is not None
        and _common.on_device(vocab_mask_ptr)
        and vocab_mask_ptr.dim() == 2
        and vocab_mask_ptr.dtype == torch.int32
        and vocab_mask_ptr.is_contiguous()
        and full_row
    ):
        try:
            _common.note_native(KERNEL_RESET_MASK, "reset_vocab_mask")
            op(vocab_mask_ptr, int(batch_idx), int(reset_value))
            return
        except Exception as exc:  # noqa: BLE001 - torch body below
            _common.native_failed(KERNEL_RESET_MASK, "reset_vocab_mask", exc)
    vocab_mask_ptr[int(batch_idx), : int(num_elements)].fill_(int(reset_value))


def _bit_matrix_to_words(
    num_elements: int,
    element_idx: torch.Tensor,
    bit_idx: torch.Tensor,
    invert: bool,
    device: torch.device,
) -> torch.Tensor:
    """Reduce a (word, bit) scatter into one int32 word mask per element."""
    matrix = torch.zeros(
        (int(num_elements), BITS_PER_WORD), dtype=torch.float32, device=device
    )
    matrix[element_idx, bit_idx] = 1.0
    if invert:
        matrix = 1.0 - matrix
    shifts = torch.arange(BITS_PER_WORD, device=device, dtype=torch.int64)
    return (matrix.to(torch.int64) << shifts).sum(dim=1).to(torch.int32)


def set_token_filter_batch_kernel(
    vocab_mask_ptr: torch.Tensor,
    token_ids_ptr: torch.Tensor,
    batch_idx: int,
    num_tokens: int,
    num_elements: int,
    is_allowed: bool = True,
    **_ignored,
) -> None:
    """Set (``is_allowed``) or clear the bits of ``token_ids`` in one batch row."""
    _common.note(KERNEL_SET_FILTER)
    count = int(num_tokens)
    if count <= 0:
        return
    op = _common.native_op(KERNEL_SET_FILTER, "set_token_filter_batch")
    if (
        op is not None
        and _common.on_device(vocab_mask_ptr)
        and vocab_mask_ptr.dim() == 2
        and vocab_mask_ptr.dtype == torch.int32
        and vocab_mask_ptr.is_contiguous()
        and 0 <= count <= int(token_ids_ptr.numel())
    ):
        ids_i32 = token_ids_ptr.reshape(-1)[:count]
        try:
            _common.note_native(KERNEL_SET_FILTER, "set_token_filter_batch")
            op(
                vocab_mask_ptr,
                ids_i32.to(torch.int32).contiguous(),
                int(batch_idx),
                bool(is_allowed),
            )
            return
        except Exception as exc:  # noqa: BLE001 - torch body below
            _common.native_failed(KERNEL_SET_FILTER, "set_token_filter_batch", exc)
    ids = token_ids_ptr.reshape(-1)[:count].to(torch.int64)
    element_idx = torch.div(ids, BITS_PER_WORD, rounding_mode="floor")
    bit_idx = ids % BITS_PER_WORD
    keep = element_idx < int(num_elements)
    element_idx = element_idx[keep]
    bit_idx = bit_idx[keep]
    row = vocab_mask_ptr[int(batch_idx), : int(num_elements)]
    if bool(is_allowed):
        row.bitwise_or_(
            _bit_matrix_to_words(
                num_elements, element_idx, bit_idx, False, row.device
            )
        )
    else:
        row.bitwise_and_(
            _bit_matrix_to_words(
                num_elements, element_idx, bit_idx, True, row.device
            )
        )


def _install_token_filter() -> bool:
    installed = False
    for kernel, symbol, body in (
        (KERNEL_RESET_MASK, "reset_vocab_mask_kernel", reset_vocab_mask_kernel),
        (KERNEL_SET_FILTER, "set_token_filter_batch_kernel",
         set_token_filter_batch_kernel),
    ):
        if not _common.enabled(kernel):
            logger.info(
                "sglang-kunlun glm53 shims: %s disabled by %s",
                kernel,
                _common.switch_name(kernel),
            )
            continue
        installed |= _common.patch_symbol_for(
            kernel,
            TOKEN_FILTER_PATHS,
            symbol,
            lambda _original, k=symbol, b=body: _common.kernel_launcher(k, b),
        )
    return installed


def concat_mla_absorb_q_general(q_nope, q_rope):
    """Torch replacement for the JIT ``concat_mla_absorb_q`` helper.

    ``sglang/kernels/ops/attention/utils.py::concat_mla_absorb_q_general`` takes
    the JIT/Triton path whenever ``_is_cuda`` is true and the widths are 512/64 —
    which is exactly this model, because Kunlun masquerades as CUDA.  The JIT
    build then dies in nvcc (``#include <concepts>`` is C++20 and unsupported),
    taking the whole prefill down.  The kernel itself is a plain concatenation
    along the last dim, and upstream already keeps that as its own ``else``
    branch — reuse it verbatim instead of re-deriving it.
    """
    _common.note(KERNEL_CONCAT_MLA)
    return torch.cat([q_nope, q_rope], dim=-1)


def _install_concat_mla() -> bool:
    return _common.patch_symbol_for(
        KERNEL_CONCAT_MLA,
        CONCAT_MLA_PATHS,
        "concat_mla_absorb_q_general",
        lambda _original: concat_mla_absorb_q_general,
    )


def install() -> bool:
    """Install the five small-kernel shims (idempotent, individually switchable)."""
    installed = False
    jobs = [
        (KERNEL_CLAMP, _install_clamp),
        (KERNEL_VOCAB, _install_vocab),
        (KERNEL_BITMASK, _install_bitmask),
        (KERNEL_RESET_MASK, _install_token_filter),
        (KERNEL_SET_FILTER, _install_token_filter),
        (KERNEL_CONCAT_MLA, _install_concat_mla),
    ]
    for kernel, installer in jobs:
        if not _common.enabled(kernel):
            logger.info(
                "sglang-kunlun glm53 shims: %s disabled by %s",
                kernel,
                _common.switch_name(kernel),
            )
            continue
        try:
            installed |= bool(installer())
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "sglang-kunlun glm53 shims: %s install failed: %s: %s",
                kernel,
                type(exc).__name__,
                exc,
            )
    return installed
