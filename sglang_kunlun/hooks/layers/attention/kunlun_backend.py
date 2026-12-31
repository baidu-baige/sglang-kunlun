# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun attention backend implementation adapted from the validated FlashAttention hook implementation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import os
import numpy as np
import torch
import triton
import triton.language as tl

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.server_args import get_global_server_args
from sglang.srt.speculative.spec_info import SpecInput
from sglang.srt.utils import get_compiler_backend

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

from sgl_kernel import merge_state_v2
from sgl_kernel.flash_attn import flash_attn_varlen_func as flash_attn_varlen_func_fa3
from sgl_kernel.flash_attn import flash_attn_with_kvcache as flash_attn_with_kvcache_fa3

flash_attn_varlen_func = flash_attn_varlen_func_fa3
flash_attn_with_kvcache = flash_attn_with_kvcache_fa3

from sglang.jit_kernel.flash_attention_v4 import (
    flash_attn_varlen_func as flash_attn_varlen_func_fa4,
)
from sglang.jit_kernel.flash_attention_v4 import (
    flash_attn_with_kvcache as flash_attn_with_kvcache_fa4,
)

import kunlun_ops

# ---- MLA 路径观测（SGLANG_KUNLUN_MLA_TRACE=1 打开；纯日志，不改行为）----
import logging as _mla_logging

_mla_trace_logger = _mla_logging.getLogger("sglang_kunlun.mla_trace")
_MLA_TRACE = os.environ.get("SGLANG_KUNLUN_MLA_TRACE", "0") == "1"
_MLA_TRACE_SEEN = set()


def _mla_trace(tag, layer=None, fb=None, **tensors):
    if not _MLA_TRACE:
        return
    try:
        lid = getattr(layer, "layer_id", None)
        key = (tag, lid)
        first = key not in _MLA_TRACE_SEEN
        _MLA_TRACE_SEEN.add(key)
        desc = {}
        for k, v in tensors.items():
            if hasattr(v, "shape"):
                desc[k] = (tuple(v.shape), str(getattr(v, "dtype", "")))
            else:
                desc[k] = v
        _mla_trace_logger.info(
            "[mla_trace] %s layer=%s mode=%s first=%s tp_head=%s %s",
            tag, lid,
            getattr(getattr(fb, "forward_mode", None), "name", None),
            first, getattr(layer, "tp_q_head_num", None), desc,
        )
    except Exception as exc:  # 观测本身绝不能影响主流程
        _mla_trace_logger.warning("[mla_trace] log failed: %s", exc)


@dataclass
class KunlunAttentionMetadata:
    """Metadata to be init once in the model forward pass,
    each layer's forward pass can reuse the metadata.

    For each init metadata function, we will try set up them in below order
    """

    # Sequence lengths for the forward batch
    cache_seqlens_int32: torch.Tensor = None
    # Maximum sequence length for query
    max_seq_len_q: int = 1
    # Maximum sequence length for key
    max_seq_len_k: int = 0
    # Cumulative sequence lengths for query
    cu_seqlens_q: torch.Tensor = None
    # Cumulative sequence lengths for key
    cu_seqlens_k: torch.Tensor = None
    # Window size (typically used by Gemma)
    window_size: tuple = (-1, -1)
    # Page table, the index of KV Cache Tables/Blocks
    page_table: torch.Tensor = None
    # Page table for Sliding Window Attention
    swa_page_table: torch.Tensor = None
    # Pre-translated full->SWA write loc (set per-forward for hybrid SWA pools)
    swa_out_cache_loc: torch.Tensor = None

    # Encoder metadata
    # Cumulative sequence lengths for encoder key
    encoder_cu_seqlens_k: torch.Tensor = None
    # Maximum sequence length for encoder key
    encoder_max_seq_len_k: int = 0
    # Sequence lengths for the forward batch
    encoder_lens_int32: torch.Tensor = None
    # Page table for the encoder
    encoder_page_table: torch.Tensor = None

    @dataclass
    class LocalAttentionMetadata:
        """LocalAttentionMetadata"""
        local_query_start_loc: torch.Tensor = None  # cu_seqlens_q for local attention
        local_seqused_k: torch.Tensor = None  # sequence lengths for local attention
        local_block_table: torch.Tensor = None  # block table for local attention
        local_max_query_len: int = 0  # max query length for local attention
        local_max_seq_len: int = 0  # max sequence length for local attention

    local_attn_metadata: Optional[LocalAttentionMetadata] = None

    # For sliding window attention topk>1 spec decoding
    swa_spec_metadata: Optional["KunlunAttentionMetadata"] = None

    @dataclass
    class KLXFlashAttentionExtraMetadata:
        """KLXFlashAttentionExtraMetadata"""
        cu_seqlens_q_cpu: torch.Tensor = None
        cu_seqlens_k_cpu: torch.Tensor = None
        host_valid_batch_tensor: torch.Tensor = None
        context_len_tensor: torch.Tensor = None
        host_context_len_tensor: torch.Tensor = None
        device_valid_batch_tensor: Optional[torch.Tensor] = None
        kv_lod_cpu: torch.Tensor = None
        kv_lod_xpu: torch.Tensor = None

    extra_attn_metadata: Optional[KLXFlashAttentionExtraMetadata] = None


# Copied from:
# https://github.com/houseroad/vllm/blob/4e45bfcaf928bdb9bd952b4ac922a3c205589ae8/vllm/v1/attention/backends/flash_attn.py
#
# Take in `query_start_loc_np` and `seq_lens_np` and break the sequences into
# local attention blocks, where each block is passed to the attention kernel
# as an independent local ("virtual") batch item.
#
# For example, if are performing a chunked prefill a batch of 3 sequences:
#   q_seqlens  = [4, 10, 5]
#   kv_seqlens = [6, 17, 9]
# Then normally for regular attention we would compute with an attention mask
#  for batch idx 0 (q_seqlens = 4, kv_seqlens = 6) like:
#   batch idx: 0 (q_seqlens = 4, kv_seqlens = 6)
#        k_toks >   0 1 2 3 4 5
#        q_toks v  _____________
#               0 | 1 1 1
#               1 | 1 1 1 1
#               2 | 1 1 1 1 1
#               3 | 1 1 1 1 1 1
#
# for local attention (with attn_chunk_size = 4) we would compute with an
#  attention mask like:
#   batch idx: 0  (q_seqlens = 4, kv_seqlens = 6, attn_chunk_size = 4)
#        k_toks >   0 1 2 3 4 5
#        q_toks v  _____________
#               0 | 1 1 1
#               1 | 1 1 1 1
#               2 |         1
#               3 |         1 1
#
# We can simulate this mask using standard flash-attention by breaking the
#  sequences into local ("virtual") batches, where each local batch item is a
#  local attention block, so in this case batch idx 0 would be broken up into:
#
#   local-batch idx: 0 (q_seqlens = 2, kv_seqlens = 4)  (batch 0)
#        k_toks >   0 1 2 3
#        q_toks v  _____________
#               0 | 1 1 1
#               1 | 1 1 1 1
#   local-batch idx: 1 (q_seqlens = 2, kv_seqlens = 2) (batch 0)
#        k_toks >   4 5
#        q_toks v  _____________
#               2 | 1
#               3 | 1 1
#
# e.g. if we have:
#   attn_chunk_size = 4
#   query_start_loc_np = [0, 4, 14, 19] (q_seqlens = [4, 10, 5])
# Then this function would return:
#                           __b0__  ______b1______  __b2__ < orig batch indices
#   q_seqlens_local    = [   2,  2,  1,  4,  4,  1,  4,  1]
#   cu_seqlens_q_local = [0, 4,  6, 10, 14, 18, 19, 23, 24]
#   seqlens_k_local    = [   4,  2,  4,  4,  4,  1,  4,  1]
#   block_table_local  : shape[local_virtual_batches, pages_per_local_batch]
def make_local_attention_virtual_batches(
    attn_chunk_size: int,
    query_start_loc_np: np.ndarray,
    seq_lens_np: np.ndarray,
    block_table: torch.Tensor,
    page_size: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
    """
    Take in `query_start_loc_np` and `seq_lens_np` and break the sequences into
    local attention blocks, where each block is passed to the attention kernel
    as an independent local ("virtual") batch item.

    Args:
        attn_chunk_size: Size of local attention chunks
        query_start_loc_np: Cumulative sum of query lengths (numpy array)
        seq_lens_np: Sequence lengths (numpy array)
        block_table: Block table for KV cache
        page_size: Size of each page in the KV cache

    Returns:
        seqlens_q_local: Query sequence lengths for local attention
        cu_seqlens_q_local: Cumulative sum of query sequence lengths for local attention
        seqlens_k_local: Key sequence lengths for local attention
        block_table_local: Block table for local attention
    """
    # Adjust attention_chunk_size based on the actual sequence length
    # to avoid index out of bounds errors
    max_seq_len = seq_lens_np.max()
    effective_chunk_size = min(attn_chunk_size, max_seq_len)
    # Make sure effective_chunk_size is divisible by page_size
    effective_chunk_size = (effective_chunk_size // page_size) * page_size
    if effective_chunk_size < page_size:
        effective_chunk_size = page_size
    attn_chunk_size = effective_chunk_size

    q_seqlens = query_start_loc_np[1:] - query_start_loc_np[:-1]
    actual_batch_size = seq_lens_np.shape[0]

    # Handle if we are starting in the middle of a local attention block,
    #  we assume q_seqlens > 0 (for all elements), for each batch idx we compute
    #  the number of tokens that are not in the first local attention block and
    #  then we can simply use a cdiv for the rest.
    # For example if we have:
    #   attn_chunk_size = 4
    #   q_seqlens = [4, 10, 5]
    #   k_seqlens = [6, 17, 9]
    # Then we would get:
    #   new_tokens_in_first_block = [2, 1, 4]
    #   local_blocks = [2, 4, 2]
    q_tokens_in_first_block = np.minimum(
        attn_chunk_size - ((seq_lens_np - q_seqlens) % attn_chunk_size), q_seqlens
    ).astype(np.int32)
    tokens_in_last_block = attn_chunk_size + (seq_lens_np % -attn_chunk_size)
    local_blocks = 1 + cdiv(q_seqlens - q_tokens_in_first_block, attn_chunk_size)

    # Once we know the number of local blocks we can compute the request spans
    #  for each batch idx, we can figure out the number of "virtual" requests we
    #  have to make,
    # For the above example we would get:
    #   seqlens_q_local = [2, 2, 1, 4, 4, 1, 4, 1]
    #
    # First Get batched arange. (E.g., [2, 4, 2] -> [0, 1, 0, 1, 2, 3, 0, 1])
    #   (TODO: max a utility to share this code with _prepare_inputs)
    # arange step 1. [2, 4, 2] -> [2, 6, 8]
    cu_num_blocks = np.cumsum(local_blocks)
    virtual_batches = cu_num_blocks[-1]
    # arange step 2. [2, 6, 8] -> [0, 0, 2, 2, 2, 2, 6, 6]
    block_offsets = np.repeat(cu_num_blocks - local_blocks, local_blocks)
    # arange step 3. [0, 1, 0, 1, 2, 3, 0, 1]
    arange = np.arange(virtual_batches, dtype=np.int32) - block_offsets
    # also compute reverse arange (i.e. [1, 0, 3, 2, 1, 0, 1, 0])
    rarange = np.repeat(local_blocks, local_blocks) - arange - 1
    # Then we can compute the seqlens_q_local, handling the fact that the
    #  first and last blocks could be partial
    seqlens_q_local = np.repeat(q_seqlens - q_tokens_in_first_block, local_blocks)
    # set the first block since this may be a partial block
    seqlens_q_local[arange == 0] = q_tokens_in_first_block
    # set the remaining blocks
    seqlens_q_local[arange > 0] = np.minimum(
        seqlens_q_local - attn_chunk_size * (arange - 1), attn_chunk_size
    )[arange > 0]

    # convert from q_seqlens to cu_seqlens_q
    cu_seqlens_q_local = np.pad(np.cumsum(seqlens_q_local), (1, 0)).astype(np.int32)

    # compute the seqlens_k_local,
    #  basically a full local attention block for all but the last block in each
    #  batch
    # For our example this will be:
    #   seqlens_k_local = [4, 2, 4, 4, 4, 1, 4, 1]
    seqlens_k_local = np.full(cu_num_blocks[-1], attn_chunk_size, dtype=np.int32)
    seqlens_k_local[cu_num_blocks - 1] = tokens_in_last_block

    k_seqstarts_absolute = np.repeat(seq_lens_np, local_blocks) - (
        rarange * attn_chunk_size + np.repeat(tokens_in_last_block, local_blocks)
    )
    # For the example the local attention blocks start at:
    #                           _b0_  _____b1_____  _b2_
    #   k_seqstarts_absolute = [0, 4, 4, 8, 12, 16, 4, 8]
    block_starts = k_seqstarts_absolute // page_size

    assert attn_chunk_size % page_size == 0, (
        f"attn_chunk_size {attn_chunk_size} is not "
        f"divisible by page_size {page_size}"
    )
    pages_per_local_batch = attn_chunk_size // page_size

    # Create a block_table for the local attention blocks
    # For out example if we have a block-table like (assuming page_size=2):
    #   block_table = [
    #     [ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9],  < batch 0
    #     [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],  < batch 1
    #     [20, 21, 22, 23, 24, 25, 26, 27, 28, 29],  < batch 2
    #   ]
    # Then for the local batches we would want a block-table like
    #   block_table_local = [
    #     [  0,  1 ], < local-batch 0, (batch 0, starting from k[0])
    #     [  2,  3 ], < local-batch 1, (batch 0, starting from k[4])
    #     [ 12, 13 ], < local-batch 2, (batch 1, starting from k[4])
    #     [ 14, 15 ], < local-batch 3, (batch 1, starting from k[8])
    #     [ 16, 17 ], < local-batch 4, (batch 1, starting from k[12])
    #     [ 18, 19 ], < local-batch 5, (batch 1, starting from k[16])
    #     [ 22, 23 ], < local-batch 6, (batch 2, starting from k[4])
    #     [ 24, 25 ], < local-batch 7, (batch 2, starting from k[8])
    #   ]
    block_indices = np.broadcast_to(
        np.arange(pages_per_local_batch, dtype=np.int32),
        (virtual_batches, pages_per_local_batch),
    ) + np.expand_dims(block_starts, axis=1)
    # Ensure block_indices doesn't exceed block_table dimensions
    # This is a critical safety check that prevents index out of bounds errors
    # when dealing with large sequences (>8192 tokens) or when the block_table
    # dimensions are smaller than what would be needed for the full attention chunk size.
    block_indices = block_indices.flatten().clip(max=block_table.shape[1] - 1)
    batch_indices = np.repeat(
        np.arange(actual_batch_size, dtype=np.int32),
        local_blocks * pages_per_local_batch,
    )

    # NOTE: https://github.com/pytorch/pytorch/pull/160256 causes performance
    # regression when using numpy arrays (batch and block indices) to index into
    # torch tensor (block_table). As a workaround, convert numpy arrays to torch
    # tensor first, which recovers perf.
    batch_indices_torch = torch.from_numpy(batch_indices)
    block_indices_torch = torch.from_numpy(block_indices)
    block_table_local = block_table[batch_indices_torch, block_indices_torch].view(
        virtual_batches, -1
    )

    return seqlens_q_local, cu_seqlens_q_local, seqlens_k_local, block_table_local


def cdiv(a: int, b: int) -> int:
    """Ceiling division."""
    return -(a // -b)


def _expand_kv_heads(x: torch.Tensor, query_heads: int) -> torch.Tensor:
    kv_heads = x.shape[1]
    if kv_heads == query_heads:
        return x
    if query_heads % kv_heads != 0:
        raise ValueError(
            f"query heads ({query_heads}) must be divisible by KV heads ({kv_heads})"
        )
    return x.repeat_interleave(query_heads // kv_heads, dim=1)


def _torch_paged_mla_attention(
    q_rope: torch.Tensor,
    q_nope: torch.Tensor,
    kv_cache_page: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    *,
    softmax_scale: float,
    causal: bool,
    v_head_dim: int,
    rope_head_dim: int,
    softcap: float = 0.0,
    return_softmax_lse: bool = False,
):
    """Torch correctness path for absorbed MLA over a paged latent cache.

    ``kv_cache_page`` is the *combined* latent cache reshaped to
    ``[num_pages, page_size, 1, v_head_dim + rope_head_dim]`` (nope latent
    followed by rope), i.e. the contiguous pool layout *before* splitting into
    separate nope/rope views. Selecting pages on this combined layout then
    splitting keeps ``index_select`` operating on a small number of pages
    instead of implicitly materializing the whole pool (which happens when
    ``index_select`` receives a non-contiguous nope-only slice).
    """
    supported_cache_dtypes = {torch.float16, torch.bfloat16, torch.float32}
    if kv_cache_page.dtype not in supported_cache_dtypes:
        raise NotImplementedError(
            "Torch paged MLA fallback supports only FP16/BF16/FP32 KV caches"
        )
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Torch paged MLA fallback cannot run during CUDA graph capture"
        )
    q_bounds = cu_seqlens_q.to(device="cpu", dtype=torch.int64).tolist()
    key_lengths = cache_seqlens.to(device="cpu", dtype=torch.int64).tolist()
    if len(q_bounds) != len(key_lengths) + 1:
        raise ValueError("Q cumulative lengths and cache lengths must describe one batch")

    page_size = kv_cache_page.shape[1]
    query_heads = q_rope.shape[1]
    # Blocked online-softmax: never materialize the full [heads, q, kv] score
    # matrix (quadratic in context); score each block of keys then rescale and
    # accumulate. Matches flash attention numerics up to softmax sum ordering.
    block_size = 256
    outputs = []
    lse_parts = []
    for batch_idx, (q_start, q_end, key_len) in enumerate(
        zip(q_bounds[:-1], q_bounds[1:], key_lengths)
    ):
        if key_len <= 0:
            raise ValueError("absorbed MLA attention requires a non-empty cache")
        num_pages = (key_len + page_size - 1) // page_size
        page_ids = page_table[batch_idx, :num_pages].to(
            device=kv_cache_page.device, dtype=torch.int64
        )
        # Select the pages for this sequence first (small, contiguous), then
        # split into rope / latent.  [key_len, 1, v+rope]
        kv_selected = kv_cache_page.index_select(0, page_ids).flatten(0, 1)[:key_len]
        rope_keys = kv_selected[..., v_head_dim:]
        latent_values = kv_selected[..., :v_head_dim]

        query_len = q_end - q_start
        rope_queries = q_rope[q_start:q_end].transpose(0, 1).float()  # [H, q, rope]
        latent_queries = q_nope[q_start:q_end].transpose(0, 1).float()  # [H, q, v]

        # Online softmax accumulators: [H, q] and [H, q, v].
        running_max = torch.full(
            (query_heads, query_len),
            float("-inf"),
            dtype=torch.float32,
            device=q_rope.device,
        )
        running_sum = torch.zeros(
            (query_heads, query_len),
            dtype=torch.float32,
            device=q_rope.device,
        )
        acc = torch.zeros(
            (query_heads, query_len, v_head_dim),
            dtype=torch.float32,
            device=q_rope.device,
        )
        causal_offset = key_len - query_len
        _mla_no_expand = os.environ.get("SGLANG_KUNLUN_MLA_NOEXPAND", "0") == "1"
        for col_start in range(0, key_len, block_size):
            col_end = min(col_start + block_size, key_len)
            if _mla_no_expand:
                # KV 由 head 共享：expand(stride-0) 代替 repeat_interleave 的物理复制；
                # fp32 转换只在小张量 [blk, 1, D] 上做（原实现对 [H, blk, 512] 物化 6.3MB/block）
                rope_keys_blk = (
                    rope_keys[col_start:col_end]
                    .float()
                    .expand(-1, query_heads, -1)
                    .transpose(0, 1)
                )
                latent_values_blk = (
                    latent_values[col_start:col_end]
                    .float()
                    .expand(-1, query_heads, -1)
                    .transpose(0, 1)
                )
            else:
                rope_keys_blk = _expand_kv_heads(
                    rope_keys[col_start:col_end], query_heads
                ).transpose(0, 1).float()
                latent_values_blk = _expand_kv_heads(
                    latent_values[col_start:col_end], query_heads
                ).transpose(0, 1).float()

            scores = (
                torch.matmul(rope_queries, rope_keys_blk.transpose(-1, -2))
                + torch.matmul(
                    latent_queries, latent_values_blk.transpose(-1, -2)
                )
            ) * softmax_scale
            if softcap and softcap > 0:
                scores = torch.tanh(scores / softcap) * softcap
            if causal:
                row_idx = torch.arange(query_len, device=q_rope.device)
                col_idx = torch.arange(col_start, col_end, device=q_rope.device)
                # token i attends key j iff j <= i + (key_len - query_len)
                block_mask = col_idx[None, :] > row_idx[:, None] + causal_offset
                scores = scores.masked_fill(block_mask[None, :, :], float("-inf"))

            block_max = torch.amax(scores, dim=-1)
            new_max = torch.maximum(running_max, block_max)
            scale = torch.exp(running_max - new_max)
            if _mla_no_expand:
                _p = torch.exp(scores - new_max.unsqueeze(-1))
                running_sum = running_sum * scale + torch.sum(_p, dim=-1)
                acc = acc * scale.unsqueeze(-1) + torch.matmul(
                    _p, latent_values_blk
                )
            else:
                running_sum = running_sum * scale + torch.sum(
                    torch.exp(scores - new_max.unsqueeze(-1)), dim=-1
                )
                acc = acc * scale.unsqueeze(-1) + torch.matmul(
                    torch.exp(scores - new_max.unsqueeze(-1)), latent_values_blk
                )
            running_max = new_max

        output = (acc / running_sum.unsqueeze(-1)).transpose(0, 1).to(q_nope.dtype)
        outputs.append(output)
        if return_softmax_lse:
            lse_parts.append(running_max + torch.log(running_sum))

    output = torch.cat(outputs, dim=0)
    if not return_softmax_lse:
        return output
    return output, torch.cat(lse_parts, dim=-1)




_MLA_DUMPED = False


def _mla_dump_once(q_rope, q_nope, kv_cache_page, page_table, cache_seqlens, cu_seqlens_q,
                   *, causal, softmax_scale, v_head_dim):
    """首次 MLA 调用时把真实输入落到 /workspace（env 门控），供离线对参数口径。"""
    global _MLA_DUMPED
    if os.environ.get("SGLANG_KUNLUN_MLA_DUMP", "0") != "1" or _MLA_DUMPED:
        return
    _MLA_DUMPED = True
    path = os.environ.get("SGLANG_KUNLUN_MLA_DUMP_PATH", "/workspace/mla_dump.pt")
    try:
        ps = int(kv_cache_page.shape[1])
        kvc = cache_seqlens.to(device="cpu", dtype=torch.int64)
        mb = int(-(-int(kvc.max().item()) // ps))
        pt = page_table[:, :mb].to(device="cpu", dtype=torch.int64).reshape(-1)
        uniq, inv = torch.unique(pt, return_inverse=True)
        sub = kv_cache_page.index_select(0, uniq.to(kv_cache_page.device))
        torch.save({
            "q_rope": q_rope.detach().to("cpu").clone(),
            "q_nope": q_nope.detach().to("cpu").clone(),
            "kv_sub": sub.detach().to("cpu").clone(),
            "block_table": inv.reshape(page_table.shape[0], mb).to(torch.int32),
            "cache_seqlens": kvc.to(torch.int32),
            "cu_seqlens_q": cu_seqlens_q.to(device="cpu", dtype=torch.int32),
            "page_size": ps,
            "causal": bool(causal),
            "softmax_scale": float(softmax_scale),
            "v_head_dim": int(v_head_dim),
        }, path)
        _mla_trace_logger.info(
            "[mla_dump] saved %s q=%s pages=%d cache_seqlens=%s",
            path, tuple(q_nope.shape), int(uniq.numel()), kvc.tolist())
    except Exception as exc:  # noqa: BLE001
        _mla_trace_logger.warning("[mla_dump] failed: %s", exc)


def _mla_prefill_attention(
    q_rope,
    q_nope,
    kv_cache_page,
    page_table,
    cache_seqlens,
    cu_seqlens_q,
    *,
    softmax_scale,
    causal,
    v_head_dim,
    rope_head_dim,
    softcap=0.0,
    return_softmax_lse=False,
    kv_head_num=1,
):
    """MLA prefill 的算子接线入口（env: SGLANG_KUNLUN_MLA_FLASH_PREFILL）。

    0=原 torch fallback；1=kunlun_ops.flash_mla_with_kvcache；2=两边都跑并 log 差值（返回 fallback）。
    任何异常都会回落 fallback，保证服务不被打挂。
    """
    _mla_dump_once(
        q_rope, q_nope, kv_cache_page, page_table, cache_seqlens, cu_seqlens_q,
        causal=causal, softmax_scale=softmax_scale, v_head_dim=v_head_dim,
    )
    mode = os.environ.get("SGLANG_KUNLUN_MLA_FLASH_PREFILL", "0")
    fallback = lambda: _torch_paged_mla_attention(
        q_rope,
        q_nope,
        kv_cache_page,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        softmax_scale=softmax_scale,
        causal=causal,
        v_head_dim=v_head_dim,
        rope_head_dim=rope_head_dim,
        softcap=softcap,
        return_softmax_lse=return_softmax_lse,
    )
    if mode not in ("1", "2"):
        return fallback()
    try:
        import kunlun_ops as _kl_ops

        # MLA_PREFILL_OP_WIRED
        # 布局依据 wrapper/kernel/attention/prefill_attention.cpp:93-97：page attn 时
        #   kv_head_num = k.size(-3)，block_size = k.size(-2)  ⇒ k/v 必须是
        #   [block_num, kv_head(=1), page_size, head_dim] 且**内存连续**（wrapper 只吃
        #   data_ptr + shape，create_xops_tensor 不带 stride）。
        # MLA latent pool 是 [tokens, 1, 576] 连续内存，`view(-1, 1, page, 576)` 与
        # `reshape(-1, page, 1, 576)` 是同一块内存的两种解释（零拷贝）。
        # 严禁 permute+contiguous：整池 32973 block × 128 × 576 × 2B = 4.9 GB/层/次。
        # V = latent（每行前 512 列）。单独切 [..., :512] 是非连续视图，op 只认 data_ptr
        # ⇒ 直接把 576 宽的 k 当 v 传（零拷贝、多算 64 列无用输出），最后取前 512 列。
        # 口径：causal=True + is_prefix_cache=True(paged) + context_kvlen_lod=累积 +
        # alpha=softmax_scale（离线对拍 scripts/mla_prefill_attn_bisect.py，max_abs=0.0186）。
        # 该 op 没有 softcap / softmax_lse 口径 ⇒ 这两种情况强制回落。
        if softcap and softcap > 0:
            _mla_trace_logger.warning("[mla_op] softcap=%s >0, 该 op 不支持 ⇒ 回落 fallback", softcap)
            return fallback()
        if return_softmax_lse:
            _mla_trace_logger.warning("[mla_op] return_softmax_lse=True，该 op 不支持 ⇒ 回落 fallback")
            return fallback()
        page_size = kv_cache_page.shape[1]
        head_dim_full = kv_cache_page.shape[-1]
        q_view = torch.cat([q_nope, q_rope], dim=-1).contiguous()          # [T, H, 576]
        kv_paged = kv_cache_page.view(-1, 1, page_size, head_dim_full)      # [blocks,1,page,576]
        out_full = torch.empty(
            q_view.shape[0], q_view.shape[1], head_dim_full,
            dtype=q_view.dtype, device=q_view.device,
        )
        # 注意：torch.cumsum 对 int32 会**提升到 int64**（accumulate dtype），wrapper 里
        # create_vp<int32_t> 会直接 CHECK 失败（ValueError: left operand=long int）
        # ⇒ 末尾必须显式 .to(torch.int32)。
        kv_lod = torch.nn.functional.pad(
            torch.cumsum(cache_seqlens.to(torch.int32), dim=0), (1, 0)
        ).to(torch.int32)
        q_lod = cu_seqlens_q.to(torch.int32)
        _kl_ops.prefill_attention(
            q=q_view,
            k=kv_paged,
            v=kv_paged,
            out=out_full,
            is_causal=causal,
            is_prefix_cache=True,
            alpha=softmax_scale,
            use_xfa_boost=False,
            context_qlen_lod_cpu=q_lod.to("cpu"),
            context_qlen_lod_xpu=q_lod,
            context_kvlen_lod_cpu=kv_lod.to("cpu"),
            context_kvlen_lod_xpu=kv_lod,
            block_table=page_table,
        )
        out = out_full[..., :v_head_dim].contiguous()
        if mode == "2":
            ref = fallback()
            ref_o = ref[0] if isinstance(ref, tuple) else ref
            try:
                d = (out.float() - ref_o.float()).abs()
                rel = d.max().item() / max(ref_o.float().abs().max().item(), 1e-6)
                _mla_trace_logger.info(
                    "[mla_op_check] prefill_attention vs fallback: max_abs=%.6g rel=%.3g "
                    "out=%s ref=%s q=%s cache_seqlens=%s bt=%s",
                    d.max().item(), rel, tuple(out.shape), tuple(ref_o.shape),
                    tuple(q_nope.shape), cache_seqlens.tolist(), tuple(page_table.shape),
                )
            except Exception as exc:
                _mla_trace_logger.warning("[mla_op_check] diff failed: %s", exc)
            return ref
        return out
    except Exception as exc:
        _mla_trace_logger.warning(
            "[mla_flash_prefill] op failed (%s: %s), falling back to torch path",
            type(exc).__name__, exc,
        )
        return fallback()


# TODO(hebiao064): remove this once we have a better way to handle the merge_state_v2 torch.compile issue
@torch._dynamo.disable()
def merge_state_v2_wrapper(o, s_a, o_exp, s_b):
    """merge_state_v2_wrapper"""
    return merge_state_v2(o, s_a, o_exp, s_b)


class KunlunAttentionBackend(AttentionBackend):
    """FlashAttention backend implementation.

    Note about the init:
    - If no spec decoding
        - FlashAttentionBackend will be init once when the server starts.
    - If spec decoding
        - FlashAttentionBackend will be init once for the target worker
        - FlashAttentionMultiStepBackend will be once for the draft worker
            - It will spawn num_steps FlashAttentionBackend for the draft worker

    Note about CUDA Graph:
    - We only support CUDA Graph for Decode (Normal Decode and Draft Decode) and Target Verify.
    - We don't support CUDA Graph for Extend and Draft Extend.
    - When server init, init_cuda_graph_state will be called first and then init_cuda_graph_capture will be called.
    - For each forward batch, init_replay_cuda_graph will be called first and then replay the graph.
    """

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        speculative_step_id=0,
        topk=0,
        speculative_num_steps=0,
        fa_impl_ver=3,
    ):
        super().__init__()

        assert not (
            model_runner.sliding_window_size is not None
            and model_runner.model_config.is_encoder_decoder
        ), "Sliding window and cross attention are not supported together"

        self.is_encoder_decoder = model_runner.model_config.is_encoder_decoder
        self.forward_metadata: KunlunAttentionMetadata = None
        # extra metadata for handling speculative decoding topk > 1, extended draft decode and verify
        self.forward_metadata_spec_decode_expand: KunlunAttentionMetadata = None
        self.max_context_len = model_runner.model_config.context_len
        self.device = model_runner.device
        self.decode_cuda_graph_metadata = {}
        self.target_verify_metadata = {}
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.kv_cache_dtype = model_runner.kv_cache_dtype
        self.kv_cache_dtype_str = model_runner.server_args.kv_cache_dtype
        self.page_size = model_runner.page_size
        self.use_mla = model_runner.model_config.attention_arch == AttentionArch.MLA
        self.skip_prefill = skip_prefill

        self.use_sliding_window_kv_pool = (
            isinstance(model_runner.token_to_kv_pool, SWAKVPool)
            and model_runner.token_to_kv_pool.swa_layer_nums > 0
        )

        self.topk = model_runner.server_args.speculative_eagle_topk or 0
        self.speculative_num_steps = speculative_num_steps
        self.speculative_num_draft_tokens = (
            model_runner.server_args.speculative_num_draft_tokens
        )
        self.speculative_step_id = speculative_step_id

        self.fa_impl_ver = fa_impl_ver

        # Local attention settings
        self.has_local_attention = model_runner.model_config.is_local_attention_model
        if self.has_local_attention:
            assert (
                model_runner.attention_chunk_size is not None
            ), "Attention chunk size is required for local attention"
            self.attention_chunk_size = model_runner.attention_chunk_size

        # For each layer, the sliding_window_size can be different. This is only used for preparing SWA metadata.
        # We use `layer.sliding_window_size` to decide whether to use SWA for each layer.
        self.sliding_window_size = model_runner.sliding_window_size
        self.has_swa = (
            self.sliding_window_size is not None and self.sliding_window_size > -1
        )

        # If num_splits == 0, we use a heuristic to automatically determine the number of splits.
        # We set nums splits to 1 if deterministic inference is enabled.
        # See https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ for more details.
        # Furthermore, FA4 does not support num_splits=0 with CUDA Graph
        # so we set num_splits to 1 if CUDA Graph is enabled.
        self.num_splits = (
            1
            if model_runner.server_args.enable_deterministic_inference
            or (
                self.fa_impl_ver == 4
                and not model_runner.server_args.disable_cuda_graph
            )
            else 0
        )

    def _init_forward_metadata_klx(
        self,
        forward_batch: ForwardBatch,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_metadata: FlashAttentionMetadata,
        spec_info: Optional["SpecInfo"],
        mode: str = "normal_extend",  # "normal_extend" / "decode" / "draft_extend" / "target_verify"
    ):
        bs = forward_batch.batch_size

        if mode == "draft_extend":
            adjusted_seq_lens_cpu = forward_batch.seq_lens_cpu
            adjusted_seq_lens = forward_batch.seq_lens
        elif mode == "target_verify":
            num_draft_tokens = self.speculative_num_draft_tokens
            adjusted_seq_lens_cpu = forward_batch.seq_lens_cpu + num_draft_tokens
            adjusted_seq_lens = forward_batch.seq_lens + num_draft_tokens
        elif mode == "decode" or mode == "normal_extend":
            adjusted_seq_lens_cpu = forward_batch.seq_lens_cpu
            adjusted_seq_lens = forward_batch.seq_lens
        else:
            raise ValueError(f"Unknown mode: {mode}")

        host_valid_batch_tensor = torch.arange(bs, device="cpu", dtype=torch.int32)
        if mode == "draft_extend" or mode == "target_verify":
            device_valid_batch_tensor = host_valid_batch_tensor.to(
                forward_batch.seq_lens.device
            )
        else:
            device_valid_batch_tensor = host_valid_batch_tensor.cuda()
        host_context_len_tensor = adjusted_seq_lens_cpu.int()
        context_len_tensor = adjusted_seq_lens.int().contiguous()
        if spec_info and (
            mode == "target_verify"
            or (
                mode == "draft_extend"
                and not forward_batch.forward_mode.is_draft_extend_v2()
            )
        ):
            _, _, self.qo_indptr, self.custom_mask = (
                spec_info.generate_attn_arg_prefill(
                    req_pool_indices,
                    forward_batch.seq_lens,
                    forward_batch.seq_lens.sum().item(),
                    self.req_to_token_pool.req_to_token,
                )
            )
        forward_metadata.extra_attn_metadata.host_valid_batch_tensor = (
            host_valid_batch_tensor
        )
        forward_metadata.extra_attn_metadata.device_valid_batch_tensor = (
            device_valid_batch_tensor
        )
        forward_metadata.extra_attn_metadata.host_context_len_tensor = (
            host_context_len_tensor
        )
        forward_metadata.extra_attn_metadata.context_len_tensor = context_len_tensor
        cache_seqlens_int32_cpu = forward_metadata.cache_seqlens_int32.to('cpu')
        forward_metadata.extra_attn_metadata.kv_lod_cpu = torch.zeros(bs + 1, dtype=torch.int32, device="cpu")
        forward_metadata.extra_attn_metadata.kv_lod_cpu[1:] = cache_seqlens_int32_cpu.to(torch.int32).cumsum(dim=0)
        forward_metadata.extra_attn_metadata.kv_lod_xpu = \
            forward_metadata.extra_attn_metadata.kv_lod_cpu.to(forward_metadata.cache_seqlens_int32.device)

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Initialize forward metadata hence all layers in the forward pass can reuse it."""
        metadata = KunlunAttentionMetadata()
        seqlens_in_batch = forward_batch.seq_lens
        batch_size = forward_batch.batch_size
        device = seqlens_in_batch.device
        metadata.extra_attn_metadata = (
            KunlunAttentionMetadata.KLXFlashAttentionExtraMetadata()
        )

        if forward_batch.forward_mode.is_decode_or_idle():
            # Draft Decode
            if forward_batch.spec_info is not None:
                if self.topk <= 1:
                    metadata.cache_seqlens_int32 = (
                        seqlens_in_batch + (self.speculative_step_id + 1)
                    ).to(torch.int32)
                    metadata.max_seq_len_k = forward_batch.seq_lens_cpu.max().item() + (
                        self.speculative_step_id + 1
                    )
                    metadata.cu_seqlens_q = torch.arange(
                        0, batch_size + 1, dtype=torch.int32, device=device
                    )
                    metadata.cu_seqlens_k = torch.nn.functional.pad(
                        torch.cumsum(
                            metadata.cache_seqlens_int32, dim=0, dtype=torch.int32
                        ),
                        (1, 0),
                    )
                    metadata.page_table = self.req_to_token_pool.req_to_token[
                        forward_batch.req_pool_indices, : metadata.max_seq_len_k
                    ]
                else:
                    metadata.cache_seqlens_int32 = (seqlens_in_batch).to(torch.int32)
                    metadata.max_seq_len_q = self.topk
                    metadata.max_seq_len_k = forward_batch.seq_lens_cpu.max().item()
                    metadata.cu_seqlens_q = torch.arange(
                        0,
                        batch_size * self.topk + 1,
                        step=self.topk,
                        dtype=torch.int32,
                        device=device,
                    )
                    metadata.cu_seqlens_k = torch.nn.functional.pad(
                        torch.cumsum(
                            metadata.cache_seqlens_int32, dim=0, dtype=torch.int32
                        ),
                        (1, 0),
                    )
                    metadata.page_table = self.req_to_token_pool.req_to_token[
                        forward_batch.req_pool_indices, : metadata.max_seq_len_k
                    ]
                    metadata_expand = KunlunAttentionMetadata()
                    decode_length = self.speculative_step_id + 1
                    metadata_expand.cache_seqlens_int32 = torch.full(
                        (seqlens_in_batch.numel() * self.topk,),
                        decode_length,
                        device=device,
                        dtype=torch.int32,
                    )
                    metadata_expand.max_seq_len_q = 1
                    metadata_expand.cu_seqlens_q = torch.arange(
                        0,
                        metadata_expand.cache_seqlens_int32.numel() + 1,
                        dtype=torch.int32,
                        device=device,
                    )
                    metadata_expand.cu_seqlens_k = torch.arange(
                        0,
                        metadata_expand.cache_seqlens_int32.numel() * decode_length + 1,
                        step=decode_length,
                        dtype=torch.int32,
                        device=device,
                    )
                    # shape: [bs, num_steps, topk] -> [bs x topk, num_steps]
                    cache_loc = forward_batch.out_cache_loc.view(
                        -1, self.speculative_num_steps
                    )
                    metadata_expand.page_table = (
                        cache_loc[:, :decode_length].contiguous().to(torch.int32)
                    )
                    self.forward_metadata_spec_decode_expand = metadata_expand
            else:
                # Normal Decode
                metadata.cache_seqlens_int32 = seqlens_in_batch.to(torch.int32)
                metadata.max_seq_len_k = forward_batch.seq_lens_cpu.max().item()
                metadata.cu_seqlens_q = torch.arange(
                    0, batch_size + 1, dtype=torch.int32, device=device
                )
                metadata.cu_seqlens_k = torch.nn.functional.pad(
                    torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0)
                )
                metadata.page_table = self.req_to_token_pool.req_to_token[
                    forward_batch.req_pool_indices, : metadata.max_seq_len_k
                ]
            self._init_forward_metadata_klx(
                forward_batch=forward_batch,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                forward_metadata=metadata,
                spec_info=None,  # no spec_info
                mode="decode",  # decode
            )
            # TODO: we need to test this part for llama 4 eagle case
            self._maybe_init_local_attn_metadata(forward_batch, metadata, device)
            # metadata.extra_attn_metadata.cu_seqlens_q_cpu = metadata.cu_seqlens_q
        elif forward_batch.forward_mode.is_target_verify():
            if self.topk <= 1:
                metadata.cache_seqlens_int32 = (
                    forward_batch.seq_lens + self.speculative_num_draft_tokens
                ).to(torch.int32)
                metadata.max_seq_len_q = self.speculative_num_draft_tokens
                metadata.max_seq_len_k = (
                    forward_batch.seq_lens_cpu.max().item()
                    + self.speculative_num_draft_tokens
                )
                metadata.cu_seqlens_q = torch.arange(
                    0,
                    batch_size * self.speculative_num_draft_tokens + 1,
                    self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=device,
                )
                metadata.cu_seqlens_k = torch.nn.functional.pad(
                    torch.cumsum(
                        metadata.cache_seqlens_int32, dim=0, dtype=torch.int32
                    ),
                    (1, 0),
                )
                metadata.extra_attn_metadata.cu_seqlens_q_cpu = torch.arange(
                    0,
                    batch_size * self.speculative_num_draft_tokens + 1,
                    self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                )
                metadata.page_table = self.req_to_token_pool.req_to_token[
                    forward_batch.req_pool_indices, : metadata.max_seq_len_k
                ]

                self._maybe_init_local_attn_metadata(forward_batch, metadata, device)

                self._init_forward_metadata_klx(
                    forward_batch=forward_batch,
                    req_pool_indices=forward_batch.req_pool_indices,
                    seq_lens=forward_batch.seq_lens,
                    forward_metadata=metadata,
                    spec_info=forward_batch.spec_info,
                    mode="target_verify",
                )
            else:
                metadata.cache_seqlens_int32 = forward_batch.seq_lens.to(torch.int32)
                metadata.max_seq_len_q = self.speculative_num_draft_tokens
                metadata.max_seq_len_k = forward_batch.seq_lens_cpu.max().item()
                metadata.cu_seqlens_q = torch.arange(
                    0,
                    batch_size * self.speculative_num_draft_tokens + 1,
                    step=self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=device,
                )
                metadata.cu_seqlens_k = torch.nn.functional.pad(
                    torch.cumsum(
                        metadata.cache_seqlens_int32, dim=0, dtype=torch.int32
                    ),
                    (1, 0),
                )
                metadata.page_table = self.req_to_token_pool.req_to_token[
                    forward_batch.req_pool_indices, : metadata.max_seq_len_k
                ]

                metadata_expand = KunlunAttentionMetadata()
                metadata_expand.extra_attn_metadata = (
                    KunlunAttentionMetadata.KLXFlashAttentionExtraMetadata()
                )

                metadata_expand.max_seq_len_q = 1
                metadata_expand.cu_seqlens_q = torch.arange(
                    0,
                    forward_batch.seq_lens.numel() * self.speculative_num_draft_tokens
                    + 1,
                    dtype=torch.int32,
                    device=device,
                )

                # create expand page table
                offsets = torch.arange(
                    self.speculative_num_draft_tokens, device=device
                ).unsqueeze(
                    0
                )  # shape: (1, self.speculative_num_draft_tokens)
                cols = offsets.expand(
                    forward_batch.seq_lens.numel(), -1
                ) + forward_batch.seq_lens.unsqueeze(1)
                cum_len = torch.nn.functional.pad(
                    torch.cumsum(
                        (
                            forward_batch.seq_lens + self.speculative_num_draft_tokens
                        ).repeat_interleave(self.speculative_num_draft_tokens),
                        dim=0,
                    ),
                    (1, 0),
                )[:-1]
                mask_extraction_indices = (
                    cols.repeat_interleave(self.speculative_num_draft_tokens, dim=0)
                    + cum_len[:, None]
                ).view(1, -1)
                mask = forward_batch.spec_info.custom_mask[
                    mask_extraction_indices
                ].view(
                    -1, self.speculative_num_draft_tokens
                )  # (bsz * draft_num, draft_num)

                # shift table indices to avoid padding
                # non_masked_page_table [[8, 9, 10],   mask (display with int format) [[1, 0, 0],
                #                        [8, 9, 10],                                   [1, 1, 0],
                #                        [8, 9, 10]]                                   [1, 0, 1]]
                # if masked with padding [[8, 0, 0],   our mask without padding       [[8, 9, 10],
                #                        [8, 9, 0],                                    [8, 9, 10],
                #                        [8, 0, 10]]                                   [8, 10, 9]]
                # note here cache_seqlens_int32 is [1, 2, 2] so extra page indices will be ignored in each row
                col_indices = offsets.expand(
                    mask.shape[0], self.speculative_num_draft_tokens
                )
                # Build keys: if an entry is valid (mask==True), keep its original index;
                # if not, add self.speculative_num_draft_tokens so that it sorts after all valid entries.
                keys = torch.where(
                    mask, col_indices, col_indices + self.speculative_num_draft_tokens
                )
                _, sort_order = torch.sort(keys, dim=1)
                non_masked_page_table = (
                    self.req_to_token_pool.req_to_token[
                        forward_batch.req_pool_indices, :
                    ]
                    .gather(1, cols)
                    .repeat_interleave(self.speculative_num_draft_tokens, dim=0)
                )  # (bsz, draft_num)
                metadata_expand.page_table = non_masked_page_table.gather(1, sort_order)
                metadata_expand.cache_seqlens_int32 = mask.sum(dim=1).to(torch.int32)
                metadata_expand.cu_seqlens_k = torch.nn.functional.pad(
                    torch.cumsum(
                        metadata_expand.cache_seqlens_int32, dim=0, dtype=torch.int32
                    ),
                    (1, 0),
                )
                self.forward_metadata_spec_decode_expand = metadata_expand

                self._init_forward_metadata_klx(
                    forward_batch=forward_batch,
                    req_pool_indices=forward_batch.req_pool_indices,
                    seq_lens=forward_batch.seq_lens,
                    forward_metadata=metadata,
                    spec_info=forward_batch.spec_info,
                    mode="target_verify",
                )

                if self.has_swa:
                    self._init_sliding_window_attn_spec_metadata(
                        metadata, metadata_expand
                    )

        elif forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed(
            include_draft_extend_v2=True
        ):
            metadata.cache_seqlens_int32 = seqlens_in_batch.to(torch.int32)
            metadata.max_seq_len_k = forward_batch.seq_lens_cpu.max().item()
            metadata.cu_seqlens_k = torch.nn.functional.pad(
                torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0)
            )
            metadata.page_table = self.req_to_token_pool.req_to_token[
                forward_batch.req_pool_indices, : metadata.max_seq_len_k
            ]

            if any(
                forward_batch.extend_prefix_lens_cpu
            ) or forward_batch.forward_mode.is_draft_extend_v2():
                extend_seq_lens = forward_batch.extend_seq_lens
                extend_seq_lens_cpu = torch.tensor(
                                            forward_batch.extend_seq_lens_cpu,
                                            dtype=torch.int32,
                                        )
                metadata.max_seq_len_q = max(forward_batch.extend_seq_lens_cpu)
                metadata.cu_seqlens_q = torch.nn.functional.pad(
                    torch.cumsum(extend_seq_lens, dim=0, dtype=torch.int32), (1, 0)
                )
                metadata.extra_attn_metadata.cu_seqlens_q_cpu = torch.nn.functional.pad(
                    torch.cumsum(extend_seq_lens_cpu, dim=0, dtype=torch.int32), (1, 0)
                )
            else:
                metadata.max_seq_len_q = metadata.max_seq_len_k
                metadata.cu_seqlens_q = metadata.cu_seqlens_k

            # Setup local attention if enabled
            if forward_batch.forward_mode == ForwardMode.EXTEND:
                self.cum_q_lod_cpu = torch.zeros(
                    (batch_size + 1,), dtype=torch.int32, device="cpu"
                )
                self.cum_q_lod_cpu[1:] = torch.cumsum(
                    torch.tensor(forward_batch.extend_seq_lens_cpu), dim=0
                )
                self.cum_kv_lod_cpu = torch.zeros(
                    (batch_size + 1,), dtype=torch.int32, device="cpu"
                )
                self.cum_kv_lod_cpu[1:] = torch.cumsum(
                    torch.tensor(forward_batch.seq_lens_cpu), dim=0
                )
                metadata.extra_attn_metadata.cu_seqlens_q_cpu = self.cum_q_lod_cpu
                metadata.extra_attn_metadata.cu_seqlens_k_cpu = self.cum_kv_lod_cpu

                if metadata.cu_seqlens_k is not None:
                    metadata.extra_attn_metadata.kv_lod_cpu = metadata.cu_seqlens_k.cpu()
                    metadata.extra_attn_metadata.kv_lod_xpu = metadata.cu_seqlens_k
                else:
                    metadata.extra_attn_metadata.kv_lod_cpu = self.cum_kv_lod_cpu.clone()
                    metadata.extra_attn_metadata.kv_lod_xpu = self.cum_kv_lod_cpu.to(device)

                self._maybe_init_local_attn_metadata(forward_batch, metadata, device)
            if forward_batch.forward_mode.is_draft_extend_v2():
                self._init_forward_metadata_klx(
                    forward_batch=forward_batch,
                    req_pool_indices=forward_batch.req_pool_indices,
                    seq_lens=forward_batch.seq_lens,
                    forward_metadata=metadata,
                    spec_info=forward_batch.spec_info,
                    mode="draft_extend",
                )
                metadata.extra_attn_metadata.cu_seqlens_q_cpu = metadata.cu_seqlens_q.cpu()

        # Encoder metadata for cross attention
        if forward_batch.encoder_lens is not None:
            assert (
                forward_batch.encoder_lens.numel() == 1
            ), "Only encoder size 1 is supported for now"

            metadata.encoder_lens_int32 = forward_batch.encoder_lens.to(torch.int32)
            metadata.encoder_cu_seqlens_k = torch.nn.functional.pad(
                torch.cumsum(metadata.encoder_lens_int32, dim=0, dtype=torch.int32),
                (1, 0),
            )
            metadata.encoder_max_seq_len_k = metadata.encoder_lens_int32.max().item()
            metadata.encoder_page_table = self.req_to_token_pool.req_to_token[
                forward_batch.req_pool_indices, : metadata.encoder_max_seq_len_k
            ]

            # Currently only support forward_batch.encoder_lens.numel() == 1
            metadata.page_table = self.req_to_token_pool.req_to_token[
                forward_batch.req_pool_indices,
                metadata.encoder_max_seq_len_k : (
                    metadata.encoder_max_seq_len_k + metadata.max_seq_len_k
                ),
            ]

        if self.use_sliding_window_kv_pool:
            metadata.swa_page_table = (
                self.token_to_kv_pool.translate_loc_from_full_to_swa(
                    metadata.page_table
                )
            )
            # Pre-translate the write loc (full->SWA) once per forward so
            # set_kv_buffer can route SWA-layer writes without re-translating
            # (0.5.14 SWAKVPool.set_kv_buffer requires a pre-translated swa_loc).
            if forward_batch.out_cache_loc is not None:
                metadata.swa_out_cache_loc = (
                    self.token_to_kv_pool.translate_loc_from_full_to_swa(
                        forward_batch.out_cache_loc
                    )
                )
        if self.page_size > 1:
            self.strided_indices = torch.arange(
                0, metadata.page_table.shape[1], self.page_size, device=self.device
            )
            if self.use_sliding_window_kv_pool:
                metadata.swa_page_table = (
                    metadata.swa_page_table[:, self.strided_indices] // self.page_size
                )
            metadata.page_table = (
                metadata.page_table[:, self.strided_indices] // self.page_size
            )

            if (
                self.topk > 1
                and forward_batch.forward_mode.is_decode_or_idle()
                and forward_batch.spec_info is not None
            ):
                # Modifies cache_seqlens_int32 and page_table(B, speculative_num_steps).
                last_page_lens = forward_batch.seq_lens % self.page_size
                # First attention handles prefix - last_page_len part.
                metadata.cache_seqlens_int32 -= last_page_lens  # Both (B, )

                # Second attention handles last_page_len + decode part.
                expanded_last_page_lens = last_page_lens.repeat_interleave(self.topk)
                self.forward_metadata_spec_decode_expand.cache_seqlens_int32 += (
                    expanded_last_page_lens
                )
                # NOTE: the max decode length is speculative_num_steps - 1 (one token always generated by draft extend)
                # and we leave one extra for last_page_len, which -> speculative_num_steps for the page table
                expand_page_table = torch.zeros(
                    forward_batch.batch_size * self.topk,
                    self.speculative_num_steps,
                    dtype=torch.int32,
                    device=self.device,
                )
                # shape: [bs, num_steps, topk] -> [bs x topk, num_steps]
                cache_loc = forward_batch.out_cache_loc.view(
                    -1, self.speculative_num_steps
                )
                draft_decode_set_expand_metadata(
                    cache_seqlens_int32=self.forward_metadata_spec_decode_expand.cache_seqlens_int32,
                    page_table=expand_page_table,
                    last_page_lens=last_page_lens,
                    decode_length=decode_length,
                    cache_loc=cache_loc,
                    topk=self.topk,
                    page_size=self.page_size,
                )
                self.forward_metadata_spec_decode_expand.page_table = expand_page_table

        self.forward_metadata = metadata

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        # For multi-head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
    ):
        """forward_extend"""
        if k is not None:
            assert v is not None
            if save_kv_cache:
                cache_loc = (
                    forward_batch.out_cache_loc
                    if not layer.is_cross_attention
                    else forward_batch.encoder_out_cache_loc
                )
                if not self.use_mla:
                    self.token_to_kv_pool.set_kv_buffer(
                        layer,
                        KVWriteLoc(
                            cache_loc,
                            getattr(
                                self.forward_metadata, "swa_out_cache_loc", None
                            ),
                        ),
                        k,
                        v,
                        layer.k_scale,
                        layer.v_scale,
                    )
                elif k_rope is not None:
                    self.token_to_kv_pool.set_mla_kv_buffer(
                        layer,
                        cache_loc,
                        k,
                        k_rope,
                    )
                else:
                    # Upstream MLA convention (e.g. flashinfer_mla_backend):
                    # k_rope None means k already carries the combined
                    # latent+rope [B, 1, kv_lora+rope] payload (the
                    # attn_mqa MQA-style call); MLATokenToKVPool.set_kv_buffer
                    # writes it into the pool slot directly.
                    self.token_to_kv_pool.set_kv_buffer(
                        layer,
                        KVWriteLoc(
                            cache_loc,
                            getattr(
                                self.forward_metadata, "swa_out_cache_loc", None
                            ),
                        ),
                        k,
                        v,
                    )

        # Use precomputed metadata across all layers
        metadata = self.forward_metadata

        # Calculate window size (can be moved to metadata if layer properties don't change)
        # we don't do layer.sliding_window_size - 1 since in model.get_attention_sliding_window_size() we already - 1
        # here is two side inclusive
        is_swa_layer = (
            layer.sliding_window_size is not None and layer.sliding_window_size > -1
        )
        window_size = (layer.sliding_window_size, 0) if is_swa_layer else (-1, -1)
        k_descale, v_descale = None, None
        # only use kv scaling if: 1) fp8 kv is explicitly enabled, 2) RadixAttention
        # has corresponding quantization method so that layer.k_scale is not None,
        # 3) layer.head_dim <= 256 since fa3 kernel require fp16 and bf16 data type in this case,
        # 4) fa_impl_ver != 4 since fa4 does not currently support fp8 queries and keys.
        if (
            self.kv_cache_dtype_str != "auto"
            and layer.head_dim <= 256
            and self.fa_impl_ver != 4
        ):
            if layer.k_scale is not None:
                descale_shape = (forward_batch.batch_size, layer.tp_k_head_num)
                k_descale = layer.k_scale.expand(descale_shape)
                v_descale = layer.v_scale.expand(descale_shape)
            q = q.to(self.kv_cache_dtype)
            q_rope = q_rope.to(self.kv_cache_dtype) if q_rope is not None else None
            k_rope = k_rope.to(self.kv_cache_dtype) if k_rope is not None else None
        causal = True
        if layer.is_cross_attention or layer.attn_type == AttentionType.ENCODER_ONLY:
            causal = False

        # Check if we should use local attention
        use_local_attn = (
            self.has_local_attention
            and self.attention_chunk_size is not None
            and metadata.local_attn_metadata is not None
            and (hasattr(layer, "use_irope") and layer.use_irope)
        )

        # We do cascade attention for Target Verify with topk > 1
        # We don't use cascade attention for Sliding Window Attention:
        # - Different window sizes should be passed in for each q in the first
        #stage of cascade attention, 
        #but FA3 interface doesn't support pass in a list of window sizes.
        # - The overhead of duplicated computation of the common prefix part
        #is small for sliding window layers (seq_len <= window_size),
        #so we can just expand it.
        use_cascade_attn = (
            forward_batch.forward_mode.is_target_verify()
            and self.topk > 1
            and not is_swa_layer
        )

        flash_attn_varlen_func_base = flash_attn_varlen_func_fa3
        flash_attn_with_kvcache_base = flash_attn_with_kvcache_fa3

        flash_attn_varlen_func = (
            flash_attn_varlen_func_fa4
            if self.fa_impl_ver == 4
            else flash_attn_varlen_func_base
        )
        flash_attn_with_kvcache = (
            flash_attn_with_kvcache_fa4
            if self.fa_impl_ver == 4
            else flash_attn_with_kvcache_base
        )

        kwargs = {}
        if sinks is not None:
            kwargs["sinks"] = sinks

        # Get the appropriate page table based on whether we're using local attention
        if use_local_attn:
            local_metadata = metadata.local_attn_metadata
            page_table = local_metadata.local_block_table
            cu_seqlens_q = local_metadata.local_query_start_loc
            cache_seqlens = local_metadata.local_seqused_k
            max_seqlen_q = local_metadata.local_max_query_len
        elif is_swa_layer and metadata.swa_spec_metadata is not None:
            swa_spec_metadata = metadata.swa_spec_metadata
            page_table = swa_spec_metadata.page_table
            cu_seqlens_q = swa_spec_metadata.cu_seqlens_q
            cache_seqlens = swa_spec_metadata.cache_seqlens_int32
            max_seqlen_q = swa_spec_metadata.max_seq_len_q
            cu_seqlens_k = swa_spec_metadata.cu_seqlens_k
            cu_seqlens_q_cpu = metadata.extra_attn_metadata.cu_seqlens_q_cpu
            cu_seqlens_k_cpu = metadata.extra_attn_metadata.cu_seqlens_k_cpu
        else:
            page_table = metadata.page_table
            if is_swa_layer and self.use_sliding_window_kv_pool:
                if metadata.swa_page_table is not None:
                    page_table = metadata.swa_page_table
                else:
                    page_table = self.token_to_kv_pool.translate_loc_from_full_to_swa(
                        metadata.page_table
                    )
            cu_seqlens_q = metadata.cu_seqlens_q
            cache_seqlens = metadata.cache_seqlens_int32
            max_seqlen_q = metadata.max_seq_len_q
            cu_seqlens_k = metadata.cu_seqlens_k
            cu_seqlens_q_cpu = metadata.extra_attn_metadata.cu_seqlens_q_cpu
            cu_seqlens_k_cpu = metadata.extra_attn_metadata.cu_seqlens_k_cpu

        # Use Flash Attention for prefill
        # Kimi-K3's MLA full-attn layers run the non-absorbed "normal core":
        # the model materializes per-head k/v (attn_mha, save_kv_cache=False)
        # and calls this backend with an explicit MHA-style payload. Detect
        # that (heads dim > 1 on k) and take the plain MHA path instead of the
        # weight-absorbed MLA path, whose pool views assume the compressed
        # latent layout and would misinterpret these tensors.
        mha_style_kv = (
            self.use_mla
            and k is not None
            and v is not None
            and k.dim() >= 3
            and k.shape[-2] > 1
        )
        if not self.use_mla or mha_style_kv:
            # Do multi-head attention
            key_cache, value_cache = self.token_to_kv_pool.get_kv_buffer(
                layer.layer_id
            )
            # key_cache = key_cache.view(
            #     -1, self.page_size, layer.tp_k_head_num, layer.head_dim
            # )
            # value_cache = value_cache.view(
            #     -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
            # )
            if layer.is_cross_attention:
                page_table = metadata.encoder_page_table
                cache_seqlens = metadata.encoder_lens_int32
                cu_seqlens_k = metadata.encoder_cu_seqlens_k
                window_size = (-1, -1)

            is_qo_indptr = False
            is_MTP = False
            is_draft_extend = None
            import kunlun_ops
            if (
                forward_batch.forward_mode.is_draft_extend_v2()
                or forward_batch.forward_mode.is_target_verify()
            ):
                is_MTP = True
                is_draft_extend = forward_batch.forward_mode.is_draft_extend_v2()
                reshape_q = q.view(-1, 1, layer.tp_q_head_num, layer.head_dim)
                if hasattr(self, "qo_indptr"):
                    is_qo_indptr = True
                batch_size = forward_batch.batch_size

                kv_head_num = value_cache.shape[1]
                v_dim = value_cache.shape[-1]

                head_num = layer.tp_q_head_num
                head_dim = layer.head_dim
                # max_num_blocks_per_seq = math.ceil(self.max_context_len / self.page_size)
                q = q.contiguous().view(-1,  layer.tp_q_head_num, layer.head_dim)
                token_num = q.size(0)
                o_select = torch.zeros(token_num, head_num, v_dim, dtype=q.dtype, device=q.device)
                context_lens_cpu = (
                    self.forward_metadata.extra_attn_metadata.host_context_len_tensor
                )
                context_lens_xpu = self.forward_metadata.extra_attn_metadata.context_len_tensor
                if context_lens_cpu is None or context_lens_xpu is None:
                    context_lens_xpu = metadata.cache_seqlens_int32.to(torch.int32).contiguous()
                    context_lens_cpu = context_lens_xpu.cpu().to(torch.int32)

                if is_draft_extend:
                    kunlun_ops.speculative_attention(
                        out=o_select,
                        q=q,
                        k_cache=key_cache,
                        v_cache=value_cache,
                        context_lens_cpu=context_lens_cpu,
                        context_lens_xpu=context_lens_xpu,
                        batch_num=batch_size,
                        qlen=max_seqlen_q,
                        max_context_len=page_table.shape[1] * self.page_size,
                        head_num=head_num,
                        head_dim=head_dim,
                        scale=0.0,
                        kv_head_num=kv_head_num,
                        block_size=self.page_size,
                        max_num_blocks_per_seq=page_table.shape[1],
                        max_window_size=layer.sliding_window_size if layer.sliding_window_size is not None else -1,
                        block_tables=page_table,
                        sink=sinks.to(torch.float32) if sinks is not None else None
                        # vo_head_dim=v_dim,
                    )
                    result = o_select.contiguous()
                else: # target verify
                    kunlun_ops.speculative_attention(
                        out=o_select,
                        q=q.view(
                            -1, self.speculative_num_draft_tokens,
                            layer.tp_q_head_num, layer.head_dim
                        ),
                        k_cache=key_cache,
                        v_cache=value_cache,
                        context_lens_cpu=context_lens_cpu,
                        context_lens_xpu=context_lens_xpu,
                        batch_num=batch_size,
                        qlen=self.speculative_num_draft_tokens,
                        max_context_len=page_table.shape[1] * self.page_size,
                        head_num=head_num,
                        head_dim=head_dim,
                        scale=0.0,
                        kv_head_num=kv_head_num,
                        block_size=self.page_size,
                        max_num_blocks_per_seq=page_table.shape[1],
                        max_window_size=(
                            layer.sliding_window_size
                            if layer.sliding_window_size is not None else -1
                        ),
                        block_tables=page_table,
                        sink=(
                            sinks.to(torch.float32)
                            if sinks is not None else None
                        )
                    )
                    result = o_select.contiguous()
                result = result.view(-1, head_num, head_dim)[
                    ..., : layer.v_head_dim
                ].reshape(-1, layer.tp_q_head_num * layer.v_head_dim)
                return  result.view(-1, layer.tp_q_head_num * layer.v_head_dim)
            kv_head_num = value_cache.shape[1]
            head_num = layer.tp_q_head_num
            head_dim = layer.head_dim
            k = k.contiguous()
            v = v.view(-1, kv_head_num, v.shape[-1])
            v = torch.nn.functional.pad(v, [0, head_dim - v.shape[-1]], value=0)
            v = v.view(-1, kv_head_num, head_dim)
            o_ = torch.zeros([q.shape[0], layer.tp_q_head_num, layer.head_dim], dtype=q.dtype, device="cuda")

            # Get original LODs from metadata (before alignment)
            orig_cu_seqlens_q_cpu = metadata.extra_attn_metadata.cu_seqlens_q_cpu
            orig_kv_lod_cpu = metadata.extra_attn_metadata.kv_lod_cpu

            # When Q total != KV total, there are prefix tokens in kvcache that
            # the current raw k/v doesn't include. Use paged kvcache mode to read
            # all KV (prefix + extend) from cache.
            # IMPORTANT: Use ORIGINAL LODs for branch decision, NOT aligned ones.
            # _align_lod_to_runtime_tokens uses k.shape[0] which is only the current
            # chunk's tokens, not total KV. It would incorrectly override the real KV total.
            # When Q total != KV total (cross-chunk), all layers should use
            # paged kvcache to read full KV history from cache.
            use_paged_cache = (
                orig_cu_seqlens_q_cpu is not None
                and orig_kv_lod_cpu is not None
                and orig_cu_seqlens_q_cpu[-1] != orig_kv_lod_cpu[-1]
            )

            if use_paged_cache:
                # Paged kvcache mode for chunk 1+ (Q tokens < total KV tokens).
                # For SWA layers: swa_page_table has dummy zero entries at the
                # start (evicted blocks). The operator indexes into page_table
                # based on kv_lod, so we adjust kv_lod to skip the evicted
                # prefix. Must pass swa_left=0 to avoid double-clipping since
                # the window is already encoded in the adjusted kv_lod.
                context_seq_lod_cpu = orig_cu_seqlens_q_cpu
                context_seq_lod_xpu = metadata.cu_seqlens_q
                context_kvlen_lod_cpu = orig_kv_lod_cpu
                context_kvlen_lod_xpu = metadata.extra_attn_metadata.kv_lod_xpu
                _q_view = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
                kunlun_ops.prefill_attention(
                    q=_q_view,
                    k=key_cache,
                    v=value_cache,
                    out=o_,
                    is_causal=False,
                    is_prefix_cache=True,
                    block_table=page_table,
                    context_qlen_lod_cpu=context_seq_lod_cpu,
                    context_qlen_lod_xpu=context_seq_lod_xpu,
                    context_kvlen_lod_cpu=context_kvlen_lod_cpu,
                    context_kvlen_lod_xpu=context_kvlen_lod_xpu,
                    alibi_slopes=None,
                    softmax_lse=None,
                    swa_right=window_size[1],
                    swa_left=window_size[0],
                    sink=sinks.to(torch.float32) if sinks is not None else None,
                )
            else:
                # Raw k/v mode: first chunk, all tokens are in k/v.
                # Q == KV, no prefix cache needed.
                _q_view = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
                kunlun_ops.prefill_attention(
                    q=_q_view,
                    k=k,
                    v=v,
                    out=o_,
                    is_causal=True,
                    is_prefix_cache=False,
                    context_qlen_lod_cpu=orig_cu_seqlens_q_cpu,
                    context_qlen_lod_xpu=metadata.cu_seqlens_q,
                    context_kvlen_lod_cpu=orig_kv_lod_cpu,
                    context_kvlen_lod_xpu=metadata.extra_attn_metadata.kv_lod_xpu,
                    alibi_slopes=None,
                    softmax_lse=None,
                    swa_right=window_size[1],
                    swa_left=window_size[0],
                    sink=sinks.to(torch.float32) if sinks is not None else None,
                )
            result = o_.view(-1, head_num, head_dim)[
                ..., : layer.v_head_dim
            ].reshape(-1, head_num * layer.v_head_dim)
            return result

            # return (out, softmax_lse) if use_cascade_attn else out

            if use_cascade_attn:
                o, softmax_lse, *rest = result
                o_expand, softmax_lse_expand, *rest_expand = flash_attn_with_kvcache(
                    q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
                    # Here metadata_expand.page_table is not divided with page_size.
                    # This is because we loose the fine control of  what token to attend,
                    # but has to attend to some block completely.
                    k_cache=key_cache.view(-1, 1, layer.tp_k_head_num, layer.head_dim),
                    v_cache=value_cache.view(
                        -1, 1, layer.tp_v_head_num, layer.head_dim
                    ),
                    page_table=self.forward_metadata_spec_decode_expand.page_table,
                    cache_seqlens=self.forward_metadata_spec_decode_expand.cache_seqlens_int32,
                    cu_seqlens_q=self.forward_metadata_spec_decode_expand.cu_seqlens_q,
                    cu_seqlens_k_new=self.forward_metadata_spec_decode_expand.cu_seqlens_k,
                    max_seqlen_q=self.forward_metadata_spec_decode_expand.max_seq_len_q,
                    softmax_scale=layer.scaling,
                    causal=False,
                    window_size=window_size,
                    softcap=layer.logit_cap,
                    k_descale=k_descale,
                    v_descale=v_descale,
                    return_softmax_lse=True,
                    num_splits=self.num_splits,
                    **kwargs,
                )
                o, _ = merge_state_v2_wrapper(
                    o,
                    softmax_lse.T.contiguous(),
                    o_expand,
                    softmax_lse_expand.T.contiguous(),
                )
            else:
                o = result
        else:
            _mla_trace(
                "branch", layer, forward_batch,
                attend_prefix_cache=forward_batch.attn_attend_prefix_cache,
                mha_one_shot=getattr(forward_batch, "mha_one_shot", None),
            )
            if (
                forward_batch.attn_attend_prefix_cache is not None
                and not forward_batch.forward_mode.is_target_verify()
                and not forward_batch.forward_mode.is_draft_extend_v2()
            ):
                # Do multi-head attention with chunked prefix cache
                if forward_batch.attn_attend_prefix_cache:
                    assert not get_global_server_args().disable_chunked_prefix_cache
                    # MHA for chunked prefix kv cache when running model with MLA
                    assert forward_batch.prefix_chunk_idx is not None
                    assert forward_batch.prefix_chunk_cu_seq_lens is not None
                    assert forward_batch.prefix_chunk_max_seq_lens is not None

                    chunk_idx = forward_batch.prefix_chunk_idx
                    assert chunk_idx >= 0

                    assert forward_batch.mha_return_lse
                    output = flash_attn_varlen_func(
                        q=q.view(-1, layer.tp_q_head_num, layer.head_dim),
                        k=k.view(-1, layer.tp_k_head_num, layer.head_dim).to(q.dtype),
                        v=v.view(-1, layer.tp_k_head_num, layer.v_head_dim).to(q.dtype),
                        cu_seqlens_q=metadata.cu_seqlens_q,
                        cu_seqlens_k=forward_batch.prefix_chunk_cu_seq_lens[chunk_idx],
                        max_seqlen_q=metadata.max_seq_len_q,
                        max_seqlen_k=forward_batch.prefix_chunk_max_seq_lens[chunk_idx],
                        softmax_scale=layer.scaling,
                        causal=False,
                        return_softmax_lse=True,
                        **kwargs,
                    )
                else:
                    # MHA for extend part of sequence without attending prefix kv cache
                    cu_seqlens_k = (
                        metadata.cu_seqlens_q
                        if not forward_batch.mha_one_shot
                        else metadata.cu_seqlens_k
                    )
                    max_seqlen_k = (
                        metadata.max_seq_len_q
                        if not forward_batch.mha_one_shot
                        else metadata.max_seq_len_k
                    )
                    output = flash_attn_varlen_func(
                        q=q.view(-1, layer.tp_q_head_num, layer.head_dim),
                        k=k.view(-1, layer.tp_k_head_num, layer.head_dim).to(q.dtype),
                        v=v.view(-1, layer.tp_k_head_num, layer.v_head_dim).to(q.dtype),
                        cu_seqlens_q=metadata.cu_seqlens_q,
                        cu_seqlens_k=cu_seqlens_k,
                        max_seqlen_q=metadata.max_seq_len_q,
                        max_seqlen_k=max_seqlen_k,
                        softmax_scale=layer.scaling,
                        causal=True,
                        return_softmax_lse=forward_batch.mha_return_lse,
                        **kwargs,
                    )
                if forward_batch.mha_return_lse:
                    output, lse, *rest = output
                    lse = torch.transpose(lse, 0, 1).contiguous()
                    return output, lse
                return output
            else:
                assert self.fa_impl_ver in [3], "Only FA3 support here"
                # Do absorbed multi-latent attention
                kv_cache = self.token_to_kv_pool.get_key_buffer(
                    layer.layer_id
                ).to(q.dtype)
                # Combined latent cache, reshaped to a *contiguous* page layout
                # [num_pages, page_size, 1, v_head_dim + rope_head_dim]. Keep the
                # nope|rope combined so the fallback selects pages on a small
                # contiguous slice instead of a non-contiguous nope-only view
                # (which would force index_select to copy the whole pool).
                kv_cache_page = kv_cache.reshape(
                    -1, self.page_size, 1, layer.head_dim
                )
                if _MLA_TRACE:
                    _mla_trace(
                        "absorbed_torch_fallback", layer, forward_batch,
                        q=q, kv_cache_page=kv_cache_page, page_table=page_table,
                        cache_seqlens=cache_seqlens, cu_seqlens_q=cu_seqlens_q,
                        kv_blocks=int(-(-int(cache_seqlens.max().item()) // 256)),
                        cache_seqlens_vals=cache_seqlens.tolist(),
                    )
                if q_rope is not None:
                    q_nope = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
                    q_rope = q_rope.view(
                        -1, layer.tp_q_head_num, layer.head_dim - layer.v_head_dim
                    )
                else:
                    q_all = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
                    q_nope = q_all[:, :, : layer.v_head_dim]
                    q_rope = q_all[:, :, layer.v_head_dim :]

                result = _mla_prefill_attention(
                    q_rope,
                    q_nope,
                    kv_cache_page,
                    page_table,
                    cache_seqlens,
                    cu_seqlens_q,
                    softmax_scale=layer.scaling,
                    causal=False if use_cascade_attn else causal,
                    v_head_dim=layer.v_head_dim,
                    rope_head_dim=layer.head_dim - layer.v_head_dim,
                    softcap=layer.logit_cap,
                    return_softmax_lse=use_cascade_attn,
                )
                if use_cascade_attn:
                    o, softmax_lse, *rest = result
                    o_expand, softmax_lse_expand = _torch_paged_mla_attention(
                        q_rope,
                        q_nope,
                        kv_cache_page,
                        self.forward_metadata_spec_decode_expand.page_table,
                        self.forward_metadata_spec_decode_expand.cache_seqlens_int32,
                        self.forward_metadata_spec_decode_expand.cu_seqlens_q,
                        softmax_scale=layer.scaling,
                        causal=False,
                        v_head_dim=layer.v_head_dim,
                        rope_head_dim=layer.head_dim - layer.v_head_dim,
                        softcap=layer.logit_cap,
                        return_softmax_lse=True,
                    )
                    o, _ = merge_state_v2_wrapper(
                        o,
                        softmax_lse.T.contiguous(),
                        o_expand,
                        softmax_lse_expand.T.contiguous(),
                    )
                else:
                    o = result

        return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        # For multi-head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """forward_decode"""
        assert self.fa_impl_ver in [3], "Only FA3 support decoding"
        if k is not None:
            assert v is not None
            if save_kv_cache:
                cache_loc = (
                    forward_batch.out_cache_loc
                    if not layer.is_cross_attention
                    else forward_batch.encoder_out_cache_loc
                )
                if not self.use_mla:
                    self.token_to_kv_pool.set_kv_buffer(
                        layer,
                        KVWriteLoc(
                            cache_loc,
                            getattr(
                                self.forward_metadata, "swa_out_cache_loc", None
                            ),
                        ),
                        k,
                        v,
                        layer.k_scale,
                        layer.v_scale,
                    )
                elif k_rope is not None:
                    self.token_to_kv_pool.set_mla_kv_buffer(
                        layer,
                        cache_loc,
                        k,
                        k_rope,
                    )
                else:
                    # Upstream MLA convention (e.g. flashinfer_mla_backend):
                    # k_rope None means k already carries the combined
                    # latent+rope [B, 1, kv_lora+rope] payload (the
                    # attn_mqa MQA-style call); MLATokenToKVPool.set_kv_buffer
                    # writes it into the pool slot directly.
                    self.token_to_kv_pool.set_kv_buffer(
                        layer,
                        KVWriteLoc(
                            cache_loc,
                            getattr(
                                self.forward_metadata, "swa_out_cache_loc", None
                            ),
                        ),
                        k,
                        v,
                    )

        # Use precomputed metadata across all layers
        metadata = self.forward_metadata
        local_attn_metadata = getattr(metadata, "local_attn_metadata", None)
        use_local_attn = (
            self.has_local_attention
            and self.attention_chunk_size is not None
            and local_attn_metadata is not None
            and (hasattr(layer, "use_irope") and layer.use_irope)
        )

        # When Spec Decode enabled, forward_decode would be called with two mode:
        # 1. DRAFT_DECODE: we enable cascade attention when top_k > 1
        # 2. IDLE: we don’t need cascade attention, spec_info will be none in this case
        use_cascade_attn = forward_batch.spec_info is not None and self.topk > 1

        # Calculate window size (can be moved to metadata if layer properties don't change)
        # we don't do layer.sliding_window_size - 1 since in model.get_attention_sliding_window_size() we already - 1
        # here is two side inclusive
        is_swa_layer = (
            layer.sliding_window_size is not None and layer.sliding_window_size > -1
        )
        window_size = (layer.sliding_window_size, 0) if is_swa_layer else (-1, -1)

        causal = True
        if layer.is_cross_attention or layer.attn_type == AttentionType.ENCODER_ONLY:
            causal = False

        kwargs = {}
        if sinks is not None:
            kwargs["sinks"] = sinks

        k_descale, v_descale = None, None
        # only use kv scaling if: 1) fp8 kv is explicitly enabled, 2) RadixAttention
        # has corresponding quantization method so that layer.k_scale is not None,
        # 3) layer.head_dim <= 256 since fa3 kernel require fp16 and bf16 data type in this case.
        if self.kv_cache_dtype_str != "auto" and layer.head_dim <= 256:
            if layer.k_scale is not None:
                descale_shape = (forward_batch.batch_size, layer.tp_k_head_num)
                k_descale = layer.k_scale.expand(descale_shape)
                v_descale = layer.v_scale.expand(descale_shape)
            q = q.to(self.kv_cache_dtype)
            q_rope = q_rope.to(self.kv_cache_dtype) if q_rope is not None else None
            k_rope = k_rope.to(self.kv_cache_dtype) if k_rope is not None else None
        if not self.use_mla:
            # Do multi-head attention

            key_cache, value_cache = self.token_to_kv_pool.get_kv_buffer(
                layer.layer_id
            )
            # key_cache = key_cache.view(
            #     -1, self.page_size, layer.tp_k_head_num, layer.head_dim
            # )
            # value_cache = value_cache.view(
            #     -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
            # )

            if layer.is_cross_attention:
                # Always use non-chunked logic for cross-attention
                o = flash_attn_with_kvcache(
                    q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
                    k_cache=key_cache,
                    v_cache=value_cache,
                    page_table=metadata.encoder_page_table,
                    cache_seqlens=metadata.encoder_lens_int32,
                    cu_seqlens_q=metadata.cu_seqlens_q,
                    cu_seqlens_k_new=metadata.encoder_cu_seqlens_k,
                    max_seqlen_q=1,
                    softmax_scale=layer.scaling,
                    causal=False,
                    window_size=(-1, -1),
                    softcap=layer.logit_cap,
                    k_descale=k_descale,
                    v_descale=v_descale,
                    num_splits=self.num_splits,
                    **kwargs,
                )
            elif use_local_attn:
                # Use chunked (local) attention batching for self-attention
                o = flash_attn_with_kvcache(
                    q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
                    k_cache=key_cache,
                    v_cache=value_cache,
                    page_table=local_attn_metadata.local_block_table,
                    cache_seqlens=local_attn_metadata.local_seqused_k,
                    cu_seqlens_q=local_attn_metadata.local_query_start_loc,
                    cu_seqlens_k_new=None,
                    max_seqlen_q=local_attn_metadata.local_max_query_len,
                    softmax_scale=layer.scaling,
                    causal=True,
                    window_size=(-1, -1),
                    softcap=layer.logit_cap,
                    k_descale=k_descale,
                    v_descale=v_descale,
                    num_splits=self.num_splits,
                    **kwargs,
                )
            else:
                page_table = metadata.page_table
                if is_swa_layer and self.use_sliding_window_kv_pool:
                    if metadata.swa_page_table is not None:
                        page_table = metadata.swa_page_table
                    else:
                        page_table = (
                            self.token_to_kv_pool.translate_loc_from_full_to_swa(
                                metadata.page_table
                            )
                        )
                cache_seqlens = metadata.cache_seqlens_int32
                cu_seqlens_k = metadata.cu_seqlens_k
                cu_seqlens_q = metadata.cu_seqlens_q
                cu_seqlens_q_cpu = metadata.extra_attn_metadata.cu_seqlens_q_cpu
                max_seqlen_q = metadata.max_seq_len_q
                q_reshaped = None

                batch_size = forward_batch.batch_size

                kv_head_num = value_cache.shape[1]
                v_dim = value_cache.shape[-1]
                import math

                head_num = layer.tp_q_head_num
                head_dim = layer.head_dim
                max_num_blocks_per_seq = math.ceil(self.max_context_len / self.page_size)
                q = q.contiguous().view(batch_size, 1, layer.tp_q_head_num, layer.head_dim)

                o_select = torch.zeros(batch_size, 1, head_num, head_dim, dtype=q.dtype, device=q.device)
                context_lens_cpu = (
                    self.forward_metadata.extra_attn_metadata.host_context_len_tensor
                )
                context_lens_xpu = self.forward_metadata.extra_attn_metadata.context_len_tensor
                if context_lens_cpu is None or context_lens_xpu is None:
                    context_lens_xpu = metadata.cache_seqlens_int32.to(torch.int32).contiguous()
                    context_lens_cpu = context_lens_xpu.cpu().to(torch.int32)

                kunlun_ops.speculative_attention(
                    out=o_select,
                    q=q,
                    k_cache=key_cache,
                    v_cache=value_cache,
                    context_lens_cpu=context_lens_cpu,
                    context_lens_xpu=context_lens_xpu,
                    batch_num=batch_size,
                    qlen=1,
                    max_context_len=page_table.shape[1] * self.page_size,
                    head_num=head_num,
                    head_dim=head_dim,
                    scale=0.0,
                    kv_head_num=kv_head_num,
                    block_size=self.page_size,
                    max_num_blocks_per_seq=page_table.shape[1],
                    max_window_size=layer.sliding_window_size if layer.sliding_window_size is not None else -1,
                    block_tables=page_table,
                    sink=sinks.to(torch.float32) if sinks is not None else None,
                    qlod_cpu=cu_seqlens_q_cpu,
                    qlod_xpu=cu_seqlens_q,
                )
                result = o_select.view(-1, head_num, head_dim)[
                    ..., : layer.v_head_dim
                ].reshape(-1, head_num * layer.v_head_dim).contiguous()
                return result
                if use_cascade_attn:
                    o, softmax_lse, *rest = result
                    o_expand, softmax_lse_expand, *rest_expand = (
                        flash_attn_with_kvcache(
                            # q=q_reshaped,
                            k_cache=key_cache,
                            v_cache=value_cache,
                            page_table=self.forward_metadata_spec_decode_expand.page_table,
                            cache_seqlens=self.forward_metadata_spec_decode_expand.cache_seqlens_int32,
                            cu_seqlens_q=self.forward_metadata_spec_decode_expand.cu_seqlens_q,
                            cu_seqlens_k_new=self.forward_metadata_spec_decode_expand.cu_seqlens_k,
                            max_seqlen_q=self.forward_metadata_spec_decode_expand.max_seq_len_q,
                            softmax_scale=layer.scaling,
                            causal=False,
                            window_size=window_size,
                            softcap=layer.logit_cap,
                            k_descale=k_descale,
                            v_descale=v_descale,
                            return_softmax_lse=True,
                            num_splits=self.num_splits,
                            **kwargs,
                        )
                    )
                    o, _ = merge_state_v2(
                        o,
                        softmax_lse.T.contiguous(),
                        o_expand,
                        softmax_lse_expand.T.contiguous(),
                    )
                else:
                    o = result
        else:
            # Do absorbed multi-latent attention
            kv_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id).to(
                q.dtype
            )
            k_rope = kv_cache[:, :, layer.v_head_dim :]
            c_kv = kv_cache[:, :, : layer.v_head_dim]
            k_rope_cache = k_rope.view(
                -1,
                self.page_size,
                layer.tp_k_head_num,
                layer.head_dim - layer.v_head_dim,
            )
            c_kv_cache = c_kv.view(
                -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
            )

            if q_rope is not None:
                q_nope = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
                q_rope = q_rope.view(
                    -1, layer.tp_q_head_num, layer.head_dim - layer.v_head_dim
                )
                q_full = torch.cat([q_nope, q_rope], dim=-1)
            else:
                q_full = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
            if q_full.dim() == 3:
                q_full = q_full.unsqueeze(1)  # [B, 1, H, D] as the op expects
            max_seqlen_q = metadata.max_seq_len_q

            # The FA3 ``flash_attn_with_kvcache`` (rope q + qv=latent split
            # form) is a stub on Kunlun. ``kunlun_ops.flash_mla_with_kvcache``
            # implements the same absorbed-MLA decode over the full
            # [latent|rope] cache rows (q [B, 1, H, kv_lora+rope] against
            # k_cache [pages, page, 1, kv_lora+rope], head_dim_v = kv_lora).
            import kunlun_ops as _kl_ops

            result = _kl_ops.flash_mla_with_kvcache(
                q=q_full,
                k_cache=kv_cache.view(
                    -1, self.page_size, layer.tp_k_head_num, layer.head_dim
                ),
                block_table=metadata.page_table,
                cache_seqlens=metadata.cache_seqlens_int32,
                head_dim_v=layer.v_head_dim,
                softmax_scale=layer.scaling,
                causal=causal,
                cache_seqlens_cpu=metadata.cache_seqlens_int32.to("cpu"),
            )
            o = result
        return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        """Initialize CUDA graph state for the attention backend.

        Args:
            max_bs (int): Maximum batch size to support in CUDA graphs

        This creates fixed-size tensors that will be reused during CUDA graph replay
        to avoid memory allocations.
        """
        max_num_pages = (self.max_context_len + self.page_size - 1) // self.page_size

        # SWA write-target buffer; capture binds a [:num_tokens] view, refilled
        # from the live out_cache_loc before each replay (mirrors FA backend).
        if self.use_sliding_window_kv_pool:
            self.swa_out_cache_loc_buf = torch.zeros(
                max_num_tokens, dtype=torch.int64, device=self.device
            )

        # This is being used by normal decode and draft decode when topk == 1
        self.decode_cuda_graph_metadata = {
            "cache_seqlens": torch.zeros(max_bs, dtype=torch.int32, device=self.device),
            "cu_seqlens_q": torch.arange(
                0, max_bs + 1, dtype=torch.int32, device=self.device
            ),
            "cu_seqlens_k": torch.zeros(
                max_bs + 1, dtype=torch.int32, device=self.device
            ),
            "page_table": torch.zeros(
                max_bs,
                max_num_pages,
                dtype=torch.int32,
                device=self.device,
            ),
            "strided_indices": torch.arange(
                0, self.max_context_len, self.page_size, device=self.device
            ),
            "context_len_tensor": torch.zeros(
                max_bs, dtype=torch.int32, device=self.device
            ),
            "host_context_len_tensor": torch.zeros(
                max_bs, dtype=torch.int32, device="cpu"
            ),
        }
        # Only allocate local attention buffers if local attention is enabled
        # This prevents OOM errors when local attention is not being used
        if self.has_local_attention:
            # Estimate maximum sizes for local attention metadata
            max_seq_len = self.max_context_len
            page_size = self.page_size or 1
            attn_chunk_size = self.attention_chunk_size
            max_virtual_batches = max_bs * (
                (max_seq_len + attn_chunk_size - 1) // attn_chunk_size
            )
            max_pages_per_block = (attn_chunk_size + page_size - 1) // page_size

            self.decode_cuda_graph_local_attn_metadata = {
                "local_query_start_loc": torch.zeros(
                    max_virtual_batches + 1, dtype=torch.int32, device=self.device
                ),
                "local_seqused_k": torch.zeros(
                    max_virtual_batches, dtype=torch.int32, device=self.device
                ),
                "local_block_table": torch.zeros(
                    max_virtual_batches,
                    max_pages_per_block,
                    dtype=torch.int32,
                    device=self.device,
                ),
            }

        if self.use_sliding_window_kv_pool:
            self.decode_cuda_graph_metadata["swa_page_table"] = torch.zeros(
                max_bs,
                max_num_pages,
                dtype=torch.int32,
                device=self.device,
            )

        # This is used by draft decode's first half of metadata when topk > 1
        if self.topk > 1:
            self.draft_decode_metadata_topk_normal = {
                "cache_seqlens": torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                ),
                "cu_seqlens_q": torch.arange(
                    0,
                    max_bs * self.topk + 1,
                    step=self.topk,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_k": torch.zeros(
                    max_bs + 1, dtype=torch.int32, device=self.device
                ),
                "page_table": torch.zeros(
                    max_bs,
                    self.max_context_len,
                    dtype=torch.int32,
                    device=self.device,
                ),
            }

            # This is used by draft decode's second half of metadata when topk > 1
            decode_length = self.speculative_step_id + 1
            self.draft_decode_metadata_topk_expand = {
                "cache_seqlens": torch.full(
                    (max_bs * self.topk,),
                    decode_length,
                    device=self.device,
                    dtype=torch.int32,
                ),
                "cu_seqlens_q": torch.arange(
                    0,
                    max_bs * self.topk + 1,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_k": torch.arange(
                    0,
                    max_bs * self.topk * decode_length + 1,
                    step=decode_length,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "page_table": torch.zeros(
                    max_bs * self.topk,
                    decode_length + 1,  # Additional page for last partial page
                    dtype=torch.int32,
                    device=self.device,
                ),
            }

        if (
            self.speculative_num_draft_tokens is not None
            and self.speculative_num_draft_tokens > 0
        ):
            # "page_table_draft_decode" will be set only when spec decoding enabled to save memory
            self.decode_cuda_graph_metadata["page_table_draft_decode"] = torch.zeros(
                max_bs,
                max_num_pages,
                dtype=torch.int32,
                device=self.device,
            )

            self.target_verify_metadata = {
                "cache_seqlens": torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                ),
                "cu_seqlens_q": torch.arange(
                    0,
                    max_bs * self.speculative_num_draft_tokens + 1,
                    step=self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_k": torch.zeros(
                    max_bs + 1, dtype=torch.int32, device=self.device
                ),
                "page_table": torch.zeros(
                    max_bs,
                    max_num_pages,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "strided_indices": torch.arange(
                    0, self.max_context_len, self.page_size, device=self.device
                ),
                "context_len_tensor": torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                ),
                "host_context_len_tensor": torch.zeros(
                    max_bs, dtype=torch.int32, device="cpu"
                ),
            }

            self.draft_extend_metadata = {
                "cache_seqlens": torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                ),
                "cu_seqlens_q": torch.zeros(
                    max_bs + 1,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_k": torch.zeros(
                    max_bs + 1, dtype=torch.int32, device=self.device
                ),
                "page_table": torch.zeros(
                    max_bs,
                    max_num_pages,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "strided_indices": torch.arange(
                    0, self.max_context_len, self.page_size, device=self.device
                ),
                "host_context_len_tensor": torch.zeros(
                    max_bs, dtype=torch.int32, device="cpu"
                ),
            }
            if self.use_sliding_window_kv_pool:
                self.target_verify_metadata["swa_page_table"] = torch.zeros(
                    max_bs,
                    max_num_pages,
                    dtype=torch.int32,
                    device=self.device,
                )
                self.draft_extend_metadata["swa_page_table"] = torch.zeros(
                    max_bs,
                    max_num_pages,
                    dtype=torch.int32,
                    device=self.device,
                )

        if self.topk > 1:
            self.target_verify_metadata_topk_normal = {
                "cache_seqlens": torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                ),
                "cu_seqlens_q": torch.arange(
                    0,
                    max_bs * self.speculative_num_draft_tokens + 1,
                    step=self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_k": torch.zeros(
                    max_bs + 1, dtype=torch.int32, device=self.device
                ),
                "page_table": torch.zeros(
                    max_bs,
                    self.max_context_len,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "context_len_tensor": torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                ),
                "host_context_len_tensor": torch.zeros(
                    max_bs, dtype=torch.int32, device="cpu"
                ),
            }

            self.target_verify_metadata_topk_expand = {
                "cache_seqlens": torch.zeros(
                    max_bs * self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_k": torch.zeros(
                    max_bs * self.speculative_num_draft_tokens + 1,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_q": torch.arange(
                    0,
                    max_bs * self.speculative_num_draft_tokens + 1,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "page_table": torch.zeros(
                    max_bs * self.speculative_num_draft_tokens,
                    self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "context_len_tensor": torch.zeros(
                    max_bs * self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "host_context_len_tensor": torch.zeros(
                    max_bs * self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device="cpu",
                ),
            }

            if self.has_swa:
                self.target_verify_metadata_topk_swa = {
                    "cache_seqlens": torch.zeros(
                        max_bs * self.speculative_num_draft_tokens,
                        dtype=torch.int32,
                        device=self.device,
                    ),
                    "cu_seqlens_k": torch.zeros(
                        max_bs * self.speculative_num_draft_tokens + 1,
                        dtype=torch.int32,
                        device=self.device,
                    ),
                    "cu_seqlens_q": torch.arange(
                        0,
                        max_bs * self.speculative_num_draft_tokens + 1,
                        dtype=torch.int32,
                        device=self.device,
                    ),
                    "page_table": torch.zeros(
                        max_bs * self.speculative_num_draft_tokens,
                        self.max_context_len,
                        dtype=torch.int32,
                        device=self.device,
                    ),
                }

        # Only allocate encoder metadata for encoder-decoder models
        if self.is_encoder_decoder:
            self.encoder_metadata = {
                "encoder_page_table": torch.zeros(
                    max_bs,
                    self.max_context_len,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "encoder_lens_int32": torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                ),
                "encoder_cu_seqlens_k": torch.zeros(
                    max_bs + 1, dtype=torch.int32, device=self.device
                ),
            }
        else:
            # For decoder-only models, skip encoder_metadata allocation
            self.encoder_metadata = {}

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        """0.5.14 CUDA-graph metadata entry point (outside graph.capture()).

        0.5.14 replaced the legacy
        ``init_forward_metadata_capture_cuda_graph`` /
        ``init_forward_metadata_replay_cuda_graph`` pair with
        ``init_forward_metadata_out_graph(fb, in_capture)`` +
        ``init_forward_metadata_in_graph(fb)`` (see base_attn_backend.py).

        Kunlun's host-side metadata build is non-graph-recordable, so all of
        it stays here; ``init_forward_metadata_in_graph`` is a no-op. We adapt
        the new ``forward_batch``-based signature onto the existing legacy
        capture/replay implementations, which already set
        ``self.forward_metadata`` (and ``self.forward_metadata_spec_decode_expand``)
        at their end.
        """
        bs = forward_batch.batch_size
        if in_capture:
            num_tokens = forward_batch.positions.numel()
            self.init_forward_metadata_capture_cuda_graph(
                bs,
                num_tokens,
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                encoder_lens=forward_batch.encoder_lens,
                forward_mode=forward_batch.forward_mode,
                spec_info=forward_batch.spec_info,
            )
        else:
            self.init_forward_metadata_replay_cuda_graph(
                bs,
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                forward_batch.seq_lens_sum,
                encoder_lens=forward_batch.encoder_lens,
                forward_mode=forward_batch.forward_mode,
                spec_info=forward_batch.spec_info,
                seq_lens_cpu=forward_batch.seq_lens_cpu,
                out_cache_loc=getattr(forward_batch, "out_cache_loc", None),
            )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        """No-op: Kunlun metadata is built host-side in out_graph."""
        pass

    def init_forward_metadata_capture_cuda_graph(
        self,
        bs: int,
        num_tokens: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        encoder_lens: Optional[torch.Tensor],
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
    ):
        """Initialize forward metadata for capturing CUDA graph."""
        metadata = KunlunAttentionMetadata()
        metadata.extra_attn_metadata = (
            KunlunAttentionMetadata.KLXFlashAttentionExtraMetadata()
        )

        # metadata_expand is needed for Spec Decoding when top k > 1
        metadata_expand = KunlunAttentionMetadata()

        device = seq_lens.device
        if forward_mode.is_decode_or_idle():
            if spec_info is not None:
                # Draft Decode
                if self.topk <= 1:
                    # When topk = 1, we use the normal decode metadata
                    metadata.cache_seqlens_int32 = self.decode_cuda_graph_metadata[
                        "cache_seqlens"
                    ][:bs]
                    metadata.max_seq_len_k = seq_lens.max().item() + (
                        self.speculative_step_id + 1
                    )
                    metadata.cu_seqlens_q = self.decode_cuda_graph_metadata[
                        "cu_seqlens_q"
                    ][: bs + 1]
                    metadata.cu_seqlens_k = torch.nn.functional.pad(
                        torch.cumsum(
                            metadata.cache_seqlens_int32, dim=0, dtype=torch.int32
                        ),
                        (1, 0),
                    )
                    metadata.page_table = self.decode_cuda_graph_metadata[
                        "page_table_draft_decode"
                    ][:bs, :]
                    if self.use_sliding_window_kv_pool:
                        metadata.swa_page_table = self.decode_cuda_graph_metadata[
                            "swa_page_table"
                        ][:bs, :]
                    self.decode_cuda_graph_metadata[bs] = metadata
                else:
                    # When top k > 1, we need two specific draft decode metadata, and then merge states
                    # 1. The first half of metadata for prefix tokens
                    metadata.cache_seqlens_int32 = (
                        self.draft_decode_metadata_topk_normal["cache_seqlens"][:bs]
                    )
                    metadata.max_seq_len_q = self.topk
                    metadata.max_seq_len_k = seq_lens.max().item()
                    metadata.cu_seqlens_q = self.draft_decode_metadata_topk_normal[
                        "cu_seqlens_q"
                    ][: bs + 1]
                    metadata.cu_seqlens_k = self.draft_decode_metadata_topk_normal[
                        "cu_seqlens_k"
                    ][: bs + 1]
                    metadata.page_table = self.draft_decode_metadata_topk_normal[
                        "page_table"
                    ][:bs, :]

                    # 2. The second half of metadata for draft tokens (per_batch_num_tokens = topk)
                    metadata_expand.cache_seqlens_int32 = (
                        self.draft_decode_metadata_topk_expand["cache_seqlens"][
                            : bs * self.topk
                        ]
                    )
                    metadata_expand.max_seq_len_q = 1
                    metadata_expand.cu_seqlens_q = (
                        self.draft_decode_metadata_topk_expand["cu_seqlens_q"][
                            : bs * self.topk + 1
                        ]
                    )
                    metadata_expand.cu_seqlens_k = (
                        self.draft_decode_metadata_topk_expand["cu_seqlens_k"][
                            : bs * self.topk + 1
                        ]
                    )
                    metadata_expand.page_table = self.draft_decode_metadata_topk_expand[
                        "page_table"
                    ][: bs * self.topk]
                    self.draft_decode_metadata_topk_normal[bs] = metadata
                    self.draft_decode_metadata_topk_expand[bs] = metadata_expand
            else:
                # Normal Decode
                # Get sequence information
                metadata.cache_seqlens_int32 = seq_lens.to(torch.int32)
                batch_size = len(seq_lens)
                device = seq_lens.device
                metadata.cu_seqlens_k = torch.nn.functional.pad(
                    torch.cumsum(seq_lens, dim=0, dtype=torch.int32), (1, 0)
                )
                # Precompute maximum sequence length
                metadata.max_seq_len_k = seq_lens.max().item()
                # Precompute page table
                metadata.page_table = self.decode_cuda_graph_metadata["page_table"][
                    :bs, :
                ]
                if self.use_sliding_window_kv_pool:
                    metadata.swa_page_table = self.decode_cuda_graph_metadata[
                        "swa_page_table"
                    ][:bs, :]
                # Precompute cumulative sequence lengths
                metadata.cu_seqlens_q = torch.arange(
                    0, batch_size + 1, dtype=torch.int32, device=device
                )

                metadata.extra_attn_metadata.host_context_len_tensor = (
                    self.decode_cuda_graph_metadata["host_context_len_tensor"][:bs]
                )
                metadata.extra_attn_metadata.context_len_tensor = (
                    self.decode_cuda_graph_metadata["context_len_tensor"][:bs]
                )

                self.decode_cuda_graph_metadata[bs] = metadata

                self._maybe_update_local_attn_metadata_for_capture(metadata, batch_size)

        elif forward_mode.is_target_verify():
            if self.topk <= 1:
                metadata.cache_seqlens_int32 = self.target_verify_metadata[
                    "cache_seqlens"
                ][:bs]
                metadata.cache_seqlens_int32.copy_(
                    (seq_lens + self.speculative_num_draft_tokens)
                )

                metadata.max_seq_len_q = self.speculative_num_draft_tokens
                metadata.max_seq_len_k = (
                    seq_lens.max().item() + self.speculative_num_draft_tokens
                )

                metadata.cu_seqlens_q = torch.arange(
                    0,
                    bs * self.speculative_num_draft_tokens + 1,
                    self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=device,
                )

                metadata.cu_seqlens_k = self.target_verify_metadata["cu_seqlens_k"][
                    : (bs + 1)
                ]

                metadata.page_table = self.target_verify_metadata["page_table"][:bs, :]

                if self.use_sliding_window_kv_pool:
                    metadata.swa_page_table = self.target_verify_metadata[
                        "swa_page_table"
                    ][:bs, :]

                # Initialize extra metadata for KLX flash attention (required for TARGET_VERIFY mode)
                metadata.extra_attn_metadata.cu_seqlens_q_cpu = metadata.cu_seqlens_q.cpu()
                # Use pre-allocated buffers so CUDA graph captures the correct memory address.
                # The kernel pointer is fixed at capture time; replay must update the same buffer via copy_().
                metadata.extra_attn_metadata.host_context_len_tensor = (
                    self.target_verify_metadata["host_context_len_tensor"][:bs]
                )
                metadata.extra_attn_metadata.context_len_tensor = (
                    self.target_verify_metadata["context_len_tensor"][:bs]
                )
                metadata.extra_attn_metadata.host_context_len_tensor.copy_(
                    (seq_lens.cpu() + self.speculative_num_draft_tokens).int()
                )
                metadata.extra_attn_metadata.context_len_tensor.copy_(
                    (seq_lens + self.speculative_num_draft_tokens).int()
                )

                self.target_verify_metadata[bs] = metadata
            else:
                # When topk > 1, we need two specific target verify metadata, and then merge states
                # 1. The first half of metadata for prefix tokens
                metadata.cache_seqlens_int32 = self.target_verify_metadata_topk_normal[
                    "cache_seqlens"
                ][:bs]
                metadata.max_seq_len_q = self.speculative_num_draft_tokens
                # metadata.max_seq_len_k = forward_batch.seq_lens_cpu.max().item(), do this in replay
                metadata.cu_seqlens_q = self.target_verify_metadata_topk_normal[
                    "cu_seqlens_q"
                ][: bs + 1]
                metadata.cu_seqlens_k = self.target_verify_metadata_topk_normal[
                    "cu_seqlens_k"
                ][: bs + 1]
                metadata.page_table = self.target_verify_metadata_topk_normal[
                    "page_table"
                ][:bs, :]

                # 2. The second half of metadata for draft tokens (per_batch_num_tokens = topk)
                metadata_expand.cache_seqlens_int32 = (
                    self.target_verify_metadata_topk_expand["cache_seqlens"][
                        : bs * self.speculative_num_draft_tokens
                    ]
                )
                metadata_expand.max_seq_len_q = 1
                metadata_expand.cu_seqlens_q = self.target_verify_metadata_topk_expand[
                    "cu_seqlens_q"
                ][: bs * self.speculative_num_draft_tokens + 1]
                metadata_expand.cu_seqlens_k = self.target_verify_metadata_topk_expand[
                    "cu_seqlens_k"
                ][: bs * self.speculative_num_draft_tokens + 1]

                metadata_expand.page_table = self.target_verify_metadata_topk_expand[
                    "page_table"
                ][: bs * self.speculative_num_draft_tokens]

                self.target_verify_metadata_topk_normal[bs] = metadata
                self.target_verify_metadata_topk_expand[bs] = metadata_expand

                # Initialize extra metadata for KLX flash attention (required for TARGET_VERIFY mode with topk > 1)
                metadata.extra_attn_metadata.cu_seqlens_q_cpu = metadata.cu_seqlens_q.cpu()
                # Use pre-allocated buffers so CUDA graph captures the correct memory address.
                metadata.extra_attn_metadata.host_context_len_tensor = (
                    self.target_verify_metadata_topk_normal["host_context_len_tensor"][:bs]
                )
                metadata.extra_attn_metadata.context_len_tensor = (
                    self.target_verify_metadata_topk_normal["context_len_tensor"][:bs]
                )
                metadata.extra_attn_metadata.host_context_len_tensor.copy_(
                    (seq_lens.cpu() + self.speculative_num_draft_tokens).int()
                )
                metadata.extra_attn_metadata.context_len_tensor.copy_(
                    (seq_lens + self.speculative_num_draft_tokens).int()
                )
                # Also initialize expand metadata buffers for CUDA graph capture
                expand_bs = bs * self.speculative_num_draft_tokens
                metadata_expand.extra_attn_metadata.host_context_len_tensor = (
                    self.target_verify_metadata_topk_expand["host_context_len_tensor"][:expand_bs]
                )
                metadata_expand.extra_attn_metadata.context_len_tensor = (
                    self.target_verify_metadata_topk_expand["context_len_tensor"][:expand_bs]
                )
                metadata_expand.extra_attn_metadata.host_context_len_tensor.copy_(
                    (seq_lens.cpu() + self.speculative_num_draft_tokens).int().repeat_interleave(
                        self.speculative_num_draft_tokens
                    )
                )
                metadata_expand.extra_attn_metadata.context_len_tensor.copy_(
                    (seq_lens + self.speculative_num_draft_tokens).int().repeat_interleave(
                        self.speculative_num_draft_tokens
                    )
                )

                if self.has_swa:
                    metadata_swa = KunlunAttentionMetadata()
                    metadata_swa.cache_seqlens_int32 = (
                        self.target_verify_metadata_topk_swa["cache_seqlens"][
                            : bs * self.speculative_num_draft_tokens
                        ]
                    )
                    metadata_swa.max_seq_len_q = 1
                    metadata_swa.cu_seqlens_q = self.target_verify_metadata_topk_swa[
                        "cu_seqlens_q"
                    ][: bs * self.speculative_num_draft_tokens + 1]
                    metadata_swa.cu_seqlens_k = self.target_verify_metadata_topk_swa[
                        "cu_seqlens_k"
                    ][: bs * self.speculative_num_draft_tokens + 1]

                    metadata_swa.page_table = self.target_verify_metadata_topk_swa[
                        "page_table"
                    ][: bs * self.speculative_num_draft_tokens]
                    self.target_verify_metadata_topk_swa[bs] = metadata_swa
                    metadata.swa_spec_metadata = metadata_swa

        elif forward_mode.is_draft_extend_v2():
            metadata.cache_seqlens_int32 = self.draft_extend_metadata["cache_seqlens"][
                :bs
            ]
            metadata.cache_seqlens_int32.copy_(seq_lens)

            num_tokens_per_bs = num_tokens // bs
            metadata.max_seq_len_q = num_tokens_per_bs
            metadata.max_seq_len_k = seq_lens.max().item()

            metadata.cu_seqlens_q = torch.arange(
                0,
                bs * num_tokens_per_bs + 1,
                num_tokens_per_bs,
                dtype=torch.int32,
                device=device,
            )

            metadata.cu_seqlens_k = self.draft_extend_metadata["cu_seqlens_k"][
                : (bs + 1)
            ]
            metadata.page_table = self.draft_extend_metadata["page_table"][:bs, :]

            if self.use_sliding_window_kv_pool:
                metadata.swa_page_table = self.draft_extend_metadata["swa_page_table"][
                    :bs, :
                ]

            # Initialize extra metadata for KLX flash attention (required for DRAFT_EXTEND mode).
            # context_len_tensor reuses cache_seqlens_int32 (same values, same pre-allocated buffer).
            # host_context_len_tensor uses a pre-allocated CPU buffer from draft_extend_metadata.
            # Both follow the copy_()-on-replay pattern to satisfy CUDA graph memory address constraints.
            metadata.extra_attn_metadata.cu_seqlens_q_cpu = metadata.cu_seqlens_q.cpu()
            metadata.extra_attn_metadata.context_len_tensor = metadata.cache_seqlens_int32
            metadata.extra_attn_metadata.host_context_len_tensor = (
                self.draft_extend_metadata["host_context_len_tensor"][:bs]
            )
            metadata.extra_attn_metadata.host_context_len_tensor.copy_(seq_lens.cpu().int())
            # 在 metadata.extra_attn_metadata.host_context_len_tensor.copy_(seq_lens.cpu().int()) 之后添加:
            metadata.extra_attn_metadata.kv_lod_cpu = torch.zeros(bs + 1, dtype=torch.int32, device="cpu")
            metadata.extra_attn_metadata.kv_lod_cpu[1:] = seq_lens.cpu().to(torch.int32).cumsum(dim=0)
            metadata.extra_attn_metadata.kv_lod_xpu = metadata.extra_attn_metadata.kv_lod_cpu.to(device)

            self.draft_extend_metadata[bs] = metadata

        if encoder_lens is not None:
            encoder_bs = encoder_lens.numel()
            metadata.encoder_lens_int32 = self.encoder_metadata["encoder_lens_int32"][
                :encoder_bs
            ]
            metadata.encoder_cu_seqlens_k = self.encoder_metadata[
                "encoder_cu_seqlens_k"
            ][: (encoder_bs + 1)]

            metadata.encoder_page_table = self.encoder_metadata["encoder_page_table"][
                :bs, :
            ]

        # Bind a static SWA write-loc buffer slice so the captured graph has a
        # stable address; replay refills it from the live out_cache_loc.
        if self.use_sliding_window_kv_pool:
            metadata.swa_out_cache_loc = self.swa_out_cache_loc_buf[:num_tokens]

        self.forward_metadata = metadata
        self.forward_metadata_spec_decode_expand = metadata_expand

    def init_forward_metadata_replay_cuda_graph(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_sum: int,
        encoder_lens: Optional[torch.Tensor],
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        seq_lens_cpu: Optional[torch.Tensor],
        out_cache_loc: Optional[torch.Tensor] = None,
    ):
        """Initialize forward metadata for replaying CUDA graph."""
        seq_lens = seq_lens[:bs]
        seq_lens_cpu = seq_lens_cpu[:bs]
        req_pool_indices = req_pool_indices[:bs]
        device = seq_lens.device

        # Refill the static SWA write-loc buffer from the live out_cache_loc so
        # the captured graph's bound view points at the correct SWA targets.
        if self.use_sliding_window_kv_pool and out_cache_loc is not None:
            n = out_cache_loc.shape[0]
            self.swa_out_cache_loc_buf[n:].zero_()
            self.swa_out_cache_loc_buf[:n].copy_(
                self.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc)
            )
        metadata = None
        metadata_expand = None

        if forward_mode.is_decode_or_idle():

            if spec_info is not None:
                # Draft Decode
                if self.topk <= 1:
                    # When topk = 1, we use the normal decode metadata
                    metadata = self.decode_cuda_graph_metadata[bs]
                    max_len = seq_lens_cpu.max().item()
                    metadata.max_seq_len_k = max_len + self.speculative_step_id + 1
                    max_seq_pages = (
                        metadata.max_seq_len_k + self.page_size - 1
                    ) // self.page_size

                    normal_decode_set_metadata(
                        metadata.cache_seqlens_int32,
                        metadata.cu_seqlens_k,
                        metadata.page_table,
                        self.req_to_token,
                        req_pool_indices,
                        self.decode_cuda_graph_metadata["strided_indices"],
                        max_seq_pages,
                        seq_lens,
                        self.speculative_step_id + 1,
                        self.page_size,
                        metadata.swa_page_table,
                        (
                            self.token_to_kv_pool
                            if self.use_sliding_window_kv_pool
                            else None
                        ),
                    )

                else:
                    # When top k > 1, we need two specific draft decode metadata, and then merge states
                    # 1. The first half of metadata for prefix tokens
                    metadata = self.draft_decode_metadata_topk_normal[bs]
                    if self.page_size > 1:
                        # First attention handles seq_lens - last_page_lens if page size > 1.
                        last_page_lens = seq_lens % self.page_size
                        seq_lens = seq_lens - last_page_lens
                    metadata.cache_seqlens_int32.copy_(seq_lens)
                    # metadata.max_seq_len_q = self.topk, already set in capture
                    # metadata.cu_seqlens_q already set in capture
                    # metadata.cu_seqlens_k is not needed

                    metadata.max_seq_len_k = seq_lens_cpu.max().item()
                    max_seq_pages = (
                        metadata.max_seq_len_k + self.page_size - 1
                    ) // self.page_size
                    strided_indices = self.decode_cuda_graph_metadata["strided_indices"]
                    strided_indices = strided_indices[:max_seq_pages]
                    page_table = (
                        self.req_to_token[
                            req_pool_indices[:, None],  # shape [bs, 1]
                            strided_indices[None, :],  # shape [1, max_seq_pages]
                        ]
                        // self.page_size
                    )
                    metadata.page_table[:, :max_seq_pages].copy_(page_table)
                    # 2. The second half of metadata for draft tokens (per_batch_num_tokens = topk)
                    metadata_expand = self.draft_decode_metadata_topk_expand[bs]
                    decode_length = self.speculative_step_id + 1
                    # shape: [bs, num_steps, topk] -> [bs x topk, num_steps]
                    cache_loc = out_cache_loc.view(-1, self.speculative_num_steps)
                    if self.page_size > 1:
                        draft_decode_set_expand_metadata(
                            cache_seqlens_int32=metadata_expand.cache_seqlens_int32,
                            page_table=metadata_expand.page_table,
                            last_page_lens=last_page_lens,
                            decode_length=decode_length,
                            cache_loc=cache_loc,
                            topk=self.topk,
                            page_size=self.page_size,
                        )
                    else:
                        num_seqs = cache_loc.shape[0]
                        metadata_expand.page_table[:num_seqs, :decode_length].copy_(
                            cache_loc[:, :decode_length]
                        )
                # TODO: Handle local attention metadata for draft decode when llama4 eagle is supported
            else:
                # Normal Decode
                metadata = self.decode_cuda_graph_metadata[bs]
                max_len = seq_lens_cpu.max().item()
                max_seq_pages = (max_len + self.page_size - 1) // self.page_size
                metadata.max_seq_len_k = max_len

                metadata.extra_attn_metadata.host_context_len_tensor.copy_(seq_lens_cpu)
                metadata.extra_attn_metadata.context_len_tensor.copy_(seq_lens)
                normal_decode_set_metadata(
                    metadata.cache_seqlens_int32,
                    metadata.cu_seqlens_k,
                    metadata.page_table,
                    self.req_to_token,
                    req_pool_indices,
                    self.decode_cuda_graph_metadata["strided_indices"],
                    max_seq_pages,
                    seq_lens,
                    0,
                    self.page_size,
                    metadata.swa_page_table,
                    self.token_to_kv_pool if self.use_sliding_window_kv_pool else None,
                )

                self._maybe_update_local_attn_metadata_for_replay(
                    metadata,
                    bs,
                )
        elif forward_mode.is_target_verify():
            if self.topk <= 1:
                metadata = self.target_verify_metadata[bs]
                metadata.cache_seqlens_int32.copy_(
                    (seq_lens + self.speculative_num_draft_tokens)
                )

                metadata.max_seq_len_k = (
                    seq_lens_cpu.max().item() + self.speculative_num_draft_tokens
                )
                metadata.cu_seqlens_k[1:].copy_(
                    torch.cumsum(metadata.cache_seqlens_int32, dim=0, dtype=torch.int32)
                )
                max_seq_pages = (
                    metadata.max_seq_len_k + self.page_size - 1
                ) // self.page_size
                page_indices = self.req_to_token[
                    req_pool_indices[:, None],
                    self.decode_cuda_graph_metadata["strided_indices"][:max_seq_pages],
                ]
                if (
                    self.use_sliding_window_kv_pool
                    and metadata.swa_page_table is not None
                ):
                    swa_page_indices = (
                        self.token_to_kv_pool.translate_loc_from_full_to_swa(
                            page_indices
                        )
                    )
                    metadata.swa_page_table[:, :max_seq_pages].copy_(
                        swa_page_indices // self.page_size
                    )
                page_indices //= self.page_size
                metadata.page_table[:, :max_seq_pages].copy_(page_indices)

                # Update extra metadata for KLX flash attention (required for TARGET_VERIFY mode replay).
                # Must use copy_() to update the pre-allocated buffer in-place.
                # CUDA graph captures the buffer's memory address at capture time; assigning a new tensor (=)
                # would not update what the captured kernel reads.
                metadata.extra_attn_metadata.host_context_len_tensor.copy_(
                    (seq_lens_cpu + self.speculative_num_draft_tokens).int()
                )
                metadata.extra_attn_metadata.context_len_tensor.copy_(
                    (seq_lens + self.speculative_num_draft_tokens).int()
                )
            else:
                # When topk > 1, we need two specific target verify metadata, and then merge states
                # 1. The first half of metadata for prefix tokens
                metadata = self.target_verify_metadata_topk_normal[bs]
                metadata.cache_seqlens_int32.copy_(seq_lens)
                # metadata.max_seq_len_q = self.speculative_num_draft_tokens, already set in capture
                metadata.max_seq_len_k = seq_lens_cpu.max().item()
                # metadata.cu_seqlens_q already set in capture
                metadata.cu_seqlens_k[1:].copy_(
                    torch.cumsum(metadata.cache_seqlens_int32, dim=0, dtype=torch.int32)
                )
                max_seq_pages = (
                    metadata.max_seq_len_k + self.page_size - 1
                ) // self.page_size
                page_indices = self.req_to_token[
                    req_pool_indices[:, None],
                    self.decode_cuda_graph_metadata["strided_indices"][:max_seq_pages],
                ]
                page_indices //= self.page_size
                metadata.page_table[:, :max_seq_pages].copy_(page_indices)

                # 2. The second half of metadata for draft tokens (per_batch_num_tokens = topk)
                metadata_expand = self.target_verify_metadata_topk_expand[bs]

                # metadata_expand.max_seq_len_q = 1, already set in capture
                # metadata_expand.cu_seqlens_q already set in capture
                offsets = torch.arange(
                    self.speculative_num_draft_tokens, device=device
                ).unsqueeze(
                    0
                )  # shape: (1, self.speculative_num_draft_tokens)

                cols = offsets.expand(seq_lens.numel(), -1) + seq_lens.unsqueeze(1)
                cum_len = torch.nn.functional.pad(
                    torch.cumsum(
                        (
                            seq_lens + self.speculative_num_draft_tokens
                        ).repeat_interleave(self.speculative_num_draft_tokens),
                        dim=0,
                    ),
                    (1, 0),
                )[:-1]
                mask_extraction_indices = (
                    cols.repeat_interleave(self.speculative_num_draft_tokens, dim=0)
                    + cum_len[:, None]
                ).view(1, -1)
                # avoid extracting padded seq indices which will be out of boundary
                mask_extraction_indices[
                    :,
                    spec_info.positions.numel() * self.speculative_num_draft_tokens :,
                ].fill_(0)
                mask = spec_info.custom_mask[mask_extraction_indices].view(
                    -1, self.speculative_num_draft_tokens
                )  # (bsz * draft_num, draft_num)

                col_indices = offsets.expand(
                    mask.shape[0], self.speculative_num_draft_tokens
                )
                keys = torch.where(
                    mask,
                    col_indices,
                    col_indices + self.speculative_num_draft_tokens,
                )
                _, sort_order = torch.sort(keys, dim=1)

                non_masked_page_table = (
                    self.req_to_token[req_pool_indices, :]
                    .gather(1, cols)
                    .repeat_interleave(self.speculative_num_draft_tokens, dim=0)
                )  # (bsz, draft_num)

                metadata_expand.page_table.copy_(
                    non_masked_page_table.gather(1, sort_order)
                )
                metadata_expand.cache_seqlens_int32.copy_(mask.sum(dim=1))
                metadata_expand.cu_seqlens_k[1:].copy_(
                    torch.cumsum(
                        metadata_expand.cache_seqlens_int32,
                        dim=0,
                        dtype=torch.int32,
                    )
                )

                # Update extra metadata for KLX flash attention (required for TARGET_VERIFY mode replay with topk > 1).
                # Must use copy_() to update pre-allocated buffers in-place (CUDA graph pointer constraint).
                metadata.extra_attn_metadata.host_context_len_tensor.copy_(
                    (seq_lens_cpu + self.speculative_num_draft_tokens).int()
                )
                metadata.extra_attn_metadata.context_len_tensor.copy_(
                    (seq_lens + self.speculative_num_draft_tokens).int()
                )
                metadata_expand.extra_attn_metadata.host_context_len_tensor.copy_(
                    (seq_lens_cpu + self.speculative_num_draft_tokens).int().repeat_interleave(
                        self.speculative_num_draft_tokens
                    )
                )
                metadata_expand.extra_attn_metadata.context_len_tensor.copy_(
                    (seq_lens + self.speculative_num_draft_tokens).int().repeat_interleave(
                        self.speculative_num_draft_tokens
                    )
                )

                if self.has_swa:
                    metadata_swa = self.target_verify_metadata_topk_swa[bs]
                    self._init_sliding_window_attn_spec_metadata(
                        metadata, metadata_expand, metadata_swa
                    )

        elif forward_mode.is_draft_extend_v2():
            metadata = self.draft_extend_metadata[bs]
            # cache_seqlens_int32 IS context_len_tensor (same buffer); copy_() updates both.
            metadata.cache_seqlens_int32.copy_(seq_lens)
            metadata.extra_attn_metadata.host_context_len_tensor.copy_(seq_lens_cpu.int())

            metadata.max_seq_len_k = seq_lens_cpu.max().item()
            metadata.cu_seqlens_k[1:].copy_(
                torch.cumsum(metadata.cache_seqlens_int32, dim=0, dtype=torch.int32)
            )

            extend_seq_lens_tensor = getattr(spec_info, "extend_seq_lens_tensor", None)
            extend_seq_lens_cpu = getattr(spec_info, "extend_seq_lens_cpu", None)
            if extend_seq_lens_tensor is not None:
                extend_seq_lens = extend_seq_lens_tensor.to(torch.int32)
            elif extend_seq_lens_cpu is not None:
                extend_seq_lens = torch.as_tensor(
                    extend_seq_lens_cpu,
                    dtype=torch.int32,
                    device=device,
                )
            else:
                default_extend = getattr(
                    spec_info, "num_tokens_per_req", self.speculative_num_steps + 1
                )
                extend_seq_lens = torch.full(
                    (bs,), default_extend, dtype=torch.int32, device=device
                )
                extend_seq_lens_cpu = [default_extend] * bs

            if extend_seq_lens_cpu:
                metadata.max_seq_len_q = int(max(extend_seq_lens_cpu))
            else:
                metadata.max_seq_len_q = getattr(
                    spec_info, "num_tokens_per_req", self.speculative_num_steps + 1
                )

            metadata.cu_seqlens_q[1:].copy_(
                torch.cumsum(extend_seq_lens, dim=0, dtype=torch.int32)
            )

            max_seq_pages = (
                metadata.max_seq_len_k + self.page_size - 1
            ) // self.page_size
            page_indices = self.req_to_token[
                req_pool_indices[:, None],
                self.draft_extend_metadata["strided_indices"][:max_seq_pages],
            ]
            if self.use_sliding_window_kv_pool and metadata.swa_page_table is not None:
                swa_page_indices = self.token_to_kv_pool.translate_loc_from_full_to_swa(
                    page_indices
                )
                metadata.swa_page_table[:, :max_seq_pages].copy_(
                    swa_page_indices // self.page_size
                )
            metadata.page_table[:, :max_seq_pages].copy_(page_indices // self.page_size)

        if encoder_lens is not None:
            # Only support encoder size 1 for now
            metadata.encoder_max_seq_len_k = encoder_lens[0]
            metadata.encoder_lens_int32.copy_(encoder_lens[:1])
            metadata.encoder_cu_seqlens_k[1:].copy_(
                torch.cumsum(metadata.encoder_lens_int32, dim=0, dtype=torch.int32)
            )

            metadata.encoder_page_table[:, : metadata.encoder_max_seq_len_k].copy_(
                self.req_to_token[req_pool_indices, : metadata.encoder_max_seq_len_k]
            )

            # Update the regular page table
            page_table = self.req_to_token[
                req_pool_indices,
                metadata.encoder_max_seq_len_k : (
                    metadata.encoder_max_seq_len_k + metadata.max_seq_len_k
                ),
            ]
            metadata.page_table[:, : metadata.max_seq_len_k].copy_(page_table)

        self.forward_metadata = metadata
        self.forward_metadata_spec_decode_expand = metadata_expand

    def get_cuda_graph_seq_len_fill_value(self):
        """Get the fill value for sequence length in CUDA graph."""
        return 1

    def _maybe_init_local_attn_metadata(
        self, forwardbatch: ForwardBatch, metadata: FlashAttentionMetadata, device
    ):
        """Centralized utility to initialize local_attn_metadata if chunked attention is enabled."""
        if not self.has_local_attention:
            metadata.local_attn_metadata = None
            return

        cu_seqlens_q = metadata.cu_seqlens_q
        cache_seqlens_int32 = metadata.cache_seqlens_int32
        if self.use_sliding_window_kv_pool:
            page_table = self.token_to_kv_pool.translate_loc_from_full_to_swa(
                metadata.page_table
            )
        else:
            page_table = metadata.page_table
        if cu_seqlens_q is None or cache_seqlens_int32 is None or page_table is None:
            metadata.local_attn_metadata = None
            return

        cu_seqlens_q_np = cu_seqlens_q.cpu().numpy()
        seq_lens_np = cache_seqlens_int32.cpu().numpy()
        (
            seqlens_q_local_np,
            cu_seqlens_q_local_np,
            seqlens_k_local_np,
            block_table_local,
        ) = make_local_attention_virtual_batches(
            self.attention_chunk_size,
            cu_seqlens_q_np,
            seq_lens_np,
            page_table,
            self.page_size,
        )

        local_metadata = FlashAttentionMetadata.LocalAttentionMetadata(
            local_query_start_loc=torch.from_numpy(cu_seqlens_q_local_np).to(device),
            local_seqused_k=torch.from_numpy(seqlens_k_local_np).to(device),
            local_block_table=block_table_local.to(device),
            local_max_query_len=int(seqlens_q_local_np.max()),
            local_max_seq_len=int(seqlens_k_local_np.max()),
        )
        metadata.local_attn_metadata = local_metadata

    def _maybe_update_local_attn_metadata_for_capture(
        self, metadata: FlashAttentionMetadata, bs: int
    ):
        """Update local attention metadata during CUDA graph capture phase.

        This method calculates the exact buffer sizes needed for local attention metadata
        during the CUDA graph capture phase, optimizing memory usage by creating views of
        pre-allocated buffers with exactly the sizes needed.
        """
        if not self.has_local_attention:
            return

        seq_lens_capture = metadata.cache_seqlens_int32
        max_seq_len = int(seq_lens_capture.max().item())
        page_table_capture = metadata.page_table

        cu_seqlens_q_np = metadata.cu_seqlens_q.cpu().numpy()
        seqlens_np = seq_lens_capture.cpu().numpy()
        (
            seqlens_q_local_np,
            cu_seqlens_q_local_np,
            seqlens_k_local_np,
            block_table_local_np,
        ) = make_local_attention_virtual_batches(
            self.attention_chunk_size,
            cu_seqlens_q_np,
            seqlens_np,
            page_table_capture,
            self.page_size,
        )

        # Get exact dimensions from the calculation
        q_len = len(cu_seqlens_q_local_np)
        k_len = len(seqlens_k_local_np)
        b0 = block_table_local_np.shape[0] if block_table_local_np.shape[0] > 0 else bs
        b1 = block_table_local_np.shape[1] if block_table_local_np.shape[1] > 0 else 1

        # Create views of the pre-allocated buffers with exactly these sizes
        # This is the key optimization - we only use the memory we actually need
        local_query_start_loc = self.decode_cuda_graph_local_attn_metadata[
            "local_query_start_loc"
        ][:q_len]

        local_seqused_k = self.decode_cuda_graph_local_attn_metadata["local_seqused_k"][
            :k_len
        ]

        local_block_table = self.decode_cuda_graph_local_attn_metadata[
            "local_block_table"
        ][:b0, :b1]

        metadata.local_attn_metadata = FlashAttentionMetadata.LocalAttentionMetadata(
            local_query_start_loc=local_query_start_loc,
            local_seqused_k=local_seqused_k,
            local_block_table=local_block_table,
            local_max_query_len=1,
            local_max_seq_len=max_seq_len,
        )

    def _maybe_update_local_attn_metadata_for_replay(
        self,
        metadata: FlashAttentionMetadata,
        bs: int,
    ):
        """Update preallocated local attention metadata in-place before CUDA graph replay."""
        if not self.has_local_attention:
            return

        # Access preallocated buffers
        local_q_buf = self.decode_cuda_graph_local_attn_metadata[
            "local_query_start_loc"
        ]
        local_k_buf = self.decode_cuda_graph_local_attn_metadata["local_seqused_k"]
        local_block_buf = self.decode_cuda_graph_local_attn_metadata[
            "local_block_table"
        ]
        cu_seqlens_q = self.decode_cuda_graph_metadata["cu_seqlens_q"]

        # Create a modified version for local attention that only processes the last token
        # This mimics the normal decode pattern
        cu_seqlens_q = torch.arange(
            bs + 1, device=cu_seqlens_q.device, dtype=cu_seqlens_q.dtype
        )
        seqlens = metadata.cache_seqlens_int32[:bs]
        # Slice the page_table to match the batch size and actual sequence length
        # This serves three important purposes:
        # 1. Ensures we only process the actual batch size (bs) and not the maximum batch size
        # 2. Limits the sequence length to prevent processing padding tokens or garbage values
        # 3. Prevents zeros in the block table which can cause garbage output during replay
        #
        # Without this slicing, the pre-allocated page_table may contain zeros or invalid indices
        # beyond the actual sequence length, leading to incorrect attention calculations
        max_seq_len = int(seqlens.max().item())
        if self.use_sliding_window_kv_pool:
            sliced_page_table = self.token_to_kv_pool.translate_loc_from_full_to_swa(
                metadata.page_table[:bs, :max_seq_len]
            )
        else:
            sliced_page_table = metadata.page_table[:bs, :max_seq_len]

        cu_seqlens_q_np = cu_seqlens_q.cpu().numpy()
        seqlens_np = seqlens.cpu().numpy()
        (
            seqlens_q_local_np,
            cu_seqlens_q_local_np,
            seqlens_k_local_np,
            block_table_local,
        ) = make_local_attention_virtual_batches(
            self.attention_chunk_size,
            cu_seqlens_q_np,
            seqlens_np,
            sliced_page_table,
            self.page_size,
        )

        # Convert back to tensors
        device = local_q_buf.device
        cu_seqlens_q_local = torch.from_numpy(cu_seqlens_q_local_np).to(device)
        seqlens_k_local = torch.from_numpy(seqlens_k_local_np).to(device)
        block_table_local = block_table_local.to(device)
        # Get sizes
        q_len = cu_seqlens_q_local.shape[0]
        k_len = seqlens_k_local.shape[0]
        b0, b1 = block_table_local.shape

        # In-place updates into preallocated tensors and zero out the unused space
        local_q_buf[:q_len].copy_(cu_seqlens_q_local)
        local_q_buf[q_len:].fill_(0)
        local_k_buf[:k_len].copy_(seqlens_k_local)
        local_k_buf[k_len:].fill_(0)
        local_block_buf[:b0, :b1].copy_(block_table_local)
        local_block_buf[b0:, :].fill_(0)
        local_block_buf[:b0, b1:].fill_(0)

        if metadata.local_attn_metadata is not None:
            lam = metadata.local_attn_metadata
            lam.local_max_query_len = int(seqlens_q_local_np.max())
            lam.local_max_seq_len = int(seqlens_k_local_np.max())

    def _init_sliding_window_attn_spec_metadata(
        self,
        metadata: FlashAttentionMetadata,
        metadata_expand: FlashAttentionMetadata,
        metadata_swa: Optional[FlashAttentionMetadata] = None,
    ):
        # TODO: support page_size > 1 for swa spec
        # assert (
        #     self.page_size == 1
        # ), (
        #     "FlashAttention backend doesn't support topk > 1 speculative"
        #     "decoding with page size > 1 sliding window attention"
        # )

        cache_seqlens_int32 = (
            metadata.cache_seqlens_int32.repeat_interleave(
                self.speculative_num_draft_tokens
            )
            + metadata_expand.cache_seqlens_int32
        )
        cu_seqlens_k = torch.nn.functional.pad(
            torch.cumsum(cache_seqlens_int32, dim=0, dtype=torch.int32), (1, 0)
        )
        bs = cache_seqlens_int32.shape[0]
        page_table = (
            metadata.page_table.new_zeros(
                (bs, metadata.max_seq_len_k + metadata_expand.page_table.shape[1])
            )
            if metadata_swa is None
            else metadata_swa.page_table
        )

        prepare_swa_spec_page_table_triton(
            page_table,
            metadata.page_table,
            metadata_expand.page_table,
            metadata.cache_seqlens_int32,
            metadata_expand.cache_seqlens_int32,
            self.speculative_num_draft_tokens,
        )

        if metadata_swa is None:
            metadata_swa = KunlunAttentionMetadata()
            metadata_swa.max_seq_len_q = 1
            metadata_swa.cu_seqlens_q = metadata_expand.cu_seqlens_q
            metadata_swa.cache_seqlens_int32 = cache_seqlens_int32
            metadata_swa.cu_seqlens_k = cu_seqlens_k
            metadata_swa.page_table = page_table
        else:
            metadata_swa.cache_seqlens_int32.copy_(cache_seqlens_int32)
            metadata_swa.cu_seqlens_k.copy_(cu_seqlens_k)

        metadata.swa_spec_metadata = metadata_swa


@triton.jit
def _prepare_swa_spec_page_table_kernel(
    dst_ptr,
    src_a_ptr,
    src_b_ptr,
    seq_len_a_ptr,
    seq_len_b_ptr,
    dst_stride_m,
    dst_stride_n,
    a_stride_m,
    a_stride_n,
    b_stride_m,
    b_stride_n,
    LEN_A: tl.constexpr,
    LEN_B: tl.constexpr,
    REPEAT_STEP: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    idx_a = pid_m // REPEAT_STEP
    idx_b = pid_m
    seq_len_a = tl.load(seq_len_a_ptr + idx_a)
    seq_len_b = tl.load(seq_len_b_ptr + idx_b)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    total_len = seq_len_a + seq_len_b

    if pid_n * BLOCK_N >= total_len:
        return

    mask = offs_n < total_len
    dst = dst_ptr + pid_m * dst_stride_m + offs_n * dst_stride_n

    if (pid_n + 1) * BLOCK_N < seq_len_a:
        a_ptr = src_a_ptr + idx_a * a_stride_m + offs_n * a_stride_n
        a_mask = mask & (offs_n < LEN_A)
        val = tl.load(a_ptr, mask=a_mask, other=0)
        tl.store(dst, val, mask=mask)
    elif pid_n * BLOCK_N >= seq_len_a:
        offs_b = offs_n - seq_len_a
        b_ptr = src_b_ptr + idx_b * b_stride_m + offs_b * b_stride_n
        b_mask = mask & (offs_b < LEN_B)
        val = tl.load(b_ptr, mask=b_mask, other=0)
        tl.store(dst, val, mask=mask)
    else:
        # mixed part
        a_offs = offs_n
        a_mask = (a_offs < seq_len_a) & (a_offs < LEN_A)
        a_ptr = src_a_ptr + idx_a * a_stride_m + a_offs * a_stride_n
        a_val = tl.load(a_ptr, mask=a_mask, other=0)

        b_offs = offs_n - seq_len_a
        b_mask = (b_offs >= 0) & (b_offs < seq_len_b) & (b_offs < LEN_B)
        b_ptr = src_b_ptr + idx_b * b_stride_m + b_offs * b_stride_n
        b_val = tl.load(b_ptr, mask=b_mask, other=0)

        result = tl.where(offs_n < seq_len_a, a_val, b_val)
        tl.store(dst, result, mask=mask)


def prepare_swa_spec_page_table_triton(
    page_table_dst: torch.Tensor,
    page_table_a: torch.Tensor,
    page_table_b: torch.Tensor,  # expand page table
    seq_len_a: torch.Tensor,
    seq_len_b: torch.Tensor,  # expand seq lens
    speculative_num_draft_tokens: int,
):
    """prepare_swa_spec_page_table_triton"""
    # concat page_table and expand page_table by kv seq length
    bs = seq_len_a.numel()
    bs_expand = seq_len_b.numel()
    assert bs_expand == bs * speculative_num_draft_tokens

    LEN_A = page_table_a.shape[1]
    LEN_B = page_table_b.shape[1]
    LEN_OUT = LEN_A + LEN_B
    REPEAT_STEP = speculative_num_draft_tokens
    BLOCK_N = 256

    grid = (bs_expand, triton.cdiv(LEN_OUT, BLOCK_N))
    _prepare_swa_spec_page_table_kernel[grid](
        page_table_dst,
        page_table_a,
        page_table_b,
        seq_len_a,
        seq_len_b,
        page_table_dst.stride(0),
        page_table_dst.stride(1),
        page_table_a.stride(0),
        page_table_a.stride(1),
        page_table_b.stride(0),
        page_table_b.stride(1),
        LEN_A=LEN_A,
        LEN_B=LEN_B,
        REPEAT_STEP=REPEAT_STEP,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )


class KunlunFlashAttentionMultiStepBackend:

    """FlashAttentionMultiStepBackend"""
    def __init__(
        self, model_runner: ModelRunner, topk: int, speculative_num_steps: int
    ):
        self.model_runner = model_runner
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.attn_backends = []
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends.append(
                KunlunAttentionBackend(
                    model_runner,
                    speculative_step_id=i,
                    topk=self.topk,
                    speculative_num_steps=self.speculative_num_steps,
                )
            )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """init_forward_metadata"""
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_forward_metadata(forward_batch)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        """init_cuda_graph_state"""
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_cuda_graph_state(max_bs, max_num_tokens)

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        """0.5.14 draft CUDA-graph metadata entry point.

        The draft worker always runs DECODE-mode multi-step graphs. Delegate to
        each per-step KunlunAttentionBackend via the legacy capture/replay
        bodies, forcing ForwardMode.DECODE as the original code did.
        """
        assert forward_batch.spec_info is not None
        assert forward_batch.spec_info.is_draft_input()
        bs = forward_batch.batch_size
        for i in range(self.speculative_num_steps - 1):
            if in_capture:
                self.attn_backends[i].init_forward_metadata_capture_cuda_graph(
                    bs,
                    bs * self.topk,
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens,
                    encoder_lens=forward_batch.encoder_lens,
                    forward_mode=ForwardMode.DECODE,
                    spec_info=forward_batch.spec_info,
                )
            else:
                self.attn_backends[i].init_forward_metadata_replay_cuda_graph(
                    bs,
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens,
                    forward_batch.seq_lens_sum,
                    encoder_lens=forward_batch.encoder_lens,
                    forward_mode=ForwardMode.DECODE,
                    spec_info=forward_batch.spec_info,
                    seq_lens_cpu=forward_batch.seq_lens_cpu,
                    out_cache_loc=getattr(forward_batch, "out_cache_loc", None),
                )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        """No-op: metadata built host-side in out_graph."""
        pass

    def init_forward_metadata_capture_cuda_graph(
        self,
        forward_batch: ForwardBatch,
    ):
        """init_forward_metadata_capture_cuda_graph"""
        assert forward_batch.spec_info is not None
        assert forward_batch.spec_info.is_draft_input()

        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_forward_metadata_capture_cuda_graph(
                forward_batch.batch_size,
                forward_batch.batch_size * self.topk,
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                encoder_lens=forward_batch.encoder_lens,
                forward_mode=ForwardMode.DECODE,
                spec_info=forward_batch.spec_info,
            )

    def init_forward_metadata_replay_cuda_graph(
        self, forward_batch: ForwardBatch, bs: int
    ):
        """init_forward_metadata_replay_cuda_graph"""
        assert forward_batch.spec_info is not None
        assert forward_batch.spec_info.is_draft_input()

        for i in range(self.speculative_num_steps - 1):
            # TODO: incrementally update the metadata for the later steps,
            # so that they do not need to recompute everything from scratch.
            self.attn_backends[i].init_forward_metadata_replay_cuda_graph(
                bs,
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                forward_batch.seq_lens_sum,
                encoder_lens=forward_batch.encoder_lens,
                forward_mode=ForwardMode.DECODE,
                spec_info=forward_batch.spec_info,
                seq_lens_cpu=forward_batch.seq_lens_cpu,
                out_cache_loc=forward_batch.out_cache_loc,
            )


# @torch.compile(dynamic=True, backend=get_compiler_backend())
# TODO: fuse these kernels
# NOTE: torch.compile makes it slower in speculative decoding
def normal_decode_set_metadata(
    cache_seqlens_int32: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    page_table: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    strided_indices: torch.Tensor,
    max_seq_pages: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_len_delta: int,
    page_size: int,
    swa_page_table: Optional[torch.Tensor] = None,
    token_to_kv_pool: Optional[SWAKVPool] = None,
):
    """normal_decode_set_metadata"""
    cache_seqlens_int32.copy_(seq_lens + seq_len_delta)
    cu_seqlens_k[1:].copy_(torch.cumsum(cache_seqlens_int32, dim=0, dtype=torch.int32))
    page_indices = req_to_token[
        req_pool_indices[:, None],
        strided_indices[:max_seq_pages][None, :],
    ]
    page_table[:, :max_seq_pages].copy_(page_indices // page_size)

    if swa_page_table is not None and token_to_kv_pool is not None:
        assert isinstance(token_to_kv_pool, SWAKVPool)
        swa_page_indices = token_to_kv_pool.translate_loc_from_full_to_swa(page_indices)
        swa_page_table[:, :max_seq_pages].copy_(swa_page_indices // page_size)


@torch.compile(dynamic=True, backend=get_compiler_backend())
def draft_decode_set_expand_metadata(
    cache_seqlens_int32: torch.Tensor,  # Modifies
    page_table: torch.Tensor,  # Modifies
    last_page_lens: torch.Tensor,
    decode_length: int,
    cache_loc: torch.Tensor,
    topk: int,
    page_size: int,
):
    """draft_decode_set_expand_metadata"""
    expanded_last_page_lens = last_page_lens.repeat_interleave(topk)
    cache_seqlens_int32.copy_(decode_length + expanded_last_page_lens)
    cache_loc = (cache_loc // page_size).to(torch.int32)
    if cache_loc.dim() == 1:
        cache_loc = cache_loc.unsqueeze(0)
    # Vectorized torch.unique_consecutive: track value change points then scatter
    mask = torch.ones_like(cache_loc, dtype=torch.bool)
    mask[:, 1:] = cache_loc[:, 1:] != cache_loc[:, :-1]
    positions = mask.cumsum(dim=1) - 1
    num_seqs = cache_loc.shape[0]
    page_table[:num_seqs, :].scatter_(1, positions, cache_loc)


FlashAttentionMetadata = KunlunAttentionMetadata
FlashAttentionBackend = KunlunAttentionBackend
FlashAttentionMultiStepBackend = KunlunFlashAttentionMultiStepBackend
