"""Persistent SWA-tail descriptor tensors for ``alloc_extend_swa_tail``.


``alloc_extend_swa_tail`` rebuilt five descriptor tensors per call with
``torch.tensor(..., device=device)``.  On XPU that is a host->device copy that
lowers to copy_ + a stream synchronize, i.e. a host stall per disagg-decode
admission.  The values are tiny and constant apart from the seq length, so the
procedure keeps one set of buffers per allocator and rewrites only the two
varying entries with ``fill_`` (an async device kernel).

The body below is the upstream function verbatim; the only edits are the
module-level ``_swa_tail_lens`` helper (upstream: a method) and its call site.
"""

from __future__ import annotations

import torch

from sglang.srt.mem_cache.utils import get_num_new_pages
from sglang.srt.plugins.hook_registry import HookType, plugin_hook


def _swa_tail_lens(allocator, swa_tail_len: int):
    """Persistent descriptor tensors for ``alloc_extend_swa_tail``.

    Building them per call with ``torch.tensor(..., device=device)`` is a
    host->device copy; on XPU it lowers to copy_ + cudaStreamSynchronize and
    blocks on the in-flight forward.  The values are tiny and, apart from
    the seq length, constant, so allocate once and only rewrite the varying
    one with fill_ (an async device kernel, no host sync).

    Safe to reuse: the only callers are the disagg-decode preallocation
    paths, which run sequentially on the scheduler thread/stream, and the
    tensors are read (never written) by the allocator.
    """
    bufs = getattr(allocator, "_swa_tail_desc_bufs", None)
    if bufs is None:
        device = allocator.device
        bufs = (
            torch.zeros((1,), dtype=torch.int64, device=device),
            torch.zeros((1,), dtype=torch.int64),
            torch.empty((1,), dtype=torch.int64, device=device),
            torch.empty((1,), dtype=torch.int64),
            torch.full((1,), -1, dtype=torch.int64, device=device),
        )
        allocator._swa_tail_desc_bufs = bufs
    bufs[2].fill_(swa_tail_len)
    bufs[3].fill_(swa_tail_len)
    return bufs


def alloc_extend_swa_tail(
    self,
    prefix_lens: torch.Tensor,
    prefix_lens_cpu: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    last_loc: torch.Tensor,  # last_loc for full layers
    extend_num_tokens: int,
    swa_tail_len: int,
):
    """Allocate full KV for the whole extend and SWA KV only for the tail."""
    assert self.page_size > 1
    assert len(seq_lens_cpu) == 1, "SWA tail allocation currently supports bs=1"
    assert len(prefix_lens_cpu) == 1
    assert 0 <= swa_tail_len <= extend_num_tokens

    num_full_pages = get_num_new_pages(
        seq_lens=seq_lens_cpu, page_size=self.page_size, prefix_lens=prefix_lens_cpu
    )
    num_swa_pages = (swa_tail_len + self.page_size - 1) // self.page_size
    if not self.new_pages_available(num_full_pages, num_swa_pages):
        return None

    if self._swa_req_ring:
        # See alloc_extend: full KV only.
        return self.full_attn_allocator.alloc_extend(
            prefix_lens,
            prefix_lens_cpu,
            seq_lens,
            seq_lens_cpu,
            last_loc,
            extend_num_tokens,
            num_new_pages=num_full_pages,
        )

    alloc_full_indices = self.full_attn_allocator.alloc_extend(
        prefix_lens,
        prefix_lens_cpu,
        seq_lens,
        seq_lens_cpu,
        last_loc,
        extend_num_tokens,
        num_new_pages=num_full_pages,
    )
    assert alloc_full_indices is not None

    if swa_tail_len == 0:
        return alloc_full_indices

    (
        swa_prefix_lens,
        swa_prefix_lens_cpu,
        swa_seq_lens,
        swa_seq_lens_cpu,
        swa_last_loc,
    ) = _swa_tail_lens(self, swa_tail_len)

    alloc_swa_indices = self.swa_attn_allocator.alloc_extend(
        swa_prefix_lens,
        swa_prefix_lens_cpu,
        swa_seq_lens,
        swa_seq_lens_cpu,
        swa_last_loc,
        swa_tail_len,
        num_new_pages=num_swa_pages,
    )
    assert alloc_swa_indices is not None

    self.set_full_to_swa_mapping(
        alloc_full_indices[-swa_tail_len:], alloc_swa_indices
    )
    if swa_tail_len < extend_num_tokens:
        self.clear_full_to_swa_mapping(alloc_full_indices[:-swa_tail_len])
    return alloc_full_indices


plugin_hook(
    "sglang.srt.mem_cache.allocator.swa.SWATokenToKVPoolAllocator.alloc_extend_swa_tail",
    type=HookType.REPLACE,
)(alloc_extend_swa_tail)
