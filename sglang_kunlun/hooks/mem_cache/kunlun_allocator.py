"""Kunlun paged KV pool allocator selected by platform factory.

Main-line ``SWATokenToKVPoolAllocator`` now uses
``current_platform.get_paged_allocator_cls()`` for OOT platforms, so allocator
customization can be expressed as a subclass instead of REPLACE hooks.
"""

from __future__ import annotations

import torch

from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.utils import get_num_new_pages
from sglang.srt.utils import get_bool_env_var, next_power_of_2

# Correctness A/B switch.  When enabled, every alloc_extend reads the kernel's
# packed page count back (device->host sync) and compares it against the CPU
# count that we advance free_pages with.  The first mismatch raises, so an
# inconsistent run fails loudly instead of silently double-allocating pages.
# This costs one sync per allocation: use it for a correctness bench only, not
# for performance runs.
_ALLOC_PAGE_CHECK = get_bool_env_var("SGLANG_KUNLUN_ALLOC_PAGE_CHECK", "false")
_page_check_count = 0


def _alloc_extend_kunlun_xdnn(
    page_size,
    free_pages,
    prefix_lens,
    seq_lens,
    last_loc,
    extend_num_tokens,
):
    """xdnn fast path."""
    from torch_xmlir.nn.alloc_extend import Alloc_extend

    op = Alloc_extend()
    if last_loc.dtype != torch.int64:
        last_loc = last_loc.to(torch.int64)
    if prefix_lens.dtype != torch.int64:
        prefix_lens = prefix_lens.to(torch.int64)
    if seq_lens.dtype != torch.int64:
        seq_lens = seq_lens.to(torch.int64)
    out_indices, origin_num_new_pages = op(
        prefix_lens,
        seq_lens,
        last_loc,
        free_pages,
        page_size,
        extend_num_tokens,
    )
    out_indices = out_indices.to(torch.int32)
    return out_indices, origin_num_new_pages


def _alloc_extend_kunlun_kernel(
    page_size,
    free_pages,
    prefix_lens,
    seq_lens,
    last_loc,
    extend_num_tokens,
):
    """xspeedgate_ops kernel path."""
    bs = prefix_lens.shape[0]
    if prefix_lens.dtype != torch.int64:
        prefix_lens = prefix_lens.to(torch.int64)
    if seq_lens.dtype != torch.int64:
        seq_lens = seq_lens.to(torch.int64)
    if last_loc.dtype != torch.int64:
        last_loc = last_loc.to(torch.int64)
    out_indices = torch.zeros(extend_num_tokens, dtype=torch.int64, device="cuda")
    ret_value = torch.zeros(1, dtype=torch.int64, device="cuda")
    torch.ops.xspeedgate_ops.alloc_extend(
        prefix_lens,
        seq_lens,
        last_loc,
        free_pages,
        bs,
        page_size,
        extend_num_tokens,
        out_indices,
        ret_value,
    )
    return out_indices, ret_value


def _alloc_extend_kunlun_torch(
    page_size,
    free_pages,
    prefix_lens,
    seq_lens,
    last_loc,
    extend_num_tokens,
):
    """Torch reference path, sharing the port of upstream's alloc_extend contract."""
    from sglang_kunlun.kernels.kernel_ops import _dsv4_alloc_extend_torch

    out_indices = torch.zeros(
        extend_num_tokens, dtype=torch.int64, device=free_pages.device
    )
    _dsv4_alloc_extend_torch(
        prefix_lens, seq_lens, last_loc, free_pages, out_indices, page_size
    )
    pages_after = -(-seq_lens.to(torch.int64) // page_size)
    pages_before = -(-prefix_lens.to(torch.int64) // page_size)
    num_new_pages = (pages_after - pages_before).clamp_min(0).sum().to(torch.int64)
    # alloc_extend packs the page count into the high half of the returned scalar.
    # Keep it on device: the caller no longer reads it back on the hot path.
    return out_indices, (num_new_pages << 32).reshape(1)


def _select_alloc_extend_func():
    if get_bool_env_var("DSV4_TORCH_ALLOC_EXTEND", "false"):
        return _alloc_extend_kunlun_torch
    if get_bool_env_var("USE_FAST_ALLOC_EXTEND_KUNLUN", "true"):
        return _alloc_extend_kunlun_xdnn
    return _alloc_extend_kunlun_kernel


class KunlunPagedTokenToKVPoolAllocator(PagedTokenToKVPoolAllocator):
    """Kunlun allocator using xspeedgate_ops/xdnn-backed allocation kernels."""

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: int = None,
    ):
        """Allocate pages for extend tokens using the selected backend kernel.

        ``num_new_pages`` (0.5.22): ``SWATokenToKVPoolAllocator.alloc_extend``
        now computes the exact page count once on the CPU tensors and passes it
        to both leaf allocators, so the parameter has to exist here -- without it
        every extend batch dies with "unexpected keyword argument". It is used
        the way upstream uses it: as the pre-launch depth check, because both the
        Triton and the native allocator read past ``free_pages`` when the pool is
        too shallow. The CPU-side count is also the authority for how many pages
        are actually consumed below: it uses the same formula as the kernel, and
        reading the kernel's packed count back would force a device->host sync
        (~14ms on XPU) that waits for the in-flight forward.
        """
        global _page_check_count
        if self.debug_mode:
            assert torch.all(
                (last_loc + 1) % self.page_size == prefix_lens % self.page_size
            )

        if extend_num_tokens == 0:
            return torch.empty((0,), dtype=torch.int64, device=self.device)

        bs = len(prefix_lens)
        if self.need_sort and extend_num_tokens // self.page_size + bs + 1 > len(
            self.free_pages
        ):
            self.merge_and_sort_free()

        if num_new_pages is None:
            # Upstream keeps this optional; several leaf allocators call
            # alloc_extend without it, so compute it here from the CPU lens.
            num_new_pages = get_num_new_pages(
                seq_lens=seq_lens_cpu,
                page_size=self.page_size,
                prefix_lens=prefix_lens_cpu,
            )
        elif self.debug_mode:
            # SGLANG_DEBUG_MEMORY_POOL: the caller's page size must match ours,
            # otherwise it would advance free_pages by the wrong amount.
            leaf_num_new_pages = get_num_new_pages(
                seq_lens=seq_lens_cpu,
                page_size=self.page_size,
                prefix_lens=prefix_lens_cpu,
            )
            assert num_new_pages == leaf_num_new_pages, (
                f"alloc_extend page count mismatch vs CPU lens: "
                f"caller={num_new_pages} leaf={leaf_num_new_pages} "
                f"page_size={self.page_size}"
            )
        if self.debug_mode:
            # The CPU formula below counts ceil(seq)-ceil(prefix) per request
            # without clamping; the kernels clamp at 0.  These two invariants
            # (seq >= prefix and extend_num_tokens == sum(seq-prefix)) are what
            # make the CPU count equal the kernel's packed count.
            assert bool((seq_lens_cpu >= prefix_lens_cpu).all()), (
                "alloc_extend requires seq_lens >= prefix_lens"
            )
            assert extend_num_tokens == int((seq_lens_cpu - prefix_lens_cpu).sum()), (
                f"alloc_extend extend_num_tokens={extend_num_tokens} != "
                f"sum(seq-prefix)={int((seq_lens_cpu - prefix_lens_cpu).sum())}"
            )
        if num_new_pages > len(self.free_pages):
            return None

        alloc_fn = _select_alloc_extend_func()
        out_indices, origin_num_new_pages = alloc_fn(
            self.page_size,
            self.free_pages,
            prefix_lens,
            seq_lens,
            last_loc,
            extend_num_tokens,
        )

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        if self.debug_mode or _ALLOC_PAGE_CHECK:
            # Cross-check the kernel's packed count against the CPU-side count
            # that free_pages is advanced with.  SGLANG_KUNLUN_ALLOC_PAGE_CHECK=1
            # runs this outside debug mode (one device->host sync per call).
            kernel_pages = int(origin_num_new_pages.item()) >> 32
            if kernel_pages != num_new_pages:
                raise RuntimeError(
                    "[SGLANG_KUNLUN_ALLOC_PAGE_CHECK] page count mismatch: "
                    f"kernel={kernel_pages} cpu={num_new_pages} "
                    f"page_size={self.page_size} "
                    f"extend_num_tokens={extend_num_tokens} "
                    f"prefix_lens_cpu={prefix_lens_cpu.tolist()[:16]} "
                    f"seq_lens_cpu={seq_lens_cpu.tolist()[:16]}"
                )
            _page_check_count += 1
            if _page_check_count in (1, 100, 1000, 10000) or _page_check_count % 50000 == 0:
                # print (not logging) so it always lands in the scheduler log
                # even when the sglang_kunlun logger has no handler configured.
                print(
                    f"[ALLOC_PAGE_CHECK] {_page_check_count} comparisons passed "
                    f"(cpu={num_new_pages} kernel={kernel_pages})",
                    flush=True,
                )

        self.free_pages = self.free_pages[num_new_pages:]
        return out_indices

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
    ):
        """Allocate pages for decode tokens using the xspeedgate_ops kernel."""
        if self.debug_mode:
            assert torch.all(
                (last_loc + 2) % self.page_size == seq_lens % self.page_size
            )

        bs = len(seq_lens)
        if self.need_sort and bs > len(self.free_pages):
            self.merge_and_sort_free()

        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu,
            page_size=self.page_size,
            decode=True,
        )
        if num_new_pages > len(self.free_pages):
            self.merge_and_sort_free()
        if num_new_pages > len(self.free_pages):
            return None

        out_indices = torch.empty((bs,), dtype=torch.int64, device=self.device)
        if num_new_pages == 0:
            out_indices.copy_(last_loc + 1)
            return out_indices

        # The vendor kernel asserts ``last_loc_ptr must be int32``. The DSPARK
        # decode path happens to hand it int32, but 0.5.22's
        # ``SWATokenToKVPoolAllocator.alloc_decode`` passes the int64 full-layer
        # ``last_loc`` (and its int64 ``swa_last_loc`` translation), so a
        # non-speculative run died on the first decode step. Normalize here, the
        # same way the alloc_extend helpers above normalize their inputs.
        if last_loc.dtype != torch.int32:
            last_loc = last_loc.to(torch.int32)
        torch.ops.xspeedgate_ops.alloc_decode_kernel(
            seq_lens,
            last_loc,
            self.free_pages,
            out_indices,
            next_power_of_2(bs),
            self.page_size,
            bs,
        )

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu,
            page_size=self.page_size,
            decode=True,
        )
        if num_new_pages > len(self.free_pages):
            return None

        self.free_pages = self.free_pages[num_new_pages:]
        return out_indices
