"""Kunlun hooks for ``sglang.kernels.ops.moe.eplb_map_record``.

The logical-to-physical map and the load histogram are one Triton kernel
upstream. Kunlun has no Triton backend, so the same computation runs on the
host in torch.
"""

from __future__ import annotations

from typing import Optional

import torch
from sglang.srt.plugins.hook_registry import HookType, plugin_hook


def _map_record_hist_torch(
    topk_ids: torch.Tensor,
    load_buffer: torch.Tensor,
    *,
    dispatch: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
) -> None:
    """Same semantics as the Triton kernel, on the host.

    XMLIR's int scatter_add_ / add and boolean indexing are unreliable on
    device, and recording is a one-off statistics run so the sync is
    acceptable.
    """
    num_physical = load_buffer.numel()
    num_logical = dispatch.numel() if dispatch is not None else num_physical
    top_k = topk_ids.shape[-1]
    # Work on the flat ids: topk_ids may have any leading shape.
    ids = topk_ids.reshape(-1).cpu().to(torch.int64)
    dispatch_cpu = dispatch.cpu().to(torch.int64) if dispatch is not None else None
    valid_logical = (ids >= 0) & (ids < num_logical)
    safe_logical = ids.clamp(min=0, max=num_logical - 1)
    physical_id = dispatch_cpu[safe_logical] if dispatch_cpu is not None else ids
    if output is not None:
        out_ids = torch.where(valid_logical, physical_id, ids).reshape(output.shape)
        output.copy_(out_ids.to(output.dtype).to(output.device))
    valid_row = valid_logical
    if num_token_non_padded is not None:
        n = int(num_token_non_padded.reshape(-1)[0])
        valid_row &= torch.arange(ids.numel()) // top_k < n
    in_range = valid_row & (physical_id >= 0) & (physical_id < num_physical)
    binned = physical_id.masked_fill(~in_range, num_physical)
    counts = torch.bincount(binned, minlength=num_physical + 1)[:num_physical]
    load_buffer.copy_((load_buffer.cpu() + counts).to(load_buffer.dtype))


@plugin_hook(
    "sglang.kernels.ops.moe.eplb_map_record._launch_map_record_hist",
    type=HookType.AROUND,
)
def eplb_map_record_hist_kunlun(original_fn, topk_ids, load_buffer, **kwargs):
    """Use the torch path on devices without a Triton backend (XPU)."""
    from sglang.srt.platforms import current_platform

    if current_platform.is_cuda_alike():
        return original_fn(topk_ids, load_buffer, **kwargs)
    return _map_record_hist_torch(topk_ids, load_buffer, **kwargs)
