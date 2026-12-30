# Copyright (c) 2026 wubing101
# SPDX-License-Identifier: Apache-2.0

"""Kunlun fallback for BF16 Mamba state clearing."""

import torch
from sglang.srt.plugins.hook_registry import HookType, plugin_hook


@plugin_hook(
    "sglang.srt.mem_cache.memory_pool.MambaPool.clear_slots",
    type=HookType.AROUND,
)
def clear_mamba_slots_kunlun(original_fn, self, indices: torch.Tensor) -> None:
    """Clear BF16 pools on the forward stream without XMLIR's index_fill_."""
    from sglang.srt.platforms import current_platform

    if getattr(current_platform, "device_name", None) != "kunlun":
        return original_fn(self, indices)

    cache = self.mamba_cache
    if cache.temporal.dtype != torch.bfloat16 and all(
        conv.dtype != torch.bfloat16 for conv in cache.conv
    ):
        return original_fn(self, indices)

    # Match MambaPool.clear_slots, including resets for an empty selection.
    for sibling in self._slot_siblings:
        sibling.reset_slots(indices)
    if indices.numel() == 0:
        return

    # XMLIR lacks index_fill_ for BF16 with int64 indices. Assign directly
    # because zero_() on an advanced-indexed tensor would clear a copy.
    slots = indices.to(torch.int64)
    for conv in cache.conv:
        conv[:, slots] = 0
    if cache.temporal.numel():
        cache.temporal[:, slots] = 0
