# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun post-gather token reorder for interleaved context parallelism."""

import torch
from sglang.srt.plugins.hook_registry import plugin_hook


@plugin_hook(
    "sglang.srt.layers.cp.interleave.InterleaveCPStrategy._gather_interleaved_tensor",
    anchor="flat_indices = torch.arange(total_tokens, device=x.device)",
)
def reorder_gathered_rows(self, gathered, total_tokens, x):
    """Restore FP16 token order on device; otherwise use the upstream index path."""
    if gathered.is_cuda and gathered.dtype == torch.float16:
        return torch.ops.xspeedgate_ops.cp_round_robin_rerange(gathered, self.cp_size)[
            :total_tokens
        ]
    # Other layouts such as byte-packed FP8 KV keep the upstream index path.
    flat_indices = torch.arange(total_tokens, device=x.device)
