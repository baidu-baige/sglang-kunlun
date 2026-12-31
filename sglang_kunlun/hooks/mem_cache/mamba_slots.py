# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""REPLACE ``MambaPool._should_fuse_slot_ops`` to force the per-tensor fallback.

The fused conv-slot clear/copy path launches a raw CUDA-target Triton kernel
(``mamba_slot_fused._fused_slot_clear_kernel``) that this image's Triton build
cannot compile for Kunlun (``RuntimeError: 0 compatible backends for target
(cuda)``).  The upstream per-tensor indexing loop is numerically identical, so
the fused path is simply disabled; the Kunlun ``is_cuda`` tensor-compat flag
would otherwise wrongly select it.
"""

from __future__ import annotations

from sglang.srt.plugins.hook_registry import HookType, plugin_hook


@plugin_hook(
    "sglang.srt.mem_cache.memory_pool.MambaPool._should_fuse_slot_ops",
    type=HookType.REPLACE,
)
def mamba_pool_should_fuse_slot_ops_kunlun(self) -> bool:
    """Force the per-tensor slot clear/copy fallback (always False).

    The fused conv-slot path launches a CUDA-target Triton kernel this
    image cannot compile; the upstream per-tensor loop it replaces is
    numerically identical, so disabling the fused path is lossless.
    """

    return False
