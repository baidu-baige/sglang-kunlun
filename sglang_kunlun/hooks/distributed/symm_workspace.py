"""Hooks for CUDA-only symmetric workspace and NVML topology probes."""

from __future__ import annotations

from sglang.srt.plugins.hook_registry import HookType, plugin_hook


@plugin_hook(
    "sglang.srt.distributed.device_communicators.symm_workspace.is_symm_workspace_supported",
    type=HookType.AROUND,
)
def is_symm_workspace_supported_kunlun(original_fn, group, device) -> bool:
    """CUDA symmetric workspaces are unavailable on Kunlun XPU."""
    del original_fn, group, device
    return False


@plugin_hook(
    "sglang.srt.distributed.device_communicators.custom_all_reduce_utils.is_full_nvlink",
    type=HookType.AROUND,
)
def is_full_nvlink_kunlun(original_fn, physical_device_ids, world_size) -> bool:
    """Skip pynvml NVLink topology probes on Kunlun XPU."""
    del original_fn, physical_device_ids, world_size
    return False


@plugin_hook(
    "sglang.srt.distributed.device_communicators.custom_all_reduce_utils.is_one_nvlink_clique",
    type=HookType.AROUND,
)
def is_one_nvlink_clique_kunlun(original_fn, group, device) -> bool:
    """Skip pynvml NVLink fabric clique probes on Kunlun XPU."""
    del original_fn, group, device
    return False
