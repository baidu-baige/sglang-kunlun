"""Compatibility re-exports for ``sglang_kunlun.hooks.utils``."""

from __future__ import annotations

from .device import (  # noqa: F401
    get_device_capability_kunlun,
    get_device_count_kunlun,
    get_device_kunlun,
    get_device_name_kunlun,
    get_nvgpu_memory_capacity_kunlun,
)
from .process import set_gpu_proc_affinity_kunlun  # noqa: F401
