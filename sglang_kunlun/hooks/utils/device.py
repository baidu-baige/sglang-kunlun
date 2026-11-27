"""Hooks for ``sglang.srt.utils.device``."""

from __future__ import annotations

import logging
import os
import subprocess
from typing import Optional

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)


def _xpusmi_path() -> Optional[str]:
    try:
        import pkg_resources

        return (
            pkg_resources.get_distribution("xmlir").location
            + "/torch_xmlir/xre/bin"
        )
    except Exception:
        return None


@plugin_hook(
    "sglang.srt.utils.device.get_nvgpu_memory_capacity",
    type=HookType.REPLACE,
)
def get_nvgpu_memory_capacity_kunlun():
    """Query Kunlun XPU memory capacity via xpu-smi."""
    bin_dir = _xpusmi_path()
    if bin_dir is None:
        return None
    try:
        cmd = (
            f"{bin_dir}/xpu-smi "
            "| awk '/^\\| *[0-9]+ +P[0-9]00 OAM/{getline; "
            'gsub(/.*\\/ |MiB.*/, ""); print}\''
        )
        result = subprocess.run(
            [cmd],
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        out = result.stdout.strip().splitlines()
        if not out:
            return None
        return int(out[0].strip())
    except (FileNotFoundError, ValueError, OSError) as e:
        logger.warning("xpu-smi memory-capacity query failed: %s", e)
        return None


@plugin_hook(
    "sglang.srt.utils.device.get_device",
    type=HookType.REPLACE,
)
def get_device_kunlun(device_id: Optional[int] = None) -> str:
    """Report cuda device string for torch_xmlir SYMBOL_REWRITE."""
    if device_id is None:
        return "cuda"
    return f"cuda:{device_id}"


@plugin_hook(
    "sglang.srt.utils.device.get_device_count",
    type=HookType.REPLACE,
)
def get_device_count_kunlun() -> int:
    """Query XPU count via torch.cuda.device_count() with xpu-smi fallback."""
    import torch

    try:
        n = int(torch.cuda.device_count())
        if n > 0:
            return n
    except Exception:
        pass

    bin_dir = _xpusmi_path()
    if bin_dir:
        try:
            result = subprocess.run(
                [f"{bin_dir}/xpu-smi", "discovery"],
                capture_output=True,
                text=True,
                check=False,
            )
            count = 0
            for line in result.stdout.splitlines():
                if line.strip().startswith("|") and "P800" in line:
                    count += 1
            if count:
                return count
        except Exception:
            pass

    tp = os.environ.get("WORLD_SIZE") or os.environ.get("KUNLUN_DEVICE_COUNT")
    if tp:
        try:
            return int(tp)
        except ValueError:
            pass
    return 1


@plugin_hook(
    "sglang.srt.utils.device.get_device_capability",
    type=HookType.REPLACE,
)
def get_device_capability_kunlun(device_id: int = 0):
    """Return a CUDA-compatible capability tuple for quantization gates."""
    return (8, 0)


@plugin_hook(
    "sglang.srt.utils.device.get_device_name",
    type=HookType.REPLACE,
)
def get_device_name_kunlun(device_id: int = 0) -> str:
    """Return a stable Kunlun identifier for cache keys and logs."""
    return "Kunlun-XPU"


@plugin_hook(
    "sglang.srt.utils.device.async_h2d",
    type=HookType.REPLACE,
)
def async_h2d_kunlun(args, *, dtype, device):
    """Stage small host vectors through pinned memory for non-blocking H2D."""
    import torch

    host = torch.tensor(args, dtype=dtype, pin_memory=True)
    out = host.to(device, non_blocking=True)
    out._kunlun_h2d_staging = host
    return out
