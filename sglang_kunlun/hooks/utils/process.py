"""Hooks for ``sglang.srt.utils.process``."""

from __future__ import annotations

import logging
import os
import subprocess
from typing import List

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)


def _parse_cpu_ranges(cpu_ranges: str) -> List[int]:
    """Parse CPU ranges like ``0-15,128-143`` into core IDs."""
    core_ids: List[int] = []
    for part in cpu_ranges.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = map(int, part.split("-", 1))
            core_ids.extend(range(start, end + 1))
        else:
            core_ids.append(int(part))
    return core_ids


def _get_gpu_topo_affinity(gpu_id: int):
    """Return ``(numa_node, cpu_cores)`` from ``xpu-smi topo -m``."""
    try:
        result = subprocess.run(
            ["xpu-smi", "topo", "-m"],
            capture_output=True,
            text=True,
            check=True,
        )
        for line in result.stdout.splitlines():
            parts = line.split()
            if not parts or parts[0] != f"XPU{gpu_id}":
                continue
            # Last two columns in xpu-smi topo -m are CPU_Affinity and NUMA.
            cpu_affinity = parts[-2]
            numa_node = int(parts[-1])
            return numa_node, _parse_cpu_ranges(cpu_affinity)
    except Exception as e:
        logger.warning("Failed to get XPU topology affinity: %s", e)
    return None, []


def _get_numa_cores(node: int) -> List[int]:
    """Return CPU core IDs belonging to NUMA ``node`` via lscpu."""
    import psutil

    try:
        result = subprocess.run(
            ["lscpu"], capture_output=True, text=True, check=True
        )
        cpu_ranges = None
        for line in result.stdout.splitlines():
            if line.startswith(f"NUMA node{node} CPU(s):"):
                cpu_ranges = line.split(":", 1)[1].strip()
                break
        if cpu_ranges is None:
            raise ValueError(f"NUMA node {node} not found")
        return _parse_cpu_ranges(cpu_ranges)
    except Exception as e:
        logger.warning("Failed to get NUMA cores: %s", e)
        return list(range(psutil.cpu_count(logical=False)))


def _contiguous_ranges(cores: List[int]) -> List[List[int]]:
    """Split a sorted core list into contiguous blocks."""
    blocks: List[List[int]] = []
    for c in sorted(cores):
        if blocks and c == blocks[-1][-1] + 1:
            blocks[-1].append(c)
        else:
            blocks.append([c])
    return blocks


def _topo_cpu_affinity_strings():
    """Return {gpu_id: cpu_affinity_string} from xpu-smi topo -m."""
    out = {}
    try:
        result = subprocess.run(
            ["xpu-smi", "topo", "-m"], capture_output=True, text=True, check=True
        )
        for line in result.stdout.splitlines():
            parts = line.split()
            if not parts or not parts[0].startswith("XPU"):
                continue
            try:
                gid = int(parts[0][3:])
            except ValueError:
                continue
            out[gid] = parts[-2]
    except Exception as e:
        logger.warning("Failed to read XPU topology for affinity split: %s", e)
    return out


def _split_shared_numa(gpu_id: int, cores: List[int]) -> List[int]:
    """Give each XPU sharing a NUMA node its own slice of that node's cores."""
    topo = _topo_cpu_affinity_strings()
    mine = topo.get(gpu_id)
    if mine is None:
        return cores
    peers = sorted(g for g, a in topo.items() if a == mine)
    if len(peers) <= 1 or gpu_id not in peers:
        return cores
    k, r = len(peers), peers.index(gpu_id)
    sliced: List[int] = []
    for block in _contiguous_ranges(cores):
        n = len(block)
        if n < k:
            sliced.extend(block)
            continue
        sliced.extend(block[r * n // k : (r + 1) * n // k])
    return sliced or cores


@plugin_hook(
    "sglang.srt.utils.process.set_gpu_proc_affinity",
    type=HookType.REPLACE,
)
def set_gpu_proc_affinity_kunlun(gpu_id: int):
    """Pin worker process to its XPU's NUMA-local core slice."""
    import psutil

    pid = os.getpid()
    p = psutil.Process(pid)
    gpu_numa_node, bind_cores = _get_gpu_topo_affinity(gpu_id)
    if not bind_cores:
        bind_cores = _get_numa_cores(gpu_numa_node or 0)
    bind_cores = _split_shared_numa(gpu_id, bind_cores)
    p.cpu_affinity(bind_cores)
    logger.info(
        "Process %s gpu_id %s is running on CPUs: %s",
        pid,
        gpu_id,
        p.cpu_affinity(),
    )
