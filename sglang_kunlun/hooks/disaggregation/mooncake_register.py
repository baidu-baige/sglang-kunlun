# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun (P800): register mooncake RDMA memory regions per allocation, not per slice.

``kv_args`` advertises one entry per **layer slice**, which is not the same thing as
one entry per allocation. K3's mamba conv state is a single packed tensor, so only
layer 0 starts on an allocation boundary and a state block that straddles the seam
between two MRs is rejected by the RDMA block assembly:

    rdma_transport.cpp:406 Memory region not registered by any active device(s)

This module plans one MR per **contiguous allocation extent** and never rounds a
device window past the memory it was told about:

* Windows are planned per group (kv / aux / state_i) and never span groups.
* Buffers that touch or overlap are merged into one window whose extent is exactly
  the union of the advertised ranges. Touching is merged because the transfer
  engine refuses a second MR over pages it already holds ("Transfer Engine does not
  support overlapped memory region", rc=-7), and that includes a *touching* pair
  once either side is rounded.
* A merged window is capped at MAX_RUN_BYTES so that a multi-GB KV pool is not
  fused into one MR (measure: 256 MiB single MR registers rc=0 on this driver).
* Device windows are NOT rounded outward to 2 MiB. Measured on this driver
  (mooncake 0.3.5 + kunlun_peermem): ``register_memory`` accepts an unaligned
  start and an unaligned length (rc=0), while rounding outward walks up to 2 MiB
  past the end of the allocation; ``kunlun_p2p_get_pages`` then returns EINVAL
  (-22, "cannot get mmapped addr for seg=...") which surfaces as rc=-202. That is
  what made the DP decode's 196 MiB state union unregisterable. Host windows keep
  the 2 MiB-clamped retry because mooncake widens host pins itself.
* Registration goes through the pybind ``register_memory``, which is the only entry
  point that reports per-window status: ``MooncakeTransferEngine.register()``
  discards its return value and ``batch_register_memory`` aggregates to 0 even when
  individual regions fail.
* Every advertised buffer is finally checked against the windows that registered
  successfully, so a gap is reported at startup instead of surfacing as a 500 on
  the first request that happens to touch it.
"""
from __future__ import annotations

import logging
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

ALIGNMENT_2M = 2 * 1024 * 1024
# A single MR this large is accepted by the driver (measured 256 MiB, rc=0) and
# bounds both the MR count and the cost of a refused window.
MAX_RUN_BYTES = 256 * 1024 * 1024


class _Buffer(NamedTuple):
    ptr: int
    length: int
    group: str
    index: int


class _Window(NamedTuple):
    lo: int
    hi: int
    is_host: bool


def _collect(kv_args) -> List[_Buffer]:
    """Every buffer this rank advertises to its PD peer, tagged with its group."""
    buffers: List[_Buffer] = []

    def add(group: str, ptrs, lens) -> None:
        for index, (ptr, length) in enumerate(zip(ptrs or (), lens or ())):
            if int(length) > 0:
                buffers.append(_Buffer(int(ptr), int(length), group, index))

    add("kv", kv_args.kv_data_ptrs, kv_args.kv_data_lens)
    add("aux", kv_args.aux_data_ptrs, kv_args.aux_data_lens)
    for gi, (ptrs, lens) in enumerate(
        zip(kv_args.state_data_ptrs or (), kv_args.state_data_lens or ())
    ):
        add("state%d" % gi, ptrs, lens)
    return buffers


def _host_mappings() -> List[Tuple[int, int]]:
    """Sorted [lo, hi) of this process' host mappings.

    XPU device addresses do not appear in /proc/self/maps, which is how a device
    buffer is told apart from a host one; there is no portable API for that question.
    """
    mappings: List[Tuple[int, int]] = []
    try:
        with open("/proc/self/maps") as fh:
            for line in fh:
                lo, hi = (int(x, 16) for x in line.split(None, 1)[0].split("-"))
                mappings.append((lo, hi))
    except OSError as exc:
        logger.warning(
            "kunlun mooncake: cannot read /proc/self/maps (%r); treating every "
            "buffer as device memory", exc,
        )
    mappings.sort()
    return mappings


def _containing_mapping(
    ptr: int, mappings: Sequence[Tuple[int, int]]
) -> Optional[Tuple[int, int]]:
    low, high = 0, len(mappings) - 1
    while low <= high:
        mid = (low + high) // 2
        lo, hi = mappings[mid]
        if ptr < lo:
            high = mid - 1
        elif ptr >= hi:
            low = mid + 1
        else:
            return lo, hi
    return None


def _plan_runs(
    buffers: Sequence[_Buffer], mappings: Sequence[Tuple[int, int]]
) -> List[_Window]:
    """Exact-extent windows: merge touching/overlapping buffers, cap the size.

    The extent of a merged window is the union of the advertised ranges, so it is
    covered by memory the caller actually owns -- the property the previous
    outward-2MiB-rounding planner violated at the end of a packed state tensor.
    """
    runs: List[List] = []
    for buf in sorted(buffers, key=lambda b: (b.ptr, b.length)):
        lo, hi = buf.ptr, buf.ptr + buf.length
        is_host = _containing_mapping(buf.ptr, mappings) is not None
        if runs:
            last = runs[-1]
            merged_hi = max(last[1], hi)
            if is_host == last[2] and lo <= last[1] and merged_hi - last[0] <= MAX_RUN_BYTES:
                last[1] = merged_hi
                continue
        runs.append([lo, hi, is_host])
    return [_Window(lo, hi, is_host) for lo, hi, is_host in runs]


def _register(engine, window: _Window) -> int:
    """Register ``window`` and return a real status code (0 on success)."""
    length = window.hi - window.lo
    raw = getattr(engine, "engine", None)
    register_memory = getattr(raw, "register_memory", None)
    try:
        if register_memory is not None:
            return int(register_memory(window.lo, length))
        # Older bindings: the wrapper aggregates, so this cannot detect a partial
        # failure, but it is better than not registering at all.
        rc = engine.batch_register([window.lo], [length])
        return 0 if rc is None else int(rc)
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "kunlun mooncake: register_memory(0x%x, %d) raised: %r",
            window.lo, length, exc,
        )
        return -1


def _aligned_within_mapping(
    window: _Window, mappings: Sequence[Tuple[int, int]]
) -> Optional[_Window]:
    """A 2MiB-aligned version of a host window, clamped inside its mapping.

    Mooncake widens host registrations to 2MiB boundaries itself; doing it here and
    clamping to the mapping keeps that widening from walking off the allocation,
    which is what returns ENOMEM.
    """
    mapping = _containing_mapping(window.lo, mappings)
    if mapping is None:
        return None
    lo = max(window.lo // ALIGNMENT_2M * ALIGNMENT_2M, mapping[0])
    hi = min((window.hi + ALIGNMENT_2M - 1) // ALIGNMENT_2M * ALIGNMENT_2M, mapping[1])
    if (lo, hi) == (window.lo, window.hi) or lo > window.lo or hi < window.hi:
        return None
    return _Window(lo, hi, True)


def _covered(lo: int, hi: int, windows: Sequence[Tuple[int, int]]) -> bool:
    """True when [lo, hi) fits entirely inside one of the sorted ``windows``."""
    low, high = 0, len(windows) - 1
    while low <= high:
        mid = (low + high) // 2
        w_lo, w_hi = windows[mid]
        if lo < w_lo:
            high = mid - 1
        elif lo >= w_hi:
            low = mid + 1
        else:
            return hi <= w_hi
    return False


@plugin_hook(
    "sglang.srt.disaggregation.mooncake.conn.MooncakeKVManager.register_buffer_to_engine",
    type=HookType.REPLACE,
)
def register_buffer_to_engine_kunlun(self):
    """Register one MR per advertised allocation extent and verify the outcome."""
    kv_args = self.kv_args
    buffers = _collect(kv_args)
    if not buffers:
        logger.info("kunlun mooncake: no buffers to register")
        return

    mappings = _host_mappings()
    by_group: Dict[str, List[_Buffer]] = {}
    for buf in buffers:
        by_group.setdefault(buf.group, []).append(buf)

    registered: List[Tuple[int, int]] = []
    attempted = 0
    for group, group_buffers in sorted(by_group.items()):
        for window in _plan_runs(group_buffers, mappings):
            attempted += 1
            if _register(self.engine, window) == 0:
                registered.append((window.lo, window.hi))
                continue

            if window.is_host:
                retry = _aligned_within_mapping(window, mappings)
                if retry is not None and _register(self.engine, retry) == 0:
                    registered.append((retry.lo, retry.hi))
                    continue

            parts = [
                b for b in group_buffers
                if window.lo <= b.ptr and b.ptr + b.length <= window.hi
            ]
            logger.error(
                "kunlun mooncake: %s window 0x%x-0x%x (%.1fMiB, %s) refused; "
                "falling back to %d individual buffer registration(s)",
                group, window.lo, window.hi, (window.hi - window.lo) / 2 ** 20,
                "host" if window.is_host else "device", len(parts),
            )
            for part in parts:
                attempted += 1
                part_window = _Window(part.ptr, part.ptr + part.length, window.is_host)
                if _register(self.engine, part_window) == 0:
                    registered.append((part_window.lo, part_window.hi))

    registered.sort()
    uncovered = [b for b in buffers if not _covered(b.ptr, b.ptr + b.length, registered)]
    logger.info(
        "kunlun mooncake: %d/%d MR window(s) registered for %d advertised buffer(s)",
        len(registered), attempted, len(buffers),
    )
    for buf in uncovered:
        logger.error(
            "kunlun mooncake: %s[%d] ptr=0x%x len=%d has no usable MR; PD transfer "
            "will fail once a request touches it",
            buf.group, buf.index, buf.ptr, buf.length,
        )
    if uncovered:
        logger.error(
            "kunlun mooncake: %d of %d advertised buffers are not covered by any "
            "successfully registered MR",
            len(uncovered), len(buffers),
        )
