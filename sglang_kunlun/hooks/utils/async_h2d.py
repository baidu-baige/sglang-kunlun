"""Non-blocking host->device copies for out-of-tree platforms.

``async_to_device`` is upstream's helper for host tensors that must reach the
device without stalling the host.  Kunlun reports pinned memory as unavailable
even though it works, so a plain ``to(device, non_blocking=True)`` still stages
through a pageable copy; the helper pins the source and then enqueues the copy
on the current stream.

The copy body is upstream verbatim.  Consumers inside sglang-kunlun import it
from here (this module), which is also what makes the plugin independent of
whether the deployed sglang tree carries the upstream patch.

Pinned staging lifetime
-----------------------
``pin_memory()`` allocates a block from the pinned host allocator, and that
block is dropped as soon as this function returns -- but the copy reading it is
asynchronous.  On XPU that is two separate hazards:

* the block goes back to the allocator and the next ``pin_memory()`` can hand
  it out and overwrite it while the DMA is still reading it, so the device
  receives a torn payload; and
* an address that the host has just written and that is still on the wire is
  the one case where the copy can fall off the fast path (measured on the D
  node: the same 3 MiB copy runs at 16.7 GB/s from an idle buffer and at
  0.143 GB/s -- ~28.5 us per 4 KiB page -- when it competes with host writes,
  which is the signature of per-page mapping/coherency work rather than of
  bandwidth).

Holding a short per-device ring of staging blocks keeps them out of the
allocator until the copy's stream event has fired, without ever synchronising
the host: ``Event.query()`` is used as a non-blocking test, so the ring only
grows while copies really are in flight.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional, Tuple

import torch

# device key -> [(pinned staging block, stream event or None), ...]
_KEEPALIVE: Dict[str, Deque[Tuple[torch.Tensor, Optional[object]]]] = {}

# What matters is that a block is not handed straight back, not that it is
# cached forever: eight in-flight copies per device is already far more than the
# queue holds, and it bounds how much pinned memory this helper retains.
_KEEPALIVE_LEN = 8
# Backstop so a device without event support (``event is None`` below, or a
# queue that never drains) cannot grow the ring without bound.
_KEEPALIVE_HARD_MAX = 256


def _hold(key: str, staged: torch.Tensor) -> None:
    """Keep ``staged`` alive until the copy that reads it has completed."""
    ring = _KEEPALIVE.get(key)
    if ring is None:
        ring = _KEEPALIVE[key] = deque()
    event: Optional[object] = None
    try:
        event = torch.cuda.Event()
        event.record()
    except Exception:  # backend without events: keep the old behaviour
        event = None
    ring.append((staged, event))
    while len(ring) > _KEEPALIVE_LEN:
        _, head_event = ring[0]
        if head_event is not None and not head_event.query():
            # Still on the wire.  Growing the ring costs a little pinned host
            # memory; dropping the reference here would let the allocator hand
            # the block back while the copy is reading it.
            if len(ring) < _KEEPALIVE_HARD_MAX:
                break
            head_event.synchronize()  # last resort, only at the hard cap
        ring.popleft()


def async_to_device(tensor: torch.Tensor, device, *, pin: Optional[bool] = None) -> torch.Tensor:
    """Move a host tensor onto ``device`` without blocking the host

    ``is_pin_memory_available`` reports False on some out-of-tree platforms
    (Kunlun) even though pinned memory works there; without pinning, a
    ``non_blocking`` copy still stages through a synchronous pageable copy.
    Pin the source so the copy is enqueued on the current stream and the host
    keeps running.  Falls back to a plain move if pinning is unsupported.
    """
    target = torch.device(device)
    if tensor.device == target:
        return tensor
    if pin is None:
        pin = str(target) != "cpu"
    staged = None
    if pin and not tensor.is_pinned():
        try:
            tensor = tensor.pin_memory()
            staged = tensor
        except (RuntimeError, AssertionError):
            pin = False
    out = tensor.to(target, non_blocking=pin)
    if staged is not None:
        _hold(str(target), staged)
    return out
