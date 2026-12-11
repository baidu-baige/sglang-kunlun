"""
Keep ``SamplingBatchInfo.from_schedule_batch``'s metadata copies async.
The four per-batch tensors (temperatures, top_p, top_k, min_p) are
already built as ``torch.tensor(..., pin_memory=_pin)`` and
moved with ``non_blocking=True``; on Kunlun that is still a synchronous
pageable copy because ``is_pin_memory_available`` reports False for a device
that does support pinned memory.  Upstream forced ``_pin`` on:

    _pin = is_pin_memory_available(device) or str(device) != "cpu"

Rather than copying the 200-line constructor, the same condition is applied by
substituting the module-level predicate for the duration of the call.
"""

from __future__ import annotations

import logging

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)


def _pin_available_on_accelerators(original_fn, *args, **kwargs):
    from sglang.srt.sampling import sampling_batch_info as _m

    original = _m.is_pin_memory_available

    def _forced(device=None) -> bool:
        return bool(original(device)) or str(device) != "cpu"

    _m.is_pin_memory_available = _forced
    try:
        return original_fn(*args, **kwargs)
    finally:
        _m.is_pin_memory_available = original


plugin_hook(
    "sglang.srt.sampling.sampling_batch_info.SamplingBatchInfo.from_schedule_batch",
    type=HookType.AROUND,
)(_pin_available_on_accelerators)
