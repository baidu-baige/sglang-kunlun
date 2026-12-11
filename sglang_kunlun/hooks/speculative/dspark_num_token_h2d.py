"""Keep ``_make_num_token_non_padded`` off the pageable H2D path.

Upstream (``sglang/srt/speculative/dspark_components/dspark_draft.py:45``)
builds a fresh scalar per call::

    torch.tensor(
        num_tokens,
        dtype=torch.int32,
        pin_memory=is_pin_memory_available(device),
    ).to(device, non_blocking=True)

``is_pin_memory_available`` reports False for Kunlun, so the source stays
pageable and the "non_blocking" move is host-synchronous: the runtime drains
the whole stream first, then copies.  On the D node that is 19 calls x 92 ms =
1.75 s of scheduler-thread stall in a 5.6 s window.  The same call costs
0.002 ms in the build without the bubble fixes -- not because it changed, but
because the host used to be kept in lockstep by the allocator's ``.item()``
and never had a queue to drain.

The value is a single int32 that only the DP-MoE sync kernels read, so it needs
no host round trip at all.  This is the same shape as the cached
``self._num_token_non_padded`` that upstream ``_fill_dp_moe_sync_metadata``
already keeps (``dspark_draft.py:594-599``): one fixed-address device scalar per
device, rewritten with ``fill_`` -- an async device kernel that orders on the
current stream.  A fixed address is also what graph replay needs: a tensor
allocated per step bakes a fresh pointer into the graph on every capture.

Stream ordering is what makes the reuse safe.  Every write here is followed by
the kernel that reads it on the same stream, and the next write happens after
that (``_run_forward`` builds the draft batch, replays it, and only then does
the verify path build its own batch), so one scalar per device is enough --
which is exactly the invariant upstream already relies on for
``self._num_token_non_padded``.  Set
``SGLANG_KUNLUN_NUM_TOKEN_NON_PADDED_CACHE=0`` to fall back to upstream.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.utils import get_bool_env_var

logger = logging.getLogger(__name__)

_ENABLED = get_bool_env_var("SGLANG_KUNLUN_NUM_TOKEN_NON_PADDED_CACHE", "true")

# device key -> fixed-address 0-dim int32 scalar
_DEVICE_SCALARS: Dict[str, torch.Tensor] = {}


def make_num_token_non_padded(
    num_tokens: int, device: "str | torch.device"
) -> Optional[torch.Tensor]:
    """Rewrite one cached device scalar instead of staging a pageable H2D."""
    from sglang.srt.model_executor.forward_batch_info import (
        enable_num_token_non_padded,
    )

    if not enable_num_token_non_padded():
        return None
    dev = torch.device(device)
    key = str(dev)
    buf = _DEVICE_SCALARS.get(key)
    if buf is None:
        buf = torch.zeros((), dtype=torch.int32, device=dev)
        _DEVICE_SCALARS[key] = buf
    buf.fill_(int(num_tokens))
    return buf


if _ENABLED:
    plugin_hook(
        "sglang.srt.speculative.dspark_components.dspark_draft."
        "_make_num_token_non_padded",
        type=HookType.REPLACE,
    )(make_num_token_non_padded)
else:
    logger.info(
        "dspark num_token_non_padded: cached device scalar disabled by "
        "SGLANG_KUNLUN_NUM_TOKEN_NON_PADDED_CACHE"
    )
