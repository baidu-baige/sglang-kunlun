# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Disaggregation patches for Kunlun (P800).

Source: kunlun-0.5.10-mimo: sgl-kernel/.../patch/disaggregation/__init__.py

The community decode/prefill code sets ``kv_args.kv_data_lens`` /
``state_data_lens`` directly from the kv-pool buffer infos. On Kunlun, per-slice
RDMA registration used to require 2MiB-aligned lengths, so we round the KV entries
up before ``KVManager`` is built. This wraps ``get_contiguous_buf_infos`` /
``get_state_buf_infos`` on the kv-pool instances right before
``_init_kv_manager`` is invoked.

State entries are NOT rounded. A mamba/SSM state tensor is one packed allocation
whose per-layer slice is the layer stride (measured 2_433_024 B = 2.32 MiB under
``--enable-dp-attention`` on this box). Rounding 2.32 MiB up to 4 MiB makes every
pair of neighbouring slices overlap, and the transfer engine refuses the second
MR over the same pages ("does not support overlapped memory region", rc=-7), so
most of the state pool can never be registered. The length only feeds
registration -- transfers use ``state_item_lens`` (exact) -- so keeping it exact
is both safe and required.

Implementation note: this patch wraps an instance-level method bound at
runtime (after ``self.token_to_kv_pool`` exists), not a class-level method.
The plugin framework's REPLACE works on class targets only, so we install
this with an AROUND hook on the queue's ``_init_kv_manager`` class method.
"""

from __future__ import annotations

import logging

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

ALIGNMENT_2M = 2 * 1024 * 1024


def _align(values):
    return [(x + ALIGNMENT_2M - 1) // ALIGNMENT_2M * ALIGNMENT_2M for x in values]


def _wrap_buf_infos(orig, *, align_lengths: bool):
    def _wrapped(*args, **kwargs):
        ptrs, lens, items = orig(*args, **kwargs)
        return ptrs, (_align(lens) if align_lengths else list(lens)), items

    return _wrapped


def _patch_pool(pool):
    if pool is None or getattr(pool, "_kunlun_2m_aligned", False):
        return
    if hasattr(pool, "get_contiguous_buf_infos"):
        pool.get_contiguous_buf_infos = _wrap_buf_infos(
            pool.get_contiguous_buf_infos, align_lengths=True
        )
    if hasattr(pool, "get_state_buf_infos"):
        # Exact lengths: see the module docstring -- rounding these both breaks
        # MR registration (overlapping slices) and is unnecessary.
        pool.get_state_buf_infos = _wrap_buf_infos(
            pool.get_state_buf_infos, align_lengths=False
        )
    pool._kunlun_2m_aligned = True


def _kunlun_init_kv_manager_around(original_fn, self):
    """AROUND wrapper: align kv-pool buf-infos to 2MiB before init."""
    _patch_pool(getattr(self, "token_to_kv_pool", None))
    draft_pool = getattr(self, "draft_token_to_kv_pool", None)
    _patch_pool(draft_pool)
    if draft_pool is not None and not hasattr(draft_pool, "head_num"):
        draft_pool.head_num = 1
    if getattr(self, "scheduler", None) is not None and getattr(
        self.scheduler, "enable_hisparse", False
    ):
        _patch_pool(self.scheduler.hisparse_coordinator.mem_pool_host)
    return original_fn(self)


# Register AROUND on both decode and prefill queues
plugin_hook(
    "sglang.srt.disaggregation.decode.DecodePreallocQueue._init_kv_manager",
    type=HookType.AROUND,
)(_kunlun_init_kv_manager_around)

plugin_hook(
    "sglang.srt.disaggregation.prefill.PrefillBootstrapQueue._init_kv_manager",
    type=HookType.AROUND,
)(_kunlun_init_kv_manager_around)

# Kunlun P800: 2MB-aligned KV buffer allocation + per-buffer RDMA registration
from . import mooncake_align  # noqa: F401,E402
from . import mooncake_register  # noqa: F401,E402
