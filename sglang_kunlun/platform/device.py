"""Kunlun device operations shared by SGLang platform interfaces."""

from __future__ import annotations

from sglang.srt.platforms.device_mixin import DeviceMixin, PlatformEnum


class KunlunDeviceMixin(DeviceMixin):
    """Kunlun device mixin."""

    _enum = PlatformEnum.OOT
    device_name = "kunlun"
    device_type = "cuda"

    def get_dispatch_key_name(self) -> str:
        """Return the MultiPlatformOp forward_cuda"""
        return "cuda"

    def get_torch_profiler_activity_str(self) -> str:
        """xpytorch exposes the XPU as a CUDA device, so profile it as CUDA."""
        return "CUDA"

    def get_torch_profiler_activity(self):
        """Activity matching :meth:`get_torch_profiler_activity_str`."""
        import torch

        return torch.profiler.ProfilerActivity.CUDA

    def get_device_total_memory(self, device_id: int = 0) -> int:
        """Get device total memory."""
        import torch

        return torch.cuda.get_device_properties(device_id).total_memory

    def is_pin_memory_available(self, device=None) -> bool:
        """Kunlun supports pinned host memory; report it as available.

        The ``DeviceMixin`` default is ``False``, which silently downgrades
        every ``torch.tensor(..., pin_memory=is_pin_memory_available(device))
        .to(device, non_blocking=True)`` -- e.g. ``ForwardBatch
        .init_mlp_sync_metadata``, ``async_h2d`` and DSpark's
        ``_fill_dp_moe_sync_metadata`` -- to a synchronous pageable copy: the
        runtime first drains whatever is queued on the stream before staging
        through its pinned bounce buffer.  With the host running ahead of the
        device (post-bubble-fix), that drain is up to ~90 ms per copy, 195
        copies in a 23.5 s profile window.

        Pinned copies measure 16.7 GB/s here.  The one multi-GB pinned
        registration that genuinely fails (vendor error 712, the hisparse cold
        pool) is already handled where it happens --
        ``hooks/hisparse.py:_skip_host_register_for_hisparse_cold_pool`` -- not
        via this flag.
        """
        if device is not None and str(device) == "cpu":
            return False
        return True

    @classmethod
    def seed_everything(cls, seed: int | None = None) -> None:
        """Make everything deterministic."""
        if seed is None:
            return
        import random

        import numpy as np
        import torch

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
