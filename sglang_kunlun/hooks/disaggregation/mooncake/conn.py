"""Kunlun hooks for ``sglang.srt.disaggregation.mooncake.conn``.

Kunlun RDMA needs MR *start* 2MiB-aligned, not just the length the package
``__init__`` rounds up: EB5's c128 compressed state buffers start at 1MiB
offsets, ``ibv_reg_mr`` still returns success, but the registered range and the
mooncake metadata disagree and transfers die.
"""

from __future__ import annotations

import logging

from sglang.srt.environ import envs
from sglang.srt.plugins.hook_registry import HookType, plugin_hook

from .. import ALIGNMENT_2M

# Mooncake rejects overlapping MRs with -7. An overlap may leave some bytes
# of the requested buffer outside all registered regions.
_MC_RC_OVERLAPPED = -7

logger = logging.getLogger(__name__)

# Ranges this process actually got registered, per engine: {id(engine): [(lo, hi)]}.
# Needed because the 2MiB round-down below makes neighbouring host buffers share a
# page, so the second one comes back as "overlapped" (-7). That is only harmless when
# the earlier MR really covers it -- see _covered().
_REGISTERED: dict = {}


def _covered(engine, lo: int, hi: int) -> bool:
    for r_lo, r_hi in _REGISTERED.get(id(engine), ()):
        if r_lo <= lo and hi <= r_hi:
            return True
    return False


def _remember(engine, lo: int, hi: int) -> None:
    _REGISTERED.setdefault(id(engine), []).append((lo, hi))


def _try_register(engine, ptr: int, length: int, register=None):
    try:
        register = register or engine.batch_register
        rc = register([ptr], [length])
    except Exception as exc:  # noqa: BLE001
        return exc
    if rc == 0 or rc is None:
        _remember(engine, ptr, ptr + length)
    return rc


def _register_region(engine, ptr, length, *, align: bool = True, register=None) -> bool:
    """Register an entire buffer or verify an existing MR contains it."""
    ptr, length = int(ptr), int(length)
    end = ptr + length
    if _covered(engine, ptr, end):
        return True

    aligned_rc = None
    if align:
        base = ptr - ptr % ALIGNMENT_2M
        span = (end - base + ALIGNMENT_2M - 1) // ALIGNMENT_2M * ALIGNMENT_2M
        aligned_rc = _try_register(engine, base, span, register)
        if aligned_rc == 0 or aligned_rc is None:
            return True
        if (base, span) == (ptr, length):
            logger.error(
                "kunlun mooncake: register ptr=0x%x len=%d failed rc=%s",
                ptr, length, aligned_rc,
            )
            return False

    exact_rc = _try_register(engine, ptr, length, register)
    ok = exact_rc == 0 or exact_rc is None
    if exact_rc == _MC_RC_OVERLAPPED:
        ok = _covered(engine, ptr, end)
    if aligned_rc is not None or not ok:
        log = logger.warning if ok else logger.error
        log(
            "kunlun mooncake: register ptr=0x%x len=%d aligned_rc=%s exact_rc=%s covered=%s",
            ptr, length, aligned_rc, exact_rc, ok,
        )
    return ok


class _KunlunRegistrationEngine:
    """Track actual MR bases while MooncakeTransport keeps logical addresses."""

    def __init__(self, engine, host_aux):
        """Wrap registration calls and delegate other operations to the engine."""
        self._engine = engine
        self._host_aux = host_aux
        self._logical_ranges = {}

    def __getattr__(self, name):
        """Delegate transfer and session methods to the original engine."""
        return getattr(self._engine, name)

    def batch_register(self, ptrs, lengths):
        """Register buffers individually and retain their covering MR ranges."""
        # The framework wrapper tolerates overlap without checking coverage.
        # Use the native return code so -7 is accepted only for a known range.
        register = self._engine.engine.batch_register_memory
        regions = sorted(zip(ptrs, lengths), key=lambda region: region not in self._host_aux)
        added = []
        try:
            for ptr, length in regions:
                if ptr in self._logical_ranges:
                    continue
                if not _register_region(
                    self, ptr, length, align=(ptr, length) not in self._host_aux,
                    register=register,
                ):
                    raise RuntimeError(f"Mooncake could not register buffer at {ptr:#x}")
                covering = next(
                    region for region in _REGISTERED[id(self)]
                    if region[0] <= ptr and ptr + length <= region[1]
                )
                self._logical_ranges[ptr] = covering
                added.append(ptr)
        except Exception:
            self.batch_deregister(added)
            raise

    def batch_deregister(self, ptrs):
        """Release physical MRs when their last logical buffer is gone."""
        removed = {
            ptr: self._logical_ranges[ptr]
            for ptr in ptrs if ptr in self._logical_ranges
        }
        remaining = {
            region for ptr, region in self._logical_ranges.items() if ptr not in removed
        }
        released = set(removed.values()) - remaining
        if released:
            rc = self._engine.batch_deregister(sorted({lo for lo, _ in released}))
            if rc not in (0, None):
                return rc
            _REGISTERED[id(self)] = [
                region for region in _REGISTERED[id(self)] if region not in released
            ]
        for ptr in removed:
            del self._logical_ranges[ptr]
        if not self._logical_ranges:
            _REGISTERED.pop(id(self), None)
        return 0


@plugin_hook(
    "sglang.srt.disaggregation.mooncake.conn.MooncakeKVManager."
    "register_buffer_to_engine",
    type=HookType.REPLACE,
)
def register_buffer_to_engine_kunlun(self):
    """Register each buffer on its own instead of as one batch.

    ``batch_register`` is all-or-nothing: one failing ``ibv_reg_mr`` rejects the
    batch, no KV segment reaches the metadata server, and the peer then cannot
    resolve the remote address (``cannot get mmapped addr`` -> ``Failed to send
    kv chunk``). One at a time isolates failures.
    """
    # MetadataBuffers uses CPU tensors for RDMA. Aligning these small host
    # allocations can overlap the next buffer without covering its far end.
    # INTRA_NODE_NVLINK can allocate aux tensors on the device.
    host_aux = set()
    if envs.SGLANG_MOONCAKE_CUSTOM_MEM_POOL.get() != "INTRA_NODE_NVLINK":
        host_aux = set(zip(self.kv_args.aux_data_ptrs, self.kv_args.aux_data_lens))
    if hasattr(self, "_kv_args_registrations"):
        if not isinstance(self.transport._engine, _KunlunRegistrationEngine):
            self.transport._engine = _KunlunRegistrationEngine(self.engine, host_aux)
        self.transport.register_all(self._kv_args_registrations())
        return

    regions = self._registerable_regions()
    regions = sorted(regions, key=lambda region: region not in host_aux)
    ok = sum(
        _register_region(self.engine, ptr, length, align=(ptr, length) not in host_aux)
        for ptr, length in regions
    )
    fail = len(regions) - ok
    logger.info("kunlun mooncake: per-buffer registration ok=%d fail=%d", ok, fail)
    if fail:
        raise RuntimeError(f"Mooncake could not register {fail} required KV or metadata buffers")
