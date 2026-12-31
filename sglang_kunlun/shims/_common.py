# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Shared plumbing for the GLM-5.3 torch/native shim batch.

Responsibilities
----------------
* the master + per-kernel environment switches (``enabled()``);
* a reversible symbol-patch registry: the upstream object is captured *before*
  the replacement is installed and kept so ``uninstall()`` restores it
  (``debug-loop.md`` §6.1 — a replacement that cannot be turned off cannot be
  proven to be the thing that fixed the run);
* already-imported ``from X import Y`` aliases are rewritten, because SGLang
  imports most of these kernels by value at module-import time;
* per-kernel dispatch counters (the only evidence that the shim really ran);
* fp8-e4m3 helpers that never execute a device-side ``.to(torch.float8_e4m3fn)``
  (``debug-loop.md`` §7.1: the P800 backend has no fp8 cast kernel, so both the
  encode and the decode side work on the raw byte patterns).
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

MASTER_SWITCH = "SGLANG_KUNLUN_GLM53_TORCH_SHIMS"
PER_KERNEL_SWITCH_PREFIX = "SGLANG_KUNLUN_GLM53_SHIM_"

# --- native (XSpeedGate) preference ----------------------------------------
# ``SGLANG_KUNLUN_GLM53_SHIM_<KERNEL>`` decides whether the shim is installed at
# all (rollback to the upstream/Triton symbol).  Once a shim is installed, this
# second switch decides whether its body runs the *delivered native operator*
# (``xspeedgate_ops``) or the pure-torch body.  Keeping the two orthogonal is
# what makes a single-operator rollback possible without a plugin edit:
#
#   SGLANG_KUNLUN_GLM53_NATIVE=0                 -> every kernel back on torch
#   SGLANG_KUNLUN_GLM53_NATIVE_<KERNEL>=0        -> that one kernel back on torch
#
# Default: native preferred whenever the installed wheel resolves the op and the
# call-site ABI guard holds; the torch body stays the fallback (SKILL: "a native
# path should be preferred when the wheel provides it and the ABI matches").
NATIVE_MASTER_SWITCH = "SGLANG_KUNLUN_GLM53_NATIVE"
NATIVE_KERNEL_SWITCH_PREFIX = "SGLANG_KUNLUN_GLM53_NATIVE_"

#: kernel -> {op name -> dispatch count} for the native paths that actually ran
_NATIVE_COUNTS: Dict[str, Dict[str, int]] = {}
#: (kernel, op) pairs whose op the wheel does not expose (logged once)
_NATIVE_MISSING: set = set()
#: op handles resolved once per process
_NATIVE_HANDLES: Dict[Tuple[str, str], Callable] = {}

_TRUTHY = ("1", "true", "on", "yes", "y")
_FALSY = ("0", "false", "off", "no", "n")

# kernel -> number of times the shim body actually ran
_COUNTS: Dict[str, int] = {}

# (module object, attribute, original, replacement)
_PATCHES: List[Tuple[object, str, object, object]] = []
# kernels whose symbol was successfully replaced at least once
_WIRED: set = set()
_STATE_ATTR = "__sglang_kunlun_glm53_shims__"


# ---------------------------------------------------------------------------
# switches
# ---------------------------------------------------------------------------
def master_enabled() -> bool:
    """Return whether the whole batch is enabled (default: yes)."""
    raw = os.environ.get(MASTER_SWITCH)
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() in _TRUTHY


def switch_name(kernel: str) -> str:
    """Return the per-kernel environment switch name for ``kernel``."""
    return PER_KERNEL_SWITCH_PREFIX + kernel.lstrip("_").upper()


def enabled(kernel: str) -> bool:
    """Return whether ``kernel`` should be shimmed right now."""
    raw = os.environ.get(switch_name(kernel))
    if raw is None or not raw.strip():
        return master_enabled()
    value = raw.strip().lower()
    if value in _TRUTHY:
        return True
    if value in _FALSY:
        return False
    logger.warning(
        "sglang-kunlun glm53 shims: %s=%r is not a boolean, assuming enabled",
        switch_name(kernel),
        raw,
    )
    return True


def note(kernel: str) -> None:
    """Record one dispatch of the shim for ``kernel``."""
    _COUNTS[kernel] = _COUNTS.get(kernel, 0) + 1


def native_switch_name(kernel: str) -> str:
    """Return the per-kernel switch that selects native vs torch inside a shim."""
    return NATIVE_KERNEL_SWITCH_PREFIX + kernel.lstrip("_").upper()


def native_enabled(kernel: str) -> bool:
    """Return whether ``kernel`` may use its delivered native operator right now.

    Independent of (and subordinate to) :func:`enabled`: turning the shim off
    restores the upstream symbol, turning ``native`` off keeps the shim but runs
    its torch body.  Both default to "on".
    """
    raw = os.environ.get(native_switch_name(kernel))
    if raw is None or not raw.strip():
        raw = os.environ.get(NATIVE_MASTER_SWITCH)
    if raw is None or not raw.strip():
        return True
    value = raw.strip().lower()
    if value in _TRUTHY:
        return True
    if value in _FALSY:
        return False
    logger.warning(
        "sglang-kunlun glm53 shims: %s=%r is not a boolean, assuming native on",
        native_switch_name(kernel),
        raw,
    )
    return True


def explicitly_enabled(kernel: str) -> bool:
    """True only when the per-kernel switch is set to a truthy value.

    Used by kernels whose native rung FAILED its numeric gate in this deployment:
    they stay on the torch body by default (the master switch must not re-enable
    them) and can only be re-tried with
    ``SGLANG_KUNLUN_GLM53_NATIVE_<KERNEL>=1`` on purpose.
    """
    raw = os.environ.get(native_switch_name(kernel))
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in _TRUTHY


def native_op(kernel: str, op_name: str, opt_in: bool = False) -> Optional[Callable]:
    """Return the delivered ``xspeedgate_ops`` handle for ``kernel``, or ``None``.

    ``None`` means "use the torch body": the switch is off, or this wheel does
    not expose the op.  Resolution is cached, so the hot path pays one dict
    lookup after the first call.  ``opt_in=True`` marks a kernel whose native
    rung must be requested explicitly (see :func:`explicitly_enabled`).
    """
    allowed = explicitly_enabled(kernel) if opt_in else native_enabled(kernel)
    if not allowed:
        return None
    key = (kernel, op_name)
    handle = _NATIVE_HANDLES.get(key)
    if handle is not None:
        return handle
    if key in _NATIVE_MISSING:
        return None
    try:
        handle = xsg_op(op_name)
    except Exception as exc:  # noqa: BLE001 - missing op is a normal fallback
        handle = _xsg_subnamespace_scan(op_name)
        if handle is None:
            _NATIVE_MISSING.add(key)
            logger.warning(
            "sglang-kunlun glm53 shims: native op %s for %s unavailable (%s: %s); "
            "the torch body serves this kernel",
            op_name,
            kernel,
            type(exc).__name__,
            exc,
        )
        return None
    _NATIVE_HANDLES[key] = handle
    logger.info(
        "sglang-kunlun glm53 shims: %s -> native xspeedgate_ops.%s "
        "(switch %s=%s)",
        kernel,
        op_name,
        native_switch_name(kernel),
        os.environ.get(native_switch_name(kernel), "unset"),
    )
    return handle


def note_native(kernel: str, op_name: str) -> None:
    """Record one dispatch of the native operator for ``kernel``."""
    per_kernel = _NATIVE_COUNTS.setdefault(kernel, {})
    per_kernel[op_name] = per_kernel.get(op_name, 0) + 1


def native_counts() -> Dict[str, Dict[str, int]]:
    """Return a copy of the per-kernel native dispatch counters."""
    return {kernel: dict(ops) for kernel, ops in _NATIVE_COUNTS.items()}


def native_status() -> Dict[str, object]:
    """Return which kernels resolved a native op and how often they ran."""
    return {
        "master_switch": NATIVE_MASTER_SWITCH,
        "resolved": {
            f"{kernel}:{op}": True for (kernel, op) in sorted(_NATIVE_HANDLES)
        },
        "missing": sorted(f"{kernel}:{op}" for (kernel, op) in _NATIVE_MISSING),
        "dispatches": native_counts(),
    }


def capturing() -> bool:
    """True while the current stream is being captured into a graph.

    Adapters that need a host-side scalar (e.g. ``seq_len_sum``) must not sync
    inside a decode-graph capture: they fall back to the torch body for the
    capture and every replay instead (correctness first, the capture contract
    stays intact).
    """
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 - backend without the query: assume eager
        return False


def native_failed(kernel: str, op_name: str, exc: BaseException) -> None:
    """Log a native call that raised; the caller then runs the torch body."""
    logger.warning(
        "sglang-kunlun glm53 shims: native %s for %s failed (%s: %s); "
        "using the torch body for this call",
        op_name,
        kernel,
        type(exc).__name__,
        exc,
    )


_SKIPS: set = set()


def native_skip(kernel: str, op_name: str, reason: str) -> None:
    """Log (once per process) why a native rung declined a call.

    The torch body then serves the call.  Kept to one line per (kernel, reason)
    so a per-step path cannot flood the log, and so the operator-integration
    evidence can say exactly why a wired op did not run.
    """
    key = (kernel, reason)
    if key in _SKIPS:
        return
    _SKIPS.add(key)
    logger.info(
        "sglang-kunlun glm53 shims: native %s for %s skipped: %s (torch body serves)",
        op_name,
        kernel,
        reason,
    )


def out_dtype_name(dtype: torch.dtype) -> Optional[str]:
    """Map a torch dtype onto the ``int8_scaled_mm`` string ABI (None if absent)."""
    return {
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
        torch.float32: "float32",
    }.get(dtype)


def dispatch_counts() -> Dict[str, int]:
    """Return a copy of the per-kernel shim dispatch counters."""
    return dict(_COUNTS)


def reset_counts() -> None:
    """Clear the dispatch counters (used by the unit checks)."""
    _COUNTS.clear()


# ---------------------------------------------------------------------------
# reversible symbol patching
# ---------------------------------------------------------------------------
def _sglang_modules() -> Iterable[object]:
    """Yield every currently imported ``sglang*`` module."""
    for name, module in list(sys.modules.items()):
        if module is None:
            continue
        if name == "sglang" or name.startswith("sglang.") or name.startswith("deep_gemm"):
            yield module


def rebind_imported(original: object, replacement: object) -> int:
    """Rewrite ``from X import Y`` copies of ``original`` to ``replacement``.

    SGLang binds most kernels by value (``from ... import Y``)
    and calls them through the local name, so replacing the definition-site
    attribute alone would leave the hot path on the upstream object.

    ``original is None`` means the definition site did not have the symbol at
    all (``create_missing=True`` on the ``deep_gemm`` stub).  Rewriting every
    attribute that happens to be ``None`` would corrupt unrelated module state —
    observed: ``sglang.srt.distributed.parallel_state._WORLD`` (an
    ``Optional[GroupCoordinator]`` initialised to ``None``) became the shim
    function, and distributed init then died on ``_WORLD.world_size``.
    """
    if original is None:
        return 0
    patched = 0
    for module in _sglang_modules():
        namespace = getattr(module, "__dict__", None)
        if not namespace:
            continue
        for name, value in list(namespace.items()):
            if value is not original:
                continue
            try:
                setattr(module, name, replacement)
            except Exception:  # noqa: BLE001 - module may reject attribute writes
                continue
            patched += 1
    if patched:
        logger.debug(
            "sglang-kunlun glm53 shims: rebound %d imported alias(es)", patched
        )
    return patched


def split_symbol(symbol: str) -> Tuple[Optional[str], str]:
    """Split ``"Klass.attr"`` into ``("Klass", "attr")``; plain names yield ``(None, name)``."""
    head, _, tail = symbol.rpartition(".")
    if head and head[:1].isupper():
        return head, tail
    return None, symbol


def resolve_module(
    module_paths: Iterable[str], symbol: str, create_missing: bool = False
) -> Optional[object]:
    """Return the first importable module in ``module_paths`` that owns ``symbol``.

    ``create_missing`` accepts a module that imports but does not define the
    symbol yet — the case for the stubbed ``deep_gemm``, whose attributes are
    supplied by this batch.
    """
    import importlib

    import_error: Optional[BaseException] = None
    for path in module_paths:
        try:
            module = importlib.import_module(path)
        except Exception as exc:  # noqa: BLE001
            import_error = exc
            continue
        owner, attr = split_symbol(symbol)
        holder = getattr(module, owner, None) if owner else module
        if holder is not None and (create_missing or hasattr(holder, attr)):
            return module
    if import_error is not None:
        logger.debug(
            "sglang-kunlun glm53 shims: %s not resolvable (%s: %s)",
            symbol,
            type(import_error).__name__,
            import_error,
        )
    return None


def patch_symbol(
    kernel: str,
    module_paths: Iterable[str],
    symbol: str,
    factory: Callable[[object], object],
    create_missing: bool = False,
) -> bool:
    """Install ``factory(original)`` in place of ``symbol`` (idempotent).

    Returns True when the symbol is (already) shimmed.
    """
    module = resolve_module(module_paths, symbol, create_missing=create_missing)
    if module is None:
        logger.warning(
            "sglang-kunlun glm53 shims: %s not found in %s; shim for %s is NOT wired",
            symbol,
            tuple(module_paths),
            kernel,
        )
        return False

    state = module.__dict__.setdefault(_STATE_ATTR, {})
    if symbol in state:
        return True

    owner, attr = split_symbol(symbol)
    holder = getattr(module, owner) if owner else module
    original = getattr(holder, attr, None)
    replacement = factory(original)
    rebind_imported(original, replacement)
    setattr(holder, attr, replacement)
    state[symbol] = (original, replacement)
    _PATCHES.append((holder, attr, original, replacement))
    logger.info(
        "sglang-kunlun glm53 shims: %s.%s -> glm53 %s shim (switch %s)",
        module.__name__,
        symbol,
        kernel,
        switch_name(kernel),
    )
    return True


def uninstall(kernel: Optional[str] = None) -> int:
    """Restore every upstream symbol captured by :func:`patch_symbol`.

    ``kernel`` limits the rollback to the symbols installed for that kernel;
    ``None`` rolls the whole batch back.  Returns the number of restored
    symbols.
    """
    restored = 0
    for entry in list(reversed(_PATCHES)):
        module, symbol, original, replacement = entry
        if kernel is not None and _PATCH_MARK.get((id(module), symbol)) != kernel:
            continue
        if original is not None:
            rebind_imported(replacement, original)
        try:
            if original is None:
                delattr(module, symbol)
            else:
                setattr(module, symbol, original)
        except Exception:  # noqa: BLE001
            continue
        module.__dict__.get(_STATE_ATTR, {}).pop(symbol, None)
        if entry in _PATCHES:
            _PATCHES.remove(entry)
        _PATCH_MARK.pop((id(module), symbol), None)
        restored += 1
    return restored


_PATCH_MARK: Dict[Tuple[int, str], str] = {}


def patch_symbol_for(
    kernel: str,
    module_paths: Iterable[str],
    symbol: str,
    factory: Callable[[object], object],
    create_missing: bool = False,
) -> bool:
    """Like :func:`patch_symbol` but remembers which kernel owns the patch."""
    ok = patch_symbol(
        kernel, module_paths, symbol, factory, create_missing=create_missing
    )
    module = resolve_module(module_paths, symbol, create_missing=create_missing)
    if ok and module is not None:
        _PATCH_MARK[(id(module), symbol)] = kernel
        _WIRED.add(kernel)
    return ok


def wired_kernels() -> set:
    """Return the kernels whose upstream symbol has actually been replaced."""
    return set(_WIRED)


# ---------------------------------------------------------------------------
# fp8 e4m3 helpers (no device-side fp8 cast)
# ---------------------------------------------------------------------------
_E4M3_LUT: Dict[str, torch.Tensor] = {}


def on_device(tensor: torch.Tensor) -> bool:
    """True when ``tensor`` lives on the XPU (which this stack reports as CUDA).

    Native ``kunlun_ops`` / ``xspeedgate_ops`` calls are device-only: handed a
    CPU tensor they do not raise, they launch an XPU kernel over host pointers
    and take the process down.  Every native attempt is therefore gated on this
    check, which also lets the whole batch be exercised on CPU in CI.
    """
    return tensor.device.type == "cuda"


def e4m3_lut(device: torch.device) -> torch.Tensor:
    """Return the 256-entry e4m3fn -> fp32 lookup table for ``device``."""
    key = str(device)
    lut = _E4M3_LUT.get(key)
    if lut is None:
        # Built on the host: the CPU cast exists, the device one does not.
        lut = (
            torch.arange(256, dtype=torch.uint8)
            .view(torch.float8_e4m3fn)
            .to(torch.float32)
            .to(device)
        )
        _E4M3_LUT[key] = lut
    return lut


def e4m3_decode(x: torch.Tensor) -> torch.Tensor:
    """Decode an e4m3fn (or its ``uint8`` byte view) tensor to fp32 by table lookup."""
    u8 = x if x.dtype == torch.uint8 else x.view(torch.uint8)
    return e4m3_lut(u8.device)[u8.long()]


def e4m3_bits(x: torch.Tensor) -> torch.Tensor:
    """Encode fp32 ``x`` to e4m3fn **byte patterns** (saturating, round-half-even).

    Replicates the hardware cast bit-exactly without calling it:

    * ``p = floor(log2(|x|))`` from the exponent field (subnormals and zero all
      collapse to the subnormal branch, whose step is ``2**-9``);
    * ``q = round_even(|x| * 2**-(p-3))`` — the scaling factor is a power of two,
      so the multiply is exact and ``round`` is the only rounding point;
    * ``bits = 8 * (p + 6) + q`` — for the subnormal branch this degenerates to
      ``bits = q`` (E=0), and ``q == 8`` carries into the smallest normal, which
      is exactly what the encoding wants.
    """
    a = x.detach().to(torch.float32)
    if not a.is_contiguous():
        a = a.contiguous()
    neg = a < 0
    a = a.abs().clamp(max=448.0)
    exponent = ((a.view(torch.int32) >> 23) & 0xFF) - 127
    p = torch.clamp(exponent, min=-6).to(torch.int32)
    step_exp = -(p - 3)
    scale = torch.pow(torch.tensor(2.0, dtype=torch.float32, device=a.device),
                      step_exp.to(torch.float32))
    q = torch.round(a * scale).to(torch.int32)
    enc = (p + 6) * 8 + q
    # 0x7E == 448.0 is the largest finite e4m3fn; everything above saturates.
    enc = torch.clamp(enc, 0, 0x7E)
    enc = torch.where(neg, enc | 0x80, enc)
    return enc.to(torch.uint8)


def e4m3_write(dst: torch.Tensor, src_fp32: torch.Tensor) -> None:
    """Write fp32 ``src`` into the fp8 tensor ``dst`` as e4m3 bytes (in place)."""
    bits = e4m3_bits(src_fp32).reshape(dst.shape)
    try:
        dst.view(torch.uint8).copy_(bits)
    except Exception:  # noqa: BLE001 - no uint8 view of an fp8 tensor on this build
        dst.copy_(e4m3_decode(bits))


def e4m3_from_bits(bits: torch.Tensor) -> torch.Tensor:
    """Return a ``float8_e4m3fn`` tensor aliasing ``bits`` (uint8 byte patterns)."""
    return bits.view(torch.float8_e4m3fn)


# ---------------------------------------------------------------------------
# misc
# ---------------------------------------------------------------------------
def simulate_negative_index_mask(
    indices: torch.Tensor, num_rows: int
) -> torch.Tensor:
    """Boolean mask of entries that address a real row of a ``num_rows`` table.

    Two separate jobs, kept separate on purpose (``accuracy-debug.md`` §5.2):
    callers must clamp the *index* for memory safety and mask the *value* for
    numerical correctness.  This helper answers the second question.
    """
    return (indices >= 0) & (indices < num_rows)


def _xsg_subnamespace_scan(op_name: str):
    """Fallback: the op may be registered under a same-prefix subnamespace
    (older wheels/split registration); scan one level for a callable whose
    name matches ``op_name``.  Returns None when nothing is found."""
    try:
        import torch
        prefix = op_name.split("_")[0]
        for attr in dir(torch.ops.xspeedgate_ops):
            obj = getattr(torch.ops.xspeedgate_ops, attr, None)
            if obj is None or not hasattr(obj, "_op_namespace"):
                continue
            if attr != prefix and attr != op_name:
                continue
            for child in dir(obj):
                if child == op_name or child.endswith("_" + op_name):
                    cand = getattr(obj, child)
                    if callable(cand):
                        return cand
                # attr is the prefix; also try direct child == op_name
        return None
    except Exception:
        return None


def xsg_op(name: str) -> Callable:
    """Return an XSpeedGate op handle, whatever namespace this wheel exposes.

    Depending on the wheel, the same op is reachable as
    ``xspeedgate_ops.ops.<name>`` (the handle ``patch_torch_ops_namespace``
    returns), ``torch.ops.xspeedgate_ops.<name>``, or the flattened
    ``torch.ops.<name>``.  Resolve at call time so a wheel difference degrades
    to the torch fallback instead of an AttributeError at import.
    """
    import importlib

    errors = []
    try:
        module = importlib.import_module("xspeedgate_ops")
        handle = getattr(getattr(module, "ops", None), name, None)
        if callable(handle):
            return handle
    except Exception as exc:  # noqa: BLE001
        errors.append(f"xspeedgate_ops.ops: {exc}")
    for holder_name, holder in (
        ("torch.ops.xspeedgate_ops", getattr(torch.ops, "xspeedgate_ops", None)),
        ("torch.ops", torch.ops),
    ):
        if holder is None:
            continue
        try:
            handle = getattr(holder, name)
            if callable(handle):
                return handle
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{holder_name}: {exc}")
    raise AttributeError(
        f"xspeedgate op {name!r} is not reachable in this wheel ({'; '.join(errors)})"
    )


class KernelLauncher:
    """Triton-compatible call adapter for a replaced ``@triton.jit`` kernel.

    Upstream launches these as ``kernel[grid](*args, CONST=...)``; the shim body
    is an ordinary function, so the launcher swallows the grid (turning it into a
    keyword only when the body asks for it) and forwards everything else.

    Deliberately local rather than reusing ``kernel_ops.KernelLauncher``:
    importing ``sglang_kunlun.kernels.kernel_ops`` drags in the MoE token
    dispatcher, which imports ``flashinfer.comm.mnnvl`` and therefore
    ``cuda-python`` — absent on this image.  A shim batch must not be able to
    take the plugin down through an unrelated optional dependency
    (``debug-loop.md`` §6.1: operator-level fallbacks are imported one by one and
    independently).
    """

    __slots__ = ("name", "impl", "_takes_grid")

    def __init__(self, name: str, impl: Callable):
        self.name = name
        self.impl = impl
        # The signature is static at registration time, so bind it once here
        # instead of re-parsing it on every indexed invocation (measured
        # ~179µs/call across ~2712 calls in a GLM53 decode trace; see
        # defect_code_evidence 初始化冗余: 反射热路径).  A callable whose
        # signature cannot be resolved keeps the old behaviour of never
        # injecting ``grid``.
        self._takes_grid = "grid" in self._param_names(impl)

    @staticmethod
    def _param_names(impl: Callable) -> dict:
        try:
            import inspect

            return inspect.signature(impl).parameters
        except (TypeError, ValueError):
            return {}

    def __getitem__(self, grid):
        """Return the callable that Triton's ``kernel[grid]`` syntax produces."""
        takes_grid = self._takes_grid

        def run(*args, **kwargs):
            if takes_grid:
                kwargs.setdefault("grid", grid)
            return self.impl(*args, **kwargs)

        return run

    def __call__(self, *args, **kwargs):
        """Invoke the replacement directly for non-indexed call sites."""
        return self.impl(*args, **kwargs)


def kernel_launcher(symbol: str, impl: Callable) -> object:
    """Wrap ``impl`` so it is callable both as ``fn(*a)`` and ``fn[grid](*a)``."""
    return KernelLauncher(symbol, impl)


def resolve_qwen_style_seq_lens(seq_lens: torch.Tensor) -> Tuple[int, int]:
    """Return ``(num_rows, next_n)`` for a 1-D ``[B]`` or 2-D ``[B, next_n]`` seqlens."""
    if seq_lens.dim() == 2:
        return int(seq_lens.shape[0]), int(seq_lens.shape[1])
    return int(seq_lens.shape[0]), 1
