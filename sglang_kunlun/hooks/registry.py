"""General plugin entry point for Kunlun hooks.

``register_all()`` imports each module that owns ``@plugin_hook(...)``
registrations. The order is intentional: foundational hooks and attention
module redirects must be registered before higher-level subsystem hooks.
"""

from __future__ import annotations

import importlib
import logging

logger = logging.getLogger(__name__)

HOOK_MODULES = (
    # First: it only flips one module flag, and every later hook that runs under
    # a profiler depends on it (see the module docstring).
    "sglang_kunlun.hooks.custom_op_eager",
    "sglang_kunlun.hooks.utils",
    "sglang_kunlun.hooks.server_args",
    # Release hook for startup argument validation: must register before any arg_groups parsing.
    "sglang_kunlun.hooks.arg_groups",
    "sglang_kunlun.hooks.layers",
    "sglang_kunlun.hooks.hisparse",
    "sglang_kunlun.hooks.mem_cache",
    "sglang_kunlun.hooks.model_loader",
    "sglang_kunlun.hooks.model_executor",
    "sglang_kunlun.hooks.sampling",
    "sglang_kunlun.hooks.managers",
    "sglang_kunlun.hooks.distributed",
    "sglang_kunlun.hooks.constrained",
    "sglang_kunlun.hooks.disaggregation",
    "sglang_kunlun.models",
    "sglang_kunlun.hooks.models",
    "sglang_kunlun.hooks.speculative",
    "sglang_kunlun.hooks.production_precision",
    "sglang_kunlun.hooks.mtp_production",
    "sglang_kunlun.hooks.ragged_draft_extend",
    "sglang_kunlun.hooks.function_call",
    "sglang_kunlun.hooks.parser",
    "sglang_kunlun.hooks.entrypoints",
    # Last of the in-package modules: it wraps call sites the others REPLACE,
    # so it must not be the function a production hook resolves against.
    # Inert unless SGLANG_KUNLUN_SEG=1.
    "sglang_kunlun.hooks.stage_timing",
)

# Diagnostics live outside ``sglang_kunlun``. They register last so that no
# production hook can resolve against a probe-wrapped function, and they are
# optional: a deployment without the ``debug`` package simply skips them.
DEBUG_HOOK_MODULES = (
    "debug.tensor_dump_hooks",
    "debug.dsv4_mtp_nextn_probes",
    "debug.mtp_alignment_plugin",
    "debug.ragged_draft_attention_probe",
)


def register_all() -> None:
    """Import every hook module so decorators register with ``HookRegistry``."""
    from sglang_kunlun.bootstrap import _kunlun_pre_shim
    from sglang_kunlun.bootstrap import env_compat

    _kunlun_pre_shim()
    env_compat.install()


    # Gate off Kimi-K3 fused features that have no Kunlun equivalent. Must run
    # before any ServerArgs/model code reads the corresponding env variables.
    from sglang_kunlun.platform.k3_capabilities import disable_unsupported_k3_features

    disable_unsupported_k3_features()
    from sglang_kunlun.kernels import deep_geem_hook as _deep_geem_hook  # noqa: F401
    from sglang_kunlun.kernels import flashinfer_hook as _flashinfer_hook  # noqa: F401
    from sglang_kunlun.kernels import k3_conv_registry as _k3_conv_registry  # noqa: F401
    from sglang_kunlun.kernels import interleave_rows as _interleave_rows  # noqa: F401
    from sglang_kunlun.kernels import kernel_ops, kernel_registry

    # Operators built from the XSpeedGate tree and shipped as a SECOND .so next
    # to the installed wheel (`TORCH_LIBRARY_FRAGMENT_EXPAND` lets it add to the
    # same `torch.ops.xspeedgate_ops` namespace). Import before
    # `kernel_ops.install()` so the wiring below can test for the ops. Verified
    # offline: 256 -> 257 operators, nothing lost, `sparse_mixed_attn_int8`
    # intact. A missing/unloadable .so only logs and leaves the torch
    # fallbacks in place.
    from sglang_kunlun import extra_ops as _extra_ops  # noqa: F401

    # V4.1 low-ratio (compress_ratio 1/2) kernel replacements. Must be imported
    # before kernel_ops.install(), which snapshots the registration tables.
    from sglang_kunlun.kernels import dsv41_low_ratio as _dsv41_low_ratio  # noqa: F401
    from sglang_kunlun.hooks.speculative import (  # noqa: F401
        simulated_accept_torch as _simulated_accept,
    )
    from sglang_kunlun.kernels import dsv41_mhc as _dsv41_mhc  # noqa: F401

    # Must precede kernel_ops.install(): ``sglang.kernels.selector`` caches
    # resolved callables (``lru_cache`` on ``_resolve``), so the override has to
    # be in place before any op is resolved for the first time.
    kernel_registry.install()

    # Breakable prefill graphs currently only replay batches that carry a prefix
    # (`InterleaveBCGInput.allows_replay` requires `prefix_lens is not None`), so
    # cold chunks -- most of a 200-request SLO cell -- run eager. Gated by
    # SGLANG_KUNLUN_BCG_ALLOW_COLD_REPLAY, off by default.
    try:
        from sglang_kunlun.hooks.layers import cp_bcg as _cp_bcg

        _cp_bcg.install()
    except Exception:
        logger.warning(
            "sglang-kunlun: CP-BCG cold-replay seam failed to install",
            exc_info=True,
        )

    # MiniMax-M3 lives in one self-contained package: importing it applies the
    # Triton compatibility patches the upstream sparse modules need at import
    # time and registers the model's JIT replacements. Must run before
    # kernel_ops.install() (which resolves every registered kernel target) and
    # before the generic hook modules pull upstream MiniMax code in.
    importlib.import_module("sglang_kunlun.hooks.models.minimax")

    # QuaRot-R1 rotated checkpoints (INT8-Dynamic) carry two block-diagonal
    # corrections for the MTP head; without them accept collapses to ~2 %.
    importlib.import_module("sglang_kunlun.hooks.models.glm53_mtp_rotation")
    importlib.import_module("sglang_kunlun.hooks.models.glm53_lmhead_rotation")

    legacy_jit_specs = [
        key
        for key, spec in kernel_ops._JIT_OPS.items()
        if spec.module_path.startswith("sglang.jit_kernel.")
    ]
    for key in legacy_jit_specs:
        kernel_ops._JIT_OPS.pop(key)
    if legacy_jit_specs:
        logger.info(
            "sglang-kunlun: ignored %d removed sglang.jit_kernel registrations",
            len(legacy_jit_specs),
        )
    kernel_ops.install()
    kernel_registry.log_resolution_report_once()
    for module_name in HOOK_MODULES:
        importlib.import_module(module_name)

    # Kunlun: under the torch profiler the custom_op fast path forces ops onto the
    # dispatcher, where Kunlun XPU tensors (CPU dispatch key under XMLIR) miss every
    # registered backend and fall to CPU -> crash (inplace_all_reduce etc.). The only way to
    # avoid the crash is to stay on the direct-eager path even while profiling: neutralize
    # `_profiling`. Trade-off: a few sglang custom ops lose their host-side name label in
    # the trace; all XPU kernels are still captured. Done here (after base import) to dodge
    # the custom_op circular-import seen in pre_shim.
    try:
        from sglang.srt.utils import custom_op as _cop

        _cop._profiling = lambda: False
    except Exception:
        logger.warning(
            "sglang-kunlun: custom_op profiling-path patch failed", exc_info=True
        )
    debug_modules = 0
    for module_name in DEBUG_HOOK_MODULES:
        try:
            importlib.import_module(module_name)
        except ImportError:
            logger.debug("sglang-kunlun: debug hooks unavailable: %s", module_name)
        else:
            debug_modules += 1
    logger.info(
        "sglang-kunlun: %d hook modules registered, %d debug hook modules "
        "registered, %d triton ops, %d jit ops and %d kernel-registry overrides "
        "installed",
        len(HOOK_MODULES),
        debug_modules,
        len(kernel_ops.registered_triton_ops()),
        len(kernel_ops.registered_jit_ops()),
        len(kernel_registry.registered_overrides()),
    )
