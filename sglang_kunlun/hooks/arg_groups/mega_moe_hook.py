"""Relax ``check_mega_moe_compat`` for Kunlun: skip the CUDA SM90/SM100 gate.

Moved out of base sglang (``arg_groups/mega_moe_hook.py``) into the plugin so the
base tree stays pristine across re-pulls. Kunlun presents as CUDA SM80
(``is_cuda=True, device_sm=80``), which upstream's SM90/SM100 capability gate
rejects, but Kunlun runs its own hydrax ``int8_int4_mega_moe`` kernel over xshmem
symmetric memory, so that gate does not apply. This hook only exists in the
Kunlun plugin, so it is inherently Kunlun-scoped. The two-batch / single-batch
overlap constraint is preserved (the megamoe kernel has no overlap split).
"""

from __future__ import annotations

from sglang.srt.plugins.hook_registry import HookType, plugin_hook


@plugin_hook(
    "sglang.srt.arg_groups.mega_moe_hook.check_mega_moe_compat",
    type=HookType.AROUND,
)
def check_mega_moe_compat_kunlun(original_fn, server_args):
    """Skip upstream's SM90/SM100 capability gate for Kunlun megamoe."""
    from sglang.srt.arg_groups.model_override_base import resolving_view

    cfg = resolving_view(server_args)
    if cfg.moe_a2a_backend != "megamoe":
        return original_fn(server_args)
    if cfg.enable_two_batch_overlap or cfg.enable_single_batch_overlap:
        # The fused kernel has no dispatch_a / combine_a split for TBO / SBO.
        raise ValueError(
            "--moe-a2a-backend megamoe has no two-batch / single-batch overlap "
            "decomposition; disable --enable-two-batch-overlap and "
            "--enable-single-batch-overlap."
        )
    # Kunlun runs its own MegaMoE kernel and reports SM80; the upstream
    # CUDA SM90/SM100 / HIP gate would reject it, so skip it here.
    return


class _Fp4ExpertsView:
    """Read-only view reporting ``is_fp4_experts = True`` for one call site."""

    __slots__ = ("_inner",)
    is_fp4_experts = True

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)


@plugin_hook(
    "sglang.srt.arg_groups.overrides.collect_model_override_declarations",
    type=HookType.AROUND,
)
def ernie55_megamoe_gates_kunlun(original_fn, architecture, server_args, hf_config):
    """Relax upstream's SM100 + MXFP4 MegaMoE gates for ERNIE 5.5 on Kunlun.

    ``model_overrides/ernie55._ernie55_overrides`` rejects
    ``--moe-a2a-backend megamoe`` unless the platform is SM100 and the
    checkpoint's routed experts are MXFP4 -- both are the SM100 DeepGEMM
    kernel's requirements, while Kunlun serves the W4A8 checkpoint with its
    own hydrax ``int8_int4_mega_moe`` kernel.

    The relaxations are scoped by hand: HookRegistry propagates a patched
    name to every module holding the same ``from X import Y`` binding, so
    hooking the shared helpers (``is_sm100_supported``, ``model_config_of``)
    directly would flip SM100/FP4 process-wide (bf16 GEMM backend selection
    then demands cutlass). Patching the ernie55 module's own bindings only
    for the duration of its provider call keeps the rest of the process on
    the real functions.
    """
    import sys

    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.configs.ernie55 import ERNIE5_5_MOE_ARCH

    cfg = resolving_view(server_args)
    module = sys.modules.get("sglang.srt.arg_groups.model_overrides.ernie55")
    if (
        architecture != ERNIE5_5_MOE_ARCH
        or module is None
        or (
            cfg.moe_a2a_backend != "megamoe"
            and cfg.speculative_moe_a2a_backend != "megamoe"
        )
    ):
        return original_fn(architecture, server_args, hf_config)
    orig_sm100 = module.is_sm100_supported
    orig_model_config_of = module.model_config_of
    module.is_sm100_supported = lambda: True
    module.model_config_of = lambda sa: _Fp4ExpertsView(orig_model_config_of(sa))
    try:
        return original_fn(architecture, server_args, hf_config)
    finally:
        module.is_sm100_supported = orig_sm100
        module.model_config_of = orig_model_config_of
