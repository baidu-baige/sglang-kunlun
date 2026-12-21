"""ERNIE 5.5 MegaMoE gate relaxation for Kunlun.

The generic ``check_mega_moe_compat`` SM90/SM100 relaxation lives in
``hooks/layers/moe/megamoe.py`` (``megamoe_compat_kunlun``); this module only
owns the ERNIE-5.5-specific gate: 1.0 rejects ``--moe-a2a-backend megamoe``
for DSpark+DP-attention through the ``_DSPARK_DP_A2A_BACKENDS`` registry
because the upstream MegaMoE kernel hardcodes SwiGLU, while Kunlun serves
the W4A8 SiTU experts with its own hydrax ``int8_int4_mega_moe`` kernel.
"""

from __future__ import annotations

from sglang.srt.plugins.hook_registry import HookType, plugin_hook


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
    hooking the shared helpers directly would flip SM100/FP4 process-wide
    (bf16 GEMM backend selection then demands cutlass).

    1.0 rewrote the ERNIE 5.5 overrides: the module no longer carries
    ``is_sm100_supported`` / ``model_config_of`` bindings, and the MegaMoE
    rejection moved to the ``_DSPARK_DP_A2A_BACKENDS`` registry
    (``register_dspark_dp_a2a_backends(ERNIE5_5_MOE_ARCH, ("none", "deepep"))``,
    consumed later by ``speculative_hook._handle_dspark``). Widen that
    registry entry for the Kunlun run instead; the patch is sticky because
    the consumer runs in a later resolution step, and it is Kunlun-scoped
    like every other hook in this plugin.
    """
    from sglang.srt.arg_groups import model_override_base as mob
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.configs.ernie55 import ERNIE5_5_MOE_ARCH

    cfg = resolving_view(server_args)
    if architecture != ERNIE5_5_MOE_ARCH or (
        cfg.moe_a2a_backend != "megamoe"
        and cfg.speculative_moe_a2a_backend != "megamoe"
    ):
        return original_fn(architecture, server_args, hf_config)
    allowed = mob._DSPARK_DP_A2A_BACKENDS.get(ERNIE5_5_MOE_ARCH, ())
    if "megamoe" not in allowed:
        mob._DSPARK_DP_A2A_BACKENDS[ERNIE5_5_MOE_ARCH] = tuple(allowed) + (
            "megamoe",
        )
    return original_fn(architecture, server_args, hf_config)
