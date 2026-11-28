"""KLX MegaMoE plugin hooks for SGLang v1.0."""

from __future__ import annotations

import logging
import os

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)


def _is_megamoe() -> bool:
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    return get_moe_a2a_backend().is_megamoe()


def _on_kunlun() -> bool:
    """Return True when serving on Kunlun XPU."""
    return (
        os.environ.get("SGLANG_USE_XPU") == "1"
        or os.environ.get("SGLANG_PLATFORM", "").lower() == "kunlun"
    )


@plugin_hook(
    "sglang.srt.arg_groups.mega_moe_hook.check_mega_moe_compat",
    type=HookType.AROUND,
)
def megamoe_compat_kunlun(original, server_args, *args, **kwargs):
    """Enforce TBO/SBO exclusion while bypassing CUDA SM90/SM100 gate on Kunlun."""
    if not _on_kunlun():
        return original(server_args, *args, **kwargs)

    from sglang.srt.arg_groups.overrides import resolving_view

    cfg = resolving_view(server_args)
    if cfg.moe_a2a_backend != "megamoe":
        return None
    if cfg.enable_two_batch_overlap or cfg.enable_single_batch_overlap:
        raise ValueError(
            "--moe-a2a-backend megamoe has no two-batch / single-batch overlap "
            "decomposition; disable --enable-two-batch-overlap and "
            "--enable-single-batch-overlap."
        )
    return None


@plugin_hook(
    "sglang.srt.arg_groups.mega_moe_hook.validate_mega_moe_token_budget",
    type=HookType.AROUND,
)
def megamoe_token_budget_kunlun(original, server_args, *args, **kwargs):
    """Skip DeepGEMM token-budget check because KLX sizes workspace dynamically."""
    if _on_kunlun():
        return None
    return original(server_args, *args, **kwargs)


@plugin_hook(
    "sglang.srt.arg_groups.overrides._a2a_backend_overrides",
    type=HookType.AROUND,
)
def megamoe_xshmem_env(original, view, *args, **kwargs):
    """Configure XSHMEM_MODE and XSHMEM_SYMMETRIC_SIZE before workers spawn."""
    result = original(view, *args, **kwargs)
    if getattr(view, "moe_a2a_backend", None) != "megamoe":
        return result

    from sglang_kunlun.hooks.layers.moe.klx_megamoe import (
        megamoe_capacity_for,
        megamoe_xshmem_size,
    )

    if os.environ.get("XSHMEM_MODE") is None:
        os.environ["XSHMEM_MODE"] = "1"
        logger.warning("MegaMoE: XSHMEM_MODE is set to 1.")

    needed = megamoe_xshmem_size(view)
    current = os.environ.get("XSHMEM_SYMMETRIC_SIZE")
    if current is None:
        os.environ["XSHMEM_SYMMETRIC_SIZE"] = str(needed)
        logger.warning(
            "MegaMoE: XSHMEM_SYMMETRIC_SIZE set to %d bytes (%.2f GiB) for "
            "%d-token per-rank capacity.",
            needed,
            needed / 2**30,
            megamoe_capacity_for(view),
        )
    elif int(current) < needed:
        logger.warning(
            "MegaMoE: XSHMEM_SYMMETRIC_SIZE=%s is below %d bytes (%.2f GiB) "
            "needed for %d-token capacity.",
            current,
            needed,
            needed / 2**30,
            megamoe_capacity_for(view),
        )
    return result


@plugin_hook(
    "sglang_kunlun.hooks.layers.quantization.compressed_tensors.schemes."
    "compressed_tensors_wna16_moe.KunlunCompressedTensorsWNA16MoE."
    "process_weights_after_loading",
    type=HookType.AFTER,
)
def megamoe_build_weights(*args, **kwargs):
    """Interleave W4A8 expert weights into hydrax layout and init workspace."""
    if not _is_megamoe():
        return

    from sglang_kunlun.hooks.layers.moe.klx_megamoe import (
        build_megamoe_expert_weights,
        megamoe_init_symm_buffer,
    )

    candidates = list(args) + list(kwargs.values())
    layer = next((c for c in candidates if hasattr(c, "w13_weight_packed")), None)
    if layer is None:
        logger.warning(
            "MegaMoE: process_weights_after_loading saw no packed W4A8 layer "
            "(args=%s); fused path stays off.",
            [type(a).__name__ for a in candidates],
        )
        return
    if build_megamoe_expert_weights(layer):
        megamoe_init_symm_buffer(layer)


@plugin_hook(
    "sglang.srt.layers.moe.mega_moe.allocate_mega_moe_buffers",
    type=HookType.AROUND,
)
def allocate_mega_moe_buffers_kunlun(original, model, *args, **kwargs):
    """Replace DeepGEMM buffer pre-allocation with KLX hydrax workspace setup."""
    if not _on_kunlun():
        return original(model, *args, **kwargs)
    from sglang_kunlun.hooks.layers.moe.klx_megamoe import (
        allocate_megamoe_buffers_for_model,
    )

    allocate_megamoe_buffers_for_model(model)
    return None


@plugin_hook(
    "sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward",
    type=HookType.AROUND,
)
def megamoe_forward(original, moe, hidden_states, *args, **kwargs):
    """Dispatch DeepseekV2MoE to KLX MegaMoE when hydrax weights are built."""
    if _is_megamoe():
        from sglang_kunlun.hooks.layers.moe.klx_megamoe import (
            forward_megamoe_deepseek,
            should_use_megamoe,
        )

        if should_use_megamoe(moe):
            forward_batch = args[0] if len(args) > 0 else kwargs.get("forward_batch")
            allocator = (
                args[1]
                if len(args) > 1
                else kwargs.get("gemm_output_zero_allocator")
            )
            input_ids_global = (
                args[3] if len(args) > 3 else kwargs.get("input_ids_global")
            )
            skip_shared = (
                args[4]
                if len(args) > 4
                else bool(kwargs.get("skip_shared_experts", False))
            )
            return forward_megamoe_deepseek(
                moe,
                hidden_states,
                forward_batch=forward_batch,
                gemm_output_zero_allocator=allocator,
                input_ids_global=input_ids_global,
                skip_shared_experts=skip_shared,
            )
    return original(moe, hidden_states, *args, **kwargs)
