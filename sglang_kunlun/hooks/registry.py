# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""General plugin entry point for Kunlun hooks.

``register_all()`` imports each module that owns ``@plugin_hook(...)``
registrations. The order is intentional: foundational hooks and attention
module redirects must be registered before higher-level subsystem hooks.
"""

from __future__ import annotations

import importlib
import logging
import os

logger = logging.getLogger(__name__)

HOOK_MODULES = (
    "sglang_kunlun.hooks.utils.common",
    "sglang_kunlun.hooks.layers",
    "sglang_kunlun.hooks.mem_cache",
    "sglang_kunlun.hooks.model_executor",
    "sglang_kunlun.hooks.distributed",
    "sglang_kunlun.hooks.constrained",
    "sglang_kunlun.hooks.disaggregation",
    "sglang_kunlun.hooks.entrypoints",
    "sglang_kunlun.models",
    "sglang_kunlun.hooks.speculative",
    # Individual module, not the ``sglang_kunlun.hooks.models`` package: the
    # sibling deepseek_v4.py in that package is currently unregistered and
    # references an unimported ``kunlun_ops``, so importing the package would
    # activate a hook that raises NameError. Wire modules in one at a time.
    "sglang_kunlun.hooks.models.kimi_k3",
    # GLM-5.3 HF-config repair (``head_dim`` -> ``qk_rope_head_dim`` alias
    # collision in the glm_moe_dsa config class); must be registered before the
    # first ModelConfig is built.
    "sglang_kunlun.hooks.models.glm53_config",
    # GLM-5.3 fp16-serve restore (``w_kc``/``w_vc`` + unquantised attention
    # Linears back to the served dtype at ``post_load_weights``); inert unless
    # ``--dtype fp16``.
    "sglang_kunlun.hooks.models.glm53_precision",
    # GLM-5.3 bmm-only fp16 experiment: the two absorbed-MLA bmm hooks
    # (statement k-bmm + whole-function ``_mla_absorbed_v_bmm``) register only
    # when SGLANG_KUNLUN_MLA_BMM_FP16=1.
    "sglang_kunlun.hooks.models.glm53_bmm_fp16",
    # GLM-5.3 absorbed-MLA v-bmm: replace the forward_absorb_core torch.bmm
    # with xspeedgate_ops.mla_v_correction_bmm. Registers only when
    # SGLANG_KUNLUN_MLA_V_BMM=1.
    "sglang_kunlun.hooks.models.glm53_v_bmm",
    # GLM-5.3 per-layer activation stats: with SGLANG_KUNLUN_LAYER_STATS=<path>
    # the loaded model appends absmax/absmean/NaN/Inf per layer for the first
    # few forwards (bf16-vs-fp16 divergence localisation); inert otherwise.
    "sglang_kunlun.hooks.models.glm53_layer_stats",
    # GLM-5.3 model-struct dump: with SGLANG_KUNLUN_DUMP_MODEL_STRUCT=1 the
    # weight-loaded model prints its full module tree into the engine log
    # (``[MODEL-STRUCT-BEGIN]`` markers) for perf-024's channel ①; inert
    # otherwise.
    "sglang_kunlun.hooks.models.glm53_model_struct",
    "sglang_kunlun.hooks.models.mla",

)


def register_all() -> None:
    """Import every hook module so decorators register with ``HookRegistry``."""
    from sglang_kunlun.bootstrap.pre_shim import patch_float16_kv_cache
    from sglang_kunlun.bootstrap.glm53_reasoning import install as install_reasoning

    # Standard entry-point discovery can run without Kunlun env at Python
    # startup. Repair loaded objects and intercept subsequent engine imports.
    install_reasoning()

    try:
        patch_float16_kv_cache()
    except Exception as exc:
        logger.warning("sglang-kunlun: float16 KV cache patch failed: %s", exc)

    try:
        from sglang_kunlun.hooks.models.kimi_k3 import install_expert_location_config

        install_expert_location_config()
    except Exception as exc:
        logger.warning("sglang-kunlun: expert location config install failed: %s", exc)

    from sglang_kunlun.kernels import deep_geem_hook as _deep_geem_hook  # noqa: F401
    from sglang_kunlun.kernels import flashinfer_hook as _flashinfer_hook  # noqa: F401
    from sglang_kunlun.kernels import kernel_ops
    # A/B KDA op replacements: must import AFTER kernel_ops (captures its
    # registrations as fallbacks) and BEFORE kernel_ops.install().
    from sglang_kunlun.kernels import kda_hook as _kda_hook  # noqa: F401
    # MTP draft-decode replacements (draft topk1 argmax) — same ordering rule:
    # register before kernel_ops.install() applies the table.
    from sglang_kunlun.kernels import mtp_hook as _mtp_hook  # noqa: F401

    try:
        from sglang_kunlun.bootstrap import module_alias

        module_alias.install()
        module_alias.bind_parent_attributes()
    except Exception as exc:
        logger.warning("sglang-kunlun: kernel module alias binding failed: %s", exc)

    try:
        from sglang_kunlun.hooks.entrypoints.http_server import (
            patch_completion_request_is_warmup,
            patch_generate_req_input_extra_kwargs,
        )

        patch_completion_request_is_warmup()
        patch_generate_req_input_extra_kwargs()
    except Exception as exc:
        logger.warning("sglang-kunlun: completions request patches failed: %s", exc)

    try:
        from sglang_kunlun.hooks.entrypoints.http_server import (
            patch_function_call_parser_legacy_tag_alias,
        )

        patch_function_call_parser_legacy_tag_alias()
    except Exception as exc:
        logger.warning("sglang-kunlun: function call parser patch failed: %s", exc)

    kernel_ops.install()

    # GLM-5.3 torch/native shim batch (skm-004): a reversible fallback for every
    # 待自研 kernel of the operator gap report.  Deliberately placed here — after
    # ``kernel_ops.install()`` (whose clamp_position / topk_transform_512_v2
    # bindings this batch supersedes) but *before* the upper-level hook imports,
    # per debug-loop.md §6.1: operator-level fallbacks are installed first, one by
    # one and independently, so a failing hook module cannot take them with it.
    # Master switch: SGLANG_KUNLUN_GLM53_TORCH_SHIMS (default on); per-kernel
    # override: SGLANG_KUNLUN_GLM53_SHIM_<KERNEL>.
    try:
        from sglang_kunlun.shims import glm53 as _glm53_shims

        _glm53_shims.install()
    except Exception as exc:
        logger.warning("sglang-kunlun: glm53 shim batch install failed: %s", exc)

    try:
        from sglang_kunlun.kernels import torch_dispatch

        torch_dispatch.install()
    except Exception as exc:
        logger.warning("sglang-kunlun: torch dispatch routing failed: %s", exc)

    try:
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_compress_old_prefill_plan

        patch_compress_old_prefill_plan()
    except Exception as exc:
        logger.warning("sglang-kunlun: compress_old prefill plan patch failed: %s", exc)

    try:
        from sglang_kunlun.hooks.layers.attention.dsv4.compressor import (
            patch_compressor_online_state_slot_offset_kwarg,
        )

        patch_compressor_online_state_slot_offset_kwarg()
    except Exception as exc:
        logger.warning(
            "sglang-kunlun: create_paged_compressor_data online_state_slot_offset "
            "compat patch failed: %s",
            exc,
        )

    try:
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_compress_old_forward

        patch_compress_old_forward()
    except Exception as exc:
        logger.warning("sglang-kunlun: compress_old compress_forward patch failed: %s", exc)

    try:
        from sglang_kunlun.kernels.dsv4_torch_shim import patch_compress_old_norm_rope

        patch_compress_old_norm_rope()
    except Exception as exc:
        logger.warning("sglang-kunlun: compress_old norm_rope patch failed: %s", exc)

    try:
        from sglang_kunlun.hooks.layers.attention.dsv4.compressor import (
            patch_compressor_forward_cuda_alias,
        )

        patch_compressor_forward_cuda_alias()
    except Exception as exc:
        logger.warning("sglang-kunlun: Compressor forward_cuda alias patch failed: %s", exc)

    try:
        from sglang_kunlun.hooks.layers.attention.dsv4.compressor import (
            patch_backend_v1_compressor_mixin,
        )

        patch_backend_v1_compressor_mixin()
    except Exception as exc:
        logger.warning("sglang-kunlun: v1 compressor mixin rebind failed: %s", exc)

    for module_name in HOOK_MODULES:
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            # The pod's plugin tree lags the checkout: a module listed here but
            # not deployed (glm53_bmm_fp16, glm53_model_struct) must not abort
            # the rest of the registration, including later hooks.
            logger.warning(
                "sglang-kunlun: hook module %s not deployed (%s); skipped",
                module_name,
                exc,
            )

    # Bind the DeepSeek-V4 flash_mla adapters now that sglang.srt.* is
    # importable (get_mla_metadata / flash_mla_with_kvcache / flash_mla_sparse_fwd).
    try:
        from sglang_kunlun.bootstrap.sgl_kernel_stub import install_flash_mla_shim

        install_flash_mla_shim()
    except Exception as exc:
        logger.warning("sglang-kunlun: flash_mla shim install failed: %s", exc)

    logger.info(
        "sglang-kunlun: %d hook modules registered, %d triton ops and %d jit ops installed",
        len(HOOK_MODULES),
        len(kernel_ops.registered_triton_ops()),
        len(kernel_ops.registered_jit_ops()),
    )
