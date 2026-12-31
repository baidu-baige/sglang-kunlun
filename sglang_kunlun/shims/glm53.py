# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""GLM-5.3 torch/native shim batch: orchestrator for all 21 待自研 kernels.

This module is the single integration point of the batch.  It is imported from
``sglang_kunlun.hooks.registry.register_all`` **after** ``kernel_ops.install()``
so the plugin's own table is already applied and ``sglang.srt.*`` importable.

Coverage (skm-002 ``operator_gap_report.json`` — 21 kernels, P0 and P1, no
priority escape).  Each row is ``(kernel, group module, upstream call site)``:

===================  ==================  =============================================
router               ``glm53_router``    moe/moe_fused_gate.py:343
quantisation         ``glm53_quant``     compressed_tensors_w8a8_int8.py:177,
                                         compressed_tensors.py:192
attention            ``glm53_attn``      dsa_backend.py:2407 / :2460,
                                         dsa/dequant_k_cache.py:255
indexer              ``glm53_dsa``       dsa/triton_kernel.py:10,
                                         dsa/index_buf_accessor.py:632,
                                         dsa_indexer.py:1419 / :1134 / :1098
top-k                ``glm53_topk``      dsv4/topk.py:86 / :69
DSA metadata         ``glm53_meta``      dsa_metadata.py:15 / :211 / :459
small kernels        ``glm53_misc``      attention/clamp_position.py:34,
                                         embeddings/vocab_parallel_embedding.py:9,
                                         grammar/bitmask_ops.py:14,
                                         grammar/token_filter_ops.py:27 / :58
===================  ==================  =============================================

Discipline (``torch_shim_batch/SKILL.md`` + ``debug-loop.md`` §6.1):

* every group module captures the upstream object before replacing it and keeps
  it, so :func:`uninstall` restores the upstream behaviour;
* every group is imported and installed under its own ``try/except`` so one
  broken shim cannot take the others (or the plugin) down;
* each kernel has its own env switch on top of the master switch;
* these are **declared fallbacks**, never XPU-ready: the downstream
  operator_candidate_integration swaps them for the skm-003 operators.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

from sglang_kunlun.shims import _common
from sglang_kunlun.shims import glm53_attn
from sglang_kunlun.shims import glm53_dsa
from sglang_kunlun.shims import glm53_meta
from sglang_kunlun.shims import glm53_misc
from sglang_kunlun.shims import glm53_quant
from sglang_kunlun.shims import glm53_router
from sglang_kunlun.shims import glm53_topk

logger = logging.getLogger(__name__)

#: kernel -> shim source module (relative to the plugin copy)
SHIM_SOURCES: Dict[str, str] = {
    "_router_triton_kernel": "sglang_kunlun/shims/glm53_router.py",
    "int8_scaled_mm": "sglang_kunlun/shims/glm53_quant.py",
    "get_moe_scheme": "sglang_kunlun/shims/glm53_quant.py",
    "flash_mla_sparse_fwd": "sglang_kunlun/shims/glm53_attn.py",
    "flash_attn_with_kvcache": "sglang_kunlun/shims/glm53_attn.py",
    "_dequantize_k_cache_paged_kernel": "sglang_kunlun/shims/glm53_attn.py",
    "_act_quant_kernel": "sglang_kunlun/shims/glm53_dsa.py",
    "_get_k_and_s_triton_kernel": "sglang_kunlun/shims/glm53_dsa.py",
    "fp8_mqa_logits": "sglang_kunlun/shims/glm53_dsa.py",
    "fp8_paged_mqa_logits": "sglang_kunlun/shims/glm53_dsa.py",
    "get_paged_mqa_logits_metadata": "sglang_kunlun/shims/glm53_dsa.py",
    "transform_index_page_table": "sglang_kunlun/shims/glm53_dsa.py",
    "fast_topk_transform_fused": "sglang_kunlun/shims/glm53_dsa.py",
    "topk_transform_512_v2": "sglang_kunlun/shims/glm53_topk.py",
    "plan_topk_v2": "sglang_kunlun/shims/glm53_topk.py",
    "_fused_dsa_decode_metadata_kernel": "sglang_kunlun/shims/glm53_meta.py",
    "_fused_dsa_target_verify_metadata_kernel": "sglang_kunlun/shims/glm53_meta.py",
    "_fused_dsa_draft_extend_metadata_kernel": "sglang_kunlun/shims/glm53_meta.py",
    "_vocab_parallel_embedding_kernel": "sglang_kunlun/shims/glm53_misc.py",
    "apply_token_bitmask_inplace_kernel": "sglang_kunlun/shims/glm53_misc.py",
    "reset_vocab_mask_kernel": "sglang_kunlun/shims/glm53_misc.py",
    "set_token_filter_batch_kernel": "sglang_kunlun/shims/glm53_misc.py",
    "clamp_position": "sglang_kunlun/shims/glm53_misc.py",
    "concat_mla_absorb_q_general": "sglang_kunlun/shims/glm53_misc.py",
    "mla_v_correction_bmm": "sglang_kunlun/shims/glm53_attn.py",
}

_GROUPS: Tuple[Tuple[str, object], ...] = (
    ("glm53_router", glm53_router),
    ("glm53_quant", glm53_quant),
    ("glm53_attn", glm53_attn),
    ("glm53_dsa", glm53_dsa),
    ("glm53_topk", glm53_topk),
    ("glm53_meta", glm53_meta),
    ("glm53_misc", glm53_misc),
)

_INSTALLED = False


def kernels() -> List[str]:
    """Return the 21 shimmed kernel names (sorted for stable output)."""
    return sorted(SHIM_SOURCES)


def pending() -> List[str]:
    """Enabled kernels whose upstream symbol is not replaced yet."""
    return sorted(
        k for k in SHIM_SOURCES if _common.enabled(k) and k not in _common.wired_kernels()
    )


def install() -> bool:
    """Install every group shim (idempotent and retry-safe).

    A kernel can only be wired once its upstream module is importable, and the
    earliest plugin entry point (``sglang_kunlun/__init__``) runs before
    ``sglang.srt`` is fully up.  The batch therefore never latches "done" while
    an enabled kernel is still unresolved: a later call retries exactly those,
    which is also what makes a partially-blocked image recoverable without a
    restart.
    """
    global _INSTALLED
    if not _common.master_enabled():
        logger.info(
            "sglang-kunlun glm53 shims: disabled by %s=0", _common.MASTER_SWITCH
        )
        return False
    if _INSTALLED:
        return True

    installed_any = False
    for name, module in _GROUPS:
        try:
            ok = module.install()
            installed_any |= bool(ok)
            logger.info(
                "sglang-kunlun glm53 shims: group %s %s",
                name,
                "installed" if ok else "skipped (switches off or symbol absent)",
            )
        except Exception as exc:  # noqa: BLE001 - independent import/install
            logger.warning(
                "sglang-kunlun glm53 shims: group %s failed to install: %s: %s",
                name,
                type(exc).__name__,
                exc,
            )
    missing = pending()
    _INSTALLED = not missing
    if missing:
        logger.warning(
            "sglang-kunlun glm53 shims: %d/%d kernels wired; still unresolved "
            "(call install() again once sglang.srt is imported): %s",
            len(_common.wired_kernels()),
            len(SHIM_SOURCES),
            ", ".join(missing),
        )
    else:
        logger.info(
            "sglang-kunlun glm53 shims: batch installed, %d/%d kernels wired "
            "(master switch %s=%s)",
            len(_common.wired_kernels()),
            len(SHIM_SOURCES),
            _common.MASTER_SWITCH,
            "on" if _common.master_enabled() else "off",
        )
    return installed_any


def uninstall() -> int:
    """Restore every upstream symbol the batch replaced."""
    global _INSTALLED
    restored = _common.uninstall()
    _INSTALLED = False
    logger.info(
        "sglang-kunlun glm53 shims: rolled back %d symbol(s)", restored
    )
    return restored


def status() -> Dict[str, object]:
    """Return the switch state, the dispatch counters and the shimmed symbols."""
    return {
        "master_switch": _common.MASTER_SWITCH,
        "master_enabled": _common.master_enabled(),
        "installed": _INSTALLED,
        "kernels": {
            kernel: {
                "enabled": _common.enabled(kernel),
                "switch": _common.switch_name(kernel),
                "shim_path": path,
                "dispatches": _common.dispatch_counts().get(kernel, 0),
            }
            for kernel, path in SHIM_SOURCES.items()
        },
    }
