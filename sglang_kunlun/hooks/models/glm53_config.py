# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""GLM-5.3 (``GlmMoeDsaForCausalLM``) HF-config repair.

``transformers/models/glm_moe_dsa/configuration_glm_moe_dsa.py`` declares

    attribute_map = {"num_local_experts": "n_routed_experts",
                     "head_dim": "qk_rope_head_dim"}

so the ``head_dim`` key that the GLM-5.3 checkpoint ships in ``config.json``
(``192``, the *nope* head width) is written into ``qk_rope_head_dim`` on top of
the explicit ``qk_rope_head_dim: 64``.  ``GlmMoeDsaConfig.__init__`` then derives
``qk_head_dim = qk_nope_head_dim + qk_rope_head_dim = 384`` instead of ``256``.

Consequences, none of which fails early or loudly:

* ``DeepseekV2AttentionMLA`` builds ``fused_qkv_a_proj_with_mqa`` with
  ``q_lora_rank + kv_lora_rank + qk_rope_head_dim`` = ``2048 + 512 + 192`` =
  ``2752`` rows, while the checkpoint's ``q_a_proj`` (2048) + ``
  kv_a_proj_with_mqa`` (576 = 512 + 64) concatenation is ``2624`` — the loader
  aborts with ``AssertionError: param.shape=[2752, 6144] loaded_weight.shape=
  [2624, 6144]`` (observed);
* even with the shapes forced to agree, RoPE would be applied to a 192-wide slice
  of a 64-wide rope segment, i.e. silently wrong numbers.

The checkpoint itself is authoritative and is not ours to edit, so the plugin
restores the explicit ``qk_rope_head_dim`` from the raw ``config.json`` and
recomputes ``qk_head_dim``.  The repair is a no-op when the values already
agree, so it is inert for every other model and for a corrected checkpoint.
"""

from __future__ import annotations

import json
import logging
import os

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

MODEL_TYPE = "glm_moe_dsa"


def _raw_config(model_path: str):
    """Return the checkpoint's ``config.json`` as a dict, or ``None``."""
    if not model_path:
        return None
    path = os.path.join(model_path, "config.json")
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:  # noqa: BLE001 - missing/unreadable config is not fatal here
        return None


def repair_rope_head_dim(config, model_path: str) -> bool:
    """Restore ``qk_rope_head_dim`` / ``qk_head_dim`` from the raw config.json.

    Returns True when a repair was applied.
    """
    if config is None or getattr(config, "model_type", None) != MODEL_TYPE:
        return False
    raw = _raw_config(model_path)
    if not raw:
        return False
    declared_rope = raw.get("qk_rope_head_dim")
    if declared_rope is None:
        return False
    current = getattr(config, "qk_rope_head_dim", None)
    if current == declared_rope:
        return False

    config.qk_rope_head_dim = declared_rope
    nope = getattr(config, "qk_nope_head_dim", None) or raw.get("qk_nope_head_dim")
    if nope is not None:
        config.qk_head_dim = nope + declared_rope
    logger.warning(
        "sglang-kunlun: GLM-5.3 config repair — qk_rope_head_dim %s -> %s, "
        "qk_head_dim -> %s (transformers attribute_map aliases head_dim -> "
        "qk_rope_head_dim and the checkpoint's head_dim=%s overrode the "
        "explicit value)",
        current,
        declared_rope,
        getattr(config, "qk_head_dim", None),
        raw.get("head_dim"),
    )
    return True


@plugin_hook(
    "sglang.srt.utils.hf_transformers_utils.get_config",
    type=HookType.AROUND,
)
def get_config_around(original_fn, *args, **kwargs):
    """Repair the HF config *before* any consumer derives fields from it.

    ``ModelConfig.__init__`` reads ``qk_rope_head_dim`` out of the object and
    caches the derived values (``self.qk_rope_head_dim``, the MLA ``scaling``,
    and — via ``calculate_mla_kv_cache_dim`` — ``kv_cache_dim``), so repairing
    the object afterwards is too late: with the stale 192 the KV pool was
    allocated 704 wide instead of 576, and the sparse-attention shim then died
    reshaping a ``[6, 2048, 704]`` gather into ``[6, 2048, 576]``.
    """
    config = original_fn(*args, **kwargs)
    try:
        model_path = kwargs.get("model_path") or (args[0] if args else None)
        repair_rope_head_dim(config, model_path)
    except Exception as exc:  # noqa: BLE001 - never block startup on a repair
        logger.warning("sglang-kunlun: GLM-5.3 config repair failed: %s", exc)
    return config


@plugin_hook(
    "sglang.srt.configs.model_config.ModelConfig.__init__",
    type=HookType.AROUND,
)
def model_config_init_around(original_fn, self, *args, **kwargs):
    """Re-apply the repair to ``ModelConfig``'s copies (safety net).

    ``get_config_around`` normally already fixed the object, so this is a no-op;
    it still covers a ``ModelConfig`` built from an HF config that did not come
    through ``get_config`` (e.g. a test fixture or a future cache path), and it
    re-syncs the fields ``ModelConfig`` cached off the raw object.
    """
    original_fn(self, *args, **kwargs)
    try:
        model_path = kwargs.get("model_path") or getattr(self, "model_path", None)
        repaired = repair_rope_head_dim(getattr(self, "hf_config", None), model_path)
        text_config = getattr(self, "hf_text_config", None)
        if text_config is not None and text_config is not getattr(
            self, "hf_config", None
        ):
            repaired = repair_rope_head_dim(text_config, model_path) or repaired
        if repaired:
            # ModelConfig cached these before the repair; re-sync them.
            for attr in ("qk_rope_head_dim", "head_dim"):
                if hasattr(self, attr) and hasattr(text_config, "qk_rope_head_dim"):
                    setattr(self, attr, text_config.qk_rope_head_dim)
            logger.warning(
                "sglang-kunlun: repaired GLM-5.3 rope dims for %s", model_path
            )
    except Exception as exc:  # noqa: BLE001 - never block startup on a repair
        logger.warning("sglang-kunlun: GLM-5.3 config repair failed: %s", exc)
