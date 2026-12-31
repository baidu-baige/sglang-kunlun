# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun hook for Kimi-K3 WNA16 (weight-only int4) expert weight loading.

``KimiK3LinearForCausalLM.load_weights`` unconditionally rewrites
``weight_packed`` -> ``weight`` in every checkpoint key::

    if "weight_packed" in name:
        name = name.replace("weight_packed", "weight")

That rename is only correct for ``mxfp4-pack-quantized``, whose FusedMoE
registers runtime parameters named ``w13_weight`` / ``w2_weight``.  For a
plain compressed-tensors ``pack-quantized`` (W4A16 int4) checkpoint,
``CompressedTensorsWNA16MoEMethod.create_weights`` registers
``w13_weight_packed`` / ``w2_weight_packed`` instead, so the renamed key
misses ``params_dict`` and hits the expert branch's silent::

    if name not in params_dict:
        break

Every packed expert tensor is therefore discarded -- yet still recorded in
``loaded_params`` -- and the packed buffers stay at their ``torch.empty``
garbage.  On Kimi-K3 (7 MoE layers x 896 experts x {w1,w2,w3}) that is 18816
of 56828 tensors, 33.1%.  Only the scales and shapes load, which is why the
failure is silent: startup succeeds and the model emits plausible tokens.

Rather than vendoring the 255-line loader, this hook tees the packed expert
tensors out of the weight stream *upstream of the rename* and loads them
directly.  That is possible because ``FusedMoE.make_expert_params_mapping``
only supplies the parameter-name *prefix* (``experts.w13_`` / ``experts.w2_``)
-- the ``weight_packed`` suffix rides along from the checkpoint key -- so the
destination name is reconstructible from the source name alone.

Fall-through, not filtering: a packed expert tensor whose ``*_weight_packed``
parameter is **not** registered is forwarded to the original loader untouched.
That keeps MXFP4 working (where ``w13_weight`` is the registered name and the
upstream rename is the correct behaviour) and lets the original loader apply
its own PP-range and truncated-``num_hidden_layers`` filters.  The hook is
therefore inert on every checkpoint except the one it fixes.
"""

from __future__ import annotations

import logging
import re

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

# Matches only a per-expert packed projection, e.g.
#   model.layers.1.mlp.experts.5.w1.weight_packed
# Anchored at both ends so scales/shapes, non-expert packed tensors
# (self_attn.*.weight_packed), unknown shards (w4) and already-mapped
# parameter names (experts.w13_weight_packed) never match.
_PACKED_EXPERT = re.compile(
    r"^(?P<stem>.*\.experts)\.(?P<eid>\d+)\.(?P<shard>w[123])\.weight_packed$"
)

# FusedMoE stacks the gate (w1) and up (w3) projections into one w13 parameter.
_SHARD_PREFIX = {"w1": "w13_", "w3": "w13_", "w2": "w2_"}


@plugin_hook(
    "sglang.srt.models.kimi_k3.KimiK3LinearForCausalLM.load_weights",
    type=HookType.AROUND,
)
def load_weights_around(original_fn, self, *args, **kwargs):
    """Load packed int4 expert weights before the loader's rename can drop them.

    Reproduces the original expert branch's call exactly -- same destination
    parameter name, same ``expert_id``, same ``shard_id``, same order -- so the
    result is indistinguishable from gating the rename at its source.
    """
    params_dict = dict(self.named_parameters())
    stats = {"loaded": 0, "forwarded": 0}

    def tee(src):
        # Elements may be 2- or 3-tuples: the loader reads
        # ``name, loaded_weight = args[:2]`` and ``kwargs = args[2] if
        # len(args) > 2 else {}``, so forward whatever arrived, unmodified.
        for item in src:
            name = item[0]
            match = _PACKED_EXPERT.match(name)
            if match is None:
                yield item
                continue

            param_name = (
                f"{match['stem']}.{_SHARD_PREFIX[match['shard']]}weight_packed"
            )
            param = params_dict.get(param_name)
            if param is None:
                # Not a WNA16 packed MoE parameter (MXFP4), or the layer was
                # filtered out by PP range / truncated num_hidden_layers.
                # Let the original loader decide.
                stats["forwarded"] += 1
                yield item
                continue

            param.weight_loader(
                param,
                item[1],
                param_name,
                expert_id=int(match["eid"]),
                shard_id=match["shard"],
            )
            stats["loaded"] += 1

    if args:
        args = (tee(args[0]),) + args[1:]
    else:
        kwargs["weights"] = tee(kwargs["weights"])

    try:
        return original_fn(self, *args, **kwargs)
    finally:
        logger.info(
            "sglang-kunlun: K3 packed expert weights loaded=%d forwarded=%d",
            stats["loaded"],
            stats["forwarded"],
        )


# ---------------------------------------------------------------------------
# EPLB / expert-distribution metadata for Kimi-K3
#
# ``ExpertDistributionRecorder`` refuses to initialise unless the model class
# exposes ``get_model_config_for_expert_location``:
#
#   expert_location.py:751  from_model_config()
#       if hasattr(model_class, "get_model_config_for_expert_location"): ...
#       else: return None
#
# Kimi-K3 upstream does not define it, so ``--enable-expert-distribution-metrics``
# dies at model init with
#   AssertionError: ExpertLocationMetadata is required for expert distribution recording.
#
# The reference implementations (deepseek_v2, qwen3_moe, ... 12 models) only
# report the layer count and the routed-expert count, so mirror that here.
# This does not change expert placement: ``init_expert_location`` stays
# "trivial", so ``init_trivial()`` still yields the identity physical->logical map.
#
# ``plugin_hook`` cannot express this: ``HookRegistry._apply_target`` resolves
# the target with ``getattr``, so it can only rewrite symbols that already
# exist. Installing a missing classmethod has to be done explicitly, which is
# why this is a function called from ``hooks/registry.register_all()`` next to
# the other engine-side patches.
# ---------------------------------------------------------------------------
def install_expert_location_config() -> None:
    """Give Kimi-K3 the EPLB/expert-distribution metadata hook it is missing."""
    from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
    from sglang.srt.models.kimi_k3 import KimiK3ForConditionalGeneration

    if hasattr(KimiK3ForConditionalGeneration, "get_model_config_for_expert_location"):
        return

    def _get_model_config_for_expert_location(cls, config):
        text_config = getattr(config, "text_config", config)
        return ModelConfigForExpertLocation(
            num_layers=int(text_config.num_hidden_layers),
            num_logical_experts=int(text_config.num_experts),
            num_groups=getattr(text_config, "num_expert_group", None),
        )

    KimiK3ForConditionalGeneration.get_model_config_for_expert_location = classmethod(
        _get_model_config_for_expert_location
    )
    logger.info(
        "sglang-kunlun: installed KimiK3 get_model_config_for_expert_location "
        "(expert-distribution / EPLB metadata enabled)"
    )
