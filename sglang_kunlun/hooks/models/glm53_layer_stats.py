# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Per-layer activation statistics dump for GLM-5.3 precision debugging.

With ``SGLANG_KUNLUN_LAYER_STATS=<path>`` set, the loaded model registers
forward hooks on every decoder layer and on each layer's ``self_attn`` /
``mlp`` (plus embedding / final norm / lm_head) and appends one line per
tensor for the first few forwards:

    layer.12.out shape=(25, 6144) dtype=torch.float16 absmax=... nan=0 inf=0

The point is a bf16-vs-fp16 diff: the first layer whose statistics stop
matching (NaN/Inf or orders of magnitude off) is where the fp16 prefill
path breaks.  Debug-only; inert without the env var.
"""

from __future__ import annotations

import logging
import os

import torch
from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

_PATH_ENV = "SGLANG_KUNLUN_LAYER_STATS"
_MAX_FORWARDS = 3
_STATE = {"calls": 0, "installed": False}
_FWD = {"n": 0}


def _fmt(tag: str, tensor) -> None:
    """Append one stats line for ``tensor``; never raises."""
    try:
        if _FWD["n"] >= _MAX_FORWARDS:
            return
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            return
        flat = tensor.detach().reshape(-1, tensor.shape[-1]).float()
        last = flat[-1]
        line = (
            "%s shape=%s dtype=%s absmax=%.6g absmean=%.6g "
            "last_absmax=%.6g last_absmean=%.6g nan=%d inf=%d\n"
            % (
                tag,
                tuple(tensor.shape),
                tensor.dtype,
                float(flat.abs().max()),
                float(flat.abs().mean()),
                float(last.abs().max()),
                float(last.abs().mean()),
                int(torch.isnan(flat).sum()),
                int(torch.isinf(flat).sum()),
            )
        )
        with open(_STATE["path"], "a", encoding="utf-8") as fh:
            fh.write(line)
    except Exception as exc:  # noqa: BLE001 - debug only
        logger.warning("layer-stats %s failed: %s", tag, exc)


def _unwrap(output):
    if isinstance(output, tuple):
        return output[0]
    return output


def _install(model) -> None:
    root = getattr(model, "model", model)
    layers = getattr(root, "layers", None)
    if not layers:
        logger.warning("layer-stats: no decoder layers found")
        return

    def layer_hook(idx):
        def hook(_module, _args, output):
            if idx == 0:
                _FWD["n"] += 1
            _fmt("layer.%d.out" % idx, _unwrap(output))
        return hook

    def part_hook(idx, name):
        def hook(_module, _args, output):
            _fmt("layer.%d.%s" % (idx, name), _unwrap(output))
        return hook

    for idx, layer in enumerate(layers):
        layer.register_forward_hook(layer_hook(idx))
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        if attn is not None:
            attn.register_forward_hook(part_hook(idx, "attn"))
        if mlp is not None:
            mlp.register_forward_hook(part_hook(idx, "mlp"))

    for name in ("embed_tokens", "norm", "lm_head"):
        module = getattr(root, name, None) or getattr(model, name, None)
        if module is not None:
            module.register_forward_hook(
                lambda _m, _a, out, n=name: _fmt(n, _unwrap(out)))
    logger.warning("layer-stats installed: layers=%d path=%s",
                   len(layers), _STATE["path"])


@plugin_hook(
    "sglang.srt.models.deepseek_common.deepseek_weight_loader."
    "DeepseekV2WeightLoaderMixin.post_load_weights",
    type=HookType.AFTER,
)
def dump_layer_stats_kunlun(result, self, *args, **kwargs):
    """Install the per-layer stats hooks after weights load (env-gated)."""
    path = os.environ.get(_PATH_ENV)
    if not path or _STATE["installed"]:
        return result
    if type(self).__name__ not in (
        "GlmMoeDsaForCausalLM", "GlmMoeDsaForCausalLMNextN"
    ):
        return result
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    pid = os.getpid()
    _STATE["path"] = "%s.rank%d.pid%d" % (path, rank, pid)
    try:
        _install(self)
        _STATE["installed"] = True
    except Exception as exc:  # noqa: BLE001 - never block startup
        logger.warning("layer-stats install failed: %s", exc)
    return result
