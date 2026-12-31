# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Route upstream triton/torch kernel dispatchers to their torch path.

Newer SGLang metadata kernels expose a dispatch class with ``triton`` and
``torch`` classmethods and pick the triton path whenever the inputs live on the
accelerator. Kunlun tensors report ``is_cuda``, so the triton path is chosen and
compilation fails ("0 compatible backends for target (cuda)"). These kernels are
pure index/metadata math, so the upstream torch reference is used instead.

Classes whose ``triton`` entry point is replaced by a Kunlun kernel in
``kernel_ops`` are deliberately not listed here.
"""

from __future__ import annotations

import importlib
import inspect
import logging

logger = logging.getLogger(__name__)

TORCH_DISPATCH_MODULES = (
    "sglang.kernels.ops.attention.dsv4_attn_metadata_kernels",
    "sglang.kernels.ops.speculative.ragged_verify_kernels",
)


def install() -> None:
    """Point the ``triton`` classmethod of each dispatcher at its torch path."""
    for module_path in TORCH_DISPATCH_MODULES:
        try:
            module = importlib.import_module(module_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("torch_dispatch: cannot import %s: %s", module_path, exc)
            continue
        for name, obj in vars(module).items():
            if not inspect.isclass(obj):
                continue
            if "triton" not in obj.__dict__ or "torch" not in obj.__dict__:
                continue
            obj.triton = obj.__dict__["torch"]
            logger.info("torch_dispatch: %s.%s.triton -> torch", module_path, name)
