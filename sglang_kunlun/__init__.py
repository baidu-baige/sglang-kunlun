# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""sglang-kunlun: OOT SGLang platform plugin for Kunlun (XPU) chips."""

import logging as _logging

from sglang_kunlun.bootstrap import _kunlun_pre_shim

__all__ = ["_kunlun_pre_shim"]

# Early, best-effort attempt at the GLM-5.3 torch/native shim batch (skm-004).
# The authoritative installation happens in ``hooks.registry.register_all`` right
# after ``kernel_ops.install()``; this call only covers the case where the hook
# registry never gets that far, and it is deliberately harmless: ``install()`` is
# idempotent, retries whatever is still unresolved, and swallows its own errors.
try:  # pragma: no cover - depends on import order
    from sglang_kunlun.shims import glm53 as _glm53_shims

    _glm53_shims.install()
except Exception as _exc:  # noqa: BLE001
    _logging.getLogger(__name__).debug(
        "sglang-kunlun: early glm53 shim install deferred: %s", _exc
    )
