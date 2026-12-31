# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Batch torch / native-XPU shims for the GLM-5.3 (``GlmMoeDsaForCausalLM``) bring-up.

This package is the skm-004 deliverable: one clearly-scoped module per kernel
family that installs a functionally equivalent, *reversible* fallback for every
待自研 kernel of the skm-002 operator gap report.

Entry point: :func:`sglang_kunlun.shims.glm53.install`.  It is pulled in from
``sglang_kunlun.hooks.registry.register_all`` after ``kernel_ops.install()`` so
that the plugin's own kernel table is already in place and ``sglang.srt.*`` is
importable.

Every shim is a **declared fallback**: it keeps the model runnable on P800, it
is never XPU-ready, and it is removed again by the downstream
operator_candidate_integration step (skm-003 operator swap).

Switches
--------
``SGLANG_KUNLUN_GLM53_TORCH_SHIMS`` (master, default ``1``)
    ``1`` installs the batch, ``0`` leaves upstream untouched.
``SGLANG_KUNLUN_GLM53_SHIM_<KERNEL>`` (per kernel, e.g.
    ``SGLANG_KUNLUN_GLM53_SHIM_INT8_SCALED_MM=0``) overrides the master switch
    for one kernel.  An explicit per-kernel value always wins, so a single
    suspect shim can be switched back to the upstream implementation without
    restarting the rest of the batch.
"""

from sglang_kunlun.shims import _common

__all__ = ["_common"]
