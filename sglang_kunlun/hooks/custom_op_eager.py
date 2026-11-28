"""Give sglang's custom ops a kernel for Kunlun's CPU dispatch key under profiling."""

from __future__ import annotations

import logging

import torch
from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

_KEY = "CPU"


def _has_cpu_kernel(op_name: str) -> bool:
    try:
        return torch._C._dispatch_has_kernel_for_dispatch_key(
            f"sglang::{op_name}", _KEY
        )
    except RuntimeError:
        return True


def _add_cpu_kernel(op_name: str, op_func) -> bool:
    if _has_cpu_kernel(op_name):
        return False
    try:
        from sglang.srt.utils.custom_op import sglang_lib

        sglang_lib.impl(op_name, op_func, _KEY)
    except Exception as exc:
        logger.warning(
            "sglang-kunlun: could not add a %s kernel for sglang::%s (%s)",
            _KEY,
            op_name,
            exc,
        )
        return False
    return True


@plugin_hook(
    "sglang.srt.utils.custom_op.direct_register_custom_op",
    type=HookType.AROUND,
)
def direct_register_custom_op_kunlun(
    original_fn,
    op_name,
    op_func,
    mutates_args,
    fake_impl=None,
    target_lib=None,
):
    """Also register a CPU dispatch key kernel for Kunlun XPU fallback dispatch."""
    original_fn(
        op_name=op_name,
        op_func=op_func,
        mutates_args=mutates_args,
        fake_impl=fake_impl,
        target_lib=target_lib,
    )
    _add_cpu_kernel(op_name, op_func)


@plugin_hook(
    "sglang.srt.utils.custom_op._profiling",
    type=HookType.REPLACE,
)
def _profiling_kunlun() -> bool:
    """Keep custom ops on the eager Python path when torch profiler is attached."""
    return False
