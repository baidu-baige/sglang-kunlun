# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Compat aliases for SGLang kernel module relocations.

Newer SGLang consolidated Triton/JIT kernels that used to live under
``sglang.jit_kernel.*``, ``sglang.srt.layers.*`` and ``sglang.srt.*.triton_ops.*``
into ``sglang.kernels.ops.*``. The Kunlun plugin still refers to the historical
paths both in plain imports and in kernel-patch targets, so we install import
aliases for the moved modules and expose the same mapping for symbol-level
fallback lookups (see ``sglang_kunlun.kernels.kernel_ops``).
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec, PathFinder
from typing import Dict, Iterator, Tuple

logger = logging.getLogger(__name__)

# Historical module path -> current upstream module path.
MODULE_ALIASES: Dict[str, str] = {
    # sglang.jit_kernel.* was folded into sglang.kernels.ops.*
    "sglang.jit_kernel": "sglang.kernels.ops",
    "sglang.jit_kernel.dsv4": "sglang.kernels.ops.attention.dsv4",
    "sglang.jit_kernel.dsv4.attn": "sglang.kernels.ops.attention.dsv4.attn",
    "sglang.jit_kernel.dsv4.compress": "sglang.kernels.ops.attention.dsv4.compress",
    "sglang.jit_kernel.dsv4.compress_old": "sglang.kernels.ops.attention.dsv4.compress_old",
    "sglang.jit_kernel.dsv4.elementwise": "sglang.kernels.ops.attention.dsv4.elementwise",
    "sglang.jit_kernel.dsv4.gemm": "sglang.kernels.ops.attention.dsv4.gemm",
    "sglang.jit_kernel.dsv4.moe": "sglang.kernels.ops.attention.dsv4.moe",
    "sglang.jit_kernel.dsv4.topk": "sglang.kernels.ops.attention.dsv4.topk",
    "sglang.jit_kernel.flash_attention_v4": "sglang.kernels.ops.attention.flash_attention_v4",
    "sglang.jit_kernel.fused_metadata_copy": "sglang.kernels.ops.attention.fused_metadata_copy",
    "sglang.jit_kernel.hadamard": "sglang.kernels.ops.quantization.hadamard",
    "sglang.jit_kernel.activation": "sglang.kernels.ops.activation.activation",
    "sglang.jit_kernel.kvcache": "sglang.kernels.ops.kvcache.kvcache",
    "sglang.jit_kernel.rope": "sglang.kernels.ops.attention.rope",
    # attention kernels
    "sglang.srt.layers.attention.dsa.dequant_k_cache": "sglang.kernels.ops.attention.dsa.dequant_k_cache",
    "sglang.srt.layers.attention.dsa.quant_k_cache": "sglang.kernels.ops.attention.dsa.quant_k_cache",
    "sglang.srt.layers.attention.dsa.transform_index": "sglang.kernels.ops.attention.dsa.transform_index",
    "sglang.srt.layers.attention.dsa.index_buf_accessor": "sglang.kernels.ops.attention.dsa.index_buf_accessor",
    "sglang.srt.layers.attention.dsa.triton_kernel": "sglang.kernels.ops.attention.dsa.triton_kernel",
    "sglang.srt.layers.attention.dsv4.dequant_k_cache": "sglang.kernels.ops.attention.dsv4.dequant_k_cache",
    "sglang.srt.layers.attention.dsv4.quant_k_cache": "sglang.kernels.ops.attention.dsv4.quant_k_cache",
    "sglang.srt.layers.attention.dsv4.index_buf_accessor": "sglang.kernels.ops.attention.dsv4.index_buf_accessor",
    "sglang.srt.layers.attention.dsv4.metadata_kernel": "sglang.kernels.ops.attention.dsv4.metadata_kernel",
    "sglang.srt.layers.attention.fla": "sglang.kernels.ops.attention.fla",
    "sglang.srt.layers.attention.fla.utils": "sglang.kernels.ops.attention.fla.utils",
    "sglang.srt.layers.attention.fla.fused_recurrent": (
        "sglang.kernels.ops.attention.fla.fused_recurrent"
    ),
    "sglang.srt.layers.attention.fla.fused_sigmoid_gating_recurrent": (
        "sglang.kernels.ops.attention.fla.fused_sigmoid_gating_recurrent"
    ),
    # Kimi-K3 KDA prefill/decode kernels
    "sglang.srt.layers.attention.mamba.causal_conv1d_triton": (
        "sglang.kernels.ops.mamba.causal_conv1d_triton"
    ),
    # norm / quantization kernels
    "sglang.srt.layers.mhc": "sglang.kernels.ops.layernorm.mhc",
    "sglang.srt.layers.mhc_head": "sglang.kernels.ops.layernorm.mhc_head",
    "sglang.srt.layers.quantization.fp8_kernel": "sglang.kernels.ops.quantization.fp8_kernel",
    "sglang.srt.layers.quantization.int8_kernel": "sglang.kernels.ops.quantization.int8_kernel",
    # memory / speculative / position kernels
    "sglang.srt.mem_cache.triton_ops": "sglang.kernels.ops.memory",
    "sglang.srt.mem_cache.triton_ops.allocator": "sglang.kernels.ops.memory.allocator",
    "sglang.srt.speculative.triton_ops": "sglang.kernels.ops.speculative",
    "sglang.srt.speculative.triton_ops.cache_locs": "sglang.kernels.ops.speculative.cache_locs",
    "sglang.srt.speculative.triton_ops.eagle": "sglang.kernels.ops.speculative.eagle",
    "sglang.srt.speculative.triton_ops.gather_spec_extras": "sglang.kernels.ops.speculative.gather_spec_extras",
    "sglang.srt.speculative.triton_ops.multi_layer_eagle": "sglang.kernels.ops.speculative.multi_layer_eagle",
    "sglang.srt.speculative.reject_sampling": "sglang.kernels.ops.speculative.reject_sampling",
    "sglang.srt.model_executor.triton_ops": "sglang.kernels.ops.attention",
    "sglang.srt.model_executor.triton_ops.position": "sglang.kernels.ops.attention.position",
}

# Historical module path -> current modules that may hold the symbol. Used for
# kernel-patch targets whose old module still exists but no longer owns the
# kernel (the kernel itself moved into sglang.kernels.ops.*).
SYMBOL_MODULE_FALLBACKS: Dict[str, Tuple[str, ...]] = {
    "sglang.srt.mem_cache.common": ("sglang.kernels.ops.memory.common",),
    "sglang.srt.layers.dp_attention": ("sglang.kernels.ops.memory.memcpy_triton",),
    "sglang.srt.speculative.multi_layer_eagle_utils": (
        "sglang.kernels.ops.speculative.multi_layer_eagle",
        "sglang.kernels.ops.speculative.cache_locs",
    ),
    "sglang.srt.layers.attention.utils": (
        "sglang.kernels.ops.attention.utils",
        "sglang.kernels.ops.attention.pad",
        "sglang.kernels.ops.kvcache.cache_ops",
    ),
    "sglang.srt.layers.attention.dsa.index_buf_accessor": (
        "sglang.kernels.ops.attention.dsa.index_buf_accessor",
    ),
}


def candidate_modules(module_path: str) -> Iterator[str]:
    """Yield module paths that may own a kernel declared under ``module_path``."""

    yield module_path
    alias = MODULE_ALIASES.get(module_path)
    if alias is not None:
        yield alias
    for fallback in SYMBOL_MODULE_FALLBACKS.get(module_path, ()):
        yield fallback


class _AliasLoader(Loader):
    """Loader that resolves an alias name to an already relocated module."""

    def __init__(self, target: str):
        self._target = target

    def create_module(self, spec: ModuleSpec):
        """Return the relocated module as the alias module object."""

        return importlib.import_module(self._target)

    def exec_module(self, module) -> None:
        """No-op: the relocated module is already executed."""


class _AliasFinder(MetaPathFinder):
    """Resolve historical kernel module paths to their new locations."""

    def find_spec(self, fullname, path=None, target=None):
        """Return a spec aliasing ``fullname`` when it has been relocated."""

        new_name = MODULE_ALIASES.get(fullname)
        if new_name is None:
            return None
        # Never shadow a module that still exists at its historical path. When the
        # parent is itself aliased, ``path`` already points into the relocated
        # package, so a hit there is the alias target rather than the historical
        # module and the check has to be skipped.
        parent = fullname.rpartition(".")[0]
        if parent not in MODULE_ALIASES:
            try:
                if PathFinder.find_spec(fullname, path) is not None:
                    return None
            except Exception:  # noqa: BLE001
                pass
        try:
            if importlib.util.find_spec(new_name) is None:
                return None
        except Exception:  # noqa: BLE001 - parent package may be unavailable
            return None
        return ModuleSpec(fullname, _AliasLoader(new_name))


def bind_parent_attributes() -> None:
    """Expose aliased modules as attributes of their historical parent package.

    ``sglang.srt.plugins.hook_registry`` resolves hook targets with
    ``pkgutil.resolve_name``, which walks attributes instead of importing
    submodules. Binding the alias onto the already-imported parent package makes
    those historical targets resolvable.
    """

    for alias, new_name in MODULE_ALIASES.items():
        parent, _, leaf = alias.rpartition(".")
        parent_module = sys.modules.get(parent)
        if parent_module is None or hasattr(parent_module, leaf):
            continue
        try:
            module = importlib.import_module(new_name)
        except Exception as exc:  # noqa: BLE001
            logger.debug("module_alias: %s unavailable: %s", new_name, exc)
            continue
        sys.modules.setdefault(alias, module)
        setattr(parent_module, leaf, module)


def install() -> None:
    """Install the alias finder once."""

    if any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
        return
    sys.meta_path.insert(0, _AliasFinder())
