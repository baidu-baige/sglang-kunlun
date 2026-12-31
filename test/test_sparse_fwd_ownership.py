# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Install-order regression for the shared ``flash_mla_sparse_fwd`` function.

``glm53_attn`` directly aliases the function in ``kernels.flash_mla_shim``;
normal and legacy installation must bind that same object in ``sgl_kernel``.
The late legacy install must also retain its metadata, KV-cache and backend
context bindings.

These checks drive the real installers with import-only stubs for native
libraries and ``sglang.srt``.  They check installation and function identity,
never call attention/device operators, and make no numerical or performance
claims.
"""

import importlib
import sys
import types
import unittest

import torch

_SPARSE_FWD = "flash_mla_sparse_fwd"
_FLASH_MLA = "sgl_kernel.flash_mla"
_FLASH_MLA_SHIM = "sglang_kunlun.kernels.flash_mla_shim"
_GLM53_ATTN = "sglang_kunlun.shims.glm53_attn"
_DEEPSEEK_V4_BACKEND = "sglang.srt.layers.attention.deepseek_v4_backend"


def _module(name, is_package=False, **attrs):
    """Build a throwaway module, optionally marked as a package."""
    module = types.ModuleType(name)
    if is_package:
        module.__path__ = []  # type: ignore[attr-defined]
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _upstream_sparse_fwd(*args, **kwargs):
    """Stand-in for the CUDA ``sgl_kernel.flash_mla.flash_mla_sparse_fwd``."""
    raise AssertionError("the upstream CUDA flash_mla_sparse_fwd must not be called here")


def _fake_modules():
    """Stub everything ``kernels/flash_mla_shim.py`` imports except torch."""
    dequant = _module(
        "sglang.srt.layers.attention.dsv4.dequant_k_cache",
        DIM_NOPE=448,
        DIM_ROPE=64,
        NOPE_ROPE_BYTES=576,
        NUM_SCALE_TILES=4,
        TILE_SIZE=128,
        PADDED_SCALE_PER_TOKEN=8,
        fp8_dtype=torch.float8_e4m3fn,
        dequantize_k_cache_paged=lambda *a, **k: None,
    )

    class DeepseekV4AttnBackend:
        """Minimal stand-in for the engine backend the context patch wraps."""

        def forward(self, q, k, v, layer, forward_batch, compress_ratio, *a, **kw):
            return None

    backend = _module(
        _DEEPSEEK_V4_BACKEND, DeepseekV4AttnBackend=DeepseekV4AttnBackend
    )

    sglang = _module("sglang", is_package=True)
    srt = _module("sglang.srt", is_package=True)
    layers = _module("sglang.srt.layers", is_package=True)
    attention = _module("sglang.srt.layers.attention", is_package=True)
    dsv4 = _module("sglang.srt.layers.attention.dsv4", is_package=True)
    sglang.srt = srt
    srt.layers = layers
    layers.attention = attention
    attention.dsv4 = dsv4
    dsv4.dequant_k_cache = dequant
    attention.deepseek_v4_backend = backend

    flash_mla = _module(
        _FLASH_MLA,
        flash_mla_sparse_fwd=_upstream_sparse_fwd,
        get_mla_metadata=lambda *a, **k: None,
        flash_mla_with_kvcache=lambda *a, **k: None,
    )
    sgl_kernel = _module("sgl_kernel", is_package=True, flash_mla=flash_mla)

    return {
        "cocopod": _module("cocopod"),
        # Import-only stubs: intentionally expose no device operators.
        "kunlun_ops": _module("kunlun_ops"),
        "xspeedgate_ops": _module("xspeedgate_ops"),
        "sglang": sglang,
        "sglang.srt": srt,
        "sglang.srt.layers": layers,
        "sglang.srt.layers.attention": attention,
        "sglang.srt.layers.attention.dsv4": dsv4,
        "sglang.srt.layers.attention.dsv4.dequant_k_cache": dequant,
        _DEEPSEEK_V4_BACKEND: backend,
        "sgl_kernel": sgl_kernel,
        _FLASH_MLA: flash_mla,
    }


def _clear_test_modules():
    """Drop both cached modules and their ``from package import module`` aliases."""
    for name in (_GLM53_ATTN, _FLASH_MLA_SHIM):
        sys.modules.pop(name, None)
        parent_name, _, attr = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None:
            parent.__dict__.pop(attr, None)


def _reset_wiring(common):
    """Drop the glm53 patch bookkeeping (the batch is process-global state)."""
    common.uninstall()
    common._WIRED.clear()


class SparseFwdInstallOrderTest(unittest.TestCase):
    def setUp(self):
        fakes = _fake_modules()
        self._before = {name: sys.modules.get(name) for name in fakes}
        sys.modules.update(fakes)
        self.addCleanup(self._restore, fakes)

        _clear_test_modules()
        self._common = None
        self._common = importlib.import_module("sglang_kunlun.shims._common")
        self.glm53_attn = importlib.import_module(_GLM53_ATTN)
        self.flash_mla_shim = importlib.import_module(_FLASH_MLA_SHIM)
        # The first plugin import may run bootstrap installers.  Each case starts
        # unwired, with the same upstream symbol, regardless of those side effects.
        _reset_wiring(self._common)
        self.flash_mla = sys.modules[_FLASH_MLA]
        self.upstream = _upstream_sparse_fwd
        self.flash_mla.flash_mla_sparse_fwd = self.upstream

    def _restore(self, fakes):
        if self._common is not None:
            _reset_wiring(self._common)
        # Neither module may retain this case's native-library / engine stubs.
        _clear_test_modules()
        for name in fakes:
            previous = self._before.get(name)
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

    def _bound(self):
        return sys.modules[_FLASH_MLA].flash_mla_sparse_fwd

    # ------------------------------------------------------------------
    # production order (hooks.registry.register_all)
    # ------------------------------------------------------------------
    def test_late_legacy_install_keeps_the_shared_alias(self):
        # register_all(): the glm53 batch installs right after kernel_ops.install()
        self.assertTrue(
            self.glm53_attn._install_sparse_fwd(), "glm53 sparse-fwd shim did not wire"
        )
        self.assertIs(self._bound(), self.glm53_attn.flash_mla_sparse_fwd)

        # ... and the legacy install runs after the late hook-module imports
        self.flash_mla_shim.install()

        self.assertIs(self._bound(), self.glm53_attn.flash_mla_sparse_fwd)
        self.assertIs(self._bound(), self.flash_mla_shim.flash_mla_sparse_fwd)
        self.assertIsNot(self._bound(), self.upstream)

    def test_late_install_keeps_the_rest_of_its_binding(self):
        self.glm53_attn._install_sparse_fwd()
        self.flash_mla_shim.install()

        # The shared symbol is the only one the glm53 batch owns.
        self.assertIs(
            self.flash_mla.get_mla_metadata, self.flash_mla_shim.get_mla_metadata
        )
        self.assertIs(
            self.flash_mla.flash_mla_with_kvcache,
            self.flash_mla_shim.flash_mla_with_kvcache,
        )
        # The late call still did its sglang.srt-dependent work.
        backend = sys.modules[_DEEPSEEK_V4_BACKEND].DeepseekV4AttnBackend
        self.assertTrue(backend._kunlun_flash_mla_context_patched)

    def test_early_legacy_install_is_claimed_by_the_glm53_batch(self):
        """The early install binds the shared function; the batch records ownership."""
        self.flash_mla_shim.install()
        self.assertIs(self._bound(), self.flash_mla_shim.flash_mla_sparse_fwd)

        self.assertTrue(self.glm53_attn._install_sparse_fwd())
        self.assertIs(self._bound(), self.glm53_attn.flash_mla_sparse_fwd)

    # ------------------------------------------------------------------
    # ownership rules
    # ------------------------------------------------------------------
    def test_legacy_install_still_binds_when_the_batch_did_not_wire_it(self):
        """Rollback path (``SGLANG_KUNLUN_GLM53_SHIM_FLASH_MLA_SPARSE_FWD=0``)."""
        self.assertNotIn(_SPARSE_FWD, self._common.wired_kernels())
        self.flash_mla.flash_mla_sparse_fwd = self.upstream

        self.flash_mla_shim.install()

        self.assertIs(self._bound(), self.flash_mla_shim.flash_mla_sparse_fwd)

    def test_shared_function_identity_is_kept_without_bookkeeping(self):
        """The shared function remains bound even without batch bookkeeping."""
        self.assertNotIn(_SPARSE_FWD, self._common.wired_kernels())
        self.flash_mla.flash_mla_sparse_fwd = self.glm53_attn.flash_mla_sparse_fwd

        self.flash_mla_shim.install()

        self.assertIs(self._bound(), self.glm53_attn.flash_mla_sparse_fwd)

    def test_late_install_restores_a_clobbered_symbol(self):
        self.assertTrue(self.glm53_attn._install_sparse_fwd())
        self.flash_mla.flash_mla_sparse_fwd = self.upstream
        self.flash_mla_shim.install()
        self.assertIs(self._bound(), self.glm53_attn.flash_mla_sparse_fwd)


if __name__ == "__main__":
    unittest.main()
