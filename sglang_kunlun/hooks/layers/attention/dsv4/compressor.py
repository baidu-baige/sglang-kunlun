# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun overrides for the v1 legacy DeepSeek-V4 compressor.

Corresponds to upstream ``sglang.srt.layers.attention.dsv4.compressor``
(``compress_old.py``-backed v1 path, selected when
``SGLANG_OPT_USE_COMPRESSOR_V2`` is False). Each ``patch_*`` function fixes a
call-signature / dispatch incompatibility specific to running the v1 path on
Kunlun (mismatches introduced by the v2-oriented upstream callers).
"""

from __future__ import annotations

import functools
import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# v1 legacy create_paged_compressor_data (compressor.py) signature patch.
# compressor_v2.py's create_paged_compressor_data accepts an
# ``online_state_slot_offset: int = 0`` kwarg (used to thread state-pool slot
# offsets through the online-compress path), but the v1 function does not
# declare this parameter at all. Callers written against the v2 signature
# (e.g. deepseek_v4_backend.py) pass this kwarg unconditionally, which raises
# ``TypeError: create_paged_compressor_data() got an unexpected keyword
# argument 'online_state_slot_offset'`` when running the v1 path. v1 has no
# online-compress branch, so the value is accepted but unused -- this patch
# only restores call-signature compatibility.
# ---------------------------------------------------------------------------

def patch_compressor_online_state_slot_offset_kwarg():
    """Make v1 create_paged_compressor_data accept (and ignore) online_state_slot_offset.

    NOTE: ``deepseek_v4_backend.py`` does ``from ...compressor import
    create_paged_compressor_data`` at module load time, binding the name into
    its OWN module namespace. Patching only
    ``sglang.srt.layers.attention.dsv4.compressor.create_paged_compressor_data``
    does not affect that already-bound reference. We must also patch the
    ``deepseek_v4_backend`` module's local name (only when it is running the
    v1 path, i.e. it imported from ``compressor`` and not ``compressor_v2``).
    """
    try:
        import sglang.srt.layers.attention.dsv4.compressor as _compressor_mod

        original_fn = _compressor_mod.create_paged_compressor_data

        @functools.wraps(original_fn)
        def _create_paged_compressor_data_v1_compat(
            *args, online_state_slot_offset: int = 0, **kwargs
        ):
            # v1 has no online-compress branch; the offset is a no-op here.
            return original_fn(*args, **kwargs)

        _compressor_mod.create_paged_compressor_data = (
            _create_paged_compressor_data_v1_compat
        )
        logger.info(
            "sglang-kunlun: patched v1 compressor.create_paged_compressor_data to "
            "accept online_state_slot_offset kwarg (no-op)"
        )

        try:
            import sglang.srt.layers.attention.deepseek_v4_backend as _backend_mod

            if (
                getattr(_backend_mod, "create_paged_compressor_data", None)
                is original_fn
            ):
                _backend_mod.create_paged_compressor_data = (
                    _create_paged_compressor_data_v1_compat
                )
                logger.info(
                    "sglang-kunlun: also patched deepseek_v4_backend's locally "
                    "bound create_paged_compressor_data reference"
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "sglang-kunlun: deepseek_v4_backend create_paged_compressor_data "
                "rebind failed: %s",
                exc,
            )
    except Exception as exc:  # noqa: BLE001 - v1 compressor.py may not be importable
        logger.warning(
            "sglang-kunlun: create_paged_compressor_data online_state_slot_offset "
            "compat patch failed: %s",
            exc,
        )


# ---------------------------------------------------------------------------
# Compressor.forward_cuda alias (v1 legacy compressor.py). Kunlun masquerades
# as CUDA (torch.version.cuda is not None -> is_cuda()==True), but
# sglang-kunlun-standalone never registers itself as an OOT platform via
# current_platform.is_out_of_tree()/register_oot_forward(). As a result,
# MultiPlatformOp.dispatch_forward() falls through to the hardcoded
# "if _is_cuda: return self.forward_cuda" branch and lands on the
# unimplemented base-class forward_cuda, which raises NotImplementedError.
# Fix: alias Compressor.forward_cuda -> Compressor.forward_native so the
# native (pure-torch/Kunlun-kernel) path is used instead.
# ---------------------------------------------------------------------------

def patch_compressor_forward_cuda_alias():
    """Alias v1 Compressor.forward_cuda -> forward_native on Kunlun.

    Kunlun's torch build reports ``is_cuda()==True``, so
    ``MultiPlatformOp.dispatch_forward()`` picks ``forward_cuda`` unless the
    platform is registered as out-of-tree. ``Compressor`` only implements
    ``forward_native``, so without this alias any call raises
    ``NotImplementedError``.
    """
    try:
        from sglang.srt.layers.attention.dsv4.compressor import Compressor

        Compressor.forward_cuda = Compressor.forward_native
        logger.info(
            "sglang-kunlun: patched Compressor.forward_cuda -> forward_native"
        )
    except Exception as exc:  # noqa: BLE001 - v1 compressor.py may not be importable
        logger.warning(
            "sglang-kunlun: Compressor forward_cuda alias patch failed: %s", exc
        )


# ---------------------------------------------------------------------------
# Backend compressor-mixin selection. sglang <= 0.5.14 picked
# ``CompressorBackendMixin`` by ``SGLANG_OPT_USE_COMPRESSOR_V2``; newer sglang
# imports the v2 mixin unconditionally in ``deepseek_v4_backend``, so the v2
# ``forward_unified`` compress path runs even with the flag off, while
# ``models/deepseek_v4.py`` still builds the v1 ``Compressor``. On Kunlun only
# the v1 compress path (compress_old kernels) is numerically validated; the v2
# path silently produces different compressed KV, which shows up as output that
# drifts further from the reference the longer the prompt is.
# ---------------------------------------------------------------------------

_V1_MIXIN_METHODS = (
    "get_paged_compress_metadata",
    "forward_compress",
    "forward_core_compressor",
    "forward_indexer_compressor",
)


def patch_backend_v1_compressor_mixin():
    """Rebind the v1 compressor mixin onto the DSV4 backend when v2 is off."""
    try:
        from sglang.srt.environ import envs

        if envs.SGLANG_OPT_USE_COMPRESSOR_V2.get():
            return

        import sglang.srt.layers.attention.deepseek_v4_backend as _backend_mod
        import sglang.srt.layers.attention.dsv4.compressor as _v1

        backend_cls = _backend_mod.DeepseekV4AttnBackend
        v1_mixin = _v1.CompressorBackendMixin
        if getattr(_backend_mod, "CompressorBackendMixin", None) is v1_mixin:
            return

        for name in _V1_MIXIN_METHODS:
            setattr(backend_cls, name, getattr(v1_mixin, name))
        _backend_mod.CompressorBackendMixin = v1_mixin
        _backend_mod.FusedCompressMetadata = _v1.FusedCompressMetadata
        _backend_mod.create_paged_compressor_data = _v1.create_paged_compressor_data
        logger.info(
            "sglang-kunlun: rebound DeepseekV4AttnBackend to the v1 compressor mixin"
        )
    except Exception as exc:  # noqa: BLE001 - backend layout may differ
        logger.warning("sglang-kunlun: v1 compressor mixin rebind failed: %s", exc)
