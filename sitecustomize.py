# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun bootstrap hook loaded automatically from PYTHONPATH."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import sys


def _enable_kunlun_attention_choice(module) -> None:
    choices = getattr(module, "ATTENTION_BACKEND_CHOICES", None)
    if choices is not None and "kunlun" not in choices:
        choices.append("kunlun")


def _install_http_routes(module) -> None:
    """Attach the Kunlun /ready /health_forward /get_instance_info routes.

    Runs right after ``sglang.srt.entrypoints.http_server`` finishes executing,
    in *every* process that imports it — including the fresh uvicorn worker
    processes spawned for ``--tokenizer-worker-num N`` (which never run
    ``launch_server``/``load_plugins`` and therefore miss the plugin's
    launch_server hook).
    """
    try:
        from sglang_kunlun.hooks.entrypoints.http_server import install_routes

        install_routes(module)
    except Exception as exc:  # noqa: BLE001 - never block server import
        if os.environ.get("SGLANG_KUNLUN_SHIM_DEBUG"):
            print(f"[kunlun-shim] install_http_routes failed: {exc}", file=sys.stderr)


def _patch_int8_dsa_backend(module) -> None:
    """Let ``dsa_backend`` read the int8 mixed latent row (spawned workers)."""
    try:
        from sglang_kunlun.bootstrap.pre_shim import patch_int8_dsa_backend

        patch_int8_dsa_backend(module)
    except Exception as exc:  # noqa: BLE001 - never block backend import
        if os.environ.get("SGLANG_KUNLUN_SHIM_DEBUG"):
            print(f"[kunlun-shim] patch_int8_dsa_backend failed: {exc}",
                  file=sys.stderr)


def _patch_int8_pool_cell_size(module) -> None:
    """Price the int8 mixed row in the parent-side KV token budget."""
    try:
        from sglang_kunlun.bootstrap.pre_shim import (
            patch_int8_pool_cell_size,
        )

        patch_int8_pool_cell_size(module)
    except Exception as exc:  # noqa: BLE001 - never block pool sizing
        if os.environ.get("SGLANG_KUNLUN_SHIM_DEBUG"):
            print(f"[kunlun-shim] patch_int8_pool_cell_size failed: {exc}",
                  file=sys.stderr)


# Modules we intercept at import time → post-exec callback.
_POST_EXEC_HOOKS = {
    "sglang.srt.server_args": _enable_kunlun_attention_choice,
    "sglang.srt.entrypoints.http_server": _install_http_routes,
    "sglang.srt.layers.attention.dsa_backend": _patch_int8_dsa_backend,
    "sglang.srt.model_executor.pool_configurator": _patch_int8_pool_cell_size,
}


class _KunlunLoader(importlib.abc.Loader):
    def __init__(self, wrapped, on_exec):
        self._wrapped = wrapped
        self._on_exec = on_exec

    def create_module(self, spec):
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module) -> None:
        self._wrapped.exec_module(module)
        try:
            self._on_exec(module)
        except Exception:
            if os.environ.get("SGLANG_KUNLUN_SHIM_DEBUG"):
                import traceback

                traceback.print_exc()


class _KunlunFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        on_exec = _POST_EXEC_HOOKS.get(fullname)
        if on_exec is None:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            if not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _KunlunLoader(spec.loader, on_exec)
                return spec
        return None


if os.environ.get("SGLANG_PLATFORM") == "kunlun" or os.environ.get("SGLANG_USE_XPU") == "1":
    try:
        from sglang_kunlun import _kunlun_pre_shim
        from sglang_kunlun.bootstrap.glm53_reasoning import install as _install_reasoning

        # Register before later engine imports in fresh tokenizer workers.
        _install_reasoning()
        _kunlun_pre_shim()
        # server_args may already be imported; patch in place if so.
        if "sglang.srt.server_args" in sys.modules:
            _enable_kunlun_attention_choice(sys.modules["sglang.srt.server_args"])
        # http_server is normally imported later; if it is already present
        # (unusual), install routes now.
        if "sglang.srt.entrypoints.http_server" in sys.modules:
            _install_http_routes(sys.modules["sglang.srt.entrypoints.http_server"])
        if not any(isinstance(finder, _KunlunFinder) for finder in sys.meta_path):
            sys.meta_path.insert(0, _KunlunFinder())
    except Exception as exc:
        if os.environ.get("SGLANG_KUNLUN_SHIM_DEBUG"):
            print(f"[kunlun-shim] sitecustomize failed: {exc}", file=sys.stderr)
