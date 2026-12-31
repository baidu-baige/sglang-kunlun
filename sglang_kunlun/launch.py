# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Explicit launcher for SGLang on Kunlun XPU."""

from __future__ import annotations

import os
import runpy


def main() -> None:
    """Run SGLang launch_server after installing Kunlun bootstrap hooks."""
    os.environ.setdefault("SGLANG_PLATFORM", "kunlun")

    from sglang_kunlun.bootstrap import _kunlun_pre_shim
    from sglang_kunlun.bootstrap.glm53_reasoning import install as install_reasoning

    install_reasoning()
    _kunlun_pre_shim()
    try:
        import sglang.srt.server_args as server_args

        choices = getattr(server_args, "ATTENTION_BACKEND_CHOICES", None)
        if choices is not None and "kunlun" not in choices:
            choices.append("kunlun")
    except Exception:
        pass

    from sglang_kunlun.bootstrap.pre_shim import patch_float16_kv_cache

    try:
        patch_float16_kv_cache()
    except Exception:
        pass

    # int8 mixed-row readers/sizing are installed from sitecustomize's
    # post-exec hooks (dsa_backend, pool_configurator), because the scheduler
    # and TP workers are ``spawn``ed and do not inherit parent-time patches.

    import sglang_kunlun.hooks.layers.attention.attention_registry  # noqa: F401

    # Patch after launch_server is imported so tokenizer_manager already holds its
    # binding of get_tokenizer / get_tokenizer_from_processor and the guard wraps it.
    # Kimi-K3's tokenizer returns None for out-of-vocab ids and crashes the whole
    # deployment on a logprobs request; see hooks/managers/tokenizer_none_token_guard.
    import sglang.launch_server  # noqa: F401
    from sglang_kunlun.hooks.managers.tokenizer_none_token_guard import (
        install as _guard_tokenizer,
    )

    try:
        _guard_tokenizer()
    except Exception:
        pass

    runpy.run_module("sglang.launch_server", run_name="__main__")


if __name__ == "__main__":
    main()
