# Adapted from sgl-project/sglang (https://github.com/sgl-project/sglang)
# Copyright 2023-2024 SGLang Team
#
# This file has been modified by Baidu, Inc. to support Kunlun XPU.
# Modifications Copyright (c) 2026 Baidu, Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Hooks for ``sglang.srt.model_executor.model_runner``.

Part of the float16 KV cache support for DeepSeek V4 on Kunlun (see
``sglang_kunlun/hooks/server_args.py`` for the full picture).

``ModelRunner.configure_kv_cache_dtype`` (model_runner.py:2337) maps the
``kv_cache_dtype`` server-arg string to a ``torch`` dtype and has no ``float16``
branch, so the value would fall through to the trailing else and raise. Resolve
it to ``torch.float16`` up front and leave every other dtype to the original.

The second hook runs in the same model-runner window to materialize the
MegaMoE weight layout before any graph capture; see
``maybe_transform_mega_moe_weights`` in the EP MoE layer hook.
"""

from __future__ import annotations

import torch
from sglang.srt.plugins.hook_registry import HookType, plugin_hook


@plugin_hook(
    "sglang.srt.model_executor.model_runner.ModelRunner.configure_kv_cache_dtype",
    type=HookType.AROUND,
)
def configure_kv_cache_dtype_kunlun(original_fn, self):
    """Resolve ``float16`` / ``half`` to ``torch.float16``."""
    # The original function has no float16 branch: both strings fall through to
    # the trailing else and raise.
    if self.server_args.kv_cache_dtype in ("float16", "half"):
        self.kv_cache_dtype = torch.float16
        return
    # Every other dtype keeps the original resolution logic.
    return original_fn(self)


@plugin_hook(
    "sglang.srt.model_executor.model_runner.ModelRunner.init_cuda_graphs",
    type=HookType.AROUND,
)
def init_cuda_graphs_kunlun(original_fn, self, *args, **kwargs):
    """Build the interleaved MegaMoE L1 weights before any graph capture.

    ``init_cuda_graphs`` is the only safe window for the weight interleave: it
    always runs (even with graphs disabled, to build the eager runner), after
    ``init_memory_pool`` and before prefill/decode graph capture -- so the
    interleave neither races the KV pool allocation nor gets traced into a
    captured graph. See ``maybe_transform_mega_moe_weights`` for what happens
    if it runs in the wrong window.
    """
    # Imported lazily to avoid a circular dependency with the EP MoE layer hook.
    from sglang_kunlun.hooks.layers.moe.ep_moe.layer import (
        maybe_transform_mega_moe_weights,
    )

    maybe_transform_mega_moe_weights(self.model)
    return original_fn(self, *args, **kwargs)
