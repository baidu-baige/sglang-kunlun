# Copyright (c) 2026 Baidu, Inc. All rights reserved.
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
"""The bf16/fp16 DSV4 KV pool must report ``bytes_per_page_padded`` in bytes.

Upstream's HiCache assembler uses it as the host mirror's ``item_bytes``; an
element count makes every host page half the size of the device page it backs.
Runs on CPU without importing SGLang: the hook functions are extracted by AST.
"""

import ast
import logging
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / "sglang_kunlun/hooks/mem_cache/deepseek_v4_memory_pool.py"
PAGE_SIZE = 256


def _load_hook_functions(names):
    tree = ast.parse(HOOK.read_text(), filename=str(HOOK))
    module = ast.Module(
        body=[
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names
        ],
        type_ignores=[],
    )

    def plugin_hook(target, type):
        def register(fn):
            return fn

        return register

    scope = {
        "torch": torch,
        "logger": logging.getLogger(__name__),
        "plugin_hook": plugin_hook,
        "HookType": SimpleNamespace(AROUND="around", REPLACE="replace"),
        # 2MB alignment only matters for Kunlun RDMA; a plain CPU buffer keeps
        # the shape/dtype contract under test.
        "alloc_2m_aligned": lambda shape, dtype, device: torch.zeros(
            shape, dtype=dtype
        ),
        "empty_cache": lambda: None,
    }
    exec(compile(module, str(HOOK), "exec"), scope)
    return scope


class Bf16KVPoolBytesTest(unittest.TestCase):
    def setUp(self):
        self.scope = _load_hook_functions({"_is_bf16", "create_buffer_kunlun"})

    def _create(self, dtype):
        pool = SimpleNamespace(store_dtype=dtype, page_size=PAGE_SIZE, device="cpu")
        original = mock.Mock()
        buf = self.scope["create_buffer_kunlun"](original, pool, num_pages=3)
        original.assert_not_called()
        return pool, buf

    def test_bytes_per_page_padded_matches_the_device_page_in_bytes(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                pool, buf = self._create(dtype)
                self.assertEqual(tuple(buf.shape), (3, PAGE_SIZE * 512))
                self.assertEqual(pool.kv_cache_total_dim, 512)
                page_bytes = buf[0].numel() * buf.element_size()
                self.assertEqual(pool.bytes_per_page_padded, page_bytes)
                self.assertEqual(pool.bytes_per_page_padded, PAGE_SIZE * 1024)


if __name__ == "__main__":
    unittest.main()
