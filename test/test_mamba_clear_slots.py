# Copyright (c) 2026 wubing101
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for MambaPool.clear_slots on Kunlun."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from sglang.srt.plugins.hook_registry import HookRegistry, HookType

from sglang_kunlun.hooks import mem_cache


class TestMambaClearSlots(unittest.TestCase):
    def test_registered(self):
        target = "sglang.srt.mem_cache.memory_pool.MambaPool.clear_slots"
        self.assertTrue(
            any(
                kind == HookType.AROUND
                and hook is mem_cache.mamba.clear_mamba_slots_kunlun
                for kind, hook, _ in HookRegistry._hooks[target]
            )
        )

    def check_clear(self, device):
        for slots in ([], [1], [4, 2], [2, 4, 2]):
            for state_dtype in (None, torch.float32, torch.bfloat16):
                with self.subTest(device=device, slots=slots, state_dtype=state_dtype):
                    indices = torch.tensor(slots, dtype=torch.int32, device=device)
                    # Exercise BF16 in either buffer and preserve the unselected
                    # half of a strided convolution view in the backing storage.
                    dtype = (
                        torch.float32
                        if state_dtype == torch.bfloat16
                        else torch.bfloat16
                    )
                    backing = torch.full((3, 6, 4, 12), 3, dtype=dtype)
                    conv = torch.full((3, 6, 5, 7), 5, dtype=dtype)
                    state = (
                        torch.full((3, 6, 2, 8, 8), 7, dtype=state_dtype)
                        if state_dtype is not None
                        else torch.empty(0)
                    )
                    expected = (backing, conv, state)
                    actual = [x.to(device, copy=True) for x in expected]
                    sibling = Mock()
                    pool = SimpleNamespace(
                        _slot_siblings=[sibling],
                        mamba_cache=SimpleNamespace(
                            conv=[actual[0][..., ::2], actual[1]], temporal=actual[2]
                        ),
                    )
                    original = Mock()
                    with patch(
                        "sglang.srt.platforms.current_platform", device_name="kunlun"
                    ):
                        mem_cache.mamba.clear_mamba_slots_kunlun(
                            original, pool, indices
                        )
                    original.assert_not_called()
                    sibling.reset_slots.assert_called_once_with(indices)
                    ids = indices.cpu().long()
                    backing[..., ::2].index_fill_(1, ids, 0)
                    conv.index_fill_(1, ids, 0)
                    if state.numel():
                        state.index_fill_(1, ids, 0)
                    for result, reference in zip(actual, expected):
                        self.assertTrue(torch.equal(result.cpu(), reference))

    def test_cpu_reference(self):
        self.check_clear("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires a device")
    def test_device(self):
        self.check_clear("cuda")

    def test_delegate(self):
        for platform, dtype in (("kunlun", torch.float32), ("cuda", torch.bfloat16)):
            with self.subTest(platform=platform, dtype=dtype):
                original = Mock()
                buf = torch.ones((1, 2, 3), dtype=dtype)
                pool = SimpleNamespace(
                    mamba_cache=SimpleNamespace(conv=[buf], temporal=buf)
                )
                indices = torch.tensor([1])
                with patch(
                    "sglang.srt.platforms.current_platform", device_name=platform
                ):
                    result = mem_cache.mamba.clear_mamba_slots_kunlun(
                        original, pool, indices
                    )
                self.assertIs(result, original.return_value)
                original.assert_called_once_with(pool, indices)


if __name__ == "__main__":
    unittest.main()
