"""Regression checks for Kunlun Mooncake buffer registration."""

import ast
import logging
import unittest
from pathlib import Path
from types import SimpleNamespace


SOURCE = (
    Path(__file__).resolve().parents[1]
    / "sglang_kunlun/hooks/disaggregation/mooncake/conn.py"
)
ALIGNMENT_2M = 2 * 1024 * 1024


def load_registration(custom_mem_pool=None):
    tree = ast.parse(SOURCE.read_text())
    # Exercise the production helpers without importing the accelerator plugin.
    tree.body = [node for node in tree.body if not isinstance(node, ast.ImportFrom)]
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list.clear()
    scope = {
        "ALIGNMENT_2M": ALIGNMENT_2M,
        "envs": SimpleNamespace(
            SGLANG_MOONCAKE_CUSTOM_MEM_POOL=SimpleNamespace(get=lambda: custom_mem_pool)
        ),
    }
    exec(compile(tree, str(SOURCE), "exec"), scope)
    return SimpleNamespace(**scope)


class Engine:
    def __init__(self, regions=()):
        self.regions = list(regions)
        self.calls = []

    def batch_register(self, ptrs, lengths):
        ptr, length = ptrs[0], lengths[0]
        self.calls.append((ptr, length))
        if any(ptr < hi and lo < ptr + length for lo, hi in self.regions):
            return -7
        self.regions.append((ptr, ptr + length))
        return 0


class MooncakeRegistrationTest(unittest.TestCase):
    def test_exact_retry_rejects_incomplete_overlap_without_remembering_it(self):
        registration = load_registration()
        engine = Engine()
        base, ptr, length = 0x2D800000, 0x2D9FF440, 8192
        self.assertTrue(registration._register_region(engine, base, ALIGNMENT_2M))
        with self.assertLogs(level=logging.ERROR):
            self.assertFalse(registration._register_region(engine, ptr, length))
        self.assertEqual(engine.calls[-2:], [(base, 2 * ALIGNMENT_2M), (ptr, length)])
        self.assertFalse(registration._covered(engine, ptr, ptr + length))

    def test_existing_registration_with_full_coverage_is_reused(self):
        registration = load_registration()
        engine = Engine()
        self.assertTrue(registration._register_region(engine, ALIGNMENT_2M, ALIGNMENT_2M))
        self.assertTrue(registration._register_region(engine, ALIGNMENT_2M + 64, 8192))
        self.assertEqual(len(engine.calls), 1)

    def test_host_aux_uses_exact_regions_including_across_alignment_boundary(self):
        registration = load_registration()
        engine = Engine()
        aux = [(0x2D900000, 8192), (0x2D9FF440, 8192), (0x2DA014C0, 8192)]
        kv = (0x4000000000, ALIGNMENT_2M)
        manager = SimpleNamespace(
            engine=engine,
            kv_args=SimpleNamespace(
                aux_data_ptrs=[ptr for ptr, _ in aux],
                aux_data_lens=[length for _, length in aux],
            ),
            _registerable_regions=lambda: [kv, *aux],
        )
        registration.register_buffer_to_engine_kunlun(manager)
        self.assertEqual(engine.calls, [*aux, kv])
        self.assertTrue(registration._covered(engine, 0x2DA00000, 0x2DA00040))

    def test_manager_rejects_a_missing_required_registration(self):
        registration = load_registration()
        ptr, length = 0x2D9FF440, 8192
        engine = Engine([(0x2D800000, 0x2DA00000)])
        manager = SimpleNamespace(
            engine=engine,
            kv_args=SimpleNamespace(aux_data_ptrs=[ptr], aux_data_lens=[length]),
            _registerable_regions=lambda: [(ptr, length)],
        )
        with self.assertLogs(level=logging.ERROR):
            with self.assertRaisesRegex(RuntimeError, "1 required KV or metadata buffers"):
                registration.register_buffer_to_engine_kunlun(manager)


if __name__ == "__main__":
    unittest.main()
