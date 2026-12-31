# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
import runpy
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


MODULE = "sglang.srt.function_call.function_call_parser"


class FunctionCallParserLegacyTagAliasTest(unittest.TestCase):
    """Cover the upstream `_get_legacy_structural_tag` typo workaround."""

    @staticmethod
    def _apply_patch(parser_cls):
        # Exercise the real alias installer without booting the HTTP server
        # or registering process-wide hooks during test collection.
        module = types.ModuleType(MODULE)
        module.FunctionCallParser = parser_cls
        registry = types.SimpleNamespace(
            HookType=types.SimpleNamespace(AROUND="around"),
            plugin_hook=lambda *args, **kwargs: lambda fn: fn,
        )
        stubs = {
            MODULE: module,
            "sglang.srt.plugins.hook_registry": registry,
            "fastapi": types.SimpleNamespace(Request=object),
            "fastapi.responses": types.SimpleNamespace(Response=object),
        }
        root = Path(__file__).resolve().parents[1]
        with mock.patch.dict(sys.modules, stubs):
            hooks = runpy.run_path(str(root / "sglang_kunlun/hooks/entrypoints/http_server.py"))
            hooks["patch_function_call_parser_legacy_tag_alias"]()

    def test_alias_is_installed_when_upstream_name_is_missing(self):
        class FunctionCallParser:
            def get_legacy_structural_tag(self, at_least_one=False):
                return ("tag", at_least_one)

        self._apply_patch(FunctionCallParser)

        self.assertTrue(hasattr(FunctionCallParser, "_get_legacy_structural_tag"))
        self.assertEqual(
            FunctionCallParser()._get_legacy_structural_tag(),
            ("tag", False),
        )

    def test_existing_underscored_method_is_not_overwritten(self):
        class FunctionCallParser:
            def get_legacy_structural_tag(self, at_least_one=False):
                return "public"

            def _get_legacy_structural_tag(self, at_least_one=False):
                return "already-fixed"

        self._apply_patch(FunctionCallParser)

        self.assertEqual(
            FunctionCallParser()._get_legacy_structural_tag(),
            "already-fixed",
        )

    def test_missing_public_method_is_tolerated(self):
        class FunctionCallParser:
            pass

        self._apply_patch(FunctionCallParser)

        self.assertFalse(hasattr(FunctionCallParser, "_get_legacy_structural_tag"))


if __name__ == "__main__":
    unittest.main()
