# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
import builtins
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PLUGIN = Path(__file__).resolve().parents[1] / "sglang_kunlun"


class KunlunPreShimTest(unittest.TestCase):
    """Validate Kunlun bootstrap compatibility patches."""

    def test_pre_shim_forces_triton_backend_and_stubs_cuda(self):
        """The pre-shim exposes CUDA-compatible device metadata."""
        from sglang_kunlun.bootstrap import pre_shim

        # Start with a non-CUDA target. Exercise both the existing driver and
        # the factory wrapper without loading libcuda on a CPU-only host.
        def create_driver():
            return SimpleNamespace(get_current_target=lambda: SimpleNamespace(backend="cpu"))

        driver = SimpleNamespace(active=create_driver(), _create_driver=create_driver)
        runtime = SimpleNamespace(driver=driver)
        torch = SimpleNamespace(cuda=SimpleNamespace())
        stubs = {
            "torch_xmlir": mock.Mock(),
            "torch": torch,
            "triton": SimpleNamespace(runtime=runtime),
            "triton.runtime": runtime,
            "triton.runtime.driver": driver,
        }
        with mock.patch.dict(sys.modules, stubs), mock.patch.object(sys, "meta_path", sys.meta_path[:]):
            pre_shim._kunlun_pre_shim()
            self.assertEqual(driver.active.get_current_target().backend, "cuda")
            self.assertEqual(driver._create_driver().get_current_target().backend, "cuda")
            self.assertEqual(torch.cuda.get_device_name(0), "Kunlun-XPU")
            self.assertEqual(torch.cuda.get_device_capability(0), (8, 0))

    def test_platform_import_runs_pre_shim_before_srt_import(self):
        """Platform import runs the pre-shim before importing SGLang SRT."""
        events = []

        class Device:
            @property
            def KunlunDeviceMixin(self):
                events.append("device")
                return object

        class SRT:
            activate = None

            @property
            def KunlunSRTPlatform(self):
                events.append("srt")
                return object

        name = "_test_kunlun_platform"
        spec = importlib.util.spec_from_file_location(name, PLUGIN / "platform/__init__.py")
        platform = importlib.util.module_from_spec(spec)
        stubs = {
            name: platform,
            name + ".device": Device(),
            name + ".srt": SRT(),
            "sglang_kunlun": SimpleNamespace(_kunlun_pre_shim=lambda: events.append("shim")),
        }
        with mock.patch.dict(sys.modules, stubs):
            spec.loader.exec_module(platform)
        self.assertEqual(events, ["shim", "device", "srt"])

    def test_tilelang_shared_library_failure_becomes_optional_import(self):
        from sglang_kunlun.bootstrap.pre_shim import _patch_optional_tilelang_import

        original_import = builtins.__import__

        def import_with_broken_tilelang(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "tilelang" or name.startswith("tilelang."):
                raise OSError("libz3.so.4.15: cannot open shared object file")
            return original_import(name, globals, locals, fromlist, level)

        with mock.patch.object(builtins, "__import__", import_with_broken_tilelang):
            _patch_optional_tilelang_import()
            with self.assertRaises(ModuleNotFoundError):
                builtins.__import__("tilelang")
            self.assertIs(builtins.__import__("sys"), sys)

    def test_float16_kv_patch_is_available_to_general_plugin(self):
        """The general plugin installs the float16 KV compatibility patch."""
        import argparse
        import types

        from sglang_kunlun.bootstrap.pre_shim import patch_float16_kv_cache

        class FakeServerArgs:
            """Provide the ServerArgs methods patched by the plugin."""

            @staticmethod
            def add_cli_args(parser):
                """Register the baseline KV cache argument choices."""
                parser.add_argument("--kv-cache-dtype", choices=["auto", "bf16"])

            def _set_default_dsa_kv_cache_dtype(self, major, quantization):
                """Record use of the unpatched DSA dtype implementation."""
                self.kv_cache_dtype = "original"

        class FakeModelRunner:
            """Provide the model runner method patched by the plugin."""

            def configure_kv_cache_dtype(self):
                """Record use of the unpatched model runner implementation."""
                self.kv_cache_dtype = "original"

        seen_dtypes = []
        raise_from_defaults = [False]

        def apply_deepseek_v4_defaults(server_args, model_arch):
            """Capture the dtype observed by the original defaults hook."""
            seen_dtypes.append(server_args.kv_cache_dtype)
            if raise_from_defaults[0]:
                raise RuntimeError("defaults failed")

        fake_torch = types.ModuleType("torch")
        fake_torch.float16 = object()
        server_args_module = types.ModuleType("sglang.srt.server_args")
        server_args_module.ServerArgs = FakeServerArgs
        model_runner_module = types.ModuleType("sglang.srt.model_executor.model_runner")
        model_runner_module.ModelRunner = FakeModelRunner
        model_executor_module = types.ModuleType("sglang.srt.model_executor")
        model_executor_module.model_runner = model_runner_module
        deepseek_v4_module = types.ModuleType("sglang.srt.arg_groups.deepseek_v4_hook")
        deepseek_v4_module.apply_deepseek_v4_defaults = apply_deepseek_v4_defaults
        arg_groups_module = types.ModuleType("sglang.srt.arg_groups")
        arg_groups_module.deepseek_v4_hook = deepseek_v4_module

        modules = {
            "torch": fake_torch,
            "sglang.srt.server_args": server_args_module,
            "sglang.srt.model_executor": model_executor_module,
            "sglang.srt.model_executor.model_runner": model_runner_module,
            "sglang.srt.arg_groups": arg_groups_module,
            "sglang.srt.arg_groups.deepseek_v4_hook": deepseek_v4_module,
        }
        with mock.patch.dict(sys.modules, modules):
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                list(executor.map(lambda _: patch_float16_kv_cache(), range(8)))
            patch_float16_kv_cache()

        parser = argparse.ArgumentParser()
        FakeServerArgs.add_cli_args(parser)
        action = next(a for a in parser._actions if a.dest == "kv_cache_dtype")
        self.assertEqual(action.choices, ["auto", "bf16", "float16", "half", "int8"])
        self.assertEqual(parser.parse_args(["--kv-cache-dtype", "int8"]).kv_cache_dtype, "int8")

        server_args = FakeServerArgs()
        server_args.kv_cache_dtype = "half"
        server_args._set_default_dsa_kv_cache_dtype(8, None)
        self.assertEqual(server_args.kv_cache_dtype, "float16")

        defaults_args = types.SimpleNamespace(kv_cache_dtype="float16")
        deepseek_v4_module.apply_deepseek_v4_defaults(defaults_args, "DeepseekV4")
        self.assertEqual(seen_dtypes, ["bfloat16"])
        self.assertEqual(defaults_args.kv_cache_dtype, "float16")

        raise_from_defaults[0] = True
        defaults_args.kv_cache_dtype = "half"
        with self.assertRaisesRegex(RuntimeError, "defaults failed"):
            deepseek_v4_module.apply_deepseek_v4_defaults(defaults_args, "DeepseekV4")
        self.assertEqual(defaults_args.kv_cache_dtype, "half")

        runner = FakeModelRunner()
        runner.server_args = types.SimpleNamespace(kv_cache_dtype="float16")
        runner.configure_kv_cache_dtype()
        self.assertIs(runner.kv_cache_dtype, fake_torch.float16)


if __name__ == "__main__":
    unittest.main()
