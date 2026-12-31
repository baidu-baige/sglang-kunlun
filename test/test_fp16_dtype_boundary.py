# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Host-only dtype-boundary checks for the ``--dtype float16`` pose.

Two operators on the prefill path are bf16-only and used to pin the model dtype:

* ``torch.ops.xspeedgate_ops.hadamard_transform`` (NSA indexer rotation) --
  ``_rotate_activation`` asserted ``bfloat16`` outright, so an fp16 pose died
  before any attention ran.
* the packed-int4 MoE stack (``moe_fc``/``reduce_sum``) -- it allocates bf16
  expert output by construction; a bf16 tensor meeting the fp16 residual stream
  promotes the decoder layer to fp32.

Both are handled by casting at the boundary and handing the caller its own dtype
back.  The decode path has a related boundary: the DP-attention gather/scatter
buffer used to be pinned to bf16 under an fp16 pose as well, and that pin is now
opt-in (``SGLANG_KUNLUN_DP_BUFFER_BF16=1``), the default being the activation
dtype.

These checks run on a bare host: the ``sglang`` modules the sources import at
load time are stubbed, ``kunlun_ops`` is replaced by a fake that only fills its
output buffers, and no device kernel is ever launched.
"""

import importlib.util
import os
import pathlib
import sys
import types
import unittest
from unittest import mock

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DP_ATTENTION_PATH = REPO_ROOT / "sglang_kunlun" / "hooks" / "layers" / "dp_attention.py"
NSA_INDEXER_PATH = (
    REPO_ROOT
    / "sglang_kunlun"
    / "hooks"
    / "layers"
    / "attention"
    / "nsa"
    / "nsa_indexer.py"
)

_WNAT16 = (
    "sglang.srt.layers.quantization.compressed_tensors.schemes."
    "compressed_tensors_wNa16_moe"
)

#: Env switch that restores the legacy bf16 DP gather/scatter buffer pin.
_DP_BUFFER_BF16 = "SGLANG_KUNLUN_DP_BUFFER_BF16"

# Packages and modules the two sources import at module/build time.
_STUBBED = (
    "sglang",
    "sglang.srt",
    "sglang.srt.model_executor",
    "sglang.srt.model_executor.forward_batch_info",
    "sglang.srt.plugins",
    "sglang.srt.plugins.hook_registry",
    "sglang.srt.layers",
    "sglang.srt.layers.moe",
    "sglang.srt.layers.moe.token_dispatcher",
    "sglang.srt.layers.quantization",
    "sglang.srt.layers.quantization.compressed_tensors",
    "sglang.srt.layers.quantization.compressed_tensors.schemes",
    _WNAT16,
    "kunlun_ops",
)


def _module(name, is_package=False, **attrs):
    module = types.ModuleType(name)
    if is_package:
        module.__path__ = []  # type: ignore[attr-defined]
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


class _HookType:
    REPLACE = "replace"
    AROUND = "around"


def _plugin_hook(*args, **kwargs):
    """``plugin_hook`` stand-in: keep the decorated function as it is."""

    def decorate(func):
        return func

    return decorate


class _StandardCombineInput:
    def __init__(self, hidden_states):
        self.hidden_states = hidden_states


class _CompressedTensorsWNA16MoE:
    """Base class of the W4A8 scheme; only ``_apply_native`` is exercised."""

    def __init__(self, *args, **kwargs):
        pass


class _StubMixin:
    """Install the ``sglang``/``kunlun_ops`` stubs for the duration of a class."""

    @classmethod
    def setUpClass(cls):
        cls._saved = {name: sys.modules.get(name) for name in _STUBBED}
        for name in _STUBBED:
            if name not in sys.modules:
                sys.modules[name] = _module(name, is_package=True)
        sys.modules["sglang.srt.model_executor.forward_batch_info"] = _module(
            "sglang.srt.model_executor.forward_batch_info", ForwardBatch=object
        )
        sys.modules["sglang.srt.plugins.hook_registry"] = _module(
            "sglang.srt.plugins.hook_registry",
            HookType=_HookType,
            plugin_hook=_plugin_hook,
        )
        sys.modules["sglang.srt.layers.moe.token_dispatcher"] = _module(
            "sglang.srt.layers.moe.token_dispatcher",
            StandardCombineInput=_StandardCombineInput,
        )
        sys.modules[_WNAT16] = _module(
            _WNAT16, CompressedTensorsWNA16MoE=_CompressedTensorsWNA16MoE
        )
        sys.modules["kunlun_ops"] = _module("kunlun_ops")

    @classmethod
    def tearDownClass(cls):
        for name, module in cls._saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class RotateActivationDtypeTest(_StubMixin, unittest.TestCase):
    """``_rotate_activation`` runs bf16 maths but keeps the caller's dtype."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        spec = importlib.util.spec_from_file_location(
            "_fp16_nsa_indexer_under_test", NSA_INDEXER_PATH
        )
        assert spec is not None and spec.loader is not None
        cls.nsa = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.nsa)

    def setUp(self):
        self._real_hadamard = self.nsa._hadamard_transform
        self.calls = []

        def fake_hadamard(x, scale=None):
            # the real kernel is bf16-only: fail the way the C++ op does
            assert x.dtype == torch.bfloat16, "hadamard_transform is bf16-only"
            self.calls.append((x.dtype, scale))
            out = x.clone()
            return out if scale is None else out * scale

        self.nsa._hadamard_transform = fake_hadamard

    def tearDown(self):
        self.nsa._hadamard_transform = self._real_hadamard

    def test_fp16_in_fp16_out(self):
        x = torch.randn(4, 128, dtype=torch.float16)
        out = self.nsa._rotate_activation(x)

        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(self.calls, [(torch.bfloat16, 128**-0.5)])
        # the rotation ran on the bf16 view of the very same values
        expected = (x.to(torch.bfloat16) * 128**-0.5).to(torch.float16)
        torch.testing.assert_close(out, expected)

    def test_bf16_takes_the_no_copy_path(self):
        x = torch.randn(4, 128, dtype=torch.bfloat16)
        out = self.nsa._rotate_activation(x)

        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(self.calls, [(torch.bfloat16, 128**-0.5)])
        torch.testing.assert_close(out, x * 128**-0.5)

    def test_fp16_xpu_width_128_fuses_without_explicit_scale(self):
        x = mock.Mock(is_cuda=True, dtype=torch.float16)
        x.size.return_value = 128
        x.is_contiguous.return_value = True
        op = mock.Mock()
        op.default._schema.arguments = [types.SimpleNamespace(name="bf16_compute")]
        with mock.patch.object(torch.ops.xspeedgate_ops, "hadamard_transform", op, create=True):
            self.assertIs(self.nsa._rotate_activation(x), op.return_value)
        op.assert_called_once_with(x, bf16_compute=True)
        self.assertEqual(self.calls, [])

    def test_fp16_xpu_older_schema_keeps_bf16_fallback(self):
        x = mock.Mock(is_cuda=True, dtype=torch.float16)
        x.size.return_value = 128
        x.is_contiguous.return_value = True
        bf16 = torch.ones(1, 128, dtype=torch.bfloat16)
        x.to.return_value = bf16
        op = mock.Mock()
        op.default._schema.arguments = [types.SimpleNamespace(name="scale")]
        with mock.patch.object(torch.ops.xspeedgate_ops, "hadamard_transform", op, create=True):
            out = self.nsa._rotate_activation(x)
        op.assert_not_called()
        self.assertEqual(self.calls, [(torch.bfloat16, 128**-0.5)])
        self.assertEqual(out.dtype, torch.float16)

    def test_hidden_size_must_stay_a_power_of_two(self):
        for hidden in (96, 1000):
            with self.subTest(hidden=hidden):
                with self.assertRaises(AssertionError):
                    self.nsa._rotate_activation(
                        torch.zeros(2, hidden, dtype=torch.float16)
                    )


class MoeEpilogueDtypeTest(_StubMixin, unittest.TestCase):
    """``_apply_native`` hands the expert output back in the model dtype."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from sglang_kunlun.shims import glm53_quant

        cls.mod = glm53_quant
        cls.scheme_cls = glm53_quant._build_scheme_class()

    def setUp(self):
        # the native ops assert the XPU tensor; the fake below is host safe
        self._real_on_device = self.mod._common.on_device
        self.mod._common.on_device = lambda tensor: True
        self._saved_ops = sys.modules["kunlun_ops"]
        sys.modules["kunlun_ops"] = self._fake_kunlun_ops()

    def tearDown(self):
        self.mod._common.on_device = self._real_on_device
        sys.modules["kunlun_ops"] = self._saved_ops

    @staticmethod
    def _fake_kunlun_ops():
        """Every GEMM writes 1.0; routing weight 1.0 and scaling 4.0 -> 4.0."""

        def quant2d(x, x_q, x_scale, force_sdnn=False):
            x_q.zero_()
            x_scale.fill_(1.0)

        def moe_fc(**kwargs):
            kwargs["y"].fill_(1.0)

        def swiglu(x, y):
            y.fill_(1.0)

        def reduce_sum(src, dim, out):
            out.copy_(src.sum(dim=dim))

        def moe_sorted_topk_idx(*args, **kwargs):
            return None

        return _module(
            "kunlun_ops",
            quant2d=quant2d,
            moe_fc=moe_fc,
            swiglu=swiglu,
            reduce_sum=reduce_sum,
            moe_sorted_topk_idx=moe_sorted_topk_idx,
        )

    def _run(self, in_dtype, params_dtype, scaling=4.0):
        num_tokens, hidden, top_k, num_experts, inter = 3, 64, 1, 2, 32
        layer = types.SimpleNamespace(
            w13_weight_packed=torch.zeros(
                num_experts, 2 * inter, hidden // 8, dtype=torch.int32
            ),
            w2_weight_packed=torch.zeros(
                num_experts, hidden, inter // 8, dtype=torch.int32
            ),
            w13_weight_scale=torch.ones(num_experts, 2 * inter, 1),
            w2_weight_scale=torch.ones(num_experts, hidden, 1),
        )
        dispatch_output = types.SimpleNamespace(
            hidden_states=torch.ones(num_tokens, hidden, dtype=in_dtype),
            topk_output=types.SimpleNamespace(
                topk_ids=torch.zeros(num_tokens, top_k, dtype=torch.int32),
                topk_weights=torch.ones(num_tokens, top_k, dtype=torch.float32),
            ),
        )
        scheme = self.scheme_cls.__new__(self.scheme_cls)
        scheme.moe_runner_config = types.SimpleNamespace(
            top_k=top_k,
            num_experts=num_experts,
            routed_scaling_factor=scaling,
            params_dtype=params_dtype,
        )
        return scheme._apply_native(layer, dispatch_output)

    def test_fp16_residual_stream_stays_fp16(self):
        out = self._run(torch.float16, torch.float16).hidden_states

        self.assertEqual(out.dtype, torch.float16)
        torch.testing.assert_close(out, torch.full_like(out, 4.0))

    def test_bf16_pose_is_unchanged(self):
        out = self._run(torch.bfloat16, torch.bfloat16).hidden_states

        self.assertEqual(out.dtype, torch.bfloat16)
        torch.testing.assert_close(out, torch.full_like(out, 4.0))

    def test_params_dtype_is_the_fallback(self):
        # a non-float hidden state cannot name the dtype: cfg.params_dtype does
        out = self._run(torch.int32, torch.float16).hidden_states

        self.assertEqual(out.dtype, torch.float16)


class DpBufferBridgeDtypeTest(_StubMixin, unittest.TestCase):
    """``_dp_buffer_bf16_bridge`` keeps the activation dtype unless opted in."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        spec = importlib.util.spec_from_file_location(
            "_fp16_dp_attention_under_test", DP_ATTENTION_PATH
        )
        assert spec is not None and spec.loader is not None
        cls.dp_attention = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.dp_attention)

    def _allocate(self, dtype, env_value=None):
        """Drive the bridge with a recording ``set_metadata`` body.

        Args:
            dtype: The dtype the engine asks the buffer for.
            env_value: Value for ``SGLANG_KUNLUN_DP_BUFFER_BF16``; ``None``
                leaves the variable unset.

        Returns:
            list: One ``(cls, hidden_size, dtype, device)`` tuple per call.
        """
        calls = []

        def fake_set_metadata(cls_arg, hidden_size, dtype_arg, device_arg):
            calls.append((cls_arg, hidden_size, dtype_arg, device_arg))
            return "allocated"

        environ = {
            key: value for key, value in os.environ.items() if key != _DP_BUFFER_BF16
        }
        if env_value is not None:
            environ[_DP_BUFFER_BF16] = env_value
        with mock.patch.dict(os.environ, environ, clear=True):
            result = self.dp_attention._dp_buffer_bf16_bridge(
                fake_set_metadata, object, 7168, dtype, "xpu:0"
            )

        self.assertEqual(result, "allocated")
        return calls

    def test_fp16_pose_keeps_the_activation_dtype(self):
        # the fp16 decode pose: an fp16 buffer meets the fp16 residual stream
        calls = self._allocate(torch.float16)

        self.assertEqual(calls, [(object, 7168, torch.float16, "xpu:0")])

    def test_fp16_pose_with_the_flag_switched_off(self):
        self.assertEqual(
            self._allocate(torch.float16, env_value="0"),
            [(object, 7168, torch.float16, "xpu:0")],
        )

    def test_fp16_pose_with_the_legacy_bf16_pin(self):
        self.assertEqual(
            self._allocate(torch.float16, env_value="1"),
            [(object, 7168, torch.bfloat16, "xpu:0")],
        )

    def test_other_dtypes_never_take_the_pin(self):
        for dtype in (torch.bfloat16, torch.float32):
            for env_value in (None, "0", "1"):
                with self.subTest(dtype=dtype, env=env_value):
                    self.assertEqual(
                        self._allocate(dtype, env_value=env_value),
                        [(object, 7168, dtype, "xpu:0")],
                    )


if __name__ == "__main__":
    unittest.main()
