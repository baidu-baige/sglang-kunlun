# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Host-only tests for the MegaMoE eager chunk decision, without SGLang or XPU."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

HOOKS = Path(__file__).resolve().parents[1] / "sglang_kunlun" / "hooks"
MEGAMOE = "sglang_kunlun.hooks.layers.moe.megamoe_cocopod"
SYNC_FLAG = "SGLANG_OPT_MEGA_MOE_PER_LAYER_CHUNK_SYNC"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def runtime(monkeypatch):
    megamoe = _load(MEGAMOE, HOOKS / "layers/moe/megamoe_cocopod.py")
    group = object()
    tp = SimpleNamespace(device_group=group, world_size=4)
    parallel = ModuleType("sglang.srt.distributed.parallel_state")
    parallel.get_tp_group = lambda: tp
    parallel.get_moe_ep_group = lambda: tp
    dp = ModuleType("sglang.srt.layers.dp_attention")
    dp.get_attention_dp_size = lambda: 4
    registry = ModuleType("sglang.srt.plugins.hook_registry")
    registry.HookType = SimpleNamespace(AROUND="AROUND")
    registry.plugin_hook = lambda *args, **kwargs: lambda fn: fn
    with patch.dict(
        sys.modules,
        {m.__name__: m for m in (megamoe, parallel, dp, registry)},
    ):
        hook = _load(
            "megamoe_chunk_plan", HOOKS / "model_executor/megamoe_chunk_plan.py"
        )

    runner = SimpleNamespace(
        model=type("GlmMoeDsaForCausalLM", (), {})(),
        is_draft_worker=False,
        server_args=SimpleNamespace(
            enable_dp_attention=True,
            moe_a2a_backend="deepep",
            pp_size=1,
            attn_cp_size=1,
            dcp_size=1,
            enable_prefill_cp=False,
            enable_two_batch_overlap=False,
            enable_pdmux=False,
            elastic_ep_backend=None,
        ),
    )
    monkeypatch.setenv("SGLANG_OPT_MEGA_MOE_BACKEND", "cocopod")
    monkeypatch.setenv("SGLANG_KUNLUN_USE_MEGA_MOE", "1")
    monkeypatch.delenv(SYNC_FLAG, raising=False)
    return hook, megamoe, runner, group


@pytest.mark.parametrize("has_w8a8", [True, False])
def test_load_megamoe_from_xspeedgate_namespace(runtime, monkeypatch, has_w8a8):
    """Use the bundled dispatcher ops or fall back if an op is missing."""
    _, megamoe, _, _ = runtime
    ns = SimpleNamespace(get_symm_buffer=object(), int8_int4_mega_moe=object())
    if has_w8a8:
        ns.int8_int8_mega_moe = object()
    wheel = ModuleType("xspeedgate_ops")
    wheel.__file__ = "/site-packages/xspeedgate_ops/__init__.py"
    monkeypatch.setitem(sys.modules, "xspeedgate_ops", wheel)
    monkeypatch.setitem(sys.modules, "torch_xmlir", None)
    monkeypatch.setattr(megamoe.torch.ops, "xspeedgate_ops", ns)
    monkeypatch.delenv("DEEPEP_DISABLE_XLINK", raising=False)
    monkeypatch.setenv("MEGAMOE_SINGLE_STREAM", "1")

    with patch.object(megamoe.torch.ops, "load_library") as load_library:
        assert megamoe._ensure_cocopod_loaded() is has_w8a8
        assert megamoe._COCOPOD_OPS is (ns if has_w8a8 else None)
        load_library.assert_not_called()


def _run(runtime, counts, fn):
    hook, _, runner, _ = runtime
    return hook._megamoe_eager_chunk_plan(
        fn,
        SimpleNamespace(model_runner=runner),
        SimpleNamespace(global_num_tokens_cpu=counts),
    )


def test_cpu_plan_is_shared_by_empty_short_and_long_ranks(runtime):
    _, megamoe, _, group = runtime

    def fake_forward(*args):
        return [
            megamoe._resolve_num_chunks(group, 4, "cpu", n, 1024)
            for n in (0, 17, 1024, 2049)
        ]

    with patch.object(megamoe.dist, "all_reduce") as reduce:
        assert _run(runtime, [0, 17, 1024, 2049], fake_forward) == [3, 3, 3, 3]
        assert _run(runtime, [0, 17, 1024, 1024], _empty_rank_forward(runtime)) == 1
        assert _run(runtime, [0, 0, 0, 0], _empty_rank_forward(runtime)) == 1
        reduce.assert_not_called()
    assert megamoe._EAGER_CHUNK_PLAN.get() is None


def _empty_rank_forward(runtime):
    _, megamoe, _, group = runtime
    return lambda *args: megamoe._resolve_num_chunks(group, 4, "cpu", 0, 1024)


@pytest.mark.parametrize(
    "reason",
    [
        "no_counts",
        "short_counts",
        "non_integer",
        "ep_group",
        "dp_size",
        "cp",
        "tbo",
        "draft",
        "legacy",
    ],
)
def test_unsupported_batches_use_legacy_collective(runtime, monkeypatch, reason):
    hook, megamoe, runner, group = runtime
    counts = [0, 10, 20, 40]
    if reason == "no_counts":
        counts = None
    elif reason == "short_counts":
        counts = [0, 10]
    elif reason == "non_integer":
        counts = [0, 10, 20, 40.0]
    elif reason == "ep_group":
        # Equal EP and TP sizes don't prove that the rank membership matches.
        monkeypatch.setattr(
            hook,
            "get_moe_ep_group",
            lambda: SimpleNamespace(device_group=object(), world_size=4),
        )
    elif reason == "dp_size":
        monkeypatch.setattr(hook, "get_attention_dp_size", lambda: 2)
    elif reason == "cp":
        runner.server_args.enable_prefill_cp = True
    elif reason == "tbo":
        runner.server_args.enable_two_batch_overlap = True
    elif reason == "draft":
        runner.is_draft_worker = True
    else:
        monkeypatch.setenv(SYNC_FLAG, "1")

    def fake_reduce(tensor, *, op, group):
        assert group is runtime[3]
        assert op == megamoe.dist.ReduceOp.MAX
        assert tensor.tolist() == [1]
        tensor.fill_(3)

    with patch.object(megamoe.dist, "all_reduce", side_effect=fake_reduce) as reduce:
        assert _run(runtime, counts, _empty_rank_forward(runtime)) == 3
        reduce.assert_called_once()
    assert megamoe._EAGER_CHUNK_PLAN.get() is None


def test_cpu_plan_clears_on_exception_without_rank_local_fallback(runtime):
    _, megamoe, _, group = runtime

    def wrong_shape(*args):
        return megamoe._resolve_num_chunks(group, 4, "cpu", 1025, 1024)

    with (
        patch.object(megamoe.dist, "all_reduce") as reduce,
        pytest.raises(RuntimeError, match="CPU chunk plan covers 1 chunks"),
    ):
        _run(runtime, [0, 12, 42, 1024], wrong_shape)
    reduce.assert_not_called()
    assert megamoe._EAGER_CHUNK_PLAN.get() is None


def test_single_rank_does_not_synchronize(runtime):
    _, megamoe, _, group = runtime
    with patch.object(megamoe.dist, "all_reduce") as reduce:
        assert megamoe._resolve_num_chunks(group, 1, "cpu", 1025, 1024) == 2
        reduce.assert_not_called()
