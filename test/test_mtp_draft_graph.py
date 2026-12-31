# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Host-side tests: stub engine entry points, use CPU tensors for replay state."""

import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

HOOKS = Path(__file__).resolve().parents[1] / "sglang_kunlun/hooks/speculative"


class DSA:
    pass


@pytest.fixture
def modules():
    deps = {
        "sglang.srt.plugins.hook_registry": NS(
            HookType=NS(AROUND=0), plugin_hook=lambda *a, **kw: lambda f: f
        ),
        "sglang.srt.layers.attention.dsa_backend": NS(
            DeepseekSparseAttnMultiStepBackend=DSA, DeepseekSparseAttnBackend=DSA
        ),
        "sglang.srt.model_executor.forward_batch_info": NS(ForwardMode=NS(DECODE=1)),
        "sglang.srt.model_executor.forward_context": NS(
            ForwardContext=Mock(), forward_context=Mock()
        ),
        "sglang.srt.speculative.eagle_draft_cuda_graph_runner": NS(
            EAGLEDraftCudaGraphRunner=object
        ),
        "sglang.srt.speculative.eagle_utils": NS(
            per_step_draft_out_cache_loc=lambda loc, bs, k, steps: loc.reshape(
                bs, steps
            ).T
        ),
        "sglang.kernels.ops.speculative.topk1": NS(draft_topk1_postprocess=Mock()),
    }
    with patch.dict(sys.modules, deps), patch.dict(os.environ):
        os.environ.pop("SGLANG_KUNLUN_DRAFT_GRAPH", None)
        os.environ.pop("SGLANG_KUNLUN_SKIP_DRAFT_GRAPH", None)
        gate = NS(**runpy.run_path(str(HOOKS / "mtp_draft_graph.py")))
        chain = NS(**runpy.run_path(str(HOOKS / "draft_chain_split.py")))
        yield gate, chain


def test_mode_precedence(modules, monkeypatch):
    gate, _ = modules
    assert gate._draft_graph_mode() == "skip"
    monkeypatch.setenv("SGLANG_KUNLUN_SKIP_DRAFT_GRAPH", "Off")
    assert gate._draft_graph_mode() == "full"
    for raw, expected in [
        (" extend ", "extend"),
        ("FULL", "full"),
        ("chain", "chain"),
        ("bad", "skip"),
    ]:
        monkeypatch.setenv("SGLANG_KUNLUN_DRAFT_GRAPH", raw)
        assert gate._draft_graph_mode() == expected


@pytest.mark.parametrize("mode", ["chain", "extend", "full"])
def test_user_disable_and_upstream_skip(modules, monkeypatch, mode):
    gate, _ = modules
    monkeypatch.setenv("SGLANG_KUNLUN_DRAFT_GRAPH", mode)
    worker = NS(server_args=NS(disable_cuda_graph=True))
    original = Mock()
    gate.gate_draft_cuda_graphs(original, worker)
    original.assert_not_called()
    assert worker.cuda_graph_runner is worker.cuda_graph_runner_for_draft_extend is None


@pytest.mark.parametrize(
    "mode,deny,disable_extend,steps,decode,extend",
    [
        ("extend", False, False, 3, False, True),
        ("chain", False, False, 3, True, True),
        ("chain", True, False, 3, False, False),
        ("extend", False, True, 3, False, False),
        ("chain", False, False, 1, False, True),
        ("legacy", False, False, 3, True, True),
    ],
)
def test_capture_phases(
    modules, monkeypatch, mode, deny, disable_extend, steps, decode, extend
):
    gate, _ = modules
    backend = DSA()
    backend.attn_backends = [object(), object()]
    w = NS(
        server_args=NS(
            disable_cuda_graph=False, speculative_use_rejection_sampling=False
        ),
        draft_attn_backend=backend,
        draft_extend_attn_backend=DSA(),
        target_worker=NS(device="cuda"),
        draft_runner=NS(
            model_config=NS(
                hf_config=NS(
                    model_type="glm_moe_dsa",
                    architectures=["GlmMoeDsaForCausalLMNextN"],
                )
            )
        ),
        speculative_num_steps=steps,
        speculative_num_draft_tokens=4,
        topk=1,
        hot_token_id=None,
        seed_dsa_topk_from_draft_extend=True,
    )

    def capture(worker):
        assert worker is w and (
            worker.speculative_num_steps,
            worker.speculative_num_draft_tokens,
        ) == (steps, 4)
        return object()

    split, ext = Mock(side_effect=capture), Mock(side_effect=capture)
    engine = NS(
        _is_cpu=False,
        _is_cuda=True,
        _is_xpu=False,
        Phase=NS(DECODE=1),
        Backend=NS(DISABLED=0),
        check_cuda_graph_backend=lambda p, b: deny,
        get_model=lambda: NS(model_impl="sglang"),
        envs=NS(SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH=NS(get=lambda: disable_extend)),
        EAGLEDraftExtendCudaGraphRunner=ext,
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.speculative", NS(eagle_worker_v2=engine)
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang_kunlun.hooks.speculative.draft_chain_split",
        NS(SplitDraftChainRunner=split),
    )

    def upstream(worker):
        assert mode == "legacy", "would capture a discarded decode graph"
        worker.cuda_graph_runner = worker.cuda_graph_runner_for_draft_extend = object()

    original = Mock(side_effect=upstream)
    if mode == "legacy":
        monkeypatch.setenv("SGLANG_KUNLUN_SKIP_DRAFT_GRAPH", "0")
    else:
        monkeypatch.setenv("SGLANG_KUNLUN_DRAFT_GRAPH", mode)
    gate.gate_draft_cuda_graphs(original, w)
    assert original.call_count == int(mode == "legacy")
    assert split.call_count == int(decode and mode != "legacy")
    assert ext.call_count == int(extend and mode != "legacy")
    assert (w.cuda_graph_runner is not None) == decode
    assert (w.cuda_graph_runner_for_draft_extend is not None) == extend


def test_common_metadata(modules):
    _, chain = modules
    table = torch.arange(4)

    def runner(i):
        dst = NS(page_table_1=torch.zeros(1), cache_seqlens_int32=torch.zeros(1))
        backend = NS(
            speculative_step_id=i,
            req_to_token=table,
            device="cpu",
            real_page_size=1,
            dsa_index_topk=1,
            dsa_decode_impl="test",
            decode_cuda_graph_metadata={1: dst},
            _precompute_replay_metadata=Mock(return_value=torch.tensor([23.0])),
        )

        def write(*, bs, precomputed, forward_mode):
            backend.decode_cuda_graph_metadata[bs].cache_seqlens_int32.copy_(
                precomputed
            )

        backend.init_forward_metadata_replay_cuda_graph_from_precomputed = Mock(
            side_effect=write
        )
        w = DSA()
        w.attn_backends = [backend]
        fallback = w.init_forward_metadata_out_graph = Mock()
        return (
            NS(
                draft_attn_backend=w,
                capture_bs=[1],
                captured_req_width=1,
                seq_len_fill_value=1,
                require_mlp_tp_gather=False,
            ),
            backend,
            fallback,
        )

    (r0, a, _), (r1, b, fallback) = runner(0), runner(1)
    chain._bind_common_metadata([r0, r1])
    fb = NS(
        batch_size=1,
        req_pool_indices=table,
        seq_lens=table,
        seq_lens_cpu=table,
        _chain_meta={},
    )
    prepare0 = r0.draft_attn_backend.init_forward_metadata_out_graph
    prepare1 = r1.draft_attn_backend.init_forward_metadata_out_graph
    prepare0(fb)
    assert b.decode_cuda_graph_metadata[1].cache_seqlens_int32.item() == 0
    prepare1(fb)
    a._precompute_replay_metadata.assert_called_once()
    b._precompute_replay_metadata.assert_not_called()
    for backend in (a, b):
        backend.init_forward_metadata_replay_cuda_graph_from_precomputed.assert_called_once()
        assert backend.decode_cuda_graph_metadata[1].cache_seqlens_int32.item() == 23
    fb.batch_size = 2
    prepare1(fb)
    fallback.assert_called_once_with(fb, in_capture=False)


def test_capture_boundary(modules):
    gate, _ = modules
    cfg = NS(model_type="glm_moe_dsa", architectures=["GlmMoeDsaForCausalLMNextN"])
    backend = DSA()
    backend.attn_backends = [object(), object()]
    worker = NS(
        draft_runner=NS(model_config=NS(hf_config=cfg)),
        draft_attn_backend=backend,
        speculative_num_steps=3,
        topk=1,
        hot_token_id=None,
        seed_dsa_topk_from_draft_extend=True,
        server_args=NS(speculative_use_rejection_sampling=False),
    )
    assert gate._supports_chain(worker)
    for obj, name, value in [
        (worker, "topk", 2),
        (worker, "speculative_num_steps", 1),
        (worker, "hot_token_id", [1]),
        (worker, "seed_dsa_topk_from_draft_extend", False),
        (cfg, "architectures", ["other"]),
        (worker.server_args, "speculative_use_rejection_sampling", True),
        (worker, "draft_attn_backend", None),
    ]:
        with patch.object(obj, name, value):
            assert not gate._supports_chain(worker)


@pytest.mark.parametrize(
    "idle,seed,eligible,peer,expected",
    [
        (False, None, True, True, False),
        (True, None, True, True, True),
        (False, 1, True, False, False),
        (True, None, False, True, False),
    ],
)
def test_all_ranks_vote(modules, idle, seed, eligible, peer, expected):
    _, chain = modules
    group = object()
    runner = NS(
        runners=[NS(can_run_graph=lambda fb: eligible)],
        model_runner=NS(tp_group=NS(cpu_group=group)),
    )
    batch = NS(
        spec_info=NS(dsa_topk_indices=seed), forward_mode=NS(is_idle=lambda: idle)
    )

    def vote(flag, **kwargs):
        assert kwargs == dict(group=group, op=torch.distributed.ReduceOp.MIN)
        flag.mul_(int(peer))

    with patch.object(torch.distributed, "all_reduce", side_effect=vote) as collective:
        assert chain.SplitDraftChainRunner.can_run_graph(runner, batch) is expected
        collective.assert_called_once()


@pytest.mark.parametrize("fail", [True, False])
def test_replay_state_is_request_local(modules, fail):
    _, chain = modules
    seed = object()
    batch = NS(
        batch_size=1,
        positions=torch.tensor([10]),
        out_cache_loc=torch.arange(3),
        spec_info=NS(
            dsa_topk_indices=seed,
            topk_p=None,
            topk_index=torch.tensor([[7]]),
            hidden_states=None,
        ),
    )
    saved = []

    def replay(fb):
        assert fb.spec_info.dsa_topk_indices is seed
        fb.spec_info.dsa_topk_indices = None  # upstream consumes seed
        saved.append(fb)
        assert fb.out_cache_loc.item() == len(saved) - 1
        if fail:
            raise RuntimeError("replay failed")
        return NS(logits_output=NS(next_token_logits=None, hidden_states=None))

    def post(logits, positions, tokens, step):
        positions.add_(1)
        tokens[:, step] = positions
        return None, tokens[:, step : step + 1]

    chain.draft_topk1_postprocess.side_effect = post
    runner = NS(
        eagle_worker=NS(
            topk=1, _topk1_parents_prealloc=[0], _topk1_score_indices_prealloc=[0]
        ),
        _steps=3,
        runners=[NS(execute=replay)] * 2,
    )
    if fail:
        with pytest.raises(RuntimeError, match="replay failed"):
            chain.SplitDraftChainRunner.execute(runner, batch)
    else:
        assert chain.SplitDraftChainRunner.execute(runner, batch)[2].tolist() == [
            [7, 11, 12]
        ]
    assert batch.positions.item() == 10 and batch.spec_info.dsa_topk_indices is seed
    assert all(not hasattr(fb, "_chain_meta") for fb in saved)
