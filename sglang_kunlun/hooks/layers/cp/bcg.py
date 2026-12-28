"""Kunlun hook for ``sglang.srt.layers.cp.bcg`` (CP + breakable CUDA graph).

Upstream gates context-parallel prefill capture on ``supports_prefill_cp_bcg``,
which only whitelists ``cp_strategy=zigzag`` with the ``trtllm_mha`` prefill
backend. Kunlun runs DSV4 prefill CP as the *interleave* (round-robin) strategy
# Public Kunlun names for the compressed-KV prefill backend. ``ernie55`` is the
# ERNIE 5.5 subclass of the DSV4 backend: the CP strategy dispatch only needs
# the calling convention (DSV4), so both spellings map to it.
_KUNLUN_PREFILL_ATTENTION_BACKENDS = ("kunlun_compressed", "ernie55")

* ``init_cp_strategy`` selects ``InterleaveCPStrategy`` for ``--cp-strategy
  interleave``, and that strategy implements ``can_apply`` /
  ``shard_hidden_states`` / ``shard_position_ids`` / ``gather_hidden_states``
  for token ``i -> rank i % cp_size``.
* Strategy-based prefill CP is the only implementation in 0.5.22 -- the
  ``SGLANG_ENABLE_CP_V2`` switch was removed -- so ``is_cp_active`` and the
  CP-local BCG input (``PrefillCPBCGInput``) work without further plumbing.
* ``DeepEPMoE.forward`` (Kunlun plugin) carries the BCG eager-break contract
  that keeps the rank-coupled DeepEP NORMAL a2a out of the captured graph.

So the only missing piece is the whitelist entry. Keep the upstream predicate
as the fallback: a configuration upstream already accepts keeps its result, and
every non-Kunlun configuration keeps its upstream verdict.

0.5.23 turned ``srt/layers/cp/bcg.py`` into a package: the strategy dispatch
(``get_cp_bcg_input_type``, ``supports_prefill_cp_bcg``) stayed in
``bcg/__init__.py``, while ``PrefillCPBCGInput``, ``execute_prefill_cp_bcg`` and
``_slice_output_rows`` moved to ``bcg/bcg.py`` (with per-strategy subclasses in
``bcg/interleave_bcg.py`` and ``bcg/zigzag_bcg.py``). The hook targets below
follow that split; ``InterleaveCPBCGInput`` does not override
``select_replay_bucket_for_batch``, so hooking the base class still covers the
interleave strategy this platform runs.
"""

from __future__ import annotations

from typing import Any

import logging
import os

import torch
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

_KUNLUN_PREFILL_CP_STRATEGY = "interleave"
# Set SGLANG_KUNLUN_PREFILL_BCG=0 to disable Kunlun CP breakable graph.
# The default remains enabled for backward compatibility.
_KUNLUN_PREFILL_BCG_ENABLED = os.environ.get(
    "SGLANG_KUNLUN_PREFILL_BCG", "1"
).strip().lower() not in ("0", "false", "no", "off")
_BCG_DEBUG = os.environ.get("SGLANG_KUNLUN_DEBUG_BCG", "0") == "1"
# Two prefill backends reach this platform's CP path. ``kunlun_compressed`` is
# the DSV4 backend the 0.5.22 work was validated on; ``ernie55`` is the ERNIE 5.5
# subclass of the DSV4 backend (the CP strategy dispatch only needs the calling
# convention); ``nsa``/``dsa`` is the upstream DeepseekSparseAttnBackend that
# ``--attention-backend nsa`` resolves to for GLM-5.3, which the launchers
# actually pass. The DSA backend has
# ``use_captured_forward_metadata_for_breakable_cuda_graph`` False, so the
# runner rebuilds attention metadata eagerly per replay instead of refreshing a
# capture-time copy -- the DSV4-only class of BCG bug is structurally absent there.
_KUNLUN_PREFILL_ATTENTION_BACKENDS = ("kunlun_compressed", "ernie55", "nsa", "dsa")

# 0.5.19 的 core 已经原生实现了 0.5.17 时代由本插件承担的 CP-v2 + BCG 几何
# （init_forward_metadata_prefill 自己 pad + reindex、PrefillCPBCGInput.prepare 自己
# 分片、模型侧有自己的 CP-v2 分支），所以 0.5.17 的那组「padded-global 元数据 +
# 手动 reindex」钩子已整体删除；0.5.22 又把 CP-v2 变成唯一实现（SGLANG_ENABLE_CP_V2
# 下线），所以插件侧的 CP-v2 强制也一并删除。这里只保留 Kunlun 特有的部分：
#   * supports_prefill_cp_bcg 放宽到 interleave + kunlun_compressed/ernie55/nsa/dsa：
#     ERNIE 5.5 走自己的 gate（含 CP×DP）；DSV4.1 由模型侧 postprocess_cp_output
#     接管回放尾部（prefill tail graph），
#   * 压缩器 eager 断点 + 紧凑 plan 重建（build/replay 两个钩子），
#   * 回放尾部的 DSV4 元组契约、interleave 回放桶选择，
#   * ragged draft / 投机批次不走 CP 分片。


# NOTE: 0.5.17/0.5.19 的 ``is_dsa_enable_prefill_cp`` REPLACE 钩子在 0.5.22 下线。
# 那个钩子存在的唯一理由是上游的架构白名单只认 ``is_deepseek_dsa``、漏掉
# ``DeepseekV4ForCausalLM``，于是 DSV4 的 DSA CP 行切分会被静默关掉。0.5.22 的
# ``dsa/utils.py:is_dsa_enable_prefill_cp`` 已经显式返回
# ``is_deepseek_dsa(hf_config) or is_deepseek_v4(hf_config)``，而
# ``is_deepseek_v4`` 覆盖 ``DeepseekV4ForCausalLM``/``...NextN``/``...DSpark``，
# 上游已经吸收了这个修复。保留旧钩子还会报错：它读的
# ``get_parallel().enable_dsa_prefill_context_parallel`` 在 0.5.22 的
# ``ParallelContext`` 上已不存在（字段改名为 ``enable_prefill_cp``），
# 每个 TP rank 的 scheduler 都会以 AttributeError 退出。


# NOTE: 0.5.17 的 ``cp_split_and_rebuild_data/position`` REPLACE 钩子在 0.5.19 下线：
# core 的 CP-v2 分片（``PrefillCPBCGInput.prepare`` + 模型侧 CP-v2 分支）已经把行
# 分片与 CP-v2 embedding 对齐，插件再替换一次会与原生几何冲突。


_KUNLUN_CP_DP_ATTENTION_BACKENDS = ("ernie55", "kunlun_compressed")


def _prefill_bcg_requested() -> bool:
    """Whether this process asked for the breakable prefill graph.

    ``--cuda-graph-backend-prefill=breakable`` is the only switch; the env var
    this replaces was a second one that had to be kept in sync by the launcher.
    """
    try:
        from sglang_kunlun.compat import server_arg

        return server_arg("cuda_graph_backend_prefill", None) == "breakable"
    except (AssertionError, AttributeError, ImportError, RuntimeError, ValueError):
        # Args are not resolved yet (this runs during arg parsing too). Anything
        # else is a real fault and must not be turned into "BCG not requested".
        logger.warning(
            "[bcg] could not read cuda_graph_backend_prefill; treating the "
            "prefill graph as not requested",
            exc_info=True,
        )
        return False


def _prefill_bcg_geometry():
    """Shared prelude of the two prefill-BCG gates.

    Returns ``(parallel, prefill_backend)`` or None when this process cannot run
    the Kunlun prefill graph at all; the callers only add their own CP/DP
    condition on top.
    """
    if not _prefill_bcg_requested():
        return None
    try:
        from sglang.srt.runtime_context import attention_backends, get_parallel

        parallel = get_parallel()
        prefill_backend, _ = attention_backends()
    except (AssertionError, AttributeError, RuntimeError, ValueError):
        return None
    if getattr(parallel, "attn_dp_size", 1) <= 1:
        return None
    if getattr(parallel, "pp_size", 1) != 1:
        return None
    if prefill_backend not in _KUNLUN_CP_DP_ATTENTION_BACKENDS:
        return None
    return parallel, prefill_backend


def _dp_megamoe_prefill_bcg_enabled() -> bool:
    """Runtime check for pure DP attention (CP=1, attn_dp>1) + MegaMoE BCG.

    The non-CP breakable runner captures the whole layer body per DP rank. With
    no DP gather in the graph, MegaMoE may replay per-rank SUM_LEN buckets and
    an idle rank may run eagerly; the default MAX_LEN padding would make every
    rank see the global ``num_tokens * attn_dp`` row count and overflow the
    symmetric buffer.
    """
    geometry = _prefill_bcg_geometry()
    if geometry is None:
        return False
    parallel, _ = geometry
    if getattr(parallel, "attn_cp_size", 1) != 1:
        return False
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    return get_moe_a2a_backend().is_megamoe()


def _cp_dp_prefill_bcg_enabled() -> bool:
    """Runtime check for the CP×DP prefill layout (DP attention + CP).

    Mirrors the internal ``cp_dp_prefill_bcg_enabled``: only MegaMoE with the
    EB5/ERNIE MLA+HCA compressed backend qualifies, because the captured body
    must be free of DP gather/scatter.
    """
    geometry = _prefill_bcg_geometry()
    if geometry is None:
        return False
    parallel, _ = geometry
    if not getattr(parallel, "enable_prefill_cp", False):
        return False
    if getattr(parallel, "cp_strategy", None) != _KUNLUN_PREFILL_CP_STRATEGY:
        return False
    if parallel.attn_cp_size * parallel.attn_dp_size != parallel.tp_size:
        return False
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    return get_moe_a2a_backend().is_megamoe()


@plugin_hook(
    "sglang.srt.layers.cp.base.CPAttentionBackendKind.from_string",
    type=HookType.AROUND,
)
def cp_attention_backend_kind_from_string_kunlun(
    original, cls, value
) -> "CPAttentionBackendKind":
    """Teach the CP strategy dispatch Kunlun's compressed-MLA backend name.

    ``CPAttentionBackendKind`` knows DSV4 but not the public ``ernie55``
    spelling this platform serves, so ``supports_prefill_cp_bcg`` rejected the
    combination before ``PrefillCPBCGInput.create`` could see it. ERNIE 5.5
    is DeepSeek-V4 compressed MLA plus deltas and drives the same CP row
    layout, so it takes the DSV4 strategy inputs.

    Args:
        original: upstream ``from_string`` classmethod.
        cls: the ``CPAttentionBackendKind`` enum.
        value: backend name from the server args.

    Returns:
        The enum member upstream would return, or ``cls.DSV4`` for ERNIE's
        compressed-MLA backend spelling.
    """
    try:
        return original(cls, value)
    except ValueError:
        if value in _KUNLUN_PREFILL_ATTENTION_BACKENDS:
            # ERNIE 5.5 is DeepSeek-V4 compressed MLA plus deltas: it takes the
            # DSV4 CP adapter (captured per-rank row geometry and padded
            # out_cache_loc). The hybrid DSA layers additionally need
            # forward_batch.positions kept global -- see the prepare hook below.
            return cls.DSV4
        raise


@plugin_hook(
    "sglang.srt.model_executor.forward_batch_info.prefill_graph_tolerates_sum_len",
    type=HookType.AROUND,
)
def prefill_graph_tolerates_sum_len_kunlun(original) -> bool:
    """Allow MegaMoE to replay per-rank SUM_LEN buckets for CP×DP BCG.

    The upstream helper already rejects a graph that recorded a DP gather.
    A CP×DP layout without one may let each rank replay its own bucket and an
    idle rank run eagerly; MegaMoE's rank-barrier breaks keep that safe.

    Args:
        original: upstream ``prefill_graph_tolerates_sum_len``.

    Returns:
        True when this layout may replay per-rank SUM_LEN buckets.
    """
    from sglang.srt.runtime_context import get_flags

    if get_flags().dp.prefill_graph_has_dp_gather:
        return False
    # Audit switch: force the upstream MAX_LEN path, where every DP rank pads to
    # one captured bucket (the geometry upstream requires for rank-coupled
    # collectives), instead of our per-rank SUM_LEN buckets.
    if _cp_dp_prefill_bcg_enabled() or _dp_megamoe_prefill_bcg_enabled():
        return True
    return original()


def _rebuild_compact_compress_plans_kunlun(self, forward_batch, metadata):
    """Rebuild the c4/c128 plans the way the eager path builds them.

    The compress kernels process one row of ``plan_c`` per row of work, so the
    plan's row count *is* the kernel's cost.  The vendor planner returns the
    compact plan (one row per compression group: ``num_q_tokens / ratio``) only
    when it is handed **CPU** ``seq_lens``/``extend_lens`` *and*
    ``use_cuda_graph=False``; with device tensors -- which the capture-shaped
    metadata path passes, because it withholds the CPU lists -- it pads the plan
    to ``num_q_tokens`` rows instead.  Measured on an 8192-token prefill step:
    c128 ``infer_compress_fast_c128_compress`` 19.36ms per call with the padded
    plan vs 0.26ms with the compact one, 20 calls per step.

    The padded shape only exists to keep the plan's shape stable for capture.
    With the compressor running as an eager break (``forward_core_compressor``
    above) nothing captured reads these tensors, so the eager build is both safe
    and much cheaper; ``refresh_for_breakable_cuda_graph_replay_kunlun`` keeps
    the per-replay objects instead of copying them into the capture-time ones.
    """

    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsv4.compressor_v2 import (
        create_paged_compressor_data,
    )

    seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
    extend_lens_cpu = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if seq_lens_cpu is None or extend_lens_cpu is None:
        return

    def _as_list(value):
        return list(value.tolist()) if hasattr(value, "tolist") else list(value)

    for ratio in (4, 128):
        attr_name = f"c{ratio}_compress_metadata"
        if getattr(metadata, attr_name, None) is None:
            # ``need_compress=False`` builds dummy (None) plans; leave those.
            continue
        if ratio == 128 and envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get():
            # The online planner already returns its own compact plan.
            continue
        setattr(
            metadata,
            attr_name,
            create_paged_compressor_data(
                compress_ratio=ratio,
                is_prefill=True,
                token_to_kv_pool=self.token_to_kv_pool,
                req_to_token=self.req_to_token,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                seq_lens_cpu=_as_list(seq_lens_cpu),
                extend_lens=forward_batch.extend_seq_lens,
                extend_lens_cpu=_as_list(extend_lens_cpu),
                use_prefill_cuda_graph=False,
            ),
        )


@plugin_hook(
    "sglang.srt.layers.attention.deepseek_v4_backend.DeepseekV4AttnBackend._build_forward_metadata",
    type=HookType.AROUND,
)
def rebuild_compact_compress_plans_kunlun(
    original, self, forward_batch, *args, **kwargs
):
    """0.5.19：CP-v2 几何交给 core，这里只把压缩 plan 重建成紧凑形状。

    core 的 ``init_forward_metadata_prefill`` 在 CP-v2 下按
    ``sum(per_rank_actual_token)`` pad 行数并自己 ``apply_cp_reindex``，所以
    0.5.17 那套「padded-global 元数据 + 手动 reindex」不再需要（见模块头注释）。
    但 core 依然把压缩 plan 交给定形（``num_q_tokens`` 行）的 vendor planner——
    压缩算子的开销 ∝ plan 行数（c128 下 128 倍），而压缩器在 BCG 下是 eager 断点，
    没有任何被捕获的东西读 plan，所以这里在 core 建完之后把两份 plan 按 eager 的
    方式（CPU 的 seq/extend 长度 + ``use_cuda_graph=False``）重建一遍。
    ``_rebuild_compact_compress_plans_kunlun`` 里的条件（``_compressor_runs_eager``）
    保证只在 BCG 作用域内生效；BCG=off 的 eager 路径本来就拿 CPU 长度，天然紧凑。
    """
    metadata = original(self, forward_batch, *args, **kwargs)
    if _compressor_runs_eager() and metadata is not None:
        _rebuild_compact_compress_plans_kunlun(self, forward_batch, metadata)
    return metadata


def _compressor_runs_eager() -> bool:
    """Whether the c4/c128 compressor goes through the eager break below.

    The break wrapper only fires inside the breakable CUDA graph's
    capture/replay scope, which is exactly when the runner sets
    ``is_in_breakable_cuda_graph()``.  ``cp/bcg.py`` and the plan builder in
    ``kernels/kernel_ops.py`` have to agree on this condition, so they share it.

    Only the CP body needs the break: the non-CP DP body captures the
    compressor (padded plan) and the XPU GEMM cannot be replayed from the
    graph-pool segment outside capture.
    """
    if not is_in_breakable_cuda_graph():
        return False
    try:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
    except (AssertionError, AttributeError, RuntimeError, ValueError):
        return False
    if (
        getattr(parallel, "attn_cp_size", 1) > 1
        and bool(getattr(parallel, "enable_prefill_cp", False))
    ):
        return True
    # DP body: the captured compressor keeps the graph-shaped (padded) plan,
    # which the vendor kernel bills per plan row. Breaking it out lets
    # ``_rebuild_compact_compress_plans_kunlun`` hand it the compact plan, which
    # is worth far more than the extra breaks (64K/c8: 24.3K -> 24.9K tok/s).
    return getattr(parallel, "attn_dp_size", 1) > 1


def _forward_core_compressor_impl(original_fn, self, x, layer_id, compressor):
    from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch

    # The compact plan and the compressor must use the same replay batch.
    return original_fn(self, x, get_forward_batch(), layer_id, compressor)


# The eager-break form of the compressor call (see the hook below).
_eager_forward_core_compressor = eager_on_graph(True)(_forward_core_compressor_impl)


@plugin_hook(
    "sglang.srt.layers.attention.dsv4.compressor_v2.CompressorBackendMixin.forward_core_compressor",
    type=HookType.AROUND,
)
def forward_core_compressor_kunlun(
    original_fn, self, x, forward_batch, layer_id, compressor
):
    """Run the c4/c128 compressor between graph segments instead of inside one.

    DSV4 resolves ``forward_core_compressor`` to ``compressor_v2.forward_unified``
    (the v2 mixin aliases it), so the hook has to target that class -- the v1
    ``dsv4.compressor.CompressorBackendMixin`` is not on this backend's MRO.

    The compress-v2 pipeline is what made the early BCG profile look like a
    regression: on an 8192-token prefill step
    ``infer_compress_fast_c128_compress`` costs 19.36ms per call x 20 calls
    (0.26ms eager) plus ~50ms of ``infer_dsv4_compress_norm_rope_store_128``,
    which is more than the graph saves (launch gaps, the CP all-gather).

    That cost is *not* what capture freezes, though: with this break in place the
    compressor's kernels are launched eagerly at replay (host-correlated
    ``cudaLaunchKernel``) and still took 19.36ms, because the plan handed to the
    kernel is the graph-shaped one (``num_q_tokens`` rows instead of the compact
    ``num_q_tokens/compress_ratio``).  The break is what makes restoring the
    compact plan possible (``kernel_ops.dsv4_compressor_prefill_plan_kunlun``
    reads ``_compressor_runs_eager``): with the compressor eager, nothing
    captured reads the plan any more.

    Ordering still holds: the break completes before the next segment, so the
    compressed cache is written before anything reads it.  The wrapper is
    transparent when no capture is active, so the eager and tc_piecewise paths
    keep calling the original method.
    """
    if not _compressor_runs_eager():
        return original_fn(self, x, forward_batch, layer_id, compressor)
    return _eager_forward_core_compressor(original_fn, self, x, layer_id, compressor)


@plugin_hook(
    "sglang.srt.layers.attention.deepseek_v4_backend.DSV4Metadata"
    ".refresh_for_breakable_cuda_graph_replay_",
    type=HookType.AROUND,
)
def refresh_for_breakable_cuda_graph_replay_kunlun(
    original, self, static_metadata, *args, **kwargs
):
    """Adopt the live compressor plans instead of copying them into the captured ones.

    The original copies the freshly built per-replay plans into the plan objects
    from capture time (``maybe_copy_inplace``), which needs both shapes to match.
    That is what forces the planner into graph mode; with the compressor running
    as an eager break the planner instead returns the compact plan, whose row
    count follows the live token count and therefore differs between a partial
    bucket and its capture.

    Assigning the fresh objects first makes that copy a self-copy, i.e. a no-op
    with no shape constraint.  Upstream already takes this route for the online
    c128 plan ("may carry Python-side planner state, so assign the freshly built
    per-replay object"); it is equally safe for the paged plan here because
    nothing captured reads it -- the c4/c128 plans are consumed only by
    ``forward_core_compressor``, which is an eager break, and by the indexer /
    attention metadata that carry their own tensors.
    """

    if _compressor_runs_eager():
        if static_metadata.c4_compress_metadata is not None:
            self.c4_compress_metadata = static_metadata.c4_compress_metadata
        if static_metadata.c128_compress_metadata is not None:
            self.c128_compress_metadata = static_metadata.c128_compress_metadata
    return original(self, static_metadata, *args, **kwargs)


# NOTE: 0.5.17 的 ``cp_round_robin_input_ids`` REPLACE 钩子在 0.5.19 下线：core 的
# CP 行分片已按 ``max_rank_len`` pad，MoE gating 的形状断言由原生路径满足。


@plugin_hook(
    "sglang.srt.model_executor.runner.prefill_cuda_graph_runner"
    ".PrefillCudaGraphRunner.can_replay_locally",
    type=HookType.AROUND,
)
def can_replay_locally_single_request_kunlun(original, self, *args, **kwargs):
    """Veto BCG prefill replay for merged multi-request batches.

    A merged batch (e.g. one request's tail chunk plus another's first chunk)
    rebuilds its replay metadata as a single request -- bs/extend drop to one
    aggregate 8192-token extend while the rows still hold both requests'
    positions -- so the C4 indexer addresses the wrong rows and the sparse
    attention reads another request's pages.  Set DSV4_BCG_ALLOW_MULTI_REQ=1 to
    restore the old behavior.
    """
    import os as _os

    if _os.environ.get("DSV4_BCG_ALLOW_MULTI_REQ") != "1":
        batch_size = kwargs.get("batch_size")
        if batch_size is None and args:
            batch_size = args[0]
        if batch_size is not None and int(batch_size) > 1:
            return False
    return original(self, *args, **kwargs)


@plugin_hook(
    "sglang.srt.layers.cp.utils.is_cp_active",
    type=HookType.AROUND,
)
def is_cp_active_kunlun(original, forward_batch) -> bool:
    """Allow aligned Eagle prefill extends through the runner's CP boundary.

    Ragged drafts and verify/decode draft extends retain their own row layouts.
    Eagle's ordinary prefill extend carries full target hidden states, which
    cp_shard_model_inputs shards together with embeddings and positions.

    While ``_tail_local_store_cp`` is set (see hooks/models/deepseek_v4.py), the
    CP decoder tail graph body runs ``_forward_prepare``'s local KV store: report
    CP inactive for that call so upstream's ``use_cp`` branch yields to the
    ``in_replay_tail_graph()`` eager local store.
    """
    from sglang_kunlun.hooks.models.deepseek_v4 import _tail_local_store_cp

    if _tail_local_store_cp.get():
        return False
    if getattr(forward_batch, "_kunlun_ragged_draft_extend", False):
        return False
    forward_mode = getattr(forward_batch, "forward_mode", None)
    if forward_mode is not None and (
        forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()
    ):
        return False
    spec_info = getattr(forward_batch, "spec_info", None)
    if spec_info is not None:
        from sglang.srt.speculative.eagle_info import EagleDraftExtendInput

        if (
            not isinstance(spec_info, EagleDraftExtendInput)
            or forward_mode is None
            or not forward_mode.is_context_parallel_extend()
        ):
            return False
    return original(forward_batch)


def _is_ernie55_model(runner) -> bool:
    try:
        arches = runner.model_runner.model_config.hf_config.architectures or ()
    except AttributeError:
        return False
    return "Ernie5_5_MoeForCausalLM" in arches


@plugin_hook(
    "sglang.srt.layers.cp.bcg.dsv4_bcg.DSV4CPBCGInput.prepare",
    type=HookType.AROUND,
)
def dsv4_prepare_global_positions_kunlun(
    original, self, runner, forward_batch, *args, **kwargs
) -> Any:
    """Resize the local DP buffer for ERNIE's padded CP×DP replay.

    ``prepare_cp_forward`` sizes the local DP buffer from the live per-rank
    token count, but a captured CP×DP replay runs the padded per-rank geometry,
    so the dense MLP's CP all-gather would write past it.

    Args:
        original: upstream ``dsv4_prepare_global_positions``.
        self: the CP strategy adapter.
        runner: the graph runner owning the replay.
        forward_batch: the replay batch.

    Returns:
        Whatever upstream returns.
    """
    if not _is_ernie55_model(runner):
        return original(self, runner, forward_batch, *args, **kwargs)
    ret = original(self, runner, forward_batch, *args, **kwargs)
    # CP×DP: the dense MLP's CP all-gather writes into the local DP buffer, so
    # it must cover the padded rows this replay actually runs (the captured
    # per-rank geometry), not the live count prepare_cp_forward sized it for.
    # Same two guards as upstream's prepare_cp_forward: under CP-TP group
    # sharing the model owns the row layout, and without a global token count
    # there is nothing to size against.
    try:
        from sglang.srt.layers.dp_attention import set_local_dp_buffer_len
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        if (
            parallel.attn_dp_size > 1
            and not parallel.enable_cp_tp_group_sharing
            and getattr(forward_batch, "global_num_tokens_cpu", None) is not None
        ):
            metadata = getattr(forward_batch, "attn_cp_metadata", None)
            per_rank = getattr(metadata, "per_rank_actual_token", None)
            if per_rank:
                set_local_dp_buffer_len(sum(int(n) for n in per_rank))
    except (AssertionError, AttributeError, RuntimeError, ValueError):
        # Sizing the buffer wrong means the padded replay rows write past it, so
        # this must not fail silently.
        logger.warning(
            "[bcg] could not resize the local DP buffer for the padded replay",
            exc_info=True,
        )
    return ret


def _bcg_resolved_backend(server_args):
    """Return the resolved server attrs and prefill attention backend."""
    resolved = server_args._resolved() if hasattr(server_args, "_resolved") else None
    if resolved is None:
        from sglang.srt.arg_groups.overrides import (
            attention_backends_of,
            resolved_view,
        )

        resolved = resolved_view(server_args)
        prefill_attention_backend, _ = attention_backends_of(resolved)
    else:
        prefill_attention_backend, _ = server_args._resolved_attention_backends()
    return resolved, prefill_attention_backend


def _bcg_debug_support(upstream_result, server_args, resolved, prefill_attention_backend, accepted):
    """Log every condition that decides whether Kunlun CP-BCG is accepted."""
    cp_enabled = bool(getattr(resolved, "enable_prefill_cp", False))
    cp_strategy = getattr(resolved, "cp_strategy", None)
    tp_size = getattr(resolved, "tp_size", getattr(server_args, "tp_size", None))
    attn_cp_size = getattr(resolved, "attn_cp_size", None)
    backend_ok = prefill_attention_backend in _KUNLUN_PREFILL_ATTENTION_BACKENDS
    checks = {
        "enable_prefill_cp": cp_enabled,
        "cp_strategy_is_interleave": cp_strategy == _KUNLUN_PREFILL_CP_STRATEGY,
        "attn_cp_size_equals_tp_size": attn_cp_size == tp_size,
        "attention_backend_supported": backend_ok,
    }
    logger.info(
        "[bcg-debug] supports_prefill_cp_bcg: bcg_env_enabled=%s upstream=%s accepted=%s "
        "enable_prefill_cp=%s cp_strategy=%s expected_cp_strategy=%s "
        "attn_cp_size=%s tp_size=%s prefill_attention_backend=%s checks=%s",
        _KUNLUN_PREFILL_BCG_ENABLED, upstream_result, accepted, cp_enabled,
        cp_strategy, _KUNLUN_PREFILL_CP_STRATEGY, attn_cp_size, tp_size,
        prefill_attention_backend, checks,
    )
    if _KUNLUN_PREFILL_BCG_ENABLED and not accepted:
        failed = [name for name, ok in checks.items() if not ok]
        logger.warning("[bcg-debug] Kunlun CP-BCG rejected; failed checks=%s", failed)


@plugin_hook(
    "sglang.srt.layers.cp.bcg.bcg.execute_prefill_cp_bcg",
    type=HookType.REPLACE,
)
def execute_prefill_cp_bcg_kunlun(
    runner,
    forward_batch,
    static_forward_batch,
    static_num_tokens,
    raw_num_tokens,
    **kwargs,
):
    """Replay a CP-local body, then run the global gather/logits tail eagerly.

    Upstream assumes a 2-tuple ``(hidden, before_norm)`` body. ERNIE 5.5's
    body returns ``(normed hidden, pre-mHC-head hidden, aux hidden list)``
    (``Ernie5_5Model.forward``), so each stream has to be gathered and sliced
    to the live global rows before the LM head. Keep upstream's
    ``CPBoundedTailLogits``/``CPLogitsInputs`` contract and the
    ``raw_num_tokens`` slice after the gather.
    """
    from sglang.srt.layers.cp.bcg.bcg import _slice_output_rows
    from sglang.srt.layers.cp.utils import cp_gather_after_forward
    from sglang.srt.model_executor.model_interfaces import (
        CPBoundedTailLogits,
        CPLogitsInputs,
    )
    from sglang.srt.model_executor.runner.shape_key import ShapeKey

    cp_input = runner.prefill_cp_bcg_input
    assert cp_input is not None
    model = runner.model_runner.model
    if _BCG_DEBUG:
        postprocess_cp_output = getattr(model, "postprocess_cp_output", None)
        logger.info(
            "[bcg-debug] execute_prefill_cp_bcg: model=%s static_num_tokens=%s "
            "raw_num_tokens=%s cp_input=%s postprocess_cp_output=%s last_rank=%s",
            type(model).__name__, static_num_tokens, raw_num_tokens,
            type(cp_input).__name__, callable(postprocess_cp_output),
            getattr(getattr(model, "pp_group", None), "is_last_rank", None),
        )
        if not callable(postprocess_cp_output):
            logger.warning(
                "[bcg-debug] model has no postprocess_cp_output; fallback tuple/gather path will run"
            )

    stream = torch.cuda.current_stream()

    def gather_rows(x):
        if x is None:
            return None
        return _slice_output_rows(
            cp_gather_after_forward(x, static_forward_batch, stream),
            raw_num_tokens,
        )

    with runner._prefill_forward_context(
        static_forward_batch,
        num_tokens=static_num_tokens,
        raw_num_tokens=raw_num_tokens,
    ):
        local_output = runner.backend.replay(
            ShapeKey(size=static_num_tokens),
            static_forward_batch,
            **kwargs,
        )
        if not model.pp_group.is_last_rank:
            return _slice_output_rows(local_output, cp_input.eager_local_tokens)

        local_output = _slice_output_rows(local_output, cp_input.live_local_tokens)
        capture_aux = getattr(model, "capture_aux_hidden_states", False)
        # Let the model's own CP postprocessor gather the output layout and
        # handle DSpark aux hidden states, bounded-replay tail rows and
        # logits metadata the same way the eager CP runner does.
        postprocess_cp_output = getattr(model, "postprocess_cp_output", None)
        if postprocess_cp_output is not None:
            return postprocess_cp_output(local_output, static_forward_batch)

        aux_hidden_states = None
        hidden_states_before_norm = None
        if isinstance(local_output, tuple):
            if len(local_output) >= 3:
                hidden_states, pre_hc_head, aux = local_output[:3]
                if capture_aux and aux:
                    aux_hidden_states = [gather_rows(t) for t in aux]
                if aux_hidden_states is None:
                    hidden_states_before_norm = gather_rows(pre_hc_head)
            else:
                hidden_states, second = local_output
                if capture_aux and second is not None:
                    if isinstance(second, (list, tuple)):
                        aux_hidden_states = [gather_rows(t) for t in second]
                    else:
                        aux_hidden_states = gather_rows(second)
                elif second is not None:
                    hidden_states_before_norm = gather_rows(second)
        else:
            hidden_states = local_output

        hidden_states = gather_rows(hidden_states)

        logits_inputs = CPLogitsInputs(forward_batch.input_ids, forward_batch)
        if isinstance(model, CPBoundedTailLogits):
            logits_inputs = model.prepare_cp_logits_inputs(
                forward_batch.input_ids, forward_batch
            )
        output = model.logits_processor(
            logits_inputs.input_ids,
            hidden_states,
            model.lm_head,
            logits_inputs.logits_metadata,
            aux_hidden_states,
            hidden_states_before_norm=hidden_states_before_norm,
        )
        if logits_inputs.hidden_states_token_indices is not None:
            output.hidden_states_token_indices = (
                logits_inputs.hidden_states_token_indices
            )
        return output


@plugin_hook(
    "sglang.srt.layers.cp.bcg.bcg.PrefillCPBCGInput.select_replay_bucket_for_batch",
    type=HookType.AROUND,
)
def select_replay_bucket_for_batch_kunlun(
    original, self, *, num_tokens, extend_seq_lens, capture_num_tokens, max_padding_factor
):
    """把 CP 回放桶选择扩展到 interleave（round-robin）策略。

    0.5.19 core 的 ``required_local_tokens`` 只认 ``ZigzagCPStrategy``，对
    interleave 返回 ``None`` ⇒ ``can_run_graph`` 恒 False，所有 prefill 都退
    eager。这里在原逻辑返回 None 时，用策略自己的 ``build_metadata`` 算出
    interleave 的 per-rank 行数上界（对齐后）再走同一个桶选择。
    """
    result = original(
        self,
        num_tokens=num_tokens,
        extend_seq_lens=extend_seq_lens,
        capture_num_tokens=capture_num_tokens,
        max_padding_factor=max_padding_factor,
    )
    if result is not None or extend_seq_lens is None:
        return result

    from sglang.srt.layers.cp.base import get_cp_strategy
    from sglang.srt.layers.cp.padding import get_cp_padding_align_size

    strategy = get_cp_strategy()
    if strategy is None:
        return None
    extend_lens = [int(x) for x in extend_seq_lens]
    metadata = strategy.build_metadata(
        num_tokens=sum(extend_lens), seqs_len=None, extend_seqs_len=extend_lens
    )
    align_size = get_cp_padding_align_size()
    required = (
        max(metadata.per_rank_actual_token) + align_size - 1
    ) // align_size * align_size
    return self.select_replay_bucket(
        num_tokens=num_tokens,
        required_local_tokens=required,
        capture_num_tokens=capture_num_tokens,
        max_padding_factor=max_padding_factor,
    )


@plugin_hook(
    "sglang.srt.layers.cp.bcg.supports_prefill_cp_bcg",
    type=HookType.AFTER,
)
def supports_prefill_cp_bcg_kunlun(result, server_args, *args, **kwargs):
    """Accept CP-BCG for Kunlun interleave CP on either Kunlun prefill backend."""
    if not _KUNLUN_PREFILL_BCG_ENABLED:
        if _BCG_DEBUG:
            logger.warning("[bcg-debug] SGLANG_KUNLUN_PREFILL_BCG disabled; vetoing BCG (upstream=%s)", result)
        logger.info("Kunlun prefill BCG disabled by SGLANG_KUNLUN_PREFILL_BCG")
        return False
    if result:
        if _BCG_DEBUG:
            try:
                resolved, prefill_attention_backend = _bcg_resolved_backend(server_args)
                _bcg_debug_support(result, server_args, resolved, prefill_attention_backend, True)
            except Exception:
                logger.exception("[bcg-debug] failed to inspect accepted upstream BCG config")
        return result

    # 0.5.19: resolved fields live in the resolution stash, projected by
    # resolved_view; the attention backends come from the same helper the
    # core's own supports_prefill_cp_bcg uses.
    resolved, prefill_attention_backend = _bcg_resolved_backend(server_args)
    from sglang.srt.arg_groups.overrides import model_config_of

    architectures = (
        getattr(model_config_of(server_args).hf_config, "architectures", None) or []
    )
    tp_size = getattr(resolved, "tp_size", server_args.tp_size)
    attn_dp_size = int(getattr(resolved, "attn_dp_size", 1) or 1)
    # 0.5.19 keeps the resolved CP decisions in the stash, so the raw
    # ServerAttrs fields can still read False after `--enable-dsa-prefill-...`
    # was resolved into enable_prefill_cp=True; read everything from the view.
    cp_enabled = (
        bool(getattr(resolved, "enable_prefill_cp", False))
        and getattr(resolved, "cp_strategy", None) == _KUNLUN_PREFILL_CP_STRATEGY
        and prefill_attention_backend in _KUNLUN_PREFILL_ATTENTION_BACKENDS
    )
    if "Ernie5_5_MoeForCausalLM" in architectures:
        # The DSV4-strategy adapter embeds on every rank and relies on the
        # model's CP body contract, which the ERNIE 5.5 tree provides.
        gate = (
            cp_enabled
            and getattr(resolved, "cuda_graph_backend_prefill", None) == "breakable"
            and getattr(resolved, "pp_size", 1) == 1
            and not bool(getattr(resolved, "enable_decoder_swa_bounded_replay", False))
        )
        pure_cp = gate and resolved.attn_cp_size == tp_size
        # CP×DP: DP attention plus a CP group inside each DP group
        # (attn_cp_size * attn_dp_size == tp_size). Only MegaMoE qualifies: the
        # captured body must have no DP gather/scatter.
        cp_dp = (
            gate
            and attn_dp_size > 1
            and resolved.attn_cp_size * attn_dp_size == tp_size
            and getattr(resolved, "moe_a2a_backend", None) == "megamoe"
        )
        supported = pure_cp or cp_dp
        if supported:
            logger.warning(
                "Enabling breakable prefill CUDA graph for Kunlun %s: "
                "cp_strategy=%s, attn_cp_size=%s, attn_dp_size=%s, "
                "prefill_attention_backend=%s; capture runs the CP-local body and "
                "gathers before logits.",
                "CP×DP" if cp_dp else "CP",
                getattr(resolved, "cp_strategy", None),
                resolved.attn_cp_size,
                attn_dp_size,
                prefill_attention_backend,
            )
        return supported
    # DeepSeek-V4.1 and the DSA-family models run plain CP (attn_cp_size == tp_size).
    cp_dp = False
    supported = cp_enabled and resolved.attn_cp_size == tp_size
    if _BCG_DEBUG:
        _bcg_debug_support(result, server_args, resolved, prefill_attention_backend, supported)
    if supported:
        logger.warning(
            "Enabling breakable prefill CUDA graph for Kunlun %s: "
            "cp_strategy=%s, attn_cp_size=%s, attn_dp_size=%s, "
            "prefill_attention_backend=%s; capture runs the CP-local body and "
            "gathers before logits.",
            "CP×DP" if cp_dp else "CP",
            getattr(resolved, "cp_strategy", None),
            resolved.attn_cp_size,
            attn_dp_size,
            prefill_attention_backend,
        )
    return supported


@plugin_hook(
    "sglang.srt.layers.cp.bcg.bcg.PrefillCPBCGInput.create",
    type=HookType.AROUND,
)
def prefill_cp_bcg_input_create_kunlun(original, cls, runner, *args, **kwargs):
    """Map Kunlun's prefill attention backend names to the 1.0 CP-BCG input.

    ``supports_prefill_cp_bcg_kunlun`` accepts ``kunlun_compressed`` / ``nsa``
    for interleave CP, but v1.0.0's ``PrefillCPBCGInput.create`` converts the
    resolved backend name through ``CPAttentionBackendKind.from_string``, whose
    enum only knows the upstream names.  Map ``kunlun_compressed`` to DSV4 and
    the DSA-family names to DSA so the DSV4 adapter is picked for DSV4.1 and
    the interleave adapter for GLM-family backends.
    """
    from sglang.srt.layers.cp.bcg.bcg import PrefillCPBCGInput

    if cls is PrefillCPBCGInput:
        from sglang.srt.arg_groups.overrides import (
            attention_backends_of,
            resolved_view,
        )

        backend, _ = attention_backends_of(
            resolved_view(runner.model_runner.server_args)
        )
        if _BCG_DEBUG:
            logger.info(
                "[bcg-debug] PrefillCPBCGInput.create: backend=%s recognized=%s "
                "bcg_env_enabled=%s",
                backend, backend in _KUNLUN_PREFILL_ATTENTION_BACKENDS,
                _KUNLUN_PREFILL_BCG_ENABLED,
            )
        if backend in _KUNLUN_PREFILL_ATTENTION_BACKENDS:
            from sglang.srt.layers.cp.base import (
                CPAttentionBackendKind,
                get_cp_strategy_kind,
            )
            from sglang.srt.layers.cp.bcg import get_cp_bcg_input_type

            mapped = (
                CPAttentionBackendKind.DSV4
                if backend == "kunlun_compressed"
                else CPAttentionBackendKind.DSA
            )
            if _BCG_DEBUG:
                logger.info(
                    "[bcg-debug] PrefillCPBCGInput mapping: backend=%s mapped=%s strategy=%s",
                    backend, mapped, get_cp_strategy_kind(),
                )
            return get_cp_bcg_input_type(
                get_cp_strategy_kind(), mapped
            ).create(runner)
        elif _BCG_DEBUG:
            logger.warning(
                "[bcg-debug] PrefillCPBCGInput.create called with unrecognized "
                "Kunlun BCG backend=%s",
                backend,
            )
    return original(cls, runner, *args, **kwargs)


@plugin_hook(
    "sglang.srt.layers.cp.interleave.InterleaveCPStrategy.moe_num_token_non_padded",
    type=HookType.REPLACE,
)
def moe_num_token_non_padded_kunlun(self, forward_batch):
    """Mask physical CP padding before the dispatch/combine all-to-alls.

    ``lengths`` is a host list, so a plain ``torch.tensor(v, device=...)`` is a
    *pageable* host->device copy: it blocks the host and drains the stream.  The
    value is already known on the CPU side, so fill a device tensor instead --
    same 0-dim tensor, same stream order, no H2C.
    """
    metadata = forward_batch.attn_cp_metadata
    if metadata.moe_local_token_count is None:
        lengths = metadata.per_rank_logical_token or metadata.per_rank_actual_token
        metadata.moe_local_token_count = torch.full(
            (),
            int(lengths[self.cp_rank]),
            dtype=torch.int32,
            device=forward_batch.input_ids.device,
        )
    return metadata.moe_local_token_count
