"""Hooks for ``sglang.srt.server_args``.

Kunlun captures prefill with the segmented (breakable) CUDA-graph backend; the
torch.compile-based ``tc_piecewise`` path does not exist here. A request for it --
``--cuda-graph-backend-prefill=tc_piecewise`` or the deprecated
``--enforce-piecewise-cuda-graph`` -- would otherwise fail during capture and
lose the prefill graph entirely, so it is served by ``breakable`` with the
configured capture sizes (same shapes, same skipped auto-disable cascade).

Why a hook and not ``KunlunSRTPlatform``: ``ServerArgs._handle_cuda_graph_config``
resolves the CUDA-graph config *before* ``apply_server_args_defaults`` runs, while
plugin hooks are applied ahead of ServerArgs construction (``launch_server`` loads
plugins first). This also covers every input path -- convenience flag, legacy
alias, and the ``--cuda-graph-config`` JSON.

The second hook keeps an explicitly requested ``breakable`` prefill graph alive
under ``--deepep-mode normal``: upstream's ``_handle_a2a_moe`` disables both
phases there for full-graph capture, which does not apply to the Kunlun BCG path
(the DeepEP NORMAL a2a runs as an eager node). See the hook for the details.
"""

from __future__ import annotations

import logging
import os

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)


@plugin_hook(
    "sglang.srt.arg_groups.cuda_graph_hook.handle_cuda_graph_config",
    type=HookType.AROUND,
)
def handle_cuda_graph_config_kunlun(original, server_args, *args, **kwargs):
    """Serve an unsupported prefill backend request with one Kunlun can capture.

    0.5.19 moved this out of ``ServerArgs`` into the arg-resolution pipeline
    (``arg_groups/cuda_graph_hook.py``), and resolution results are no longer
    plain field writes: the pipeline records decisions in the declaration stash
    (``server_args._resolved_overrides``) and every reader projects them through
    ``resolving_view``. So the hook reads the resolved config the same way the
    pipeline's own steps do and writes its decision back through
    ``declare_resolution`` -- mutating ``server_args.cuda_graph_config`` would
    land on a field nothing reads (it is ``None`` after resolution).
    """
    result = original(server_args, *args, **kwargs)

    from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        Phase,
        with_phase,
    )

    config = resolving_view(server_args).cuda_graph_config
    if config is not None and config.prefill.backend == Backend.TC_PIECEWISE:
        logger.warning(
            "Prefill CUDA graph backend 'tc_piecewise' is not available on Kunlun "
            "(no torch.compile capture path); using 'breakable' with the configured "
            "capture sizes instead."
        )
        declare_resolution(
            server_args,
            "kunlun_handle_cuda_graph_config",
            cuda_graph_config=with_phase(
                config, Phase.PREFILL, backend=Backend.BREAKABLE
            ),
        )
    return result


# NOTE: 0.5.22 removed ``SGLANG_ENABLE_CP_V2`` (strategy-based prefill context
# parallelism is the only generic implementation now), so the 0.5.19-era
# ``_enable_cp_v2_for_dsv4_interleave`` forcing is gone with it. The DSA CP row
# split is kept authoritative by ``hooks/layers/cp/bcg.py``
# (``is_dsa_enable_prefill_cp``), which reads the explicit
# ``--enable-dsa-prefill-context-parallel`` flag instead of an env switch.


_MEGAMOE_MARK = "_kunlun_megamoe_requested"


def _translate_megamoe_backend(server_args) -> None:
    """把用户请求的 `--moe-a2a-backend megamoe` 翻译成内部的 `deepep`。

    对外我们希望 MegaMoE 是一个独立的 a2a 后端（和 sglang 的命名一致、也不和
    `deepep` 混在一起）；对内 Kunlun 的 MegaMoE 是挂在 `DeepEPMoE.forward_impl`
    上实现的，而上游的 `megamoe` 后端指的是 NV 那条 FlashInfer 路线
    （`srt/layers/moe/mega_moe.py`，走 StandardDispatcher + sm100 校验），
    Kunlun 走不了。

    所以这里在 arg 解析阶段做一次翻译：
      * 把原始请求记在 `SGLANG_KUNLUN_MEGA_MOE_BACKEND` 里，
        `hooks/layers/moe/mega_moe.py: mega_moe_enabled()` 据此开启 MegaMoE；
      * 把解析结果改写成 `deepep`，让后面所有上游逻辑（层类选择、ep_size=tp_size、
        deepep_mode、EPLB 等）走已经验证过的那条路。

    `--moe-a2a-backend deepep` 不再附带 MegaMoE：那是纯 DeepEP。
    """
    import os

    from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view

    if getattr(server_args, _MEGAMOE_MARK, None) is not None:
        return  # 已经翻译过了（解析管线里有多个调用点），不要把 env 覆盖回 deepep

    requested = str(resolving_view(server_args).moe_a2a_backend or "none")
    setattr(server_args, _MEGAMOE_MARK, requested == "megamoe")
    if requested != "megamoe":
        # 故意不写 env：`mega_moe_enabled()` 读不到就是关。同一个进程里还会有别的
        # ServerArgs 过一遍解析管线（`RuntimeContext.override_server_args` 造的
        # `ServerArgs(model_path="dummy")` 就是一例，它的 moe_a2a_backend 是默认
        # 'none'），写进去会把真服务那次记下的 'megamoe' 擦掉，MoE 中途变回 DeepEP。
        return
    os.environ["SGLANG_KUNLUN_MEGA_MOE_BACKEND"] = requested

    declare_resolution(
        server_args, "kunlun_megamoe_backend", moe_a2a_backend="deepep"
    )
    logger.info(
        "moe_a2a_backend='megamoe' resolves to 'deepep' internally: Kunlun's MegaMoE "
        "hangs off DeepEPMoE.forward, so the layer class, ep_size=tp_size and "
        "deepep_mode are reused. The MoE all-to-all is done inside the MegaMoE op; "
        "DeepEP dispatch/combine is never called."
    )


@plugin_hook(
    "sglang.srt.arg_groups.mega_moe_hook.handle_mega_moe",
    type=HookType.AROUND,
)
def handle_mega_moe_kunlun(original, server_args, *args, **kwargs):
    """在上游的 megamoe 平台校验之前把后端翻译掉。

    `arg_groups/mega_moe_hook.check_mega_moe_compat` 会对 `moe_a2a_backend=megamoe`
    要求 CUDA SM90/SM100 或 ROCm（上游那个 megamoe 是 NV 的 DeepGEMM + CUDA
    symmetric memory 实现），昆仑上必然抛
    `--moe-a2a-backend megamoe needs a CUDA SM90 GPU ...`。
    这个 hook 在管线最早的位置（pipeline.py:49）先把 megamoe 翻译成 deepep，
    于是上游校验直接 return，后面全部按已验证的 DeepEPMoE 路径解析。
    """
    _translate_megamoe_backend(server_args)
    return original(server_args, *args, **kwargs)


@plugin_hook(
    "sglang.srt.arg_groups.speculative_hook._handle_dspark",
    type=HookType.AROUND,
)
def handle_dspark_kunlun_megamoe(original, server_args):
    """让 DP-attention 校验看到原始的 megamoe，而不是内部的 deepep。

    上面的翻译把 `megamoe` 改写成 `deepep`，而 `_handle_dspark` 在
    `attn_dp_size > 1` 时的白名单只有 `none/megamoe/mori`，于是 megamoe+DP
    在启动期被拒。这里只在校验期间把解析视图临时显示回 `megamoe`，校验结束
    （含抛异常）立刻恢复 `deepep`：DP 的真实取值不动，`--enable-dp-lm-head`、
    CP、static verify 等其余检查照旧生效。
    """
    if os.environ.get("SGLANG_KUNLUN_MEGA_MOE_BACKEND") != "megamoe":
        return original(server_args)

    from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view

    if resolving_view(server_args).moe_a2a_backend != "deepep":
        return original(server_args)

    declare_resolution(
        server_args, "kunlun_megamoe_dp_attention", moe_a2a_backend="megamoe"
    )
    try:
        return original(server_args)
    finally:
        declare_resolution(
            server_args,
            "kunlun_megamoe_dp_attention_restore",
            moe_a2a_backend="deepep",
        )


@plugin_hook(
    "sglang.srt.arg_groups.moe_hook.handle_a2a_moe",
    type=HookType.AROUND,
)
def handle_a2a_moe_deepep_normal_kunlun(original, server_args, *args, **kwargs):
    """Keep an explicitly requested breakable prefill graph under DeepEP NORMAL.

    0.5.19 keeps the same rule (``deepep_mode=normal`` disables both phases) and
    the same ``server_args._cuda_graph_config_locked`` marker, but the handler is
    the free function ``arg_groups.moe_hook.handle_a2a_moe`` and the decision
    travels through the declaration stash (see the hook above).
    """
    from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        Phase,
        with_phase,
    )

    _translate_megamoe_backend(server_args)

    config_before = resolving_view(server_args).cuda_graph_config
    locked = getattr(server_args, "_cuda_graph_config_locked", set())
    requested_breakable = (
        config_before is not None
        and (Phase.PREFILL, "backend") in locked
        and config_before.prefill.backend == Backend.BREAKABLE
    )

    result = original(server_args, *args, **kwargs)

    config_after = resolving_view(server_args).cuda_graph_config
    if (
        requested_breakable
        and config_after is not None
        and config_after.prefill.backend != Backend.BREAKABLE
    ):
        declare_resolution(
            server_args,
            "kunlun_handle_a2a_moe",
            cuda_graph_config=with_phase(
                config_after, Phase.PREFILL, backend=Backend.BREAKABLE
            ),
        )
        logger.warning(
            "Keeping the explicitly requested breakable prefill CUDA graph with "
            "deepep_mode=`normal`; the DeepEP NORMAL a2a runs as an eager graph "
            "break."
        )
    return result
