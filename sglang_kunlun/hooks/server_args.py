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


@plugin_hook(
    "sglang.srt.arg_groups.moe_hook.handle_a2a_moe",
    type=HookType.AROUND,
)
def handle_a2a_moe_deepep_normal_kunlun(original, server_args, *args, **kwargs):
    """Keep an explicitly requested breakable prefill graph under DeepEP NORMAL."""
    from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        Phase,
        with_phase,
    )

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


@plugin_hook(
    "sglang.srt.arg_groups.overrides._dsa_kv_cache_dtype_default",
    type=HookType.AROUND,
)
@plugin_hook(
    "sglang.srt.arg_groups.model_hook._dsa_kv_cache_dtype_default",
    type=HookType.AROUND,
)
def tolerate_kunlun_int8_kv_cache(original, view, *args, **kwargs):
    """Allow Kunlun int8/fp16 KV cache through the DSA dtype gate."""
    if getattr(view, "kv_cache_dtype", None) in ("int8", "fp16"):
        return {}
    return original(view, *args, **kwargs)


@plugin_hook(
    "sglang.srt.arg_groups.overrides._tp_lm_head_all_to_all_default",
    type=HookType.AROUND,
)
@plugin_hook(
    "sglang.srt.arg_groups.parallel_hook._tp_lm_head_all_to_all_default",
    type=HookType.AROUND,
)
def decline_tp_lm_head_all_to_all_kunlun(original, view, *args, **kwargs):
    """Decline inferred tp_lm_head_all_to_all when PyNCCL is unavailable on Kunlun."""
    result = original(view, *args, **kwargs)
    if result.get("enable_tp_lm_head_all_to_all"):
        logger.info(
            "Kunlun: declining inferred --enable-tp-lm-head-all-to-all "
            "(no PyNCCL communicator); keeping vocab-parallel LM head."
        )
        return {"enable_tp_lm_head_all_to_all": False}
    return result


@plugin_hook(
    "sglang.srt.arg_groups.overrides._a2a_ep_size",
    type=HookType.AROUND,
)
def a2a_ep_size_kunlun(original, view, *args, **kwargs):
    """Make the forced ep_size=tp_size adjustment explicit for A2A backends."""
    result = original(view, *args, **kwargs)
    if isinstance(result, dict) and "ep_size" in result:
        requested_ep = getattr(view, "ep_size", None)
        tp_size = getattr(view, "tp_size", None)
        effective = result.get("ep_size")
        if (
            requested_ep is not None
            and tp_size is not None
            and requested_ep != tp_size
            and effective == tp_size
        ):
            requested_backend = os.environ.get(
                "SGLANG_KUNLUN_MEGA_MOE_BACKEND", ""
            ).strip().lower()
            backend = requested_backend or str(
                getattr(view, "moe_a2a_backend", "") or ""
            )
            logger.warning(
                "[kunlun] MoE A2A backend=%s forces expert parallel size to TP size: "
                "requested ep_size=%s, tp_size=%s -> effective ep_size=%s. "
                "The --ep value is ignored in this mode; experts are sharded over "
                "tp_size ranks.",
                backend,
                requested_ep,
                tp_size,
                effective,
            )
    return result


@plugin_hook(
    "sglang.srt.arg_groups.hisparse_hook.validate_hisparse_dsa_backend",
    type=HookType.AROUND,
)
def validate_hisparse_dsa_backend_kunlun(original, server_args, attr, label, *a, **kw):
    """Keep the Kunlun DSA backends legal under HiSparse.

    ``_hisparse_allowed_backends`` is keyed by the KV dtype, so with int8 now
    permitted above there is no entry for it and the stock check would reject
    whatever backend the Kunlun path resolved (``nsa`` prefill / ``fa3`` decode).
    The backend choice on this platform comes from the plugin's own attention
    registry, so leave it alone and let the pool/backend wiring fail loudly if
    it genuinely cannot serve.
    """
    if getattr(server_args, "kv_cache_dtype", None) == "int8":
        return None
    return original(server_args, attr, label, *a, **kw)


_KUNLUN_ALLOWED_OOT_SUBSYSTEMS = frozenset(
    {
        "the HiSparse DSA KV pool",
        "the DeepSeek-V4 KV pool",
        "the MiniMax sparse-index KV pool",
    }
)


@plugin_hook(
    "sglang.srt.platforms.interface.reject_out_of_tree_path",
    type=HookType.AROUND,
)
def reject_out_of_tree_path_kunlun(original, platform, *, subsystem: str, **kwargs):
    """Allow KV pool subsystems that sglang-kunlun implements on Kunlun XPU."""
    if subsystem in _KUNLUN_ALLOWED_OOT_SUBSYSTEMS:
        return None
    return original(platform, subsystem=subsystem, **kwargs)
