"""Let ERNIE 5.5 Flash take redundant experts and a fixed expert placement.

``model_overrides/ernie55._validate_features`` rejects ``--enable-eplb``,
``--ep-num-redundant-experts`` and any non-trivial ``--init-expert-location``
together, because the upstream router does not remap logical experts to
physical ones. On Kunlun the TopK hook's ``_post_process_topk_ids`` does that
remap, so this hook keeps only the two limits that still hold and hides the
three fields from the rest of upstream's check.
"""

from __future__ import annotations

from sglang.srt.plugins.hook_registry import HookType, plugin_hook


class _DispatchRelaxedView:
    """Read-only view that reports no EPLB, replicas or placement to the check.

    Every other attribute resolves against the wrapped config.
    """

    __slots__ = ("_inner", "moe_a2a_backend")
    enable_eplb = False
    ep_num_redundant_experts = 0
    init_expert_location = "trivial"

    def __init__(self, inner):
        """Wrap ``inner``; it is only read, never modified."""
        self._inner = inner
        # 1.0 rejects ``--moe-a2a-backend megamoe`` here because the upstream
        # MegaMoE kernel hardcodes SwiGLU while these experts use SiTU. The
        # Kunlun hydray ``int8_int4_mega_moe`` path serves SiTU (see
        # ``hooks/layers/moe``), so hide the choice from this check only.
        self.moe_a2a_backend = (
            "none" if inner.moe_a2a_backend == "megamoe" else inner.moe_a2a_backend
        )

    def __getattr__(self, name):
        """Resolve everything else on the wrapped config."""
        return getattr(self._inner, name)


@plugin_hook(
    "sglang.srt.arg_groups.model_overrides.ernie55._validate_features",
    type=HookType.AROUND,
)
def ernie55_validate_features_kunlun(original_fn, cfg):
    """Replace upstream's expert-location rejection with the Kunlun limits.

    Weight migration is still not wired for this router, so ``--enable-eplb``
    stays unsupported; a fixed placement with redundant experts works. LP's
    per-token probabilistic replica choice is not wired either, so a
    non-trivial ``--init-expert-location`` needs ``--ep-dispatch-algorithm``
    static, dynamic or fake.
    """
    if cfg.enable_eplb:
        raise ValueError(
            "ERNIE 5.5 Flash does not support --enable-eplb "
            f"(got enable_eplb={cfg.enable_eplb})"
        )
    if cfg.init_expert_location != "trivial" and cfg.ep_dispatch_algorithm not in (
        "static",
        "dynamic",
        "fake",
    ):
        raise ValueError(
            "ERNIE 5.5 Flash supports a non-trivial --init-expert-location only "
            f"with --ep-dispatch-algorithm static, dynamic or fake "
            f"(got {cfg.ep_dispatch_algorithm!r})"
        )
    return original_fn(_DispatchRelaxedView(cfg))
