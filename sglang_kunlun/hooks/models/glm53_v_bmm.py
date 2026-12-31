# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Replace the absorbed-MLA v-bmm with ``xspeedgate_ops.mla_v_correction_bmm``.

The decode path in ``forward_absorb_core`` (the ``else`` of
``is_in_tc_piecewise_cuda_graph``) is:

    attn_bmm_output = empty([T, H * N])
    torch.bmm(attn_output.transpose(0, 1), self.w_vc,
              out=attn_bmm_output.view(T, H, N).transpose(0, 1))

``cocopod`` / ``xspeedgate_ops.mla_v_correction_bmm(x, w, y)`` computes the same
``Y[t,h,n] = sum_k X[t,h,k] * W[h,k,n]`` with token-major contiguous ``x`` and
``y``, so the transpose of the activation and the non-contiguous ``out=``
write both disappear. ``y.flatten(1, 2)`` is the ``[T, H*N]`` buffer ``o_proj``
already consumes.

Registered only when ``SGLANG_KUNLUN_MLA_V_BMM=1``. The wheel must expose
``torch.ops.xspeedgate_ops.mla_v_correction_bmm`` (xspeedgate_ops 1.8.0+e837796
does); a missing op leaves the torch.bmm statement in place.
"""

from __future__ import annotations

import logging

from sglang.srt.plugins.hook_registry import HookRegistry, HookType
from sglang.srt.utils import get_bool_env_var

logger = logging.getLogger(__name__)

_ENABLED = get_bool_env_var("SGLANG_KUNLUN_MLA_V_BMM")

_ANCHOR = """\
attn_bmm_output = torch.empty(
    (attn_output.shape[0], self.num_local_heads * self.v_head_dim),
    dtype=attn_output.dtype,
    device=attn_output.device,
)
torch.bmm(
    attn_output.transpose(0, 1),
    self.w_vc,
    out=attn_bmm_output.view(
        -1, self.num_local_heads, self.v_head_dim
    ).transpose(0, 1),
)"""

_CODE = """\
_glm_v_bmm_y = torch.empty(
    (attn_output.shape[0], self.num_local_heads, self.v_head_dim),
    dtype=attn_output.dtype,
    device=attn_output.device,
)
torch.ops.xspeedgate_ops.mla_v_correction_bmm(
    attn_output, self.w_vc, _glm_v_bmm_y
)
attn_bmm_output = _glm_v_bmm_y.flatten(1, 2)"""


def install() -> bool:
    """Register the v-bmm statement hook when the env is set."""
    if not _ENABLED:
        return False
    try:
        import torch

        op = torch.ops.xspeedgate_ops.mla_v_correction_bmm
    except Exception as exc:  # noqa: BLE001 - missing op keeps torch.bmm
        logger.warning(
            "sglang-kunlun: SGLANG_KUNLUN_MLA_V_BMM=1 but "
            "xspeedgate_ops.mla_v_correction_bmm is unavailable (%s); "
            "forward_absorb_core keeps torch.bmm",
            exc,
        )
        return False
    del op
    HookRegistry.register(
        "sglang.srt.models.deepseek_common.attention_forward_methods."
        "forward_mla.DeepseekMLAForwardMixin.forward_absorb_core",
        None,
        HookType.REPLACE,
        anchor=_ANCHOR,
        code=_CODE,
        occurrence=0,
    )
    logger.info(
        "sglang-kunlun: mla_v_correction_bmm ON "
        "(SGLANG_KUNLUN_MLA_V_BMM=1): forward_absorb_core v-bmm replaced"
    )
    return True


if _ENABLED:
    install()
