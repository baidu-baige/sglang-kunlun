# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun implementation of floating-point MLA query and value projections."""

import kunlun_ops
import torch

from sglang.srt.plugins.hook_registry import plugin_hook
from sglang.srt.utils import get_bool_env_var


def absorb_query(query, weight):
    """Project token-major queries with per-head weights and return head-major output."""
    packed_weight = weight.transpose(1, 2)
    if (
        query.dtype not in (torch.float16, torch.bfloat16)
        or weight.dtype != query.dtype
        or not packed_weight.is_contiguous()
        or query.size(0) == 0
        or torch.is_grad_enabled()
    ):
        return torch.bmm(query.transpose(0, 1), weight)
    out = query.new_empty((*query.shape[:2], weight.size(2)))
    rc = kunlun_ops.mla_bmm(query.contiguous(), packed_weight, out)
    if rc != 0:
        raise RuntimeError(f"MLA Q absorption returned {rc}")
    return out.transpose(0, 1)


if not get_bool_env_var("SGLANG_KUNLUN_MLA_BMM_FP16"):
    @plugin_hook(
        "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla."
        "DeepseekMLAForwardMixin.forward_absorb_prepare",
        anchor="q_nope_out = torch.bmm(q_nope.transpose(0, 1), self.w_kc)",
    )
    def replace_query_bmm(self, q_nope):
        """Replace the upstream BMM statement using its attention instance and query."""
        from sglang_kunlun.hooks.models.mla import absorb_query

        q_nope_out = absorb_query(q_nope, self.w_kc)


def project_value(value, weight, out):
    """Write the per-head value projection into the token-major output view."""
    packed_weight = weight.transpose(1, 2)
    if (
        value.dtype not in (torch.float16, torch.bfloat16)
        or weight.dtype != value.dtype
        or not packed_weight.is_contiguous()
        or value.size(0) == 0
        or torch.is_grad_enabled()
    ):
        torch.bmm(value.transpose(0, 1), weight, out=out.transpose(0, 1))
        return
    rc = kunlun_ops.mla_bmm(value.contiguous(), packed_weight, out)
    if rc != 0:
        raise RuntimeError(f"MLA V projection returned {rc}")


if not (get_bool_env_var("SGLANG_KUNLUN_MLA_V_BMM") or get_bool_env_var("SGLANG_KUNLUN_MLA_BMM_FP16")):
    @plugin_hook(
        "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla."
        "DeepseekMLAForwardMixin.forward_absorb_core",
        anchor="""\
torch.bmm(
    attn_output.transpose(0, 1),
    self.w_vc,
    out=attn_bmm_output.view(
        -1, self.num_local_heads, self.v_head_dim
    ).transpose(0, 1),
)""",
    )
    def replace_value_bmm(self, attn_output, attn_bmm_output):
        """Replace the eager BMM, preserving the output buffer consumed by o_proj."""
        from sglang_kunlun.hooks.models.mla import project_value

        project_value(
            attn_output,
            self.w_vc,
            attn_bmm_output.view(-1, self.num_local_heads, self.v_head_dim),
        )
