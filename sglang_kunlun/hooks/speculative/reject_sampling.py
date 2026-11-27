"""Temperature softmax override for Kunlun DSpark speculative sampling."""

from __future__ import annotations

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

_SOFTMAX_OP_NAME = "softmax_temp"
_SOFTMAX_TEMP_BLOCK_V = 4096


def _resolve_softmax_temp_op():
    """Return XSpeedGate softmax_temp op if available, else None."""
    return getattr(torch.ops.xspeedgate_ops, _SOFTMAX_OP_NAME, None)


@plugin_hook(
    "sglang.kernels.ops.speculative.dspark.dspark_accept.SoftmaxTemp.execute",
    type=HookType.REPLACE,
)
def softmax_temp_execute_kunlun(cls, *args, **kwargs) -> torch.Tensor:
    """Route temperature softmax to XSpeedGate XPU op or pure-Torch fallback."""
    op = _resolve_softmax_temp_op()
    if op is None:
        return cls.torch(*args, **kwargs)
    logits = kwargs["logits"]
    temperatures = kwargs["temperatures"]
    rows_per_request = kwargs["rows_per_request"]
    num_rows, vocab = logits.shape[0], logits.shape[-1]
    bs = num_rows // rows_per_request
    assert (
        bs * rows_per_request == num_rows
    ), f"num_rows {num_rows} not divisible by rows_per_request {rows_per_request}"
    out = torch.empty((num_rows, vocab), dtype=torch.float32, device=logits.device)
    op(
        logits,
        temperatures.reshape(bs).to(torch.float32).contiguous(),
        out,
        vocab,
        rows_per_request,
        logits.stride(0),
        _SOFTMAX_TEMP_BLOCK_V,
    )
    return out
