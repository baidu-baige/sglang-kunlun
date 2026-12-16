"""Exact greedy fast path for the Markov sampler on Kunlun."""

import torch

from sglang.srt.distributed.device_communicators.vocab_gather import LocalVocabGather

_LOCAL_CALL = LocalVocabGather.__call__
_LOCAL_STACKED = LocalVocabGather.gather_stacked


def _local_kept_logits_supported(kwargs):
    """Only the concrete identity gather over the complete valid vocabulary."""
    if (
        kwargs.get("has_sampled_rows") is not False
        or kwargs.get("step_dtype") != torch.float32
        or kwargs.get("vocab_start", 0) != 0
    ):
        return False
    local = kwargs.get("gather_logits")
    gather = kwargs.get("gather")
    if (
        type(local) is not LocalVocabGather
        or LocalVocabGather.__call__ is not _LOCAL_CALL
        or LocalVocabGather.gather_stacked is not _LOCAL_STACKED
        or getattr(gather, "__self__", None) is not local
        or getattr(gather, "__func__", None) is not _LOCAL_STACKED
    ):
        return False
    base, bias, out = (
        kwargs.get("base_logits"), kwargs.get("bias"), kwargs.get("logits_out")
    )
    if not all(isinstance(x, torch.Tensor) for x in (base, bias, out)):
        return False
    return (
        base.is_cuda
        and base.device == bias.device == out.device
        and base.ndim == bias.ndim == out.ndim == 2
        and base.shape[0] > 0
        and base.shape[0] == bias.shape[0] == out.shape[0]
        and 0 < bias.shape[1] == out.shape[1] <= base.shape[1]
        and out.shape[1] < 2147483647
        and base.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and bias.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and out.dtype == torch.float32
        and base.stride(1) == bias.stride(1) == out.stride(1) == 1
        and not any(x.requires_grad for x in (base, bias, out))
    )


def _local_kept_logits(cls, kwargs):
    """Preserve the FP32 recursive oracle, including its second add of +0."""
    base, bias, out = kwargs["base_logits"], kwargs["bias"], kwargs["logits_out"]
    cls._check(
        base, bias, kwargs["temperatures"], kwargs["offset"], kwargs["step_dtype"],
        kwargs.get("vocab_start", 0), kwargs["gather"], kwargs["gather_logits"], out,
    )
    value = base[:, : bias.shape[1]].to(torch.float32, copy=True)
    value.add_(bias.float())
    value.add_(torch.zeros_like(value))
    out.copy_(value)
    return value.argmax(dim=1)


def _zero_bias(width: int, device: torch.device) -> torch.Tensor:
    """Return a cached [1, width] bf16 zero row for expansion to [rows, width]."""
    cache = getattr(_zero_bias, "_cache", None)
    if cache is None:
        cache = {}
        _zero_bias._cache = cache
    key = (str(device), int(width))
    buf = cache.get(key)
    if buf is None:
        buf = torch.zeros((1, width), dtype=torch.bfloat16, device=device)
        cache[key] = buf
    return buf


def markov_greedy_step(cls, **kwargs):
    """Run greedy Markov sample step via blockwise XSpeedGate partial/finish."""
    if _local_kept_logits_supported(kwargs):
        return _local_kept_logits(cls, kwargs)
    base = kwargs["base_logits"]
    bias = kwargs["bias"]
    step_dtype = kwargs["step_dtype"]
    direct_fp32 = (
        step_dtype == torch.float32
        and base.dtype == torch.float16
        and bias.dtype == torch.bfloat16
    )
    xsg = torch.ops.xspeedgate_ops
    if (
        kwargs.get("has_sampled_rows") is not False
        or kwargs.get("logits_out") is not None
        or not base.is_cuda
        or base.shape[0] == 0
        or (step_dtype != torch.float16 and not direct_fp32)
        or not hasattr(xsg, "sharded_greedy_partial")
        or not hasattr(xsg, "sharded_greedy_finish")
    ):
        return cls.torch(**kwargs)

    vocab_start = kwargs.get("vocab_start", 0)
    gather = kwargs.get("gather")
    cls._check(
        base, bias, kwargs["temperatures"], kwargs["offset"], step_dtype,
        vocab_start, gather, kwargs.get("gather_logits"), None,
    )
    rows, width = bias.shape
    parts = (width + 4095) // 4096
    if parts == 0 or parts > 256:
        return cls.torch(**kwargs)
    blocks = torch.empty(
        (rows, parts, 2), device=base.device, dtype=torch.float32
    )
    if direct_fp32:
        value, vendor_bias = base[:, :width], bias
    else:
        value = (base[:, :width].float() + bias.float()).to(step_dtype)
        vendor_bias = _zero_bias(width, base.device).expand(rows, width)
    xsg.sharded_greedy_partial(
        vendor_bias, value, blocks, width, vocab_start, parts, 4096,
    )
    blocks[..., 0].clamp_min_(-torch.finfo(torch.float32).max)

    if gather is None:
        out = torch.empty(rows, device=base.device, dtype=torch.int64)
        xsg.sharded_greedy_finish(blocks, out, rows, parts, 1)
        # No sentinel fixup: the 2147483647 output only arises when every valid
        # lane is -inf (the vendor partial marks such a row's winner invalid),
        # which a linear head's finite logits do not hit; 0.5.22's identity-
        # gather branch also returned ``out`` untouched. Draft tokens are
        # proposals guarded by target verify.
        return out

    gathered = gather(blocks.view(rows, parts * 2))
    if not gathered.is_contiguous():
        gathered = gathered.contiguous()
    out = torch.empty(rows, device=base.device, dtype=torch.int64)
    xsg.sharded_greedy_finish(gathered, out, rows, parts, gathered.shape[0] // rows)
    return out
