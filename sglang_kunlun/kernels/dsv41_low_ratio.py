"""Torch replacements for the CUDA/Triton kernels on the DeepSeek-V4.1 low-ratio path.

The runtime reports ``torch.version.cuda = "12.9"`` and ``tensor.is_cuda = True``
on Kunlun/XPU (the platform aliases the device type to `cuda`), so upstream's
CUDA guards take the kernel branch and call ops that do not exist on P800. Every
symbol registered here has an identical name and signature to its upstream
kernel so `kernel_ops.install()` can patch it in place; the bodies are the
mathematically equivalent torch expressions.

Registered symbols:
  * sglang.kernels.ops.attention.dsv4.rmsnorm_fp32.rmsnorm_fp32
  * sglang.kernels.ops.attention.dsv4.pair_pool_decode.pair_pool_decode
  * sglang.kernels.ops.attention.dsv4.rope_fake_quant_fp4.rope_tail_fake_quant_fp4
  * sglang.kernels.ops.embeddings.engram_gate.fused_engram_gate
    (XSpeedGate `fused_engram_gate`, torch fallback for the inputs it rejects)
  * sglang.kernels.ops.embeddings.engram_gather.engram_gather
  * sglang.kernels.ops.embeddings.engram_hash.engram_hash_ids
  * sglang.kernels.ops.embeddings.engram_hash.engram_hash_ids_and_commit
  * sglang.kernels.ops.embeddings.engram_hash.engram_hash_extend_and_commit
  * sglang.kernels.ops.embeddings.engram_hash.engram_commit_history
    (XSpeedGate `engram_commit_history`, torch fallback for the inputs it rejects)
"""

from __future__ import annotations

import ctypes
import threading
from contextlib import contextmanager
from typing import Optional, Tuple

import numpy as np
import torch

from sglang_kunlun.kernels import dsv4_mixed_kv
from sglang_kunlun.kernels.batch_mm_state import batch_has_mm
from sglang_kunlun.kernels.kernel_ops import (
    note_op_path,
    register_jit_op,
)


@contextmanager
def indexer_prefill_bf16_native():
    """Keep the prefill indexer q/weights chain bf16-native.

    The operator chain only ships bf16 specializations (RoPE+FP4 and the xblas
    bf16 GEMM), so under an fp16 server the prefill path otherwise upcasts to
    bf16, casts back to fp16 and immediately upcasts again before the logits
    op. While this context is active the RoPE op returns its bf16 output and
    the bf16-compute linear wrapper skips its fp16 downcast. Decode never enters
    this context and keeps the fp16 dtype contract of the fused decode op.
    """
    prev = getattr(_PREFILL_BF16_NATIVE, "enabled", False)
    _PREFILL_BF16_NATIVE.enabled = True
    try:
        yield
    finally:
        _PREFILL_BF16_NATIVE.enabled = prev


_PREFILL_BF16_NATIVE = threading.local()


def _indexer_prefill_bf16_native_enabled() -> bool:
    return bool(getattr(_PREFILL_BF16_NATIVE, "enabled", False))


@register_jit_op("sglang.kernels.ops.layernorm.rmsnorm_fp32", "rmsnorm_fp32")
def rmsnorm_fp32_kunlun(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """``weight * (x.float() * rsqrt(mean(x.float()**2) + eps))`` in x's dtype.

    Route to the fused XPU RMSNorm operator (bf16 statistics and weight multiply
    in fp32, output in x's dtype), which is bitwise identical to the torch
    fallback for bf16 rows on P800. Non-XPU/non-2D calls keep the torch form.
    """
    if (
        x.is_cuda
        and x.dim() == 2
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and weight.dtype in (x.dtype, torch.float32)
    ):
        from sglang_kunlun.kernels.sgl_kernel_kunlun.layernorm import (
            rmsnorm as _kunlun_rmsnorm,
        )

        return _kunlun_rmsnorm(x, weight, eps)
    dtype = x.dtype
    xf = x.float()
    inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return ((xf * inv_rms) * weight.float()).to(dtype)


# NOTE: the ratio-2 ``pair_pool_decode`` replacement was dropped: upstream has no
# ``sglang.kernels.ops.attention.dsv4.pair_pool_decode`` module in 0.5.19 or 0.5.22,
# so the registration only ever logged "kernel_ops: ... not found".


def _fp32_pow2(exp: torch.Tensor) -> torch.Tensor:
    """2**exp for an int32 exponent tensor, via the IEEE exponent field."""
    return ((exp + 127) << 23).view(torch.float32)


def _e4m3fn_to_fp32(bits: np.ndarray) -> np.ndarray:
    """Decode float8_e4m3fn bytes to fp32, for platforms without the fp8 cast.

    Layout: 1 sign, 4 exponent (bias 7), 3 mantissa. Exponent 0 is subnormal
    (mantissa * 2**-9); 0b01111111 / 0b11111111 is NaN.
    """
    b = bits.astype(np.int32)
    sign = np.where(b & 0x80, -1.0, 1.0)
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    normal = (1.0 + mant / 8.0) * np.exp2(exp - 7.0)
    subnormal = (mant / 8.0) * 2.0**-6
    val = np.where(exp == 0, subnormal, normal) * sign
    return np.where((exp == 0xF) & (mant == 0x7), np.nan, val)


def _round_to_e4m3_rne(v: torch.Tensor) -> torch.Tensor:
    """Round positive fp32 to the E4M3 grid with ties-to-even, as fp32.

    Equivalent to ``v.to(torch.float8_e4m3fn).float()`` for the positive range
    used by the compressed-KV scale. XPU implements neither the fp8 dtype cast
    nor a bit-exact substitute, so the rounding is done on the exponent field:
    an E4M3 normal has three explicit mantissa bits (ulp = 2**(e - 3)), and
    values below 2**-6 use the subnormal step 2**-9. `torch.round` is
    round-half-to-even, matching the cast.
    """
    v = v.clamp(min=2.0**-9, max=448.0)
    exp = ((v.view(torch.int32) >> 23) & 0xFF) - 127
    step = _fp32_pow2(torch.clamp(exp - 3, min=-9))
    return torch.round(v / step) * step


def _fake_quant_compressed_kv_torch(x: torch.Tensor) -> torch.Tensor:
    """FP4 round-trip with one E4M3 scale per 16 compressed-KV elements."""
    from sglang.kernels.ops.quantization.fp4_fake_quant import FP4_MAX, round_fp4

    blocks = x.float().unflatten(-1, (-1, 16))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = _round_to_e4m3_rne((amax * (1.0 / FP4_MAX)).clamp(min=2.0**-9, max=448.0))
    scaled = (blocks / scale).clamp(-FP4_MAX, FP4_MAX)
    deq = round_fp4(scaled) * scale
    return deq.flatten(-2).to(x.dtype)


@register_jit_op(
    "sglang.kernels.ops.quantization.fp4_fake_quant", "fake_quant_compressed_kv"
)
def fake_quant_compressed_kv_kunlun(x: torch.Tensor) -> torch.Tensor:
    """XPU-safe replacement for the E4M3-scaled FP4 round-trip."""
    return _fake_quant_compressed_kv_torch(x)


def _rope_fq4_fused(
    x: torch.Tensor,
    freqs: torch.Tensor,
    rope_dim: int,
    compressed_kv: bool,
    inverse: bool = False,
    block_size: int = 32,
) -> Optional[torch.Tensor]:
    """Run tail RoPE + FP4 round-trip on XSpeedGate for bf16/fp16 inputs."""
    if not (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.shape[-1] in (128, 512)
        and rope_dim == 64
        and (compressed_kv or block_size == 32)
        and hasattr(torch.ops.xspeedgate_ops, "rope_tail_fake_quant_fp4_kernel")
    ):
        return None
    from sglang.kernels.ops.quantization.fp4_fake_quant import FP4_AMAX_FLOOR

    packed = x.to(torch.bfloat16).contiguous()
    out = torch.empty_like(packed)
    bf16_native = _indexer_prefill_bf16_native_enabled()
    if packed.numel() == 0:
        return out if bf16_native else out.to(x.dtype)
    x_rows = packed.reshape(-1, packed.shape[-1])
    out_rows = out.reshape_as(x_rows)
    f = torch.view_as_real(freqs).contiguous()
    torch.ops.xspeedgate_ops.rope_tail_fake_quant_fp4_kernel(
        x_rows,
        f,
        out_rows,
        x_rows.stride(0),
        out_rows.stride(0),
        f.stride(0),
        x_rows.shape[0] // packed.shape[0],
        packed.shape[-1],
        rope_dim,
        16 if compressed_kv else block_size,
        FP4_AMAX_FLOOR,
        inverse,
        compressed_kv,
        x_rows.shape[0],
    )
    return out if bf16_native else out.to(x.dtype)


@register_jit_op(
    "sglang.srt.layers.attention.dsv4.dsv41_sparse",
    "_rope_fq4",
)
def _rope_fq4_kunlun(
    x: torch.Tensor,
    freqs: torch.Tensor,
    rope_dim: int,
    *,
    compressed_kv: bool = False,
    positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """RoPE + fake FP4 quantization supporting both bf16 and fp16 on Kunlun."""
    return rope_tail_fake_quant_fp4_kunlun(
        x, freqs, rope_dim, compressed_kv=compressed_kv, positions=positions
    )


@register_jit_op(
    "sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant",
    "rope_tail_fake_quant_fp4",
)
def rope_tail_fake_quant_fp4_kunlun(
    x: torch.Tensor,
    freqs: torch.Tensor,
    rope_dim: int,
    inverse: bool = False,
    block_size: int = 32,
    *,
    compressed_kv: bool = False,
    positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Rotate the last rope_dim features, then FP4 round-trip."""
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import rope_tail
    from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_fp4

    if positions is not None:
        assert positions.dim() == 1 and positions.shape[0] == x.shape[0], (
            positions.shape,
            x.shape,
        )
        freqs = freqs[positions]
    fused = _rope_fq4_fused(
        x, freqs, rope_dim, compressed_kv, inverse=inverse, block_size=block_size
    )
    if fused is not None:
        return fused
    rotated = rope_tail(x, freqs, rope_dim, inverse)
    if compressed_kv:
        return _fake_quant_compressed_kv_torch(rotated)
    return fake_quant_fp4(rotated, block_size)


# Keep the 0.5.22 RoPE wrapper above: it owns the new positions contract.
_ENGRAM_GATE_V2_COMBOS = frozenset(
    {
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float16),
        (torch.float32, torch.bfloat16),
        (torch.float32, torch.float32),
    }
)


def _engram_gate_v2_usable(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
) -> bool:
    """Whether `xspeedgate_ops::fused_engram_gate` accepts these inputs.

    Mirrors `check_fused_engram_gate_inputs`
    (`XSpeedGate/wrapper/src/fusion/fused_engram_gate.cpp:113`): io dtype
    (`x`/`kv`) and weight dtype each in bf16/fp16/fp32, `x.dtype == kv.dtype`,
    q/k weights sharing one dtype, the `(io, weight)` pair in
    `_ENGRAM_GATE_V2_COMBOS`, everything contiguous and on the same device,
    `eps > 0`. Anything else keeps the torch path instead of tripping a
    TORCH_CHECK deep inside a forward.

    The `hasattr` comes first because the op is newer than the deployed wheel:
    without this check a run would die with `AttributeError: '_OpNamespace' ...
    has no attribute 'fused_engram_gate'` instead of falling back. Same guard
    style as `_dsv4_native_rope_supported`.
    """
    if not hasattr(torch.ops.xspeedgate_ops, "fused_engram_gate"):
        return False
    if x.dtype is not kv.dtype:
        return False
    if q_weight.dtype is not k_weight.dtype:
        return False
    if (x.dtype, q_weight.dtype) not in _ENGRAM_GATE_V2_COMBOS:
        return False
    if not all(t.is_contiguous() for t in (x, kv, q_weight, k_weight)):
        return False
    if any(t.device != x.device for t in (kv, q_weight, k_weight)):
        return False
    return eps > 0.0


@register_jit_op(
    "sglang.kernels.ops.embeddings.engram_gate", "fused_engram_gate"
)
def fused_engram_gate_kunlun(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    input_ids: Optional[torch.Tensor] = None,
    image_token_id: Optional[int] = None,
) -> torch.Tensor:
    """FP32 RMS(x) * RMS(key), weighted dot, sigmoid gate, value residual.

    x [T, HC, D], kv [T, (HC+1)*D] laid out head-major with the value segment last.

    Runs on the XSpeedGate `fused_engram_gate` op when the inputs fit its
    contract — that is the production path, the shape dispatch (feature-parallel
    / row / token) lives inside the op. The torch expression below stays as the
    fallback for the cases the op rejects (mixed fp16/fp32 io, non-contiguous
    inputs), since `engram_gate`'s own CUDA guard does not cover every caller.

    0.5.23 added ``input_ids`` / ``image_token_id``: rows whose id equals
    ``image_token_id`` keep ``x`` unchanged -- no gate, no value residual. The
    XSpeedGate op has no such input (it takes six arguments), so the passthrough
    is applied to its output in torch afterwards; it is one device-side
    ``torch.where`` on a ``[T,1,1]`` mask, no host sync, and it leaves the op on
    the production path instead of falling back to torch for every multimodal
    batch.

    That ``where`` is skipped when the batch provably cannot carry image tokens
    (see ``_keep_image_rows``), which is every decode / target-verify forward.
    """
    if _engram_gate_v2_usable(x, kv, q_weight, k_weight, eps):
        note_op_path("fused_engram_gate", "xspeedgate:fused_engram_gate")
        out = torch.ops.xspeedgate_ops.fused_engram_gate(
            x, kv, q_weight, k_weight, eps, clamp_value
        )
        return _keep_image_rows(out, x, input_ids, image_token_id)
    note_op_path("fused_engram_gate", "torch")
    out = _fused_engram_gate_torch(
        x, kv, q_weight, k_weight, eps, clamp_value, input_ids, image_token_id
    )
    return out


def _keep_image_rows(
    out: torch.Tensor,
    x: torch.Tensor,
    input_ids: Optional[torch.Tensor],
    image_token_id: Optional[int],
) -> torch.Tensor:
    """0.5.23: image-token rows pass through ungated.

    Skipped entirely when the current forward is known to be text-only. The
    flag defaults to "may contain image tokens", so every path that does not
    publish keeps the ``where``. The publishers (``cp_mm_embeds``) mark decode,
    target-verify, draft-extend and idle forwards -- and the whole decode-graph
    capture, whose dummy batch has no ``mm_inputs`` -- as text-only: those
    forwards carry one generated token per request, which is never
    ``image_token_id``. Dropping the ``where`` there removes the mask, the
    broadcast and the select from both engram layers of every decode step.
    """
    if input_ids is None:
        return out
    if not batch_has_mm():
        return out
    assert image_token_id is not None and input_ids.shape == (x.shape[0],)
    keep = (input_ids == image_token_id).reshape(x.shape[0], 1, 1)
    return torch.where(keep, x, out)


def _fused_engram_gate_torch(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    input_ids: Optional[torch.Tensor] = None,
    image_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Torch transcription of the engram gate, used when the op declines."""
    t, hc, d = x.shape
    xf = x.float()
    kvf = kv.float()
    # [T, HC, D] key heads, [T, D] value.
    key = kvf[:, : hc * d].reshape(t, hc, d)
    value = kvf[:, hc * d :]
    weight = q_weight.float() * k_weight.float()  # [HC, D]
    inv_d = 1.0 / d

    rstd = torch.rsqrt(xf.square().sum(-1, keepdim=True) * inv_d + eps) * torch.rsqrt(
        key.square().sum(-1, keepdim=True) * inv_d + eps
    )
    dot = ((xf * weight) * key).sum(-1, keepdim=True) * rstd * (d**-0.5)
    gate = torch.sigmoid(torch.copysign(torch.sqrt(dot.abs().clamp_min(clamp_value)), dot))
    out = (xf + gate * value.unsqueeze(1)).to(x.dtype)
    return _keep_image_rows(out, x, input_ids, image_token_id)


_ENGRAM_HASH_INT_DTYPES = (torch.int32, torch.int64)
_EHI_MAX_N, _EHI_MAX_LN, _EHI_MAX_PH, _EHI_MAX_COL = 16, 256, 2048, 512


def _engram_hash_ids_op_args(
    input_ids, positions, *, mode, history, token_map, multipliers, primes,
    offsets, num_real, req_slots, block, row, starts,
    image_token_id=None, mm_pad_shift=0,
):
    """0519 ABI normalization, with metadata guards, value clamps and a
    lossless position cast.  Values are clamped (not validated) so the eager
    path needs no device->host sync; see the clamp comment below.
    """
    if not hasattr(torch.ops.xspeedgate_ops, "engram_hash_ids"):
        return None
    if not input_ids.is_cuda or input_ids.ndim != 1 or positions.ndim != 1:
        return None
    if positions.shape != input_ids.shape:
        return None
    if history.ndim != 2 or multipliers.ndim != 2 or primes.ndim != 3:
        return None
    if offsets.ndim != 2 or token_map.ndim != 1 or token_map.numel() == 0:
        return None
    if any(t.dtype not in _ENGRAM_HASH_INT_DTYPES
           for t in (input_ids, positions, history)):
        return None
    if positions.device != input_ids.device or history.device != input_ids.device:
        return None
    if not history.is_contiguous():
        return None
    for buf in (token_map, multipliers, primes, offsets):
        if (buf.dtype != torch.int64 or not buf.is_contiguous()
                or buf.device != input_ids.device):
            return None
    layers, n = multipliers.shape
    heads = primes.shape[2]
    total = input_ids.numel()
    if not (0 < layers and 2 <= n <= _EHI_MAX_N and heads > 0):
        return None
    if (layers * n > _EHI_MAX_LN or (n - 1) * heads > _EHI_MAX_COL
            or layers * (n - 1) * heads > _EHI_MAX_PH):
        return None
    if (primes.shape != (layers, n - 1, heads)
            or offsets.shape != (layers, (n - 1) * heads)
            or history.shape[1] != n - 1 or history.shape[0] == 0):
        return None
    if type(mode) is not int or mode not in (0, 1, 2):
        return None
    if type(block) is not int or not 1 <= block < 2**31:
        return None
    if total >= 2**31 or history.shape[0] >= 2**31:
        return None
    if num_real is not None and (
        type(num_real) is not int or not 0 <= num_real <= total
    ):
        return None
    for index in (req_slots, row, starts):
        if index is not None and (
            index.ndim != 1 or index.dtype not in _ENGRAM_HASH_INT_DTYPES
            or index.device != input_ids.device
        ):
            return None
    if mode == 2:
        if row is None or starts is None or row.numel() != total:
            return None
        rows = starts.numel()
        if rows == 0 or rows >= 2**31:
            return None
    else:
        rows = total if mode == 0 else (total + block - 1) // block
    if req_slots is not None:
        if req_slots.numel() < rows:
            return None
    elif history.shape[0] < rows:
        return None
    # Narrow multimodal support to the ordinary model contract. Other thresholds
    # retain the exact 0522 fallback, including padded-zero rewriting.
    if image_token_id is not None and (
        type(image_token_id) is not int
        or not 0 < image_token_id < token_map.numel() - 1
        or type(mm_pad_shift) is not int
        or not token_map.numel() <= mm_pad_shift < 2**63
    ):
        return None
    if token_map.numel() >= 2**31:
        return None
    # Service VERIFY hashing runs eagerly before graph replay. Value checks here
    # must never become a capture-time assumption about future input/history.
    if torch.cuda.is_current_stream_capturing() or total == 0:
        return None
    # Compact only this batch's history. Padded requests are not read by vendor.
    # Keep rows for the full batch so mode=2 row indices retain their meaning.
    slots = None if req_slots is None else (
        req_slots[:rows].to(torch.int64).clamp(0, history.shape[0] - 1).contiguous()
    )
    hist = history[:rows] if slots is None else history.index_select(0, slots)
    # Defensive clamps instead of a host-visible validity check.  The old
    # ``bool((ids in range).all() & ...)`` forced one D2H sync per eager call;
    # that verdict only chose between the vendor op and the torch fallback, and
    # the fallback hashes ``tok.clamp(0, numel - 1)`` anyway -- so clamping up
    # front yields the same hash ids for every input while removing the sync.
    # The clamps must stay out of place: ``.to()``/``.contiguous()`` return the
    # caller's own tensors when dtype/layout already match (``input_ids`` is
    # the live batch buffer), so an in-place clamp would corrupt the batch.
    vocab = token_map.numel()
    # Widen rather than truncate: multimodal placeholders may exceed int32.
    dtype = torch.promote_types(input_ids.dtype, history.dtype)
    ids = input_ids.to(dtype).contiguous()
    hist = hist.to(dtype).contiguous()
    if image_token_id is not None:
        # The kernel maps ids >= mm_pad_shift to image_token_id internally;
        # keep those values and clamp only what it would read out of range.
        def _keep_or_clamp(value):
            keep = (value >= 0) & ((value < vocab) | (value >= mm_pad_shift))
            return value.masked_fill(~keep, vocab - 1)

        ids = _keep_or_clamp(ids)
        hist = _keep_or_clamp(hist)
    else:
        ids = ids.clamp(0, vocab - 1)
        hist = hist.clamp(0, vocab - 1)
    # Only comparisons against shifts 0..n-1 observe positions. Saturation is
    # equivalent even for int64 extrema, unlike the unconditional 0519 cast.
    pos = positions.clamp(-1, n - 1).to(torch.int32).contiguous()
    row_i = None if row is None else row.to(torch.int64).contiguous()
    starts_i = None if starts is None else starts.to(torch.int64).contiguous()
    return ids, pos, hist, None, row_i, starts_i


@register_jit_op(
    "sglang.kernels.ops.embeddings.engram_hash", "engram_hash_ids"
)
def engram_hash_ids_kunlun(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    mode: int,
    history: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    pad_id: int,
    num_real: "int | None" = None,
    req_slots: "torch.Tensor | None" = None,
    block: int = 1,
    row: "torch.Tensor | None" = None,
    starts: "torch.Tensor | None" = None,
    extend_bs: int = 0,
    image_token_id: "int | None" = None,
    mm_pad_shift: int = 0,
    block_t: int = 32,
):
    """Run XSpeedGate engram_hash_ids with Torch fallback supporting extend_bs."""
    if mode == 2 and extend_bs > 0 and row is None and starts is not None:
        total = input_ids.shape[0]
        real = total if num_real is None else num_real
        row = torch.zeros(total, dtype=torch.int64, device=input_ids.device)
        if real > 0:
            t_idx = torch.arange(real, device=input_ids.device, dtype=torch.int64)
            s_idx = starts[:extend_bs].to(torch.int64).contiguous()
            row[:real] = (
                torch.searchsorted(s_idx, t_idx, right=True) - 1
            ).clamp_min(0)
    elif mode == 2 and row is not None and row.numel() < input_ids.shape[0]:
        padded_row = torch.zeros(
            input_ids.shape[0], dtype=row.dtype, device=row.device
        )
        padded_row[: row.numel()] = row
        row = padded_row
    args = _engram_hash_ids_op_args(
        input_ids, positions, mode=mode, history=history, token_map=token_map,
        multipliers=multipliers, primes=primes, offsets=offsets,
        num_real=num_real, req_slots=req_slots, block=block, row=row, starts=starts,
        image_token_id=image_token_id, mm_pad_shift=mm_pad_shift,
    )
    if args is not None and input_ids.numel():
        ids, pos, hist, slots, row_i, starts_i = args
        note_op_path("engram_hash_ids", "xspeedgate:engram_hash_ids")
        return torch.ops.xspeedgate_ops.engram_hash_ids(
            ids, pos, mode, hist, token_map, multipliers, primes, offsets,
            pad_id, num_real, slots, block, row_i, starts_i, image_token_id, mm_pad_shift,
        )
    note_op_path("engram_hash_ids", "torch")
    return _engram_hash_ids_torch(
        input_ids, positions, mode=mode, history=history, token_map=token_map,
        multipliers=multipliers, primes=primes, offsets=offsets, pad_id=pad_id,
        num_real=num_real, req_slots=req_slots, block=block, row=row, starts=starts,
        image_token_id=image_token_id, mm_pad_shift=mm_pad_shift, block_t=block_t,
    )


def _engram_hash_ids_torch(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    mode: int,
    history: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    pad_id: int,
    num_real: "int | None" = None,
    req_slots: "torch.Tensor | None" = None,
    block: int = 1,
    row: "torch.Tensor | None" = None,
    starts: "torch.Tensor | None" = None,
    image_token_id: "int | None" = None,
    mm_pad_shift: int = 0,
    block_t: int = 32,
):
    """Torch transposition of `_engram_hash_kernel`.

    The predecessor table and the blocked mask are rebuilt exactly as the kernel
    computes them; the hash arithmetic itself is delegated to
    `engram.compute_engram_hash_ids`, the same helper the hasher's own torch path
    uses, so the ids are bit-identical to the reference by construction.
    """
    from sglang.srt.layers.engram import compute_engram_hash_ids

    mode_decode, mode_verify, mode_extend = 0, 1, 2
    num_tokens = input_ids.shape[0]
    num_layers, n = multipliers.shape
    n_heads = primes.shape[-1]
    device = input_ids.device
    out = torch.empty(
        num_tokens, num_layers, (n - 1) * n_heads, dtype=torch.int64, device=device
    )
    tokens_out = torch.empty(num_tokens, n, dtype=torch.int32, device=device)
    if num_tokens == 0:
        return out, tokens_out
    if num_real is None:
        num_real = num_tokens

    ids = input_ids.to(torch.int64)
    t = torch.arange(num_tokens, device=device)
    if mode == mode_decode:
        req_of_row, off = t, torch.zeros_like(t)
    elif mode == mode_verify:
        req_of_row, off = t // block, t - (t // block) * block
    else:
        assert mode == mode_extend and row is not None and starts is not None
        req_of_row = row.to(torch.int64)
        if req_of_row.numel() < num_tokens:
            padded_row = torch.zeros(num_tokens, dtype=torch.int64, device=device)
            padded_row[: req_of_row.numel()] = req_of_row
            req_of_row = padded_row
        off = t - starts.to(torch.int64)[req_of_row]
    real = t < num_real
    hrow = req_slots.to(torch.int64)[req_of_row] if req_slots is not None else req_of_row

    shifts = torch.arange(n, device=device)
    # Predecessor at shift s: an earlier token of the same run when s <= off, else
    # the history row, which is oldest-first.
    from_batch = ids[(t.unsqueeze(-1) - shifts).clamp_min(0)]
    hist_col = (n - 2 - (shifts.unsqueeze(0) - off.unsqueeze(-1) - 1)).clamp(0, n - 2)
    from_hist = history.to(torch.int64)[hrow].gather(1, hist_col)
    tok = torch.where(shifts.unsqueeze(0) <= off.unsqueeze(-1), from_batch, from_hist)
    tok = torch.where(real.unsqueeze(-1), tok, torch.zeros_like(tok))

    blocked = positions.to(torch.int64).unsqueeze(-1) < shifts.unsqueeze(0)
    blocked = blocked | (~real).unsqueeze(-1)
    if image_token_id is not None:
        # Scheduler-provided history still carries the multimodal pad ids.
        tok = torch.where(tok >= mm_pad_shift, torch.full_like(tok, image_token_id), tok)
        blocked = blocked | (tok == image_token_id)
    blocked = blocked.to(torch.int32).cumsum(-1) > 0

    tokens_out.copy_(tok.to(torch.int32))
    # The kernel reads the map unmasked; keep indices in range so a stray id
    # cannot fault where the kernel would have read adjacent memory.
    safe_tok = tok.clamp(0, token_map.numel() - 1)
    out.copy_(
        compute_engram_hash_ids(
            safe_tok, blocked, pad_id, token_map, multipliers, primes, offsets
        )
    )
    return out, tokens_out


@register_jit_op(
    "sglang.kernels.ops.embeddings.engram_hash", "engram_hash_extend_and_commit"
)
def engram_hash_extend_and_commit_kunlun(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    history: torch.Tensor,
    commit_history: torch.Tensor,
    req_slots: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    num_real: int,
    history_via_slots: bool,
    out_cache_loc: Optional[torch.Tensor],
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    pad_id: int,
    image_token_id: Optional[int] = None,
    mm_pad_shift: int = 0,
) -> torch.Tensor:
    """Eager extend: finish every hash against old history before committing.

    Live request slots must be distinct, as in upstream. Boolean selection here
    is intentionally eager-only; decode/verify graph paths use other entries.

    Args:
        input_ids: Flattened extend tokens, including optional trailing padding.
        positions: Absolute token positions used for n-gram history masking.
        history: Old history, indexed by request or by request-pool slot.
        commit_history: Persistent history to update after all hashes are read.
        req_slots: Distinct pool slots for live requests.
        starts: Per-request offsets into the flattened token array.
        lengths: Per-request extend lengths; zero-length requests do not commit.
        num_real: Number of non-padding tokens.
        history_via_slots: Whether history rows are addressed through req_slots.
        out_cache_loc: Optional mask; a zero final-token slot prevents commit.
        token_map: Original-to-compressed vocabulary mapping.
        multipliers: Per-layer n-gram hash multipliers.
        primes: Hash moduli for each layer, n-gram size and head.
        offsets: Per-head embedding-table offsets.
        pad_id: Compressed padding token ID.
        image_token_id: Optional image token that blocks history contribution.
        mm_pad_shift: Threshold used to normalize multimodal placeholder IDs.

    Returns:
        Hash IDs for every token and layer, with commit_history updated in place.
    """
    bs = req_slots.numel()
    num_tokens = input_ids.numel()
    width = multipliers.shape[1] - 1
    assert 0 <= num_real <= num_tokens
    assert starts.numel() == lengths.numel() == bs
    assert history.is_contiguous() and commit_history.is_contiguous()
    assert all(t.ndim == 1 and t.stride(0) == 1 for t in (req_slots, starts, lengths))
    lens = lengths.to(torch.int64)
    starts64 = starts.to(torch.int64)
    # The existing torch hash gathers even padded rows before masking them.
    # Give it a full row map, and a safe dummy source when no real tokens exist.
    row = torch.zeros(num_tokens, dtype=torch.int64, device=input_ids.device)
    hash_history = history
    hash_slots = req_slots if history_via_slots else None
    hash_starts = starts64
    if num_real:
        row[:num_real] = torch.repeat_interleave(
            torch.arange(bs, device=input_ids.device), lens, output_size=num_real
        )
        row[num_real:] = row[0]
    else:
        hash_history = history.new_zeros((1, width))
        hash_slots = None
        hash_starts = starts64.new_zeros(1)
    out, tokens = engram_hash_ids_kunlun(
        input_ids, positions, mode=2, history=hash_history,
        token_map=token_map, multipliers=multipliers, primes=primes,
        offsets=offsets, pad_id=pad_id, num_real=num_real,
        req_slots=hash_slots, row=row, starts=hash_starts,
        image_token_id=image_token_id, mm_pad_shift=mm_pad_shift,
    )
    if num_tokens and bs:
        last = (starts64 + lens - 1).clamp(0, num_tokens - 1)
        live = lens > 0
        if out_cache_loc is not None:
            live = live & (out_cache_loc[last] != 0)
        # Do not redirect inactive requests to the spare row: it stays untouched.
        commit_history[req_slots.to(torch.int64)[live]] = (
            tokens[last[live], :width].flip(-1).to(commit_history.dtype)
        )
    return out


@register_jit_op(
    "sglang.kernels.ops.embeddings.engram_hash", "engram_hash_ids_and_commit"
)
def engram_hash_ids_and_commit_kunlun(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    history: torch.Tensor,
    req_slots: torch.Tensor,
    out_cache_loc: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    pad_id: int,
    image_token_id: "int | None" = None,
    mm_pad_shift: int = 0,
    block_t: int = 32,
) -> torch.Tensor:
    """Decode-phase hash id + in-place history advance, torch version.

    Upstream folded the commit into `_engram_hash_kernel` (`write_tokens=False` and passing
    `out_cache_loc`); `EngramHasher.forward` returns early on that path, so covering only
    `engram_hash_ids` is not enough: without registering this symbol, every decode step would enter triton,
    reporting `AssertionError: libcuda.so cannot found!`.

    The commit expression matches the hasher's own torch branch: the new row = this token plus its `width-1`
    most recent predecessors, oldest-first. Rows with `out_cache_loc == 0` are graph padding and must not be
    written to the table.
    """
    out, tokens = engram_hash_ids_kunlun(
        input_ids,
        positions,
        mode=0,  # MODE_DECODE
        history=history,
        token_map=token_map,
        multipliers=multipliers,
        primes=primes,
        offsets=offsets,
        pad_id=pad_id,
        num_real=None,
        req_slots=req_slots,
        block=1,
        row=None,
        starts=None,
        image_token_id=image_token_id,
        mm_pad_shift=mm_pad_shift,
        block_t=block_t,
    )
    width = history.shape[1]
    if width:
        # Unconditionally element-wise, no host sync, no data-dependent shapes, so it can enter the CUDA graph.
        # Rows with `out_cache_loc == 0` are graph padding; redirect them to the spare slot at the end of history
        # (`init_history` allocates `num_req_slots + 1` rows, and its comment literally says "a spare row for
        # graph padding", with `pad_row = num_req_slots = history.shape[0] - 1`).
        # This is the same formulation as upstream's own torch branch (`engram.py:371`:
        # `commit_rows = torch.where(out_loc == 0, self.pad_row, commit_rows)`).
        #
        # Previously we selected rows with a boolean mask (`req_slots[out_cache_loc != 0]`) +
        # `rows.numel()` emptiness check,
        # which during capture is a data-dependent shape + host read: in practice the decode graph capture allocated
        # 10.14 GiB at this line and OOM'd directly.
        pad_row = history.shape[0] - 1
        rows = torch.where(out_cache_loc == 0, pad_row, req_slots.to(torch.int64))
        history[rows] = tokens[:, :width].flip(-1).to(history.dtype)
    return out


# Two capacity limits from `engram_commit_history.cpp`, measured empirically: bs=4097 reports "exceeds SM
# cache capacity 4096", width=513 reports "exceeds LM capacity 512".
_ECH_MAX_BS, _ECH_MAX_WIDTH = 4096, 512


def _engram_commit_history_op_args(
    history: torch.Tensor,
    verify_ids: torch.Tensor,
    req_slots: torch.Tensor,
    commit_lens: torch.Tensor,
) -> "tuple | None":
    """Normalized (verify_ids, req_slots, commit_lens) for the op, or None when
    `xspeedgate_ops::engram_commit_history` cannot serve this call.

    The op's contract (`XSpeedGate/wrapper/src/embedding/engram_commit_history.cpp`):
    `history` / `verify_ids` 2D int32 with `stride(1) == 1` (row padding is fine),
    `req_slots` 1D contiguous int32/int64, `commit_lens` 1D contiguous int32, one
    row each per request, `bs <= 4096`, `width <= 512`.

    `verify_ids` arrives int64 -- `verify_ids_2d` is built from the int64 draft
    token ids -- and is cast here; it is [bs, verify_block], so the copy is
    negligible. `history` is never cast: the op updates it in place, so handing
    over a converted copy would silently drop the commit.

    The documented `commit <= width` precondition is deliberately not enforced.
    Checking it means reading `commit_lens` on the host, and the kernel was
    verified bit-exact against the torch reference for `commit` up to the verify
    block (width 3, commits 4/5/6), i.e. it implements the same general formula
    upstream does. Distinct `req_slots` stays the caller's invariant -- one row
    per live request -- exactly as upstream's own kernel assumes.
    """
    if not hasattr(torch.ops.xspeedgate_ops, "engram_commit_history"):
        return None
    if not history.is_cuda or history.dim() != 2 or verify_ids.dim() != 2:
        return None
    if history.dtype is not torch.int32 or history.stride(1) != 1:
        return None
    if req_slots.dim() != 1 or commit_lens.dim() != 1:
        return None
    if any(t.device != history.device for t in (verify_ids, req_slots, commit_lens)):
        return None
    bs, num_verify = verify_ids.shape
    if req_slots.shape[0] != bs or commit_lens.shape[0] != bs:
        return None
    if num_verify < 1 or bs > _ECH_MAX_BS or history.shape[1] > _ECH_MAX_WIDTH:
        return None

    verify = verify_ids
    if verify.dtype is not torch.int32:
        verify = verify.to(torch.int32)
    if verify.stride(1) != 1:
        verify = verify.contiguous()
    slots = req_slots
    if slots.dtype not in (torch.int32, torch.int64):
        slots = slots.to(torch.int64)
    return verify, slots.contiguous(), commit_lens.to(torch.int32).contiguous()


@register_jit_op(
    "sglang.kernels.ops.embeddings.engram_hash", "engram_commit_history"
)
def engram_commit_history_kunlun(
    history: torch.Tensor,
    verify_ids: torch.Tensor,
    req_slots: torch.Tensor,
    commit_lens: torch.Tensor,
    live_rows: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
) -> None:
    """Anchor + accepted drafts slid into the per-request history ring.

    Runs on the XSpeedGate `engram_commit_history` op, which updates `history`
    in place; `_engram_commit_history_torch` stays as the fallback for the calls
    its contract rejects. Only reachable through
    `EngramHasher.commit_after_verify`, i.e. the DSpark verify path.
    """
    if req_slots.numel() == 0 or history.shape[1] == 0:
        return
    args = _engram_commit_history_op_args(history, verify_ids, req_slots, commit_lens)
    if args is None:
        note_op_path("engram_commit_history", "torch")
        _engram_commit_history_torch(
            history, verify_ids, req_slots, commit_lens, live_rows, gate
        )
        return
    note_op_path("engram_commit_history", "xspeedgate:engram_commit_history")
    keep = _engram_commit_keep_rows(req_slots, live_rows, gate)
    if keep is None:
        torch.ops.xspeedgate_ops.engram_commit_history(history, *args)
        return
    # The op has no gating parameters and writes `history` in place, so the
    # skipped rows are put back afterwards rather than letting the op decline --
    # declining would move the DSpark verify path, which always passes
    # `live_rows`, onto the torch transcription for every decode step.
    # `req_slots` is distinct by contract, so the scatter is well defined.
    req = req_slots.to(torch.int64)
    previous = history[req].clone()
    torch.ops.xspeedgate_ops.engram_commit_history(history, *args)
    history[req] = torch.where(keep.unsqueeze(-1), history[req], previous)


def _engram_commit_keep_rows(
    req_slots: torch.Tensor,
    live_rows: Optional[torch.Tensor],
    gate: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Which rows 0.5.23 wants committed, or None when no gating applies.

    Rows whose `live_rows` entry is 0 are skipped, and `gate[0] == 0` skips every
    row. Upstream keys the whole gate on `live_rows` being present
    (`GATED=live_rows is not None`, engram_hash.py:92), so a `gate` passed on its
    own is ignored here too. Both are device tensors and stay on device: a
    `.item()` here would sync the decode critical path and is illegal under graph
    capture.
    """
    if live_rows is None:
        return None
    keep = live_rows.reshape(-1)[: req_slots.numel()] != 0
    if gate is not None:
        keep = keep & gate.reshape(-1)[:1].to(torch.bool)
    return keep


def _engram_commit_history_torch(
    history: torch.Tensor,
    verify_ids: torch.Tensor,
    req_slots: torch.Tensor,
    commit_lens: torch.Tensor,
    live_rows: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
) -> None:
    """Torch transcription, used when the op declines.

    `history[slot]` then this batch's accepted ids form one window; the new row is
    `window[commit : commit + width]`. Same expression as
    `EngramHasher.commit_after_verify`'s torch fallback.

    0.5.23 added ``live_rows`` / ``gate``: rows whose ``live_rows`` entry is 0 are
    skipped, and a ``gate[0] == 0`` skips the whole update. Both are device
    tensors, so the gate is applied with ``torch.where`` rather than a host read
    (a ``.item()`` here would sync the decode critical path and is illegal under
    graph capture).
    """
    width = history.shape[1]
    req = req_slots.to(torch.int64)
    window = torch.cat(
        [history[req], verify_ids.to(history.dtype)]
        if verify_ids.dtype is not history.dtype
        else [history[req], verify_ids],
        dim=1,
    )
    cols = commit_lens.to(torch.int64).unsqueeze(-1) + torch.arange(
        width, device=window.device
    )
    updated = window.gather(1, cols)
    keep = _engram_commit_keep_rows(req_slots, live_rows, gate)
    if keep is not None:
        updated = torch.where(keep.unsqueeze(-1), updated, history[req])
    history[req] = updated


@register_jit_op(
    "sglang.kernels.ops.embeddings.engram_gather", "engram_gather"
)
def engram_gather_kunlun(
    weight_ptr: int,
    scale_ptr: int,
    ids: torch.Tensor,
    out: torch.Tensor,
    dim: int,
    block_size: int,
    row_lo: int = 0,
    row_hi: int = 2**62,
    sort_ids: bool = False,
    mxfp4: bool = False,
    row_stride: int = 0,
) -> torch.Tensor:
    """Gather fp8/mxfp4/int8 rows over a host pointer and dequantize."""
    del sort_ids
    n = ids.numel()
    if n == 0:
        return out
    ids_cpu = ids.detach().to("cpu", torch.int64).reshape(-1).tolist()
    nblocks = dim // block_size
    int8_layout = block_size == dim
    w_t = np.zeros((n, dim), dtype=np.float32)
    s_t = np.zeros((n, 1 if int8_layout else nblocks), dtype=np.float32)
    u8 = ctypes.c_ubyte
    row_bytes = dim // 2 if mxfp4 else dim
    # `row_stride` is the distance in bytes between consecutive rows; 0 keeps
    # the legacy contiguous layouts (`dim` for payload, 2/nblocks for scales)
    # and any other value addresses the interleaved packed layout, where both
    # pointers advance by the same stride.
    w_stride = row_stride or row_bytes
    s_stride = row_stride or (2 if int8_layout else nblocks)
    for i, rid in enumerate(ids_cpu):
        if rid < row_lo or rid >= row_hi:
            continue
        local = rid - row_lo
        if int8_layout:
            w_t[i] = np.frombuffer(
                (u8 * dim).from_address(weight_ptr + local * w_stride), dtype=np.int8
            ).astype(np.float32)
            sbits = np.frombuffer(
                (u8 * 2).from_address(scale_ptr + local * s_stride), dtype=np.uint16
            )
            s_t[i, 0] = (sbits.astype(np.uint32) << 16).view(np.float32)[0]
            continue
        wb = np.frombuffer(
            (u8 * row_bytes).from_address(weight_ptr + local * w_stride),
            dtype=np.uint8,
        )
        if mxfp4:
            nib = np.stack([wb & 0xF, wb >> 4], axis=-1).reshape(-1)
            mag = nib & 0x7
            bits = np.where(mag >= 2, mag * 4 + 48, mag * 48).astype(np.uint8)
            wb = bits | (((nib & 0x8) << 4).astype(np.uint8))
        sb = np.frombuffer(
            (u8 * nblocks).from_address(scale_ptr + local * s_stride), dtype=np.uint8
        )
        w_t[i] = _e4m3fn_to_fp32(wb)
        # e8m0: 2**(e - 127); byte 0 encodes 2**-127, exactly as the kernel.
        exps = sb.astype(np.int32)
        s_t[i] = np.where(exps == 0, 2.0**-127, np.exp2(exps - 127.0))
    values = torch.from_numpy(
        (w_t.reshape(n, nblocks, block_size) * s_t[..., None]).reshape(n, dim)
    )
    out.view(n, dim).copy_(values.to(out.device).to(out.dtype))
    return out


@register_jit_op(
    "sglang.kernels.ops.embeddings.engram_gather",
    "engram_rows_to_token_major",
)
def engram_rows_to_token_major_kunlun(
    recv: torch.Tensor, world: int
) -> torch.Tensor:
    """Reorder all-to-all output [world * n, chunk] into [n, world * chunk]."""
    assert recv.dim() == 2 and recv.is_contiguous(), (recv.shape, recv.stride())
    assert recv.shape[0] % world == 0, (recv.shape, world)
    n, chunk = recv.shape[0] // world, recv.shape[1]
    if n == 0 or chunk == 0:
        return recv.new_empty((n, world * chunk))
    return recv.view(world, n, chunk).transpose(0, 1).contiguous().view(n, world * chunk)


@register_jit_op(
    "sglang.kernels.ops.quantization.fp4_indexer_quant", "quantize_fp4_indexer_tensor"
)
def quantize_fp4_indexer_tensor_kunlun(
    x: torch.Tensor, rne: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-32 UE8M0 FP4 quantize into (packed int8 [n, 64], packed scales [n] int32).

    Four 32-element groups per 128-wide row; group scale is
    ``ceil_pow2_exp(max(max(|x|)/6, 1e-4))`` stored as one byte each in the int32, and the
    payload packs two 4-bit e2m1 codes per byte (low nibble = even column).

    Use the native bf16 op when installed, otherwise transcribe upstream
    ``fp4_indexer.quantize_fp4_indexer_row`` with device-side torch operations.
    kunlun_ops.indexer_k_quant_and_cache only supports FP8, not this format.
    """
    assert x.shape[-1] == 128
    if (
        x.is_cuda and x.dtype == torch.bfloat16
        and hasattr(torch.ops.xspeedgate_ops, "quantize_fp4_indexer_tensor")
    ):
        return torch.ops.xspeedgate_ops.quantize_fp4_indexer_tensor(x, rne)
    rows = x.contiguous().view(-1, 128)
    payload = torch.empty((rows.shape[0], 64), dtype=torch.int8, device=x.device)
    scales = torch.empty((rows.shape[0],), dtype=torch.int32, device=x.device)
    # Bound temporary storage during prefill; chunk sizes depend only on shape.
    for start in range(0, rows.shape[0], 4096):
        blocks = rows[start:start + 4096].float().reshape(-1, 4, 32)
        sf = (blocks.abs().amax(-1) / 6.0).clamp_min(1e-4)
        bits = sf.contiguous().view(torch.int32)
        exponent = (((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0)).clamp(1, 254)
        scale = (exponent << 23).view(torch.float32)
        values = blocks / scale.unsqueeze(-1)
        magnitude = values.abs().clamp(max=6.0)
        code = torch.zeros_like(values, dtype=torch.int32)
        # At boundaries the default chooses the smaller magnitude; RNE chooses
        # the even E2M1 code. Negative zero is canonicalized to code zero.
        for i, boundary in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
            up = magnitude >= boundary if rne and i % 2 else magnitude > boundary
            code = code + up.to(torch.int32)
        code = code | (((values < 0) & (code != 0)).to(torch.int32) << 3)
        code = code.reshape(-1, 128)
        payload[start:start + 4096] = (code[:, ::2] | (code[:, 1::2] << 4)).to(torch.int8)
        scales[start:start + 4096] = (
            exponent[:, 0] | (exponent[:, 1] << 8)
            | (exponent[:, 2] << 16) | (exponent[:, 3] << 24)
        )
    return payload, scales


_PAGED_QUANT_STORE_SCALE: Optional[bool] = None


def _paged_quant_takes_store_scale() -> bool:
    """Whether this XSpeedGate build declares ``store_scale`` on the quant store.

    The 0.5.23-release image ships
    ``set_k_and_s_paged_quant(buf, loc, key, page_size)`` -- four arguments, no
    ``store_scale`` -- and passing the flag aborts decode-graph capture with
    "expected at most 4 argument(s) but received 5". The scale is written
    unconditionally there, so dropping the flag is behaviour-preserving.
    """
    global _PAGED_QUANT_STORE_SCALE
    if _PAGED_QUANT_STORE_SCALE is None:
        overloads = torch.ops.xspeedgate_ops.set_k_and_s_paged_quant.overloads()
        op = getattr(
            torch.ops.xspeedgate_ops.set_k_and_s_paged_quant,
            overloads[0] if overloads else "default",
        )
        names = [a.name for a in op._schema.arguments]
        _PAGED_QUANT_STORE_SCALE = "store_scale" in names
    return _PAGED_QUANT_STORE_SCALE


_NEG1_LOC_CACHE: dict = {}


def _neg1_like(loc: torch.Tensor) -> torch.Tensor:
    """Cached same-shape ``-1`` tensor so ``torch.where`` stays a single kernel.

    A Python scalar makes XPU's where allocate/convert a scalar tensor and
    broadcast it (two extra kernels); ``full_like`` alone re-fills every call.
    """
    key = (loc.device, loc.dtype, loc.numel())
    buf = _NEG1_LOC_CACHE.get(key)
    if buf is None:
        if len(_NEG1_LOC_CACHE) > 64:
            _NEG1_LOC_CACHE.clear()
        buf = torch.full_like(loc, -1)
        _NEG1_LOC_CACHE[key] = buf
    return buf


def store_index_k_cache_int8(input, cache, loc, *, page_size: int) -> None:
    """Write signed int8 payloads followed by one fp32 scale per token."""
    assert page_size == 64
    assert input.shape[-1] == 128
    assert cache.dtype == torch.uint8 and cache.shape[1] == page_size * 132
    if input.numel() == 0:
        return
    loc = loc.reshape(-1)
    # out_loc comes from the pool allocator (0 for padding, negative for an
    # incomplete ratio group), so no upper-bound mask is needed; masking only
    # non-positive slots drops lt/bitwise_and and keeps gt + where per layer.
    loc = torch.where(loc > 0, loc, _neg1_like(loc))
    args = (
        cache, loc.contiguous(), input.reshape(-1, 128).contiguous(), page_size,
    )
    if _paged_quant_takes_store_scale():
        torch.ops.xspeedgate_ops.set_k_and_s_paged_quant(*args, store_scale=True)
    else:
        torch.ops.xspeedgate_ops.set_k_and_s_paged_quant(*args)


def load_index_k_cache_int8(
    cache, slots, *, page_size: int, dim: int,
    out_dtype: torch.dtype = torch.bfloat16,
):
    """Decode the paged int8 layout used by set_k_and_s_paged_quant.

    Each page is ``page_size * (dim + 4)`` bytes = ``rows_per_page`` rows of
    ``dim`` bytes, so both the payload and the scale are single flat
    ``index_select`` gathers; the old 2D advanced indexing expanded each gather
    into gathernd/concat/host2device kernels on XPU. Falls back to the old
    indexing for layouts this row view cannot express.

    The stored fp32 is the per-token absmax on the four-argument build of the
    op (measured: ``_upgrade/probe_paged_quant_scale.py`` -- q saturates at 127
    and ``q * scale / 127`` reproduces the input to 0.4% while ``q * scale`` is
    127x too large), so the divisor follows the writer this build dispatches to.
    """
    slots = slots.reshape(-1).to(torch.int64)
    row_bytes = dim + 4
    page_bytes = page_size * row_bytes
    if (
        cache.ndim == 2
        and cache.is_contiguous()
        and cache.shape[1] == page_bytes
        and page_bytes % dim == 0
        and page_bytes % 4 == 0
    ):
        page, off = slots // page_size, slots % page_size
        rows_per_page = page_bytes // dim
        # XPU's index_select does not implement a uint8 output type; the
        # payload is signed int8 anyway, so gather it through that view.
        payload = cache.view(torch.int8).view(-1, dim).index_select(
            0, page * rows_per_page + off
        )
        cache_f32 = cache.view(torch.float32).view(-1)
        floats_per_page = page_bytes // 4
        scale = cache_f32.index_select(
            0,
            page * floats_per_page + off + page_size * (dim // 4),
        )
        if not _paged_quant_takes_store_scale():
            scale = scale / 127.0
        return (payload.float() * scale.unsqueeze(-1)).to(out_dtype)

    page, off = slots // page_size, slots % page_size
    cols = (off * dim).unsqueeze(-1) + torch.arange(dim, device=cache.device)
    q = cache[page.unsqueeze(-1), cols].view(torch.int8).float()
    scale = cache.view(torch.float32)[page, page_size * (dim // 4) + off]
    if not _paged_quant_takes_store_scale():
        scale = scale / 127.0
    return (q * scale.unsqueeze(-1)).to(out_dtype)


@register_jit_op(
    "sglang.kernels.ops.attention.dsv4.fp4_indexer", "flat_selection_slots"
)
def flat_selection_slots_kunlun(
    raw_indices: torch.Tensor,
    request_starts: torch.Tensor,
    slots: torch.Tensor,
    page_indices: torch.Tensor,
) -> None:
    """``page_indices[r, j] = slots[request_starts[r] + raw_indices[r, j]]``, -1
    where the request-local position is negative.

    New in 0.5.23 (``v41_indexer.scoring.write_page_indices``). Upstream's
    version is Triton-only -- no device gate, no fallback -- so on Kunlun it dies
    with "0 compatible backends for target (cuda)". The expression is upstream's
    own docstring; the index clamp only keeps the masked-out lanes in range.
    """
    rows, k = raw_indices.shape
    if not rows or not k:
        return
    idx = request_starts.reshape(-1, 1).to(torch.int64) + raw_indices.to(torch.int64)
    gathered = slots.reshape(-1)[idx.clamp_(0, slots.numel() - 1)]
    page_indices[:rows, :k] = torch.where(
        raw_indices >= 0,
        gathered.to(page_indices.dtype),
        torch.full((), -1, dtype=page_indices.dtype, device=page_indices.device),
    )


@register_jit_op(
    "sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache", "store_fp4_index_k_cache"
)
def store_fp4_index_k_cache_kunlun(
    input: torch.Tensor,
    cache: torch.Tensor,
    loc: torch.Tensor,
    *,
    page_size: int,
    rne: bool = False,
) -> None:
    """Scatter the quantized index-K payload and its 4 scale bytes into the paged
    cache: payload at ``page, page_offset*64``, scales at ``page, page_size*64 +
    page_offset*4``.

    Prefer ``xspeedgate_ops::store_fp4_index_k_cache`` when available, otherwise
    scatter bytes with torch, including caches with padded page strides.
    One difference from the Triton kernel it replaces: the Kunlun path treats
    ``loc <= 0`` and out-of-range slots as a whole-row no-op (slot 0 is padding),
    instead of writing them.
    """
    assert input.shape[-1] == 128
    assert page_size > 0
    assert cache.ndim == 2
    assert cache.dtype == torch.uint8 and cache.stride(1) == 1
    assert cache.device == input.device == loc.device
    assert loc.ndim == 1 and loc.dtype in (torch.int32, torch.int64)
    assert loc.numel() == input.numel() // 128
    # Dispatch from the allocated layout so C4 FP4 stays FP4 with low-ratio int8.
    if cache.shape[1] == page_size * 132:
        return store_index_k_cache_int8(input, cache, loc, page_size=page_size)
    assert cache.shape[1] == page_size * 68
    k_fp4, k_sf = quantize_fp4_indexer_tensor_kunlun(input.contiguous(), rne=rne)
    n_tokens = input.numel() // input.shape[-1]
    if n_tokens == 0:
        return
    assert cache.shape[0] > 0
    if (
        input.is_cuda and cache.is_contiguous()
        and hasattr(torch.ops.xspeedgate_ops, "store_fp4_index_k_cache")
    ):
        torch.ops.xspeedgate_ops.store_fp4_index_k_cache(
            k_fp4, k_sf, cache, loc.contiguous(), page_size
        )
        return
    payload_lane = torch.arange(64, device=cache.device)
    scale_lane = torch.arange(4, device=cache.device)
    for start in range(0, n_tokens, 4096):
        locations = loc[start:start + 4096].to(torch.int64)
        valid = (locations > 0) & (locations < cache.shape[0] * page_size)
        # Slot zero is reserved. Invalid rows write its original bytes back;
        # no boolean compaction, host synchronization or data-dependent shapes.
        safe = torch.where(valid, locations, 0)
        page = (safe // page_size).unsqueeze(-1)
        slot = (safe % page_size).unsqueeze(-1)
        pcol = slot * 64 + payload_lane
        scol = page_size * 64 + slot * 4 + scale_lane
        data = k_fp4[start:start + 4096].view(torch.uint8)
        sf = ((k_sf[start:start + 4096, None] >> (scale_lane * 8)) & 255).to(torch.uint8)
        # XPU where does not support uint8; select losslessly in int32.
        cache[page, pcol] = torch.where(
            valid[:, None], data.to(torch.int32), cache[page, pcol].to(torch.int32)
        ).to(torch.uint8)
        cache[page, scol] = torch.where(
            valid[:, None], sf.to(torch.int32), cache[page, scol].to(torch.int32)
        ).to(torch.uint8)


def _fp32_to_e4m3_bytes(v: torch.Tensor) -> torch.Tensor:
    """Encode fp32 to float8_e4m3fn bytes (uint8) with round-to-nearest-even,
    saturating at +-448.

    XPU has no fp8 dtype cast, so the encoding is done on the bits. Validated
    against CPU `torch.to(torch.float8_e4m3fn)` in the operator tests.
    """
    sign = (v < 0).to(torch.int32)
    a = v.abs().clamp(max=448.0)
    bits = a.contiguous().view(torch.int32)
    # Round the 23-bit mantissa to 3 bits (RNE) by adding half an ulp of the
    # target precision plus the tie-to-even adjustment, then masking.
    rounded = bits + (1 << 19) - 1 + ((bits >> 20) & 1)
    rounded = rounded & ~((1 << 20) - 1)
    exp = ((rounded >> 23) & 0xFF) - 127
    mant = (rounded >> 20) & 0x7
    normal = ((exp + 7) << 3) | mant
    # Subnormal (exp < -6): round value / 2**-9, one byte 0..7.
    sub = torch.round(a / (2.0**-9)).to(torch.int32).clamp(0, 7)
    byte = torch.where(exp < -6, sub, normal)
    byte = torch.where(a == 0.0, torch.zeros_like(byte), byte)
    byte = byte.clamp(0, 0x7E)  # 448 = 0b0_1111_110; above it saturates
    return (byte | (sign << 7)).to(torch.uint8)


_FLASHMLA_BYTES_PER_TOKEN = 584  # 448 fp8 nope + 7 ue8m0 scale + 1 pad + 128 B bf16 rope
_FLASHMLA_SLOT_BYTES = 576


def _flashmla_page_bytes(page_size: int) -> int:
    """``ceil_div(584 * page_size, 576) * 576`` -- the op's (and CUDA's) page stride."""
    raw = _FLASHMLA_BYTES_PER_TOKEN * page_size
    return -(-raw // _FLASHMLA_SLOT_BYTES) * _FLASHMLA_SLOT_BYTES


def _fused_store_flashmla_unsupported(
    input: torch.Tensor, cache_u8: torch.Tensor, indices: torch.Tensor, page_size: int
) -> Optional[str]:
    """Return why ``fused_store_flashmla_cache`` cannot run this call, else None.

    Mirrors ``check_inputs`` in
    ``XSpeedGate/wrapper/src/attention/fused_store_flashmla_cache.cpp``. The
    ``hasattr`` comes first because the op is newer than the deployed wheel
    (``xspeedgate_ops-1.6.0`` does not export it), so without the guard the
    FlashMLA store would die with ``AttributeError: '_OpNamespace' ...`` instead
    of keeping the torch transcription. Same guard style as
    ``_engram_gate_v2_usable``.
    """
    if not hasattr(torch.ops.xspeedgate_ops, "fused_store_flashmla_cache"):
        return "xspeedgate_ops has no fused_store_flashmla_cache"
    if input.dtype is not torch.bfloat16:
        return f"input dtype {input.dtype} is not bfloat16"
    if input.dim() != 2 or input.shape[1] != 512:
        return f"input shape {tuple(input.shape)} is not [num_tokens, 512]"
    if indices.dim() != 1 or indices.dtype not in (torch.int32, torch.int64):
        return "indices must be 1D int32/int64"
    if indices.shape[0] != input.shape[0]:
        return "indices length does not match the input rows"
    if page_size <= 0 or page_size & (page_size - 1):
        return f"page_size={page_size} is not a power of two"
    if cache_u8.dim() != 2 or not cache_u8.is_contiguous():
        return "cache must be a contiguous 2D byte tensor"
    if cache_u8.shape[1] < _flashmla_page_bytes(page_size):
        return (
            f"cache page is {cache_u8.shape[1]} B, the op needs "
            f"{_flashmla_page_bytes(page_size)} B"
        )
    if indices.device != input.device or cache_u8.device != input.device:
        return "input/cache/indices are on different devices"
    return None


def _fused_store_latent_unsupported(
    input: torch.Tensor, cache: torch.Tensor, indices: torch.Tensor, page_size: int
) -> Optional[str]:
    """Return why ``fused_store_latent_cache`` cannot run this call, else None.

    Mirrors ``check_fused_store_latent_cache_args`` in
    ``XSpeedGate/wrapper/src/attention/fused_store_latent_cache.cpp``. This is the
    XSpeedGate op for the **Kunlun half cache** layout: the plain fp16
    ``[num_pages, page_size*512]`` latent that ``dsv4_create_buffer_kunlun``
    allocates, i.e. exactly the torch scatter-copy the half-cache branch below
    runs (no quantization, no scale). The ``hasattr`` guard comes first so wheels
    older than ``1.6.0+c9bac3b`` (which only export ``fused_store_flashmla_cache``)
    keep the torch transcription instead of dying with ``AttributeError``.
    """
    if not hasattr(torch.ops.xspeedgate_ops, "fused_store_latent_cache"):
        return "xspeedgate_ops has no fused_store_latent_cache"
    if input.dtype is not torch.bfloat16:
        return f"input dtype {input.dtype} is not bfloat16"
    if input.dim() != 2 or input.shape[1] != 512:
        return f"input shape {tuple(input.shape)} is not [num_tokens, 512]"
    if indices.dim() != 1 or indices.dtype not in (torch.int32, torch.int64):
        return "indices must be 1D int32/int64"
    if indices.shape[0] != input.shape[0]:
        return "indices length does not match the input rows"
    if page_size <= 0 or page_size & (page_size - 1):
        return f"page_size={page_size} is not a power of two"
    if cache.dtype is not torch.float16:
        return f"cache dtype {cache.dtype} is not float16"
    if cache.dim() != 2 or not cache.is_contiguous():
        return "cache must be a contiguous 2D fp16 tensor"
    if cache.shape[0] < 1:
        return "cache must have at least one page"
    if cache.shape[1] != page_size * 512:
        return (
            f"cache row is {cache.shape[1]}, the op needs "
            f"page_size*512={page_size * 512}"
        )
    if indices.device != input.device or cache.device != input.device:
        return "input/cache/indices are on different devices"
    return None



_WRITER_IDENTITY_MAPS = {}

def _writer_identity_mapping(device, capacity):
    key = (str(device), capacity)
    mapping = _WRITER_IDENTITY_MAPS.get(key)
    if mapping is None:
        if capacity >= 2**31:
            raise ValueError("identity mapping requires capacity < 2**31")
        mapping = torch.arange(capacity + 1, device=device, dtype=torch.int32)
        mapping[-1:].zero_()
        _WRITER_IDENTITY_MAPS[key] = mapping
    return mapping

@register_jit_op(
    "sglang.kernels.ops.attention.dsv4.attn", "fused_store_cache"
)
def fused_store_cache_kunlun(
    input: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    *,
    page_size: int,
    type: str,
    layout=None,
    freqs_cis: Optional[torch.Tensor] = None,
) -> None:
    """Fused FP8 quantize + paged scatter for the DeepSeek-V4 caches.

    Torch transcription of `triton_fused_store_flashmla` (the HIP reference for
    the JIT `store.cuh` kernel this replaces on XPU). MLA slot layout per page:
    `page_size` slots of 576 bytes (448 fp8 nope + 128 bytes bf16 rope) followed
    by `page_size` 8-byte scale rows holding one UE8M0 exponent per 64-wide nope
    tile (7 written, the 8th is padding).

    Chunked over tokens: this runs while the KV pool is already resident (the card
    had ~0.5 GiB free), so the whole `[n, 512]` fp32 upcast and the `n * 64`
    int64 index tensors are built per 4096-token block instead of all at once.
    """
    if type == "indexer":
        raise NotImplementedError(
            "fused_store_cache type='indexer' has no Kunlun implementation; the "
            "V4.1 low-ratio path uses set_index_k_fp4 instead"
        )
    n = input.shape[0]
    if n == 0:
        return
    # Entry probe comes first: xspeedgate's fused_store_flashmla_cache only covers the 584B byte
    # layout branch, while the Kunlun half cache returns early below. To know "whether this path is reached", first
    # check whether the function itself was called and what dtype the cache is.
    if freqs_cis is not None:
        raise NotImplementedError(
            "fused_store_cache(freqs_cis=...) requires already-rotated latent"
        )
    if (
        cache.dtype == torch.int8
        and cache.shape[1] == page_size * dsv4_mixed_kv.STRIDE
    ):
        if input.shape[-1] != (
            dsv4_mixed_kv.NOPE_DIM + dsv4_mixed_kv.ROPE_DIM
        ):
            raise ValueError(
                f"int8 mixed latent cache ({dsv4_mixed_kv.STRIDE} B/token) "
                f"expected {dsv4_mixed_kv.NOPE_DIM + dsv4_mixed_kv.ROPE_DIM} cols"
            )
        import kunlun_ops

        note_op_path(
            "fused_store_cache", "kunlun_ops:quantize_mla_kv_cache_split_v2"
        )
        flat = cache.view(torch.int8).reshape(-1, dsv4_mixed_kv.STRIDE)
        # quantize_mla_kv_cache_split_v2 accepts int32/int64 loc and skips
        # loc < 0 or >= total_tokens in-kernel.  Upstream already maps negative
        # out_loc to 0, so clamp + int32 cast only added two launches.
        loc = indices if indices.is_contiguous() else indices.contiguous()
        kunlun_ops.quantize_mla_kv_cache_split_v2(
            input.to(dsv4_mixed_kv.ROPE_DTYPE).contiguous(),
            loc,
            flat,
            dsv4_mixed_kv.NOPE_DIM,
            dsv4_mixed_kv.ROPE_DIM,
            dsv4_mixed_kv.GROUP_SIZE,
        )
        return
    if cache.dtype in (torch.float16, torch.bfloat16):
        # Kunlun half-cache layout. `DeepSeekV4SingleKVPool` has been hooked on this platform
        # (`hooks/mem_cache/common.py::dsv4_create_buffer_kunlun` /
        # `dsv4_get_bytes_per_token_kunlun`): one page is
        # `page_size * (qk_nope_head_dim + qk_rope_head_dim)` `store_dtype` **elements**,
        # i.e. plain fp16/bf16 latent, not the N-card FlashMLA 584 B/token packing
        # (448 fp8 nope + 7 ue8m0 scale + 1 pad + 128 B bf16 rope). Both sides of XSpeedGate
        # (write `set_k_and_s_v4_with_mapping`, read `compressed_attention`) use this same layout.
        #
        # Writing the FlashMLA byte packing into this buffer was exactly why every CSA2 (ratio 1/2) layer's attention
        # output NaN: the compressed KV pool has only `set_extra_key_buffer_fused` →
        # `set_key_buffer_fused` → here, a single write path; the layout mismatch shows up as rows near
        # the fp16 limit (≈65000) with NaN, then a fully-zero final hidden state and completely uniform logits.
        dim = input.shape[-1]
        num_pages = cache.shape[0]
        assert cache.numel() == num_pages * page_size * dim, (
            f"half-cache page mismatch: cache{tuple(cache.shape)} vs "
            f"page_size={page_size} dim={dim}"
        )
        reason = _fused_store_latent_unsupported(input, cache, indices, page_size)
        if reason is None:
            # XSpeedGate's fp16 scatter-write op: equivalent to the torch advanced indexing below
            # (out-of-range rows are skipped),
            # but avoids the two page/slot int64 tensors and one `input.to(fp16)` intermediate tensor.
            note_op_path("fused_store_cache", "xspeedgate:fused_store_latent_cache")
            torch.ops.xspeedgate_ops.fused_store_latent_cache(
                input.contiguous(), cache, indices.contiguous(), page_size
            )
            return
        # The page pool is already a plain 512-element half cache. Reuse the
        # byte-preserving writer when the BF16-to-FP16 fused writer above does
        # not cover this dtype pair. Keep the original cache-dtype conversion.
        if (
            dim == 512
            and input.ndim == 2
            and input.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and indices.ndim == 1
            and indices.dtype in (torch.int32, torch.int64)
            and indices.numel() == input.shape[0]
            and cache.ndim == 2
            and cache.is_contiguous()
            and input.device == indices.device == cache.device
            and input.is_cuda
            and hasattr(torch.ops.xspeedgate_ops, "set_k_and_s_v4")
        ):
            # Slot 0 is reserved for dummy writes. Never wrap an invalid
            # location into live KV: saturate to [0, capacity], then map the
            # upper sentinel to 0. Valid locations remain unchanged.
            capacity = num_pages * page_size
            loc = indices.reshape(-1).clamp(min=0, max=capacity).contiguous()
            values = input.to(cache.dtype).contiguous()
            if capacity < 2**31 and hasattr(
                torch.ops.xspeedgate_ops, "set_k_and_s_v4_with_mapping"
            ):
                mapping = _writer_identity_mapping(cache.device, capacity)
                torch.ops.xspeedgate_ops.set_k_and_s_v4_with_mapping(
                    cache.view(torch.uint8), loc, mapping, values, page_size
                )
                note_op_path("fused_store_cache", "xspeedgate:set_k_and_s_v4_with_mapping")
            else:
                # Safe compatibility path for wheels without the mapping op.
                loc = loc.to(torch.int64).remainder(capacity)
                torch.ops.xspeedgate_ops.set_k_and_s_v4(
                    cache.view(torch.uint8), loc, values, page_size
                )
                note_op_path("fused_store_cache", "xspeedgate:set_k_and_s_v4")
            return
        note_op_path("fused_store_cache", f"torch half-cache ({reason})")
        loc = indices.to(torch.int64).reshape(-1)
        page = loc // page_size
        slot = loc - page * page_size
        view = cache.view(num_pages, page_size, dim)
        view[page, slot] = input.to(cache.dtype)
        return
    u8 = cache.view(torch.uint8)
    reason = _fused_store_flashmla_unsupported(input, u8, indices, page_size)
    if reason is None:
        # XSpeedGate fuses the fp8 quantize + ue8m0 scales + rope copy into one
        # kernel, writing the same 584 B/token FlashMLA slot layout the torch
        # transcription below builds byte by byte.
        note_op_path("fused_store_cache", "xspeedgate:fused_store_flashmla_cache")
        torch.ops.xspeedgate_ops.fused_store_flashmla_cache(
            input.contiguous(), u8, indices.contiguous(), page_size
        )
        return
    note_op_path("fused_store_cache", f"torch ({reason})")
    flat = u8.reshape(-1)
    bpp = u8.shape[1]
    tile = 64
    slot_bytes = 576
    nope_dim = 448
    scales_per_token = 8
    loc = indices.to(torch.int64).reshape(-1)

    chunk = 4096
    lane = torch.arange(tile, device=flat.device)
    rope_lane = torch.arange(2 * tile, device=flat.device)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        page = loc[start:end] // page_size
        slot = loc[start:end] - page * page_size
        x = input[start:end].to(torch.float32)
        for t in range(nope_dim // tile):
            blk = x[:, t * tile : (t + 1) * tile]
            abs_max = blk.abs().amax(dim=1, keepdim=True)
            scale = torch.maximum(abs_max, torch.full_like(abs_max, 1.0e-8)) / 448.0
            # ceil(log2(scale)) from the exponent bits, exactly (no libm).
            sbits = scale.contiguous().view(torch.int32)
            ceil_log2 = ((sbits >> 23) & 0xFF) - 127 + ((sbits & 0x7FFFFF) != 0).to(
                torch.int32
            )
            inv = torch.exp2(-ceil_log2.to(torch.float32))
            bytes_ = _fp32_to_e4m3_bytes((blk * inv).clamp(-448.0, 448.0))
            base = page * bpp + slot * slot_bytes + t * tile
            flat[(base[:, None] + lane[None, :]).reshape(-1)] = bytes_.reshape(-1)
            ue8m0 = (ceil_log2 + 127).clamp(0, 255).to(torch.uint8).reshape(-1)
            flat[
                page * bpp + page_size * slot_bytes + slot * scales_per_token + t
            ] = ue8m0
        # Rope: a straight bf16 copy at byte 448 of the slot, 128 bytes wide.
        rope = (
            input[start:end, nope_dim:]
            .contiguous()
            .view(torch.uint8)
            .reshape(-1, 2 * tile)
        )
        rbase = page * bpp + slot * slot_bytes + nope_dim
        flat[(rbase[:, None] + rope_lane[None, :]).reshape(-1)] = rope.reshape(-1)


_LAYOUT_INT = {"v4": 0, "v41": 1, "v41_fp4": 2}
_LAYOUT_PLAIN = 3
# `--kv-cache-dtype int8` uses the Kunlun 604 B/token mixed cache
# (`dsv4_mixed_kv`), which upstream labels `v4`. That marker is wrong for this
# pool (584 B/token) and the kernels would silently write 20 B off per token.
# xspeedgate >= 1.7.0+21d7e64 adds layout 4 (MIXED_INT8) for exactly this pool,
# so detect it from the cache itself instead of trusting the marker.
_LAYOUT_MIXED_INT8 = 4


def _low_ratio_layout_int(layout, cache: torch.Tensor, page_size: int) -> int:
    """Map upstream KVLayout enum/str to the XSpeedGate op layout integer.

    A bf16/fp16 cache is the Kunlun half cache, which is `PLAIN` regardless of
    the marker upstream attached (that marker prices the N-card packing).
    An int8/uint8 cache is the 604 B/token MIXED_INT8 pool; upstream still
    reports `v4` for it, so the dtype/width check -- not the marker -- decides.
    """
    if cache.dtype in (torch.bfloat16, torch.float16):
        return _LAYOUT_PLAIN
    if cache.dtype in (torch.int8, torch.uint8):
        expected = int(page_size) * dsv4_mixed_kv.STRIDE
        if int(cache.shape[1]) != expected:
            raise RuntimeError(
                "fused low-ratio compress: int8 cache row width "
                f"{int(cache.shape[1])} != page_size*{dsv4_mixed_kv.STRIDE} "
                f"= {expected}; refusing MIXED_INT8 to avoid the silent "
                "per-token misalignment seen without layout 4"
            )
        return _LAYOUT_MIXED_INT8
    name = str(getattr(layout, "value", layout)).lower()
    if name not in _LAYOUT_INT:
        raise NotImplementedError(
            f"fused low-ratio compress: unsupported KV layout {name!r}"
        )
    return _LAYOUT_INT[name]


def _xsg_low_ratio_op(name: str):
    """Fetch a required low-ratio compress operator from xspeedgate_ops."""
    op = getattr(torch.ops.xspeedgate_ops, name, None)
    if op is None:
        raise RuntimeError(f"xspeedgate_ops.{name} is missing; require >=1.7.0")
    return op


def _bf16_fp16_contig(t: torch.Tensor) -> torch.Tensor:
    """Return a contiguous bf16/fp16 view or cached bf16 cast of weight t."""
    if t.dtype in (torch.bfloat16, torch.float16):
        return t if t.is_contiguous() else t.contiguous()
    cached = getattr(t, "_kunlun_bf16_fp16_contig", None)
    if cached is not None and cached.shape == t.shape:
        return cached
    out = t.to(torch.bfloat16).contiguous()
    try:
        setattr(t, "_kunlun_bf16_fp16_contig", out)
    except Exception:
        pass
    return out


@register_jit_op(
    "sglang.kernels.ops.attention.dsv4.low_ratio_compress",
    "c1_decode_norm_rope_store",
)
def c1_decode_norm_rope_store_kunlun(
    kv_input: torch.Tensor,
    norm_weight: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    k_cache: torch.Tensor,
    *,
    page_size: int,
    layout=None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """RMSNorm + tail RoPE + fake-quant + cache store in one XSpeedGate launch."""
    op = _xsg_low_ratio_op("c1_decode_norm_rope_store")
    layout_int = _low_ratio_layout_int(layout, k_cache, page_size)
    note_op_path("c1_decode_norm_rope_store", "xspeedgate")
    kv_contig = kv_input if kv_input.is_contiguous() else kv_input.contiguous()
    return op(
        kv_contig,
        _bf16_fp16_contig(norm_weight),
        positions,
        out_loc,
        float(eps),
        freqs_cis,
        k_cache,
        int(page_size),
        layout_int,
        out,
    )


@register_jit_op(
    "sglang.kernels.ops.attention.dsv4.low_ratio_compress",
    "c2_decode_norm_rope_store",
)
def c2_decode_norm_rope_store_kunlun(
    kv_input: torch.Tensor,
    kv_state: torch.Tensor,
    norm_weight: torch.Tensor,
    positions: torch.Tensor,
    req: torch.Tensor,
    raw_out_loc: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    k_cache: torch.Tensor,
    *,
    page_size: int,
    ring_size: int,
    draft_len: int = 1,
    layout=None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pair-pool + RMSNorm + tail RoPE + fake-quant + cache store in one launch."""
    op = _xsg_low_ratio_op("c2_decode_norm_rope_store")
    layout_int = _low_ratio_layout_int(layout, k_cache, page_size)
    note_op_path("c2_decode_norm_rope_store", "xspeedgate")
    return op(
        kv_input,
        kv_state,
        _bf16_fp16_contig(norm_weight),
        positions,
        req,
        raw_out_loc,
        float(eps),
        freqs_cis,
        k_cache,
        int(page_size),
        int(ring_size),
        int(draft_len),
        layout_int,
        out,
    )


@register_jit_op(
    "sglang.kernels.ops.attention.dsv4.low_ratio_compress",
    "c2_prefill_norm_rope_store",
)
def c2_prefill_norm_rope_store_kunlun(
    kv_input: torch.Tensor,
    kv_state: torch.Tensor,
    norm_weight: torch.Tensor,
    positions: torch.Tensor,
    req: torch.Tensor,
    raw_out_loc: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    k_cache: torch.Tensor,
    extend_start_loc: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    *,
    page_size: int,
    ring_size: int,
    layout=None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Ratio-2 extend: pair-pool + RMSNorm + RoPE + store + ring writeback."""
    op = _xsg_low_ratio_op("c2_prefill_norm_rope_store")
    layout_int = _low_ratio_layout_int(layout, k_cache, page_size)
    note_op_path("c2_prefill_norm_rope_store", "xspeedgate")
    kv_input = kv_input if kv_input.is_contiguous() else kv_input.contiguous()
    kv_state = kv_state if kv_state.is_contiguous() else kv_state.contiguous()
    positions = positions if positions.is_contiguous() else positions.contiguous()
    req = req if req.is_contiguous() else req.contiguous()
    raw_out_loc = (
        raw_out_loc if raw_out_loc.is_contiguous() else raw_out_loc.contiguous()
    )
    freqs_cis = (
        freqs_cis if freqs_cis.is_contiguous() else freqs_cis.contiguous()
    )
    extend_start_loc = (
        extend_start_loc
        if extend_start_loc.is_contiguous()
        else extend_start_loc.contiguous()
    )
    extend_seq_lens = (
        extend_seq_lens
        if extend_seq_lens.is_contiguous()
        else extend_seq_lens.contiguous()
    )
    return op(
        kv_input,
        kv_state,
        _bf16_fp16_contig(norm_weight),
        positions,
        req,
        raw_out_loc,
        float(eps),
        freqs_cis,
        k_cache,
        extend_start_loc,
        extend_seq_lens,
        int(page_size),
        int(ring_size),
        layout_int,
        out,
    )


@register_jit_op(
    "sglang.kernels.ops.attention.dsv4.fp4_indexer_rope",
    "index_k_norm_rope_pack_store",
)
def index_k_norm_rope_pack_store_kunlun(
    input: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    loc: torch.Tensor,
    cache: torch.Tensor,
    *,
    ratio: int,
) -> None:
    """RMSNorm(128) + grouped tail RoPE(64) + two-stage quant + index-K store."""
    op = _xsg_low_ratio_op("index_k_norm_rope_pack_store")
    note_op_path("index_k_norm_rope_pack_store", "xspeedgate")
    op(
        input,
        _bf16_fp16_contig(norm_weight),
        float(eps),
        freqs_cis,
        positions,
        loc,
        cache,
        int(ratio),
    )

