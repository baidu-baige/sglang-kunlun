"""Plugin hooks for the DeepSeek-V4 FP16/BF16/INT8 paged cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang_kunlun.kernels.dsv4_mixed_kv import (
    GROUP_SIZE as _INT8_GROUP_SIZE,
    NOPE_DIM as _INT8_NOPE_DIM,
    ROPE_DIM as _INT8_ROPE_DIM,
    ROPE_DTYPE as _INT8_ROPE_DTYPE,
    STRIDE as _INT8_STRIDE,
)


@plugin_hook(
    target="sglang.kernels.ops.kvcache.dsv4_main_kv_store.NopeFp8RopeBf16Pack",
    type=HookType.REPLACE,
)
@dataclass
class NopeFp8RopeBf16Pack:
    """Store an unquantized half-precision/INT8 key or the FP8/BF16 split pack."""

    k_nope_fp8: torch.Tensor
    k_rope_bf16: torch.Tensor | None
    scale_k_nope_ue8m0: torch.Tensor | None
    kv_cache_dtype: torch.dtype

    def __post_init__(self):
        if self.kv_cache_dtype in (torch.bfloat16, torch.float16):
            assert self.k_nope_fp8.shape[-1] == 448 + 64
            assert self.k_rope_bf16 is None
            assert self.scale_k_nope_ue8m0 is None
            assert self.k_nope_fp8.dtype is self.kv_cache_dtype
        elif self.kv_cache_dtype == torch.int8:
            assert self.k_nope_fp8.shape[-1] == _INT8_NOPE_DIM + _INT8_ROPE_DIM
            assert self.k_rope_bf16 is None
            assert self.scale_k_nope_ue8m0 is None
            assert self.k_nope_fp8.dtype in (torch.bfloat16, torch.float16)
        else:
            assert self.k_nope_fp8.shape[-1] == 448
            assert self.k_rope_bf16.shape[-1] == 64
            assert self.scale_k_nope_ue8m0.shape[-1] == 7

    def slice_pack(self, _slice: Any) -> "NopeFp8RopeBf16Pack":
        """Return the selected rows while preserving the cache representation."""
        is_half_cache = self.kv_cache_dtype in (
            torch.bfloat16,
            torch.float16,
            torch.int8,
        )
        return NopeFp8RopeBf16Pack(
            k_nope_fp8=self.k_nope_fp8[_slice],
            k_rope_bf16=self.k_rope_bf16[_slice] if not is_half_cache else None,
            scale_k_nope_ue8m0=(
                self.scale_k_nope_ue8m0[_slice] if not is_half_cache else None
            ),
            kv_cache_dtype=self.kv_cache_dtype,
        )


def _set_k_and_s_triton(
    buf: torch.Tensor,
    loc: torch.Tensor,
    nope_fp8_rope_bf16_pack: NopeFp8RopeBf16Pack,
    page_size: int,
):
    """Store an unquantized FP16/BF16 or 604 B INT8 key in the paged cache."""
    k_val = nope_fp8_rope_bf16_pack.k_nope_fp8
    if (
        getattr(nope_fp8_rope_bf16_pack, "kv_cache_dtype", None) == torch.int8
        or (buf.dtype == torch.int8 and buf.shape[1] == page_size * _INT8_STRIDE)
    ):
        import kunlun_ops

        packed = k_val.to(_INT8_ROPE_DTYPE).contiguous()
        flat = buf.view(torch.int8).reshape(-1, _INT8_STRIDE)
        loc_i32 = (
            loc.clamp(min=0, max=flat.shape[0] - 1).to(torch.int32).contiguous()
            if loc.numel()
            else loc.to(torch.int32).contiguous()
        )
        kunlun_ops.quantize_mla_kv_cache_split_v2(
            packed,
            loc_i32,
            flat,
            _INT8_NOPE_DIM,
            _INT8_ROPE_DIM,
            _INT8_GROUP_SIZE,
        )
        return
    assert k_val.dtype in (torch.bfloat16, torch.float16), (
        f"in this kernel, kv dtype is bf16/fp16, got {k_val.dtype}"
    )
    max_valid_loc = buf.shape[0] * page_size - 1
    loc_safe = loc.clamp(min=0, max=max_valid_loc) if loc.numel() else loc
    torch.ops.xspeedgate_ops.set_k_and_s_v4(buf, loc_safe, k_val, page_size)
