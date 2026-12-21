"""kunlun_nsa attention backend"""

from __future__ import annotations

import logging
import dataclasses
import math
import os
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, List, Optional

import logging
import os

import torch

import kunlun_ops
import xspeedgate_ops  # noqa: F401  # registers torch.ops.xspeedgate_ops

# `xspeedgate_ops.sparse_attn_fwd` is registered by *this* extension, not by
# the `xspeedgate_ops` python package: its `__init__` only binds the proxy, the
# schema comes out of the cocopod .so. The `torch.ops.<ns>` proxy is lazy, so
# neither `dir()` nor `hasattr` can tell whether an op exists -- enumerating
# `torch._C._jit_get_all_schemas()` is the only reliable probe. That gives
#   xspeedgate_ops::sparse_attn_fwd(Tensor q, Tensor kv, Tensor indices,
#       float sm_scale, int d_v, Tensor topk_length, Tensor? attn_sink=None)
#       -> Tensor[]
# The import is for the registration side effect only, exactly like the
# `xspeedgate_ops` import above.
import cocopod  # noqa: F401  # registers torch.ops.xspeedgate_ops.sparse_attn_fwd

from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_backend_mtp_precompute import (
    compute_cu_seqlens,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.kernels.ops.attention.dsa.transform_index import (
    transform_index_page_table_decode,
    transform_index_page_table_prefill,
)
try:
    from sglang.srt.layers.attention.dsa.utils import (
        is_dsa_prefill_cp_round_robin_split,
    )

    def _cp_rowwise_split(forward_batch) -> bool:
        """Pre-0.5.23 spelling: the predicate took no per-batch argument."""
        return is_dsa_prefill_cp_round_robin_split()

except ImportError:
    # 0.5.23 renamed the round-robin split to "interleave" (same layout, token
    # i -> rank i % cp_size) and made the predicate per-batch, so the old name
    # is gone. Falling back to False is not harmless: the only call site swaps
    # in the CP-aware q/kv LoD before `sparse_prefill_fwd_opt`, so stuck at
    # False the kernel reads global LoD against rank-local rows. Measured on
    # ERNIE 5.5 (cp2 vs dp8, same 4K request), layer 7 -- the first full-MLA
    # layer this backend serves -- reaches maxrel 9.9e-1 and the served output
    # is empty. `kunlun_deepseek_v4_backend.py` already followed the rename.
    try:
        from sglang.srt.layers.attention.dsa.utils import (
            can_dsa_prefill_cp_interleave as _can_dsa_prefill_cp_interleave,
        )

        def _cp_rowwise_split(forward_batch) -> bool:
            """0.5.23 spelling of the same row-wise CP split."""
            return bool(_can_dsa_prefill_cp_interleave(forward_batch))

    except ImportError:

        def _cp_rowwise_split(forward_batch) -> bool:
            """Neither spelling available: no row-wise CP split on this build."""
            return False


try:
    from sglang.srt.layers.attention.dsa.utils import is_dsa_prefill_cp_in_seq_split
except ImportError:  # dsv4.1 删掉了 DSA prefill-CP 的 in-seq-split 模式

    def is_dsa_prefill_cp_in_seq_split() -> bool:
        """0.5.14 prefill-CP no longer supports in-seq-split.

        Unlike the rename above, this mode really is gone: it was a different
        layout (contiguous per-rank ranges), not a renamed one.
        """
        return False

from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    DeepseekSparseAttnMultiStepBackend,
    DSAIndexerMetadata,
    DSAMetadata,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.spec_info import SpecInput


logger = logging.getLogger(__name__)

# Diagnostic only: under the existing stage-probe switch, verify once per
# (bs, mode) that the CPU-derived host mirrors equal what the device producer
# wrote. The derivation is an inference from `seq_lens_cpu`; if the runner ever
# fills the device buffer from a different tensor, the host and device LODs
# would disagree and the kernel would read the wrong lengths. One D2H per
# (bs, mode), never on the measured path.
_LEN_MIRROR_PROBE = os.environ.get("SGLANG_KUNLUN_PROBE", "0") not in ("", "0")

# --------------------------------------------------------------------------- #
# Native INT8 mixed-cache sparse MLA attention
# --------------------------------------------------------------------------- #
# The 0.5.8 baseline never dequantized the packed rows. When the pool reported
# int8 storage it branched straight to `_native_mixed_attn` -- the same helper
# from both arms, sparse prefill/verify
# (`sgl-kernel/.../attention/nsa_backend.py:1751-1759`) and decode
# (`:2235-2238`) -- and handed the 656 B rows to the vendor op as they are.
#
# Restoring that call is also what puts the three baseline kernels back into
# the torch-profiler trace. All three are launched by ONE host function,
# `xfa::dsa_prefill_with_mixed_cache<float16, int8, bfloat16, float16, float16,
# float, int>` in `torch_xmlir/libxpu_flash_attention.so` (symbol at
# 0x13ffe10; disassembled and its call targets resolved):
#   * `fa_xpu3::dsa_fwd_mixed_cache_multistream_cluster<int8, bfloat16,
#     float16, int>` -- called directly through its PLT entry,
#   * `fa_xpu3::dsa_fwd_multistream_sdnn<float16, ..., float, 0>` -- through the
#     helper at 0x2286ed0,
#   * `fa_xpu3::constant_kl` -- through the fill helper at 0x2e51050.
# The dequant + `sparse_attn_fwd` chain reaches none of them, which is why the
# fresh traces are missing exactly those three.
#
# Two python entry points land on that host function in this image, and 0.5.8
# could use either (`SGLANG_NSA_MIXED_ATTN_IMPL`, `nsa_backend.py:190-214`):
#
#   * `torch.ops.xspeedgate_ops.sparse_mixed_attn_int8` -- 0.5.8's default
#     (`nsa_backend.py:166`). Registered here too, schema
#       (q, kv, indices, out!, max_logits!, lse!, sm_scale, qlod_cpu, qlod_xpu,
#        kvlod_cpu, kvlod_xpu, is_causal, topk, side_stream,
#        max_seq_kv_bound=-1) -> int
#     and `nm -D --undefined-only` on its .so shows it links exactly the two
#     int8/bf16-rope instantiations (q=fp16 and q=bf16) plus
#     `xmlir_rt::getXdnnContext`, i.e. the runtime context that makes it
#     graph-capture safe.
#   * `kunlun_ops.dsa_prefill_with_mixed_cache` -- 0.5.8's `=kunlun` variant
#     (`nsa_backend.py:208`). Same work, different argument order, and no
#     `max_seq_kv_bound`: it derives that scalar from `kvlod_cpu` on the host,
#     so a capture has to be fed an upper-bound host lod
#     (`nsa_backend.py:2091-2110`).
#
# Row layout: both the op's own docstring and the writer agree on
# `[kv_lora_rank(512) int8 nope | 4 fp32 scales (one per 128 nope) |
# rope_head_dim(64) bf16]` = 656 B/token, which is what
# `kunlun_ops.quantize_mla_kv_cache_split` emits and what
# `kernels/mixed_int8_kv.py` documents. The 604 B
# `kv_lora_rank(int8) + rope(TROPE) + n_scale(fp32)` order in the docstring of
# `kunlun_ops.hybrid_attention_with_mixed_cache` belongs to that *other* op
# (DSV4 SWA/CSA, 448+64+7); it takes win/com caches and window/compress
# arguments this model has no use for, and nothing in 0.5.8 ever called it.
# There is no `n_scale_blocks` / `xbf16_label` selector: the rope element type
# is a template parameter of the host function (bfloat16 in every instantiation
# the wrapper links) and the scale tiling follows from the kv_lora_rank
# argument, so the field order is fixed by the instantiation, not by a flag.

_MIXED_ATTN_IMPL = None  # ("xspeed"|"kunlun"|"none", op) -- resolved once
_MIXED_ATTN_SIDE_STREAMS: dict = {}  # device index -> persistent side stream
_MIXED_ATTN_BOUND_KVLODS: dict = {}  # (rows, topk) -> capture-time host lod
_MIXED_ATTN_FALLBACK_LOGGED = False


def _resolve_mixed_attn_impl():
    """Resolve the native mixed-cache op once. ``(kind, None)`` means none."""
    global _MIXED_ATTN_IMPL
    if _MIXED_ATTN_IMPL is None:
        # A C++ extension registers its schemas when it is *imported*, not when
        # it is installed -- so the probe below answers "has anything imported
        # `xspeedgate_ops` yet", not "does the wheel contain the op". Measured
        # on this box: before `import xspeedgate_ops` the schema set has zero
        # `xspeedgate_ops::` entries, after it has 256. If the plugin happened
        # to reach this resolver before any other module imported the package,
        # it would silently pick the dequant fallback and cost 3.5x decode
        # throughput with no error. Import it here so the answer depends on the
        # wheel, not on import order.
        try:
            import xspeedgate_ops  # noqa: F401
        except Exception:  # noqa: BLE001 - absent wheel is a legitimate state
            pass
        # `torch.ops.<ns>` is a lazy proxy, so neither `dir()` nor `hasattr`
        # can answer "is this op registered" -- enumerating the schemas is the
        # only reliable probe (same note as `sparse_attn_fwd` at the top of
        # this file).
        names = {schema.name for schema in torch._C._jit_get_all_schemas()}
        has_xspeed = "xspeedgate_ops::sparse_mixed_attn_int8" in names
        has_kunlun = hasattr(kunlun_ops, "dsa_prefill_with_mixed_cache")
        # Both entry points land on the same vendor host function
        # (`xfa::dsa_prefill_with_mixed_cache`); the wheel only carries the
        # wrapper. The `kunlun` arm was measured and returns NOT_IMPLEMENT at
        # this model's decode shape, so it is not a substitute.
        want = os.environ.get("SGLANG_NSA_MIXED_ATTN_IMPL", "auto").strip().lower()
        if want not in ("auto", "xspeed", "kunlun", "none"):
            logger.warning(
                "sglang-kunlun: SGLANG_NSA_MIXED_ATTN_IMPL=%r is not one of "
                "auto/xspeed/kunlun/none; treating it as auto.",
                want,
            )
            want = "auto"
        if want == "none":
            _MIXED_ATTN_IMPL = ("none", None)
        elif want == "kunlun" and has_kunlun:
            _MIXED_ATTN_IMPL = ("kunlun", kunlun_ops.dsa_prefill_with_mixed_cache)
        elif want == "xspeed" and has_xspeed:
            _MIXED_ATTN_IMPL = (
                "xspeed",
                torch.ops.xspeedgate_ops.sparse_mixed_attn_int8,
            )
        elif has_xspeed:
            if want != "auto":
                logger.warning(
                    "sglang-kunlun: SGLANG_NSA_MIXED_ATTN_IMPL=%s is "
                    "unavailable; falling back to xspeed.",
                    want,
                )
            _MIXED_ATTN_IMPL = (
                "xspeed",
                torch.ops.xspeedgate_ops.sparse_mixed_attn_int8,
            )
        elif has_kunlun:
            _MIXED_ATTN_IMPL = (
                "kunlun",
                kunlun_ops.dsa_prefill_with_mixed_cache,
            )
        else:
            _MIXED_ATTN_IMPL = ("none", None)
        # Say which branch won, once per process. Without this the only signal
        # that the fast path was skipped is a warning that fires from the *call*
        # site, which reads like "neither library has it" even when the real
        # reason is that the wheel was rebuilt without the operator.
        logger.info(
            "sglang-kunlun: DSA decode attention implementation = %s "
            "(requested %s; xspeedgate_ops::sparse_mixed_attn_int8 "
            "registered: %s, kunlun_ops.dsa_prefill_with_mixed_cache: %s)",
            _MIXED_ATTN_IMPL[0],
            want,
            has_xspeed,
            has_kunlun,
        )
    return _MIXED_ATTN_IMPL


def _mixed_attn_side_stream(device: torch.device) -> torch.cuda.Stream:
    """Persistent non-default side stream for one device.

    The op is multi-stream only ("仅支持多流版本, side_stream 需外部管理" in the
    vendor docstring) and dispatches part of its work onto the handle it is
    given. 0.5.8 kept one pair alive per device rather than creating one per
    call (`nsa_backend.py:229-238`): a fresh stream per call would be recorded
    into every captured graph.
    """
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    stream = _MIXED_ATTN_SIDE_STREAMS.get(index)
    if stream is None:
        stream = torch.cuda.Stream(device=index)
        _MIXED_ATTN_SIDE_STREAMS[index] = stream
    return stream


def _mixed_attn_bound_kvlod(rows: int, topk: int) -> torch.Tensor:
    """Capture-time upper-bound host kv lod, one ``topk``-long segment per row.

    Only `kunlun_ops.dsa_prefill_with_mixed_cache` needs this: it reads the
    batch's kv total off `kvlod_cpu` on the host, and under capture that scalar
    is baked into the recorded launch, so the warmup batch's (short) real lod
    would under-plan every replay. Each row's count is
    ``min(valid_kv_len, topk) <= topk``, so ``rows * topk`` bounds it. The
    device lod stays the real one, which is what the kernel reads per row
    (`nsa_backend.py:217-226`, `:2091-2110`).
    """
    cpu = _MIXED_ATTN_BOUND_KVLODS.get((rows, topk))
    if cpu is None:
        cpu = (torch.arange(0, rows + 1, dtype=torch.int32) * int(topk)).contiguous()
        _MIXED_ATTN_BOUND_KVLODS[(rows, topk)] = cpu
    return cpu


def _log_mixed_attn_fallback(reason: str) -> None:
    """Warn once that the packed rows are being dequantized instead."""
    global _MIXED_ATTN_FALLBACK_LOGGED
    if _MIXED_ATTN_FALLBACK_LOGGED:
        return
    _MIXED_ATTN_FALLBACK_LOGGED = True
    logger.warning(
        "sglang-kunlun: native INT8 mixed-cache attention unusable (%s); "
        "falling back to dequant + xspeedgate_ops.sparse_attn_fwd. That costs "
        "one dense copy of the whole KV table per layer per forward, and the "
        "torch-profiler trace will then lack fa_xpu3::constant_kl, "
        "fa_xpu3::dsa_fwd_mixed_cache_multistream_cluster and "
        "fa_xpu3::dsa_fwd_multistream_sdnn.",
        reason,
    )


_PAGED_TOPK_PATH_SEEN: set = set()
_PAGED_TOPK_FUSED_DISABLED = False
_PAGED_TOPK_SELFCHECK_DONE = False
_MIRROR_COALESCE_LOGGED = False

_DSA_GATHER_MULTISTREAM_ENV = "XPU_DSA_USE_GATHER_MULTISTREAM"
_DSA_GATHER_STREAMS: dict[torch.device, tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}


def _mark_fused_disabled(reason):
    """Disable the fused path for good and log why."""
    global _PAGED_TOPK_FUSED_DISABLED
    if not _PAGED_TOPK_FUSED_DISABLED:
        _PAGED_TOPK_FUSED_DISABLED = True
        logger.warning("ERNIE55 paged topk: fused path disabled (%s), falling back to torch", reason)


def _capturing() -> bool:
    """True while the decode cuda graph is being captured."""
    try:
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        return bool(get_is_capture_mode())
    except Exception:  # noqa: BLE001
        return False


def _gather_multistream_enabled() -> bool:
    """Return whether XPU_DSA_USE_GATHER_MULTISTREAM is enabled.

    libxops_blocks only allocates the 90 MiB L3 buffer when the env var is
    literally "1", whereas XFA parses other truthy strings such as "true".
    Reject ambiguous values so the two layers never disagree.
    """
    val = os.environ.get(_DSA_GATHER_MULTISTREAM_ENV)
    if val is None or val == "" or val.lower() in ("0", "false"):
        return False
    if val == "1":
        return True
    raise RuntimeError(
        f"{_DSA_GATHER_MULTISTREAM_ENV}={val!r} is unsupported: "
        "set '1' to enable dual-stream gather or '0'/unset to disable."
    )


def _get_dsa_gather_streams(device: torch.device):
    """Return a cached pair of distinct non-default streams for gather/SDNN overlap."""
    streams = _DSA_GATHER_STREAMS.get(device)
    if streams is None:
        main_stream = torch.cuda.Stream(device=device)
        side_stream = torch.cuda.Stream(device=device)
        main_handle = main_stream.cuda_stream
        side_handle = side_stream.cuda_stream
        if main_handle == 0 or side_handle == 0 or main_handle == side_handle:
            raise RuntimeError(
                "sparse_prefill_fwd_opt multistream requires two distinct non-default "
                f"streams, got main_stream={main_handle}, side_stream={side_handle} "
                "(check XPU_USE_DEFAULT_CTX)."
            )
        streams = (main_stream, side_stream)
        _DSA_GATHER_STREAMS[device] = streams
    return streams


def sparse_prefill_fwd_opt_kunlun(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    max_logits: torch.Tensor,
    lse: torch.Tensor,
    sm_scale: float,
    *,
    qlod_cpu: Optional[torch.Tensor] = None,
    qlod_xpu: Optional[torch.Tensor] = None,
    kvlod_cpu: Optional[torch.Tensor] = None,
    kvlod_xpu: Optional[torch.Tensor] = None,
    is_causal: bool = True,
    op=None,
):
    """Call ``kunlun_ops.sparse_prefill_fwd_opt``, bridging dual streams when enabled.

    When ``XPU_DSA_USE_GATHER_MULTISTREAM=1``, XFA unconditionally enters the
    producer-consumer dual-stream kernel (Cluster KV gather on ``main_stream``
    and SDNN attention on ``side_stream``), so every call in the process must
    run on two distinct non-default streams and satisfy XFA's preconditions.
    """
    native_op = kunlun_ops.sparse_prefill_fwd_opt if op is None else op
    call_kwargs = dict(
        q=q,
        kv=kv,
        indices=indices,
        out=out,
        max_logits=max_logits,
        lse=lse,
        sm_scale=sm_scale,
        is_causal=is_causal,
        qlod_cpu=qlod_cpu,
        qlod_xpu=qlod_xpu,
        kvlod_cpu=kvlod_cpu,
        kvlod_xpu=kvlod_xpu,
    )
    if not _gather_multistream_enabled():
        return native_op(**call_kwargs)

    topk = int(indices.shape[-1])
    if topk % 2 != 0:
        raise RuntimeError(
            f"sparse_prefill_fwd_opt multistream requires even topk, got {topk}."
        )

    main_stream, side_stream = _get_dsa_gather_streams(q.device)
    caller_stream = torch.cuda.current_stream(q.device)

    main_stream.wait_stream(caller_stream)
    side_stream.wait_stream(main_stream)
    try:
        with torch.cuda.stream(main_stream):
            rc = native_op(**call_kwargs, side_stream=side_stream.cuda_stream)
    finally:
        for tensor in (q, kv, indices, out, max_logits, lse, qlod_xpu, kvlod_xpu):
            if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                tensor.record_stream(main_stream)
                tensor.record_stream(side_stream)
        main_stream.wait_stream(side_stream)
        caller_stream.wait_stream(main_stream)
    return rc


def _selfcheck_fused(dst, score, lengths, src_page_table, topk, cu_seqlens_q):
    """Replace a mismatching fused result with the Torch reference in place."""
    global _PAGED_TOPK_SELFCHECK_DONE
    _PAGED_TOPK_SELFCHECK_DONE = True
    try:
        ref = _paged_topk_transform(
            score, lengths, src_page_table, topk, cu_seqlens_q, _force_torch=True
        )
        bad = 0
        for actual_row, reference_row in zip(dst.tolist(), ref.tolist()):
            valid_count = len(reference_row) - reference_row.count(-1)
            if (
                sorted(actual_row[:valid_count]) != sorted(reference_row[:valid_count])
                or any(slot != -1 for slot in actual_row[valid_count:])
            ):
                bad += 1
        if bad:
            _mark_fused_disabled("selfcheck mismatch on %d/%d rows" % (bad, dst.shape[0]))
            dst.copy_(ref)
        else:
            logger.warning(
                "ERNIE55 paged topk selfcheck passed (rows=%s topk=%s width=%s table_width=%s)",
                dst.shape[0], topk, score.shape[1], src_page_table.shape[1],
            )
    except Exception as exc:
        _mark_fused_disabled("selfcheck itself raised " + repr(exc)[:140])
        raise


def _paged_topk_transform(
    score: torch.Tensor,
    lengths: torch.Tensor,
    src_page_table: torch.Tensor,
    topk: int,
    cu_seqlens_q: Optional[torch.Tensor],
    *,
    fast_path: bool = True,
    out: Optional[torch.Tensor] = None,
    _force_torch: bool = False,
) -> torch.Tensor:
    """Pick the top-k scored positions and map them to page-1 cache slots.

    Torch port of the fused paged top-k transform. ``xspeedgate_ops.topk_transform``
    requires ``src_page_table`` to be at least as wide as the score, but on 0.5.14
    the score width is page aligned (``page_table_64.shape[1] * page_size``) while
    the page-1 table is exactly ``max_seqlen_k`` wide, so that contract no longer
    holds. Positions are returned in ascending order (the selected *set* is what
    the sparse attention consumes) with ``-1`` padding.
    """
    rows, width = score.shape
    device = score.device
    table_width = src_page_table.shape[1]

    # KUNLUN_PERF: prefer the fused xspeedgate topk, which does top-K search, length
    # masking and page-table mapping in one op with no [rows, width] torch temporaries
    # (the torch port below costs 615 ms / 20 steps, 20% of device time). Guarded at
    # runtime, falls back to torch when the contract does not hold, one log line per
    # outcome. The score is narrowed to table_width first: the tail columns are page
    # padding with no legal position (all seq_len <= table_width) and the fused op only
    # scans the first seq_lens[row] columns. Cost then follows the actual sequence
    # length instead of the context_length-sized buffer width.
    # Disable with ERNIE55_FUSED_PAGED_TOPK=0.
    _score_fused = score[:, :table_width] if width > table_width else score
    _fused_ok = (
        not _force_torch
        and os.environ.get("ERNIE55_FUSED_PAGED_TOPK", "1") != "0"
        and not _PAGED_TOPK_FUSED_DISABLED
        and src_page_table.shape[0] == rows
        and table_width >= _score_fused.shape[1]
        and hasattr(torch.ops.xspeedgate_ops, "topk_transform")
    )
    _key = (bool(_fused_ok), rows == src_page_table.shape[0], table_width >= width, fast_path)
    if _key not in _PAGED_TOPK_PATH_SEEN:
        _PAGED_TOPK_PATH_SEEN.add(_key)
        logger.warning(
            "ERNIE55 paged topk path=%s rows=%s width=%s table_width=%s topk=%s lengths_dtype=%s fast_path=%s",
            "xspeedgate_fused" if _fused_ok else "torch",
            rows, width, table_width, topk, lengths.dtype, fast_path,
        )
    if _fused_ok:
        dst_page_table = (
            score.new_full((rows, topk), -1, dtype=torch.int32)
            if out is None else out
        )
        _sf = _score_fused if _score_fused.is_contiguous() else _score_fused.contiguous()
        fused_lengths = lengths.clamp(max=_sf.shape[1]).to(torch.int32)
        try:
            torch.ops.xspeedgate_ops.topk_transform(
                _sf,
                fused_lengths,
                src_page_table,
                dst_page_table,
                topk,
                None,
                1,      # page_size: this path's page table is already page-1 cache slots
                fast_path,
                enable_spf=True,
            )
        except Exception as exc:  # shape not accepted: fall back to torch for good
            _mark_fused_disabled("topk_transform raised: " + repr(exc)[:160])
            return _paged_topk_transform(
                score, lengths, src_page_table, topk, cu_seqlens_q,
                fast_path=fast_path, out=out, _force_torch=True,
            )
        # Never under capture: the reference path's kernels would be recorded into the
        # graph and replayed every step. The int64 probe caught exactly that -- a
        # [rows, context] masked_fill + topk + sort baked into one decode bucket.
        if not _PAGED_TOPK_SELFCHECK_DONE and not _capturing():
            _selfcheck_fused(
                dst_page_table, _sf, fused_lengths, src_page_table, topk, cu_seqlens_q
            )
        return dst_page_table

    # KUNLUN_PERF: the torch path used to build an int64 [rows, width] mask and gather
    # through it; aten::lt alone cost 512 ms / 20 steps (17% of device time). Compare in
    # int32 and derive selected_valid on [rows, k] directly (k=2048 vs width~32k).
    # Element-wise equivalent on the selected set. Disable with ERNIE55_INT32_TOPK_MASK=0.
    if os.environ.get("ERNIE55_INT32_TOPK_MASK", "1") != "0":
        positions = torch.arange(width, device=device, dtype=torch.int32)
        lengths_i32 = lengths.to(torch.int32)
        valid = positions.unsqueeze(0) < lengths_i32.unsqueeze(1)
        k = min(topk, width)
        selected = score.masked_fill(~valid, float("-inf")).topk(k, dim=1).indices
        selected, _ = selected.sort(dim=1)
        selected_valid = selected.to(torch.int32) < lengths_i32.unsqueeze(1)
    else:
        positions = torch.arange(width, device=device)
        valid = positions.unsqueeze(0) < lengths.unsqueeze(1)
        k = min(topk, width)
        selected = score.masked_fill(~valid, float("-inf")).topk(k, dim=1).indices
        selected, _ = selected.sort(dim=1)
        selected_valid = valid.gather(1, selected)

    if src_page_table.shape[0] == rows:
        table = src_page_table
    else:
        # Prefill/verify feed one score row per query token while the page table
        # keeps one row per request; cu_seqlens_q carries that mapping.
        assert (
            cu_seqlens_q is not None
        ), "paged topk transform needs cu_seqlens_q to map tokens to requests"
        q_lens = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).to(torch.int64)
        row_index = torch.repeat_interleave(
            torch.arange(q_lens.shape[0], device=device), q_lens
        )
        table = src_page_table[row_index]

    slots = table.gather(1, selected.clamp(max=table_width - 1))
    slots = torch.where(selected_valid, slots, -torch.ones_like(slots))
    if k < topk:
        slots = torch.nn.functional.pad(slots, (0, topk - k), value=-1)
    if out is not None:
        out.copy_(slots)
        return out
    return slots.to(torch.int32)


@dataclass(frozen=True)
class KunlunDSAMetadata(DSAMetadata):
    """DSAMetadata + Kunlun specific ``cum_q_lod`` and host mirrors.

    The Kunlun kernels take both the device and the host copy of the lod/seqlen
    tensors, so the host copies are materialized once per forward batch here
    instead of once per layer.
    """

    # Cumulative q lengths in *token* space (upstream ``cu_seqlens_q`` is in
    # expanded/per-token space for verify/draft-extend).
    cum_q_lod: Optional[torch.Tensor] = None
    aligned_graph_topk: bool = False

    # (host mirror attribute, device field) pairs.
    _MIRRORED = (
        ("cache_seqlens_int32_cpu", "cache_seqlens_int32"),
        ("cu_seqlens_q_cpu", "cu_seqlens_q"),
        ("cu_seqlens_k_cpu", "cu_seqlens_k"),
        ("dsa_seqlens_expanded_cpu", "dsa_seqlens_expanded"),
        ("dsa_cu_seqlens_q_cpu", "dsa_cu_seqlens_q"),
        ("dsa_cu_seqlens_k_cpu", "dsa_cu_seqlens_k"),
        ("cum_q_lod_cpu", "cum_q_lod"),
    )

    def __post_init__(self):
        """Materialize the host mirrors used by the Kunlun kernels.

        Build them through the coalesced path as well, so a mirror's storage is
        decided once here and never moves: the graph records these host pointers,
        and swapping them on the first refresh would leave it reading a freed
        buffer.
        """
        for host_name, _dev_name in self._MIRRORED:
            object.__setattr__(self, host_name, None)
        if self._refresh_coalesced():
            return
        for host_name, dev_name in self._MIRRORED:
            dev = getattr(self, dev_name, None)
            object.__setattr__(self, host_name, None if dev is None else dev.cpu())

    def refresh_host_mirrors(self, *, fixed_query_lod: bool = False) -> None:
        """Update the host mirrors in place, keeping their storage stable.

        The graph was recorded against these host buffers, so copy into the
        existing storage and reallocate only when shape/dtype changes.

        One ``host.copy_(dev)`` per mirror, not a staged transfer. The staged
        form this replaces (seven device-to-device packs into one buffer per
        dtype, one pinned D2H each, then a single
        ``current_stream().synchronize()``) was written for bs 8; at the batch
        this cell actually decodes it is slower, because the packing costs more
        launches than the seven small reads it saves. Measured at the two
        operating shapes with ``test/test_decode_host_segments.py``
        (us per call, three calls per decode step):

            bs=2  staged 230.1 | 7x .cpu() 172.4 | 7x copy_ 126.1
            bs=3  staged 219.6 | 7x .cpu() 168.3 | 7x copy_ 124.5

        i.e. 0.69 -> 0.38 ms/step at bs=2 and 0.66 -> 0.37 at bs=3. The
        ``.cpu()`` variant is the middle column: it allocates a host tensor per
        mirror and then copies it into the recorded buffer, so it pays an extra
        allocation this form does not.
        """

        # ERNIE 5.5 decode (7d9af27): one coalesced D2H for all mirrors first;
        # per-tensor ``copy_`` remains the fallback (mixed dtypes / layout change
        # / ERNIE55_COALESCE_MIRRORS=0).
        if self._refresh_coalesced():
            return
        pairs = self._mirror_pairs(fixed_query_lod=fixed_query_lod)
        if pairs is None:
            # Shapes/dtypes changed (or a mirror had to be reallocated); the
            # mirrors are already up to date in that case.
            return
        for host, dev in pairs:
            host.copy_(dev)


    def _refresh_coalesced(self) -> bool:
        """One D2H for every mirror instead of one per tensor.

        Seven small transfers cost seven times the fixed latency: measured 221 us
        each, 1.55 ms/step out of graph, for a few hundred bytes of payload. Stage
        the device tensors into one buffer, copy once, and expose each mirror as a
        view of the same host buffer so the pointers the graph recorded stay put.
        Returns False (caller falls back to per-tensor copies) when the mirrors do
        not share a dtype or the layout changed.
        """
        if os.environ.get("ERNIE55_COALESCE_MIRRORS", "1") == "0":
            return False
        plan, total, dtype = [], 0, None
        for host_name, dev_name in self._MIRRORED:
            dev = getattr(self, dev_name, None)
            if dev is None:
                continue
            if dtype is None:
                dtype = dev.dtype
            elif dev.dtype != dtype:
                return False
            if not dev.is_contiguous():
                return False
            plan.append((host_name, dev, total, dev.numel(), tuple(dev.shape)))
            total += dev.numel()
        if not plan:
            return True
        key = (dtype, total, tuple((p[0], p[2], p[4]) for p in plan))
        if getattr(self, "_mirror_key", None) != key:
            dev0 = plan[0][1]
            object.__setattr__(
                self, "_mirror_stage", torch.empty(total, dtype=dtype, device=dev0.device)
            )
            try:
                host_flat = torch.empty(total, dtype=dtype, pin_memory=True)
            except Exception:  # noqa: BLE001  # pinned host memory is optional
                host_flat = torch.empty(total, dtype=dtype)
            object.__setattr__(self, "_mirror_host", host_flat)
            object.__setattr__(self, "_mirror_key", key)
            for host_name, _dev, off, numel, shape in plan:
                object.__setattr__(
                    self, host_name, self._mirror_host[off : off + numel].view(shape)
                )
        stage = self._mirror_stage
        for _host_name, dev, off, numel, _shape in plan:
            stage[off : off + numel].copy_(dev.reshape(-1))
        self._mirror_host.copy_(stage)
        global _MIRROR_COALESCE_LOGGED
        if not _MIRROR_COALESCE_LOGGED:
            _MIRROR_COALESCE_LOGGED = True
            # setproctitle wipes /proc/<pid>/environ for the schedulers, so the only
            # reliable readback of this path is a line in the server log.
            print(
                "[ERNIE55] dsa host mirrors coalesced: %d tensors -> 1 D2H (%d elems %s)"
                % (len(plan), total, dtype),
                flush=True,
            )
        return True

    def refresh_host_lengths_from_cpu(
        self, seq_lens_cpu, forward_mode, num_draft_tokens, index_topk
    ) -> bool:
        """Derive this replay's host lengths from its current padded CPU input.

        Only fixed graph layouts with index_kpool <= 1 may use this method.
        Device metadata still gets updated by the normal producer. No device
        tensor is read here, and every host destination keeps its storage.
        """
        if seq_lens_cpu is None or seq_lens_cpu.device.type != "cpu":
            return False
        seq = seq_lens_cpu.to(dtype=torch.int32)
        if forward_mode.is_decode_or_idle():
            cache = expanded = seq
        elif forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2():
            if num_draft_tokens <= 0:
                return False
            offsets = torch.arange(1, num_draft_tokens + 1, dtype=torch.int32)
            if forward_mode.is_target_verify():
                cache = seq + num_draft_tokens
                expanded = (seq[:, None] + offsets).reshape(-1)
            else:
                cache = seq
                expanded = (
                    seq[:, None] - num_draft_tokens + offsets
                ).clamp(min=0).reshape(-1)
        else:
            return False
        capped = expanded.clamp(max=index_topk)
        # The two prefix sums are as long as their own input: in decode both
        # are `bs`, but in target-verify / draft-extend `expanded` has
        # `bs * num_draft_tokens` rows, so one shape cannot serve both. (The
        # first cut of this used `cache`'s length for both; the shipped-helper
        # gate in `test/check_shipped_helpers.py` caught it.)
        cu_shape = (cache.shape[0] + 1,)
        dsa_cu_shape = (capped.shape[0] + 1,)
        # The two prefix sums are written straight into their destinations:
        # each is one longer than its input by a leading zero, which the
        # `torch.cat` form this replaces built with a fresh allocation plus a
        # copy. Measured at the two decode shapes
        # (`test/test_decode_host_segments.py`): a four-call step 250-265 us
        # before, and this form removes two of the eight launches each call
        # issues. The lean form is byte-exact at both shapes.
        updates = (
            ("cache_seqlens_int32_cpu", cache, cache.shape),
            ("dsa_seqlens_expanded_cpu", expanded, expanded.shape),
            ("cu_seqlens_k_cpu", cache, cu_shape),
            ("dsa_cu_seqlens_k_cpu", capped, dsa_cu_shape),
        )
        # Validate every destination before touching any of them: a different
        # layout must fall back to the device producer's mirrors as a whole.
        if any(
            (host := getattr(self, name, None)) is None
            or host.device.type != "cpu"
            or tuple(host.shape) != tuple(shape)
            for name, _, shape in updates
        ):
            return False
        for name, values, _ in updates[:2]:
            getattr(self, name).copy_(values)
        for name, src, _ in updates[2:]:
            dst = getattr(self, name)
            dst[0].zero_()
            torch.cumsum(src, dim=0, dtype=torch.int32, out=dst[1:])
        return True

    def _mirror_pairs(self, *, fixed_query_lod: bool = False):
        """Return the cached ``(host, dev)`` list, rebuilding when shapes change.

        Returns ``None`` when a rebuild happened: the rebuild path already
        refreshed every mirror, so the caller is done. The signature includes
        each device tensor's ``data_ptr`` so a producer that swaps a buffer
        (rather than writing into it) invalidates the list.
        """
        mirrored = tuple(
            (host_name, dev_name)
            for host_name, dev_name in self._MIRRORED
            if not fixed_query_lod
            or dev_name not in ("cu_seqlens_q", "dsa_cu_seqlens_q", "cum_q_lod")
        )
        signature = tuple(
            None if (dev := getattr(self, dev_name, None)) is None
            else (dev_name, tuple(dev.shape), dev.dtype, dev.data_ptr())
            for _, dev_name in mirrored
        )
        cached = getattr(self, "_mirror_staging", None)
        if cached is not None and cached[0] == signature:
            return cached[1]

        pairs = []
        for host_name, dev_name in mirrored:
            dev = getattr(self, dev_name, None)
            if dev is None:
                object.__setattr__(self, host_name, None)
                continue
            host = getattr(self, host_name, None)
            if host is None or host.shape != dev.shape or host.dtype != dev.dtype:
                host = dev.cpu()
                object.__setattr__(self, host_name, host)
            else:
                host.copy_(dev)
            pairs.append((host, dev))
        object.__setattr__(self, "_mirror_staging", (signature, pairs))
        return None


@dataclass(frozen=True)
class KunlunDSAIndexerMetadata(DSAIndexerMetadata):
    """Indexer metadata exposing the host mirrors and the Kunlun topk kernel.

    ``attn_metadata`` is always a :class:`KunlunDSAMetadata` here; it is not
    re-declared because giving it a default would break the dataclass field
    ordering inherited from upstream.
    """

    topk_window: int = 0
    graph_scores_workspace: Optional[torch.Tensor] = None

    def topk_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        """Return the eligible prefix lengths after excluding the sliding window."""
        if self.topk_window:
            return (lengths - self.topk_window).clamp_min(0)
        return lengths

    def get_seqlens_expanded_cpu(self) -> torch.Tensor:
        """Host mirror of ``dsa_seqlens_expanded``."""
        return self.attn_metadata.dsa_seqlens_expanded_cpu

    def get_cu_seqlens_k_cpu(self) -> torch.Tensor:
        """Host mirror of ``cu_seqlens_k``."""
        return self.attn_metadata.cu_seqlens_k_cpu

    def get_cu_seqlens_k(self) -> torch.Tensor:
        """Device ``cu_seqlens_k`` (used by the ragged prefill top-k path)."""
        return self.attn_metadata.cu_seqlens_k

    def get_cu_seqlens_q(self) -> torch.Tensor:
        """Device ``cu_seqlens_q``."""
        return self.attn_metadata.cu_seqlens_q

    def get_cu_seqlens_q_cpu(self) -> torch.Tensor:
        """Host mirror of ``cu_seqlens_q``."""
        return self.attn_metadata.cu_seqlens_q_cpu

    def get_seqlens_int32_cpu(self) -> torch.Tensor:
        """Host mirror of ``cache_seqlens_int32``."""
        return self.attn_metadata.cache_seqlens_int32_cpu

    def is_aligned_paged_topk(self, width: int, page_table: torch.Tensor) -> bool:
        """Check whether this call can consume scores without column slicing."""
        return (
            self.attn_metadata.aligned_graph_topk
            and width == page_table.shape[1]
        )

    def paged_topk_lengths(self, lengths: torch.Tensor, aligned_layout: bool):
        """Keep alignment padding outside the valid TopK range."""
        if aligned_layout:
            return lengths.clamp(max=self.attn_metadata.max_seq_len_k)
        return lengths

    def run_paged_topk(
        self, score, lengths, page_table, topk, cu_seqlens_q, *,
        aligned_layout: bool, out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Dispatch the shared kernel with the layout's TopK mode."""
        return _paged_topk_transform(
            score, lengths, page_table, topk, cu_seqlens_q,
            fast_path=not aligned_layout, out=out,
        )

    def topk_transform(
        self,
        logits: torch.Tensor,
        topk: int,
        ks: Optional[torch.Tensor] = None,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        ke_offset: Optional[torch.Tensor] = None,
        batch_idx_list: Optional[List[int]] = None,
        topk_indices_offset_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Same control flow as upstream; the PAGED branch runs the Kunlun kernel.

        Upstream 0.5.14 delegates the whole body to ``DSATopKBackend``. That enum is
        closed, so the Kunlun fused kernel is injected here instead.
        """
        if topk_indices_offset_override is not None:
            cu_topk_indices_offset = topk_indices_offset_override
            cu_seqlens_q_topk = None
        elif cu_seqlens_q is not None:
            cu_seqlens_q = cu_seqlens_q.to(torch.int32)
            cu_seqlens_q_topk = compute_cu_seqlens(cu_seqlens_q)
            cu_topk_indices_offset = torch.repeat_interleave(
                cu_seqlens_q_topk[:-1],
                cu_seqlens_q,
            )
        else:
            cu_seqlens_q_topk = self.attn_metadata.cu_seqlens_q
            cu_topk_indices_offset = self.attn_metadata.topk_indices_offset

        if ke_offset is not None:
            seq_lens_topk = ke_offset
        else:
            seq_lens_topk = self.get_seqlens_expanded()
        seq_lens_topk = self.topk_lengths(seq_lens_topk)

        if batch_idx_list is not None:
            page_table_size_1 = self.attn_metadata.page_table_1[batch_idx_list]
        else:
            page_table_size_1 = self.attn_metadata.page_table_1

        if not envs.SGLANG_DSA_FUSE_TOPK.get() or self.force_unfused_topk:
            return self.topk_backend.topk_func(
                logits, seq_lens_topk, topk, row_starts=ks
            )
        if self.topk_transform_method == TopkTransformMethod.PAGED:
            aligned_layout = self.is_aligned_paged_topk(logits.shape[1], page_table_size_1)
            return self.run_paged_topk(
                logits, self.paged_topk_lengths(seq_lens_topk, aligned_layout),
                page_table_size_1, topk, cu_seqlens_q_topk,
                aligned_layout=aligned_layout,
            )
        if self.topk_transform_method == TopkTransformMethod.RAGGED:
            from sgl_kernel import fast_topk_transform_ragged_fused

            return fast_topk_transform_ragged_fused(
                score=logits,
                lengths=seq_lens_topk,
                topk_indices_offset=cu_topk_indices_offset,
                topk=topk,
                row_starts=ks,
            )
        raise RuntimeError(f"Unsupported {self.topk_transform_method = }")


class KunlunDSAAttnBackend(DeepseekSparseAttnBackend):
    """DeepSeek sparse attention backend running on Kunlun XPU."""

    # 0.5.23 defaults this to False on the DSA backend
    # (`dsa_backend.py:505`, `:4173`) and then nulls the host mirror of
    # `seq_lens_cpu` for spec-v2 (`dsa_backend.py:1112`). The Kunlun indexer
    # reads that mirror on the MTP/nextn path
    # (`kunlun_dsa_indexer.py`, `assert forward_batch.seq_lens_cpu is not None`),
    # so decode dies at the first draft step with `AssertionError`. Declaring the
    # need is the upstream seam for exactly this: `BaseSpecWorker` ORs the flag
    # over `spec_v2_attn_backends` (`speculative/base_spec_worker.py:262-264`)
    # to decide whether the CPU mirror is materialised.
    needs_cpu_seq_lens = True


    # ------------------------------------------------------------------ #
    # metadata
    # ------------------------------------------------------------------ #

    def _compute_cum_q_lod(self, forward_batch: ForwardBatch) -> torch.Tensor:
        """Cumulative q lengths in token space, per forward mode."""
        batch_size = forward_batch.batch_size
        if forward_batch.forward_mode.is_decode_or_idle():
            return self.get_device_int32_arange(batch_size + 1)
        if forward_batch.forward_mode.is_target_verify():
            extend_seq_lens = torch.full(
                (batch_size,),
                self.speculative_num_draft_tokens,
                dtype=torch.int32,
                device=forward_batch.seq_lens.device,
            )
            return compute_cu_seqlens(extend_seq_lens)
        # draft_extend (v1/v2) and plain extend
        assert forward_batch.extend_seq_lens is not None
        # ``compute_cu_seqlens`` asserts int32; the prefill cuda-graph capture path
        # (0.5.19) hands us int64 extend_seq_lens.
        return compute_cu_seqlens(forward_batch.extend_seq_lens.to(torch.int32))

    def _cum_q_lod_for_graph(self, bs: int, forward_mode: ForwardMode) -> torch.Tensor:
        """cum_q_lod for the cuda-graph paths (fixed draft token count)."""
        if forward_mode.is_decode_or_idle():
            # NOTE: shares storage with cu_seqlens_q, so graph replay (which updates
            # cu_seqlens_q in place) keeps cum_q_lod in sync.
            return self.forward_metadata.cu_seqlens_q
        # Pure function of bs: every row is `speculative_num_draft_tokens`
        # wide, so the offsets are i * draft for i in [0, bs]. Memoising is what
        # this backend's own decode path already does for cu_seqlens_q
        # (`_arange_buf`), and the tensor is read-only for every consumer.
        cache = getattr(self, "_kunlun_cum_q_lod_by_bs", None)
        if cache is None:
            cache = self._kunlun_cum_q_lod_by_bs = {}
        lod = cache.get(bs)
        if lod is None:
            lod = (
                torch.arange(
                    bs + 1, dtype=torch.int32, device=self.device
                )
                * self.speculative_num_draft_tokens
            )
            cache[bs] = lod
        return lod

    @staticmethod
    def _to_kunlun_metadata(
        metadata: DSAMetadata,
        cum_q_lod: torch.Tensor,
        *,
        aligned_graph_topk: bool = False,
    ) -> KunlunDSAMetadata:
        """Re-wrap an upstream metadata object, sharing all tensors."""
        kwargs = {f.name: getattr(metadata, f.name) for f in fields(metadata)}
        kwargs["cum_q_lod"] = cum_q_lod
        kwargs["aligned_graph_topk"] = aligned_graph_topk
        return KunlunDSAMetadata(**kwargs)

    def _init_kpool_metadata_fusion(self):
        """Bind the platform-selected VERIFY implementation once per backend."""
        super()._init_kpool_metadata_fusion()
        self._page_table_write_max_cols = None
        self._verify_metadata_impl = self._fused_verify_metadata
        self._fused_verify_metadata = self._write_verify_metadata

    def _write_verify_metadata(self, *args, **kwargs):
        """Limit the current fused VERIFY update to its live columns."""
        max_cols = self._page_table_write_max_cols
        width = kwargs.get("max_seqlen_k")
        if max_cols is not None and width is not None:
            kwargs["max_seqlen_k"] = min(width, max_cols)
        return self._verify_metadata_impl(*args, **kwargs)

    def _is_aligned_graph_topk(self, metadata: DSAMetadata) -> bool:
        """Return whether the graph metadata uses an aligned page-1 table."""
        return (
            metadata.page_table_1 is not None
            and getattr(self, "_align_graph_page_table_for_topk", False)
        )

    def _graph_page_table_width(self, metadata: DSAMetadata) -> int:
        """Return the logical replay width, excluding physical alignment padding."""
        if getattr(self, "_align_graph_page_table_for_topk", False) and metadata.page_table_1 is not None:
            return min(metadata.page_table_1.shape[1], self.req_to_token.shape[1])
        return super()._graph_page_table_width(metadata)

    def _transform_table_1_to_real(self, page_table: torch.Tensor) -> torch.Tensor:
        """Convert token-slot mappings to a compact table of physical page IDs."""
        page_size = self.real_page_span
        if page_size == 1 or not getattr(self, "_align_graph_page_table_for_topk", False):
            return super()._transform_table_1_to_real(page_table)
        page_starts = page_table[:, ::page_size]
        compact = page_table.new_empty(page_starts.shape)
        compact.copy_(page_starts)
        return compact.div_(page_size, rounding_mode="floor")

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        """Initialize graph buffers and align the page-1 table for paged TopK."""
        super().init_cuda_graph_state(max_bs, max_num_tokens)
        if not getattr(self, "_align_graph_page_table_for_topk", False) or self.dsa_drop_wide_page_table:
            return
        max_ctx_len = self.req_to_token.shape[1]
        span = self.real_page_span
        page_table_width = ((max_ctx_len + span - 1) // span) * span
        cur = self.decode_cuda_graph_metadata.get("page_table")
        if cur is not None and cur.shape[1] != page_table_width:
            del cur
            self.decode_cuda_graph_metadata["page_table"] = None
            with self._memory_saver_adapter.region(tag=GPU_MEMORY_TYPE_CUDA_GRAPH):
                self.decode_cuda_graph_metadata["page_table"] = torch.zeros(
                    max_num_tokens,
                    page_table_width,
                    dtype=torch.int32,
                    device=self.device,
                )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Init the metadata for a forward pass."""
        super().init_forward_metadata(forward_batch)
        self.forward_metadata = self._to_kunlun_metadata(
            self.forward_metadata, self._compute_cum_q_lod(forward_batch)
        )

    def _build_forward_metadata_cuda_graph(
        self,
        bs: int,
        num_tokens: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        out_cache_loc: Optional[torch.Tensor] = None,
        actual_forward_mode: Optional[ForwardMode] = None,
    ):
        """Capture-time metadata: upstream build + Kunlun ``cum_q_lod``."""
        super()._build_forward_metadata_cuda_graph(
            bs,
            num_tokens,
            req_pool_indices,
            seq_lens,
            seq_lens_cpu,
            forward_mode,
            spec_info,
            out_cache_loc,
            actual_forward_mode,
        )
        if self._is_aligned_graph_topk(self.forward_metadata):
            logical_k = self._graph_page_table_width(self.forward_metadata)
            if self.forward_metadata.max_seq_len_k != logical_k:
                self.forward_metadata = dataclasses.replace(
                    self.forward_metadata, max_seq_len_k=logical_k
                )
                self.decode_cuda_graph_metadata[bs] = self.forward_metadata
        self._rewrap_graph_metadata(bs, forward_mode)

    def _apply_cuda_graph_metadata(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        out_cache_loc: Optional[torch.Tensor] = None,
        actual_forward_mode: Optional[ForwardMode] = None,
    ):
        """Shared capture+replay body: upstream apply + Kunlun ``cum_q_lod``."""
        already_built = bs in self.decode_cuda_graph_metadata
        page_table_write_max_cols = None
        if (
            getattr(self, "_align_graph_page_table_for_topk", False)
            and forward_mode.is_target_verify()
            and bs in self.decode_cuda_graph_metadata
            and seq_lens_cpu is not None
            and seq_lens_cpu.device.type == "cpu"
            and seq_lens_cpu.numel() >= bs > 0
        ):
            page_table_write_max_cols = (
                int(seq_lens_cpu[:bs].max()) + self.speculative_num_draft_tokens
            )
        previous_max_cols = self._page_table_write_max_cols
        self._page_table_write_max_cols = page_table_write_max_cols
        try:
            super()._apply_cuda_graph_metadata(
                bs,
                req_pool_indices,
                seq_lens,
                seq_lens_cpu,
                forward_mode,
                spec_info,
                out_cache_loc=out_cache_loc,
                actual_forward_mode=actual_forward_mode,
            )
        finally:
            self._page_table_write_max_cols = previous_max_cols
        # On the first call, super dispatches to our build override, which
        # already wraps the freshly built metadata and initializes its mirrors.
        if already_built:
            self._rewrap_graph_metadata(
                bs, forward_mode, seq_lens_cpu=seq_lens_cpu
            )

    def _refresh_paged_mqa_schedule_metadata(self, metadata, seqlens_32_2d):
        """Kunlun paged MQA reads context lengths directly, without this plan."""
        return

    def init_forward_metadata_replay_cuda_graph_from_precomputed(
        self,
        bs: int,
        precomputed,
        forward_mode: ForwardMode,
    ):
        """Replay-prep fast path: refresh the Kunlun host mirrors.

        The multi-step draft backend copies precomputed metadata into
        ``decode_cuda_graph_metadata[bs]`` through this method instead of
        ``_apply_cuda_graph_metadata``, so without this override the wrapper's
        host mirrors would keep the previous step's lengths.
        """
        super().init_forward_metadata_replay_cuda_graph_from_precomputed(
            bs, precomputed, forward_mode
        )
        # ``precomputed`` carries the padded CPU lengths its device buffers were
        # filled from, so the host mirrors can be derived instead of read back.
        self._rewrap_graph_metadata(
            bs, forward_mode, seq_lens_cpu=getattr(precomputed, "seq_lens_cpu", None)
        )

    def _rewrap_graph_metadata(
        self, bs: int, forward_mode: ForwardMode, seq_lens_cpu=None
    ) -> None:
        """Refresh mirrors after each producer update, retaining fixed Q LODs."""
        cache = self.decode_cuda_graph_metadata
        metadata = self.forward_metadata
        key = (bs, int(forward_mode))
        if isinstance(metadata, KunlunDSAMetadata):
            # Upstream already handed back the wrapper (it lives in the cache);
            # refresh the Kunlun-owned tensors in place. cum_q_lod is per forward
            # mode, and one wrapper is shared by the decode and verify graphs of
            # the same bs, so it has to be recomputed every time.
            new_lod = self._cum_q_lod_for_graph(bs, forward_mode)
            cur_lod = metadata.cum_q_lod
            if (
                cur_lod is None
                or cur_lod.shape != new_lod.shape
                or cur_lod.dtype != new_lod.dtype
                or cur_lod.data_ptr() == new_lod.data_ptr()
                or cur_lod.data_ptr() == metadata.cu_seqlens_q.data_ptr()
                or cur_lod.data_ptr() == metadata.dsa_cu_seqlens_q.data_ptr()
            ):
                object.__setattr__(metadata, "cum_q_lod", new_lod)
            else:
                cur_lod.copy_(new_lod)
            # Only Q LODs are shape constants. K lengths and their prefix sums
            # must follow every producer update, even at the same bs and step.
            fixed_query_lod = (
                getattr(metadata, "_kunlun_query_lod_key", None) == key
            )
            host_lengths_ready = (
                fixed_query_lod
                and self.dsa_index_kpool <= 1
                and seq_lens_cpu is not None
                and seq_lens_cpu.numel() >= bs
                and metadata.refresh_host_lengths_from_cpu(
                    seq_lens_cpu[:bs],
                    forward_mode,
                    self.speculative_num_draft_tokens,
                    self.dsa_index_topk,
                )
            )
            if not host_lengths_ready:
                metadata.refresh_host_mirrors(fixed_query_lod=fixed_query_lod)
            elif _LEN_MIRROR_PROBE and not getattr(
                metadata, "_kunlun_len_mirror_probe_done", False
            ):
                object.__setattr__(metadata, "_kunlun_len_mirror_probe_done", True)
                mismatches = 0
                for host_name, dev_name in (
                    ("cache_seqlens_int32_cpu", "cache_seqlens_int32"),
                    ("cu_seqlens_k_cpu", "cu_seqlens_k"),
                    ("dsa_seqlens_expanded_cpu", "dsa_seqlens_expanded"),
                    ("dsa_cu_seqlens_k_cpu", "dsa_cu_seqlens_k"),
                ):
                    dev = getattr(metadata, dev_name, None)
                    host = getattr(metadata, host_name, None)
                    if dev is None or host is None:
                        continue
                    if not torch.equal(dev.detach().to("cpu").reshape(-1),
                                       host.reshape(-1)):
                        mismatches += 1
                        logger.warning(
                            "[PROBE_LEN_MIRROR] %s disagrees with the device "
                            "producer (bs=%d mode=%s): host=%s device=%s",
                            host_name, bs, forward_mode, host.tolist()[:16],
                            dev.detach().to("cpu").reshape(-1).tolist()[:16],
                        )
                if not mismatches:
                    # Positive evidence that the CPU-derived path ran, not just
                    # that it never complained.
                    logger.info(
                        "[PROBE_LEN_MIRROR] derived host lengths match the device "
                        "producer (bs=%d mode=%s)",
                        bs, forward_mode,
                    )
            object.__setattr__(metadata, "_kunlun_query_lod_key", key)
            return

        metadata = self._to_kunlun_metadata(
            metadata,
            self._cum_q_lod_for_graph(bs, forward_mode),
            aligned_graph_topk=self._is_aligned_graph_topk(metadata),
        )
        object.__setattr__(metadata, "_kunlun_query_lod_key", key)
        self.forward_metadata = metadata
        if isinstance(cache, dict) and cache.get(bs) is not None:
            cache[bs] = metadata

    def get_indexer_metadata(
        self, layer_id: int, forward_batch: ForwardBatch
    ) -> KunlunDSAIndexerMetadata:
        """Indexer metadata carrying the Kunlun host mirrors."""
        force_unfused = (
            self.hisparse_coordinator is not None
            and forward_batch.forward_mode.is_decode_or_idle()
        )
        return KunlunDSAIndexerMetadata(
            attn_metadata=self.forward_metadata,
            topk_transform_method=self.get_topk_transform_method(
                forward_batch.forward_mode
            ),
            topk_backend=self.dsa_topk_backend,
            paged_mqa_schedule_metadata=self.forward_metadata.paged_mqa_schedule_metadata,
            paged_mqa_ctx_lens_2d=self.forward_metadata.paged_mqa_ctx_lens_2d,
            force_unfused_topk=force_unfused,
        )

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #

    def _native_mixed_attn(
        self,
        q_all: torch.Tensor,
        page_table_1: torch.Tensor,
        layer: RadixAttention,
        metadata: KunlunDSAMetadata,
        attn_output: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Sparse MLA attention read straight off the packed INT8 rows."""
        kind, op = _resolve_mixed_attn_impl()
        if op is None:
            _log_mixed_attn_fallback(
                "neither xspeedgate_ops::sparse_mixed_attn_int8 nor "
                "kunlun_ops.dsa_prefill_with_mixed_cache is available"
            )
            return None

        ql_cpu = metadata.dsa_cu_seqlens_q_cpu
        ql_xpu = metadata.dsa_cu_seqlens_q
        kvl_cpu = metadata.dsa_cu_seqlens_k_cpu
        kvl_xpu = metadata.dsa_cu_seqlens_k
        if any(t is None for t in (ql_cpu, ql_xpu, kvl_cpu, kvl_xpu)):
            _log_mixed_attn_fallback("the DSA lods are absent from the metadata")
            return None

        kv_rows = self.token_to_kv_pool.mixed_int8_kv_rows(layer.layer_id)
        q_all = q_all.contiguous()
        n_rows = q_all.shape[0]
        n_lod = int(kvl_cpu.numel()) - 1
        if n_lod > n_rows:
            # Cuda-graph buckets size these buffers for the batch they were
            # captured at; a lod with more segments than there are q rows would
            # make the kernel read q past its end. Slicing from 0 keeps
            # `data_ptr`, so a recorded launch still reads the same storage on
            # replay.
            ql_cpu, ql_xpu = ql_cpu[: n_rows + 1], ql_xpu[: n_rows + 1]
            kvl_cpu, kvl_xpu = kvl_cpu[: n_rows + 1], kvl_xpu[: n_rows + 1]
            n_lod = n_rows
        elif n_lod < n_rows:
            # TP + partial-DP padding adds q rows the metadata never saw.
            pad_q = torch.arange(n_lod + 1, n_rows + 1, dtype=torch.int32)
            ql_cpu = torch.cat([ql_cpu, pad_q])
            ql_xpu = torch.cat([ql_xpu, pad_q.to(ql_xpu.device)])
            pad_kv = kvl_cpu[-1:].expand(n_rows - n_lod)
            kvl_cpu = torch.cat([kvl_cpu, pad_kv])
            kvl_xpu = torch.cat([kvl_xpu, pad_kv.to(kvl_xpu.device)])
            n_lod = n_rows

        idx = page_table_1
        if idx.dtype != torch.int32:
            idx = idx.to(torch.int32)
        # Clamp indices into [0, n_kv_rows - 1] in one kernel; -1 maps to zeroed slot 0.
        n_kv_rows = kv_rows.shape[0]
        idx = idx.clamp(0, n_kv_rows - 1).contiguous()
        topk = idx.shape[-1]

        out_shape = (n_rows, q_all.shape[1], layer.v_head_dim)
        if (
            attn_output is not None
            and attn_output.dtype == q_all.dtype
            and attn_output.is_contiguous()
            and attn_output.numel() == n_rows * q_all.shape[1] * layer.v_head_dim
        ):
            out = attn_output.view(out_shape)
        else:
            out = torch.empty(out_shape, dtype=q_all.dtype, device=q_all.device)
        # Both outputs are required by the op even though only `out` is used
        # here; 0.5.8 read `lse` only for its DCP merge.
        max_logits = torch.empty(
            (n_rows, q_all.shape[1]), dtype=torch.float32, device=q_all.device
        )
        lse = torch.empty_like(max_logits)

        side = _mixed_attn_side_stream(q_all.device)
        capturing = torch.cuda.is_current_stream_capturing()
        try:
            if kind == "xspeed":
                # `max_seq_kv_bound` is a by-value scalar baked into a recorded
                # launch, so a capture must not let the C++ side derive it from
                # the (short) warmup lod -- pass the per-bucket upper bound
                # `n_rows * topk`; eager passes -1 and lets the op compute the
                # exact last-first value.
                # `is_causal=False` in both arms, decode and prefill alike:
                # each q row carries its own already causal-filtered top-k
                # list, so there is no triangle left to mask.
                if not capturing and n_rows > 4096:
                    status = 0
                    for s in range(0, n_rows, 4096):
                        e = min(s + 4096, n_rows)
                        c_ql_cpu = ql_cpu[s : e + 1] - ql_cpu[s]
                        c_kvl_cpu = kvl_cpu[s : e + 1] - kvl_cpu[s]
                        status = op(
                            q_all[s:e],
                            kv_rows,
                            idx[s:e],
                            out[s:e],
                            max_logits[s:e],
                            lse[s:e],
                            layer.scaling,
                            c_ql_cpu,
                            c_ql_cpu.to(q_all.device),
                            c_kvl_cpu,
                            c_kvl_cpu.to(q_all.device),
                            False,
                            topk,
                            side.cuda_stream,
                            -1,
                        )
                        if int(status) != 0:
                            break
                else:
                    status = op(
                        q_all,
                        kv_rows,
                        idx,
                        out,
                        max_logits,
                        lse,
                        layer.scaling,
                        ql_cpu,
                        ql_xpu,
                        kvl_cpu,
                        kvl_xpu,
                        False,
                        topk,
                        side.cuda_stream,
                        n_rows * topk if capturing else -1,
                    )
            else:
                status = op(
                    q=q_all,
                    kv_cache=kv_rows,
                    indices=idx,
                    o=out,
                    max_logits=max_logits,
                    lse=lse,
                    qlod_cpu=ql_cpu,
                    qlod_xpu=ql_xpu,
                    kvlod_cpu=(
                        _mixed_attn_bound_kvlod(n_rows, topk)
                        if capturing
                        else kvl_cpu
                    ),
                    kvlod_xpu=kvl_xpu,
                    sm_scale=layer.scaling,
                    is_causal=False,
                    topk=topk,
                    side_stream=side.cuda_stream,
                    use_xfa_boost=False,
                )
            if not capturing:
                # The op farms sub-work out to `side_stream`, so this stream has
                # to join it before anyone reads `out`. Illegal during capture,
                # where the graph records the dependency itself.
                torch.cuda.current_stream(q_all.device).wait_stream(side)
        except Exception as exc:  # noqa: BLE001 - degrade, do not kill the server
            _log_mixed_attn_fallback(f"the {kind} op raised: {exc}")
            return None
        if int(status) != 0:
            _log_mixed_attn_fallback(
                f"the {kind} op returned {int(status)} (1=INVALID_PARAM "
                f"2=RUNTIME_ERROR 3=NO_ENOUGH_WORKSPACE 4=NOT_IMPLEMENT); "
                f"capturing={capturing} rows={n_rows} lod={n_lod} topk={topk} "
                f"q={tuple(q_all.shape)}/{q_all.dtype} "
                f"kv={tuple(kv_rows.shape)}/{kv_rows.dtype} "
                f"idx={tuple(idx.shape)}"
            )
            return None
        return out



    def _forward_windowed_sparse_mla(
        self, q, kv_cache, slots, layer, forward_batch, attn_sink
    ):
        return None

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        # For multi-head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        is_neox: Optional[bool] = False,
        llama_4_scaling: Optional[torch.Tensor] = None,
        attn_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Prefill / verify / draft-extend through the Kunlun sparse kernel."""
        # 0.5.22 appended `attn_sink` to DeepseekSparseAttnBackend.forward_extend
        # (learnable per-head attention sinks, produced by the DSV4 models and
        # forwarded as a kwarg by RadixAttention only when non-None). The Kunlun
        # sparse kernel has no sink input, and upstream itself rejects sinks on
        # every dsa_impl except flashmla_sparse, so refuse explicitly instead of
        # dropping them and silently computing a different softmax.
        # 0.5.22 appended `attn_sink` (per-head learnable sinks). The Kunlun
        # sparse kernel has no sink input, but the sink is a softmax-denominator
        # term we can fold in post-hoc from the kernel's natural-log `lse`
        # (see end of this method). MHA_ONE_SHOT has no such lse here, so only
        # that path still refuses a sink.
        if k is not None:
            assert v is not None
            if save_kv_cache:
                cache_loc = (
                    forward_batch.out_cache_loc
                    if not layer.is_cross_attention
                    else forward_batch.encoder_out_cache_loc
                )
                self.token_to_kv_pool.set_mla_kv_buffer(  # type: ignore
                    layer,
                    cache_loc,
                    k,
                    k_rope,
                )

        metadata = self.forward_metadata
        causal = not layer.is_cross_attention
        assert causal, "DSA is causal only"

        # Use MHA kernel if in MHA_ONE_SHOT mode
        if self.use_mha:
            if attn_sink is not None:
                raise NotImplementedError(
                    "KunlunDSAAttnBackend: attn_sink not supported on the "
                    "MHA_ONE_SHOT path"
                )
            assert k is not None and v is not None
            assert q_rope is None, "MHA_ONE_SHOT path should not pass q_rope"
            assert (
                layer.tp_k_head_num == layer.tp_q_head_num > 1
            ), "MHA_ONE_SHOT requires dense multi-head config"
            return self._forward_standard_mha(
                q=q,
                k=k,
                v=v,
                layer=layer,
                forward_batch=forward_batch,
                metadata=metadata,
            )

        # Do absorbed multi-latent attention (MLA path)
        assert q_rope is not None
        kv_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)

        q_nope = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
        q_rope = q_rope.view(-1, layer.tp_q_head_num, layer.head_dim - layer.v_head_dim)

        # Align topk_indices with q dimensions (q may be padded: TP + partial DP)
        if topk_indices is not None:
            topk_indices = self._pad_topk_indices(topk_indices, q_nope.shape[0])

        # here we use page size = 1
        topk_transform_method = self.get_topk_transform_method(
            forward_batch.forward_mode
        )
        if envs.SGLANG_DSA_FUSE_TOPK.get():
            page_table_1 = topk_indices
        else:
            if topk_transform_method == TopkTransformMethod.RAGGED:
                topk_indices_offset = metadata.topk_indices_offset
                assert topk_indices_offset is not None
                mask = topk_indices != -1
                topk_indices_offset = (
                    topk_indices_offset.unsqueeze(1)
                    if topk_indices_offset.ndim == 1
                    else topk_indices_offset
                )
                topk_indices = torch.where(
                    mask, topk_indices + topk_indices_offset, topk_indices
                )
            elif topk_transform_method == TopkTransformMethod.PAGED:
                assert metadata.dsa_extend_seq_lens_list is not None
                page_table_1 = transform_index_page_table_prefill(
                    page_table=metadata.page_table_1,
                    topk_indices=topk_indices,
                    extend_lens_cpu=metadata.dsa_extend_seq_lens_list,
                    page_size=1,
                )

        q_all = torch.cat([q_nope, q_rope], dim=-1)

        windowed_out = self._forward_windowed_sparse_mla(
            q_all, kv_cache, page_table_1, layer, forward_batch, attn_sink
        )
        if windowed_out is not None:
            return windowed_out

        # The windowed path above is bypassed under a breakable prefill graph
        # (its packed layout requires ``not _capturing()``, which stays True for
        # capture *and* replay), so the plain kernel is what runs. That kernel
        # has no window of its own and the indexer deliberately excludes the
        # last ``window`` positions from top-k, so the window has to be appended
        # here as well -- otherwise every MLA layer loses the most recent 128
        # tokens: invisible on short prompts, ~10 points of LongBench at long
        # context (14675-token PPL 4.63 without vs 3.66 with, eager is 3.66).
        if forward_batch.forward_mode.is_extend() and getattr(self, "window", 0):
            page_table_1 = self._append_window(
                page_table_1, forward_batch, compact=True
            )

        # sparse_prefill_fwd_opt takes explicit q/kv lods and needs preallocated
        # output buffers.
        # out must match q's dtype (the kernel requires out.dtype == q.dtype;
        # registrations cover both bf16 and fp16). Hardcoding bf16 breaks the
        # fp16-latent path, so follow q_all.dtype.
        o_ = torch.zeros(
            [q_all.shape[0], layer.tp_q_head_num, layer.v_head_dim],
            dtype=q_all.dtype,
            device=q_all.device,
        )
        max_logits = torch.zeros(
            [q_all.shape[0], layer.tp_q_head_num],
            dtype=torch.float32,
            device=q_all.device,
        )
        lse = torch.zeros(
            [q_all.shape[0], layer.tp_q_head_num],
            dtype=torch.float32,
            device=q_all.device,
        )

        if (
            forward_batch.attn_cp_metadata is not None
            and is_dsa_prefill_cp_in_seq_split()
        ):
            # Only use attn_cp_metadata attributes in "in seq split" mode;
            # round-robin split is handled by the override below.
            # prefix_kv_len = KV from prior chunks (0 for first chunk, >0 for 2nd+),
            # because kv_len_prev/next only cover the current chunk's CP range.
            cp_metadata = forward_batch.attn_cp_metadata
            prefix_kv_len = 0
            if (
                forward_batch.extend_seq_lens_cpu is not None
                and forward_batch.seq_lens_cpu is not None
            ):
                prefix_kv_len = int(forward_batch.seq_lens_cpu[0].item()) - int(
                    sum(forward_batch.extend_seq_lens_cpu)
                )

            actual_seq_q_prev = cp_metadata.actual_seq_q_prev_list[0]
            kv_len_prev_total = prefix_kv_len + cp_metadata.kv_len_prev_list[0]
            kv_len_next_total = prefix_kv_len + cp_metadata.kv_len_next_list[0]

            # lod is a cumulative offset: the kernel derives per-batch length as
            # lod[i+1] - lod[i]; batch 0 is "prev", batch 1 is "next".
            cum_q_lod_cpu = torch.tensor(
                [0, actual_seq_q_prev, q_all.shape[0]], dtype=torch.int32
            )
            kv_lod_cpu = torch.tensor(
                [0, kv_len_prev_total, kv_len_prev_total + kv_len_next_total],
                dtype=torch.int32,
            )
            cum_q_lod = cum_q_lod_cpu.to(device=q_all.device)
            kv_lod = kv_lod_cpu.to(device=q_all.device)
        else:
            cum_q_lod = metadata.cu_seqlens_q
            cum_q_lod_cpu = metadata.cu_seqlens_q_cpu
            kv_lod = metadata.cu_seqlens_k
            kv_lod_cpu = metadata.cu_seqlens_k_cpu

        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            cum_q_lod = metadata.cum_q_lod
            cum_q_lod_cpu = metadata.cum_q_lod_cpu

        if _cp_rowwise_split(forward_batch):
            cum_q_lod = metadata.dsa_cu_seqlens_q
            cum_q_lod_cpu = metadata.dsa_cu_seqlens_q_cpu
            kv_lod = metadata.dsa_cu_seqlens_k
            kv_lod_cpu = metadata.dsa_cu_seqlens_k_cpu

        rc = sparse_prefill_fwd_opt_kunlun(
            q=q_all,
            kv=kv_cache.contiguous().view(-1, kv_cache.size(-1)),
            indices=page_table_1.unsqueeze(1),
            out=o_,
            max_logits=max_logits,
            lse=lse,
            sm_scale=layer.scaling,
            is_causal=True,
            qlod_cpu=cum_q_lod_cpu,
            qlod_xpu=cum_q_lod,
            kvlod_cpu=kv_lod_cpu,
            kvlod_xpu=kv_lod,
        )
        if isinstance(rc, int) and rc != 0:
            raise RuntimeError(f"sparse_prefill_fwd_opt failed with status {rc}")

        # Defensive: replace NaN with 0 (e.g. when kv_lod has 0-length padding)
        o_ = torch.nan_to_num(o_, nan=0.0)

        if attn_sink is not None:
            # Fold the learnable per-head sink (a virtual value-0 key, natural-log
            # bias) into the output: o *= Z/(Z+exp(sink-m)) = sigmoid(lse - sink),
            # with lse = m + ln(Z) the kernel's natural-log normalizer. Matches the
            # bmu reference (torch.logaddexp(lse, sink)). o_:[rows,head,vdim],
            # lse:[rows,head], sink:[head].
            sink = attn_sink.to(lse.dtype).reshape(-1)
            o_ = o_ * torch.sigmoid(lse - sink).unsqueeze(-1)
            o_ = torch.nan_to_num(o_, nan=0.0)

        del max_logits
        del lse
        return o_

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        # For multi-head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        is_neox: Optional[bool] = False,
        llama_4_scaling: Optional[torch.Tensor] = None,
        attn_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Decode through the Kunlun sparse kernel."""
        # Same 0.5.22 `attn_sink` tail as forward_extend; the Kunlun sparse
        # decode kernel has no sink input either.
        # See forward_extend: fold the per-head sink in post-hoc from the
        # decode kernel's max_logits + p_sums (lse = max_logits + ln(p_sums)).
        if k is not None:
            assert v is not None
            if save_kv_cache:
                cache_loc = (
                    forward_batch.out_cache_loc
                    if not layer.is_cross_attention
                    else forward_batch.encoder_out_cache_loc
                )
                self.token_to_kv_pool.set_mla_kv_buffer(  # type: ignore
                    layer,
                    cache_loc,
                    k,
                    k_rope,
                )

        metadata = self.forward_metadata
        causal = not layer.is_cross_attention
        assert causal, "DSA is causal only"

        kv_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        assert q_rope is not None, "Kunlun DSA decode requires the absorbed MLA path"
        q_nope = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
        q_rope = q_rope.view(-1, layer.tp_q_head_num, layer.head_dim - layer.v_head_dim)

        if topk_indices is not None:
            topk_indices = self._pad_topk_indices(topk_indices, q_nope.shape[0])

        if envs.SGLANG_DSA_FUSE_TOPK.get():
            page_table_1 = topk_indices
        else:
            page_table_1 = transform_index_page_table_decode(
                page_table=metadata.page_table_1,
                topk_indices=topk_indices,
                page_size=1,
            )

        q_all = torch.cat([q_nope, q_rope], dim=-1)

        windowed_out = self._forward_windowed_sparse_mla(
            q_all, kv_cache, page_table_1, layer, forward_batch, attn_sink
        )
        if windowed_out is not None:
            return windowed_out.unsqueeze(1)

        # fwd_kvcache_mla wants a [tokens, 1, heads, head_dim] q and preallocated
        # output buffers.
        reshape_q = q_all.view(-1, 1, layer.tp_q_head_num, layer.head_dim)
        bs = forward_batch.batch_size
        o_ = torch.zeros(
            [bs, reshape_q.shape[1], layer.tp_q_head_num, layer.v_head_dim],
            dtype=q_all.dtype,
            device=q_all.device,
        )
        max_logits = torch.zeros(
            [bs, reshape_q.shape[1], layer.tp_q_head_num],
            dtype=torch.float32,
            device=q_all.device,
        )
        p_sums = torch.zeros(
            [bs, reshape_q.shape[1], layer.tp_q_head_num],
            dtype=torch.float32,
            device=q_all.device,
        )
        kunlun_ops.fwd_kvcache_mla(
            q_c=reshape_q,
            kv_cache=kv_cache.view(-1, self.kv_cache_dim),
            indices=page_table_1.view(bs, reshape_q.shape[1], page_table_1.shape[-1]),
            out=o_,
            max_logits=max_logits,
            p_sums=p_sums,
            softmax_scale=layer.scaling,
            kv_lod_cpu=metadata.cache_seqlens_int32_cpu,
            kv_lod_xpu=metadata.cache_seqlens_int32,
            max_seq_kv=metadata.max_seq_len_k,
        )
        if attn_sink is not None:
            # lse = max_logits + ln(p_sums); o *= sigmoid(lse - sink).
            # o_:[bs,qlen,head,vdim], max_logits/p_sums:[bs,qlen,head], sink:[head].
            lse = max_logits + torch.log(p_sums.clamp_min(1e-20))
            sink = attn_sink.to(lse.dtype).reshape(-1)
            o_ = o_ * torch.sigmoid(lse - sink).unsqueeze(-1)
            o_ = torch.nan_to_num(o_, nan=0.0)

        del max_logits
        del p_sums
        return o_

    def _forward_standard_mha(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        metadata: KunlunDSAMetadata,
    ) -> torch.Tensor:
        """Dense MHA_ONE_SHOT path via ``kunlun_ops.attention``."""
        q = q.view(-1, layer.tp_q_head_num, layer.head_dim)
        k = k.view(-1, layer.tp_k_head_num, layer.head_dim)
        v = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)

        # MHA_ONE_SHOT: k/v include all tokens (prefix + current)
        cu_seqlens_q = metadata.cu_seqlens_q
        cu_seqlens_k = metadata.cu_seqlens_k
        cu_seqlens_q_cpu = metadata.cu_seqlens_q_cpu
        cu_seqlens_k_cpu = metadata.cu_seqlens_k_cpu

        assert len(cu_seqlens_q) == len(cu_seqlens_k), (
            f"batch_size mismatch: cu_seqlens_q has {len(cu_seqlens_q)-1} requests, "
            f"cu_seqlens_k has {len(cu_seqlens_k)-1} requests"
        )

        o_ = torch.empty(
            [q.shape[0], layer.tp_q_head_num, layer.v_head_dim],
            dtype=q.dtype,
            device=q.device,
        )
        ds_alpha = layer.scaling * math.sqrt(layer.head_dim)
        # the kernel requires an lse buffer even though we drop it here
        softmax_lse = torch.full(
            (layer.tp_q_head_num, q.size(0)),
            float("-inf"),
            dtype=torch.float32,
            device=q.device,
        )
        kunlun_ops.attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            o_,
            is_causal=True,
            is_prefill=True,
            prefill_len=0,
            k_perchannel_scale=None,
            v_perchannel_scale=None,
            smooth=None,
            context_seq_lod_cpu=cu_seqlens_q_cpu,
            context_seq_lod_xpu=cu_seqlens_q,
            slot_mapping_cpu=None,
            slot_mapping_xpu=None,
            context_kvlen_lod_cpu=cu_seqlens_k_cpu,
            context_kvlen_lod_xpu=cu_seqlens_k,
            v_trans=False,
            v_trans_threshold=0,
            alpha=ds_alpha,
            softmax_lse=softmax_lse,
            unpadded_lse=True,
        )
        del softmax_lse
        return o_


class KunlunDSAMultiStepBackend(DeepseekSparseAttnMultiStepBackend):
    """Multi-step (MTP) wrapper around :class:`KunlunDSAAttnBackend`.

    NOTE: 0.5.14 builds ``speculative_num_steps - 1`` backends (0.5.8 built all
    ``speculative_num_steps``); this follows upstream.
    """

    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
        seed_dsa_topk_from_draft_extend: bool = False,
    ):
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.attn_backends = []
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends.append(
                KunlunDSAAttnBackend(
                    model_runner,
                    speculative_step_id=i,
                    topk=self.topk,
                    speculative_num_steps=self.speculative_num_steps,
                    seed_dsa_topk_from_draft_extend=seed_dsa_topk_from_draft_extend,
                )
            )
