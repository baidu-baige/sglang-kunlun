"""Kunlun ERNIE 5.5 attention backend.

ERNIE 5.5 is DeepSeek-V4 compressed MLA plus ERNIE deltas, so this mirrors base
``Ernie5_5AttnBackend(DeepseekV4AttnBackend)`` one level down the Kunlun tree:
subclass ``KunlunDeepseekV4AttnBackend`` and override only the ERNIE deltas.

- HCA layers (``compress_ratio == 128``) use the compressed backend unchanged.
- MLA layers (``compress_ratio == -2``) run a DSA sub-backend over the latent
  sub-pool; the model enters them inside ``mla_layer_context()``, which publishes
  that sub-backend as the forward-context attn backend.
- ``index_topk=2048`` widened in ``KunlunErnie55AttnMetadata``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
from sglang.srt.environ import envs
from sglang.srt.layers.attention.deepseek_v4_backend import DEFAULT_INDEX_TOPK
from sglang.srt.layers.attention.dsa.dsa_backend_mtp_precompute import (
    compute_cu_seqlens,
)
from sglang.srt.mem_cache.ernie55_memory_pool import DSA_PAGE_SIZE
from sglang.srt.model_executor.forward_context import (
    forward_context,
    get_forward_context,
)

from sglang.srt.runtime_context import get_exec, get_schedule

from .kunlun_deepseek_v4_backend import (
    KunlunDeepseekV4AttnBackend,
    KunlunDeepseekV4MultiStepBackend,
    KunlunDSV4AttnMetadata,
)
from .kunlun_nsa_backend import (
    KunlunDSAAttnBackend,
    _capturing,
    _cp_rowwise_split,
    sparse_prefill_fwd_opt_kunlun,
)
from .nsa.kunlun_dsa_indexer import (
    _align_rows_to_q,
    _live_row_index,
    paged_topk_chunk_rows,
)


if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


class _MlaSubBackendView:
    """Reads through to the wrapped object except for the replaced fields.

    Lets the MLA sub-backend see the latent sub-pool, its 64-token page size and
    the ``hybrid_mla_*`` model config, with everything else falling through to
    the real ``model_runner`` / ``model_config``.
    """

    def __init__(self, base, **replaced):
        self._base = base
        self.__dict__.update(replaced)

    def __getattr__(self, name):
        return getattr(self._base, name)


class KunlunErnie55AttnMetadata(KunlunDSV4AttnMetadata):
    """Kunlun DSV4 core-attn metadata widened for ERNIE 5.5's index_topk=2048."""

    def _supported_index_topks(self) -> tuple:
        return (512, 1024, 2048)


class KunlunErnie55MlaAttnBackend(KunlunDSAAttnBackend):
    """DSA sub-backend for ERNIE 5.5's MLA layers on Kunlun sparse kernels."""

    def __init__(self, model_runner: "ModelRunner", *, window: int, **kwargs):
        import kunlun_ops

        self.window = window
        self._graph_scores_workspace = None
        self._graph_scores_stream = None
        self._has_target_verify_graph = model_runner.spec_algorithm.is_speculative() and (
            not model_runner.is_draft_worker
            or model_runner.spec_algorithm.supports_target_verify_for_draft()
        )
        self._align_graph_page_table_for_topk = (
            os.environ.get("ERNIE55_ALIGN_GRAPH_TOPK_PAGE_TABLE", "1") == "1"
        )
        super().__init__(model_runner, **kwargs)
        if (
            not envs.SGLANG_DSA_FUSE_TOPK.get()
            or self.dsa_shards_index_k
            or self.dsa_kv_cache_store_fp8
        ):
            raise RuntimeError(
                "Windowed sparse MLA requires fused paged top-k and a half KV pool"
            )
        self._native_packed_mla = kunlun_ops.sparse_prefill_fwd_opt
        self._native_packed_decode = kunlun_ops.fwd_kvcache_mla
        self._cp_prefill_kv_lod = None
        self._reported_sparse_modes = set()

    def init_forward_metadata(self, forward_batch: "ForwardBatch"):
        """Prepare the per-row KV LoD for compact interleaved prefill."""
        super().init_forward_metadata(forward_batch)
        self._cp_prefill_kv_lod = None
        if (
            forward_batch.forward_mode.name == "EXTEND"
            and forward_batch.attn_cp_metadata is not None
            and _cp_rowwise_split(forward_batch)
        ):
            metadata = self.forward_metadata
            lengths_cpu = metadata.dsa_seqlens_expanded_cpu.clamp_max(
                self.dsa_index_topk + self.window
            )
            kv_lod_cpu = compute_cu_seqlens(lengths_cpu)
            kv_lod = kv_lod_cpu.to(metadata.dsa_seqlens_expanded.device, non_blocking=True)
            self._cp_prefill_kv_lod = (kv_lod_cpu, kv_lod)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        """Reserve one Scores buffer for serial MLA layers before VERIFY capture."""
        super().init_cuda_graph_state(max_bs, max_num_tokens)
        table = self.decode_cuda_graph_metadata.get("page_table")
        configured_rows = paged_topk_chunk_rows()
        if not self._has_target_verify_graph:
            return
        if table is None or configured_rows <= 0 or not self._align_graph_page_table_for_topk:
            logger.info(
                "ERNIE55 VERIFY Scores sharing unavailable: aligned=%s page_table=%s "
                "paged_chunk_rows=%d",
                self._align_graph_page_table_for_topk, table is not None, configured_rows,
            )
            return
        overlap_cfg = get_exec().overlap
        shape = (min(configured_rows, max_num_tokens), 1, table.shape[1])
        if (
            not get_schedule().disable_overlap_schedule
            or overlap_cfg.enable_two_batch_overlap
            or overlap_cfg.enable_single_batch_overlap
        ):
            logger.info(
                "ERNIE55 VERIFY Scores sharing disabled by overlap; "
                "chunked capture can allocate local Scores with shape=%s", shape,
            )
            return
        workspace = self._graph_scores_workspace
        if workspace is not None:
            if (
                workspace.shape[0] < shape[0]
                or workspace.shape[1:] != shape[1:]
                or workspace.device != table.device
            ):
                raise RuntimeError(
                    f"Existing VERIFY Scores workspace {tuple(workspace.shape)} "
                    f"on {workspace.device} cannot serve {shape} on {table.device}"
                )
            return
        with self._memory_saver_adapter.region(tag=GPU_MEMORY_TYPE_CUDA_GRAPH):
            self._graph_scores_workspace = torch.empty(
                shape, dtype=torch.float32, device=table.device
            )
        # Captured graphs hold this address. Keep the stream binding when
        # reusing the allocation, as older graphs may still refer to it.
        workspace = self._graph_scores_workspace
        logger.info(
            "ERNIE55 preallocated VERIFY Scores workspace shape=%s bytes=%d",
            shape, workspace.numel() * workspace.element_size(),
        )

    def get_indexer_metadata(self, layer_id, forward_batch):
        """Return DSA indexer metadata with the ERNIE sliding window reserved."""
        metadata = super().get_indexer_metadata(layer_id, forward_batch)
        workspace = self._graph_scores_workspace
        if (
            workspace is not None
            and forward_batch.forward_mode.is_target_verify()
            and _capturing()
        ):
            stream = torch.cuda.current_stream(workspace.device)
            if self._graph_scores_stream is None:
                self._graph_scores_stream = stream
            if stream != self._graph_scores_stream:
                raise RuntimeError(
                    f"VERIFY Scores workspace capture stream changed from "
                    f"{self._graph_scores_stream} to {stream}"
                )
        else:
            workspace = None
        return dataclasses.replace(
            metadata, topk_window=self.window, graph_scores_workspace=workspace
        )

    def _use_packed_prefill(self, q, slots, forward_batch):
        metadata = self.forward_metadata
        # Eager paged top-k writes a complete selected prefix for live rows.
        # Exclude DP padding and require full causal lengths for those rows.
        return (
            forward_batch.forward_mode.name == "EXTEND"
            and not _capturing()
            and q.shape[0] == slots.shape[0] == metadata.dsa_seqlens_expanded.numel()
            and q.shape[0] == int(metadata.cu_seqlens_q_cpu[-1])
            and metadata.max_seq_len_k <= metadata.page_table_1.shape[1]
        )

    def _use_packed_generation(self, q, slots, forward_batch):
        mode = forward_batch.forward_mode
        if (
            not (mode.is_decode() or mode.is_target_verify())
            or forward_batch.attn_cp_metadata is not None
        ):
            return False
        metadata = self.forward_metadata
        requests = forward_batch.req_pool_indices.numel()
        if requests == 0:
            return False
        q_lod = metadata.cu_seqlens_q_cpu if mode.is_decode() else metadata.cum_q_lod_cpu
        # In the fixed-width graph, metadata and query storage include the
        # whole bucket. Slot 0 belongs to the scheduler's padded requests.
        width = 1 if mode.is_decode() else self.speculative_num_draft_tokens
        return (
            q.shape[0] == slots.shape[0] == requests * width
            and q.shape[0] == sum(metadata.dsa_extend_seq_lens_list)
            and q.shape[0] == int(q_lod[-1])
            and metadata.page_table_1.shape[1] > 0
        )

    def _append_window(self, slots, forward_batch, *, compact=False):
        metadata = self.forward_metadata
        table = metadata.page_table_1
        mode = forward_batch.forward_mode
        if mode.is_decode_or_idle() or mode.is_target_verify() or mode.is_draft_extend_v2():
            extend_lens = metadata.dsa_extend_seq_lens_list
            live_rows = sum(extend_lens)
            if live_rows == 0:
                return torch.nn.functional.pad(slots, (0, self.window), value=-1)
            lengths = (
                metadata.cache_seqlens_int32 if mode.is_decode_or_idle()
                else metadata.dsa_seqlens_expanded
            )
            lengths = _align_rows_to_q(lengths, extend_lens, live_rows)
            if table.shape[0] == live_rows:
                rows = torch.arange(live_rows, device=slots.device)
            else:
                rows = _live_row_index(extend_lens, table.shape[0], slots.device)
                if rows is None or rows.numel() != live_rows:
                    raise RuntimeError("Windowed sparse MLA cannot align the paged query rows")
        else:
            lengths = metadata.dsa_seqlens_expanded
            rows = metadata.token_to_batch_idx
            if rows is None:
                row_ids = torch.arange(lengths.numel(), device=slots.device)
                rows = torch.searchsorted(metadata.cu_seqlens_q[1:], row_ids, right=True)

        live_rows = lengths.numel()
        if live_rows == 0 or table.shape[1] == 0:
            return torch.nn.functional.pad(slots, (0, self.window), value=-1)
        if live_rows > slots.shape[0]:
            raise RuntimeError("Windowed sparse MLA has more metadata rows than queries")
        positions = (lengths.to(torch.int64) - self.window).clamp_min(0)[:, None]
        positions = positions + torch.arange(self.window, device=slots.device)
        logical_width = table.shape[1]
        if metadata.aligned_graph_topk:
            logical_width = min(logical_width, metadata.max_seq_len_k)
        inside = (positions < lengths[:, None]) & (positions < logical_width)
        window_slots = table[rows.long()[:, None], positions.clamp_max(logical_width - 1)]
        window_slots = window_slots.to(torch.int32).masked_fill_(~inside, -1)
        window_slots = torch.nn.functional.pad(
            window_slots, (0, 0, 0, slots.shape[0] - live_rows), value=-1
        )
        if compact:
            prefix_len = (lengths - self.window).clamp(0, slots.shape[-1])
            columns = prefix_len.to(torch.int64)[:, None] + torch.arange(
                self.window, device=slots.device
            )
            # Leave the unused tail invalid. The causal kernel only loads the
            # leading min(visible length, topk + window) entries.
            indices = torch.nn.functional.pad(slots, (0, self.window), value=-1)
            return indices.scatter_(1, columns, window_slots)
        return torch.cat((slots.to(torch.int32), window_slots), dim=-1)

    def _forward_windowed_sparse_mla(
        self, q, kv_cache, slots, layer, forward_batch, attn_sink
    ):
        output_rows = q.shape[0]
        forward_mode = forward_batch.forward_mode
        if output_rows == 0:
            return q.new_empty((*q.shape[:2], layer.v_head_dim))
        if forward_mode.name == "IDLE":
            return q.new_zeros((*q.shape[:2], layer.v_head_dim))
        if slots is None:
            raise RuntimeError(
                f"ERNIE sparse MLA requires top-k indices for {forward_mode.name}: "
                f"q_shape={tuple(q.shape)}"
            )
        cp_prefill = (
            forward_mode.name == "EXTEND"
            and forward_batch.attn_cp_metadata is not None
        )
        packed_cp = cp_prefill and _cp_rowwise_split(forward_batch) and not _capturing()
        masked_cp = cp_prefill and not packed_cp
        packed_generation = self._use_packed_generation(q, slots, forward_batch)
        packed_decode = packed_generation and forward_mode.is_decode()
        metadata = self.forward_metadata
        if packed_cp:
            live_rows = metadata.dsa_seqlens_expanded.numel()
            if (
                self._cp_prefill_kv_lod is None
                or slots.shape != (output_rows, self.dsa_index_topk)
                or live_rows > output_rows
                or metadata.dsa_cu_seqlens_q_cpu.numel() <= live_rows
                or metadata.max_seq_len_k > metadata.page_table_1.shape[1]
            ):
                raise RuntimeError(
                    f"Invalid ERNIE CP prefill metadata: rows={output_rows}, "
                    f"live_rows={live_rows}, topk_shape={tuple(slots.shape)}"
                )
            if live_rows == 0:
                return q.new_zeros((*q.shape[:2], layer.v_head_dim))
            # Interleave pads only the end of each rank-local shard.
            q = q[:live_rows]
            slots = slots[:live_rows]
        elif not masked_cp and not (
            packed_generation or self._use_packed_prefill(q, slots, forward_batch)
        ):
            raise RuntimeError(
                f"Unsupported ERNIE sparse MLA layout for {forward_mode.name}: "
                f"q_shape={tuple(q.shape)}, topk_shape={tuple(slots.shape)}, "
                f"cp={forward_batch.attn_cp_metadata is not None}, capture={_capturing()}"
            )
        indices = self._append_window(slots, forward_batch, compact=not masked_cp)
        kv = kv_cache.view(-1, kv_cache.shape[-1])
        out = q.new_empty((*q.shape[:2], layer.v_head_dim))
        maximum = q.new_empty(q.shape[:2], dtype=torch.float32)
        lse = torch.empty_like(maximum)
        if packed_decode:
            rc = self._native_packed_decode(
                q.unsqueeze(1), kv, indices.unsqueeze(1), metadata.cache_seqlens_int32_cpu,
                out.unsqueeze(1), maximum.unsqueeze(1), lse.unsqueeze(1), layer.scaling,
                metadata.max_seq_len_k, kv_lod_xpu=metadata.cache_seqlens_int32,
            )
            kernel = "fwd_kvcache_mla"
        elif masked_cp:
            import xpu_kunlun_ops

            rc = xpu_kunlun_ops.flash_mla_sparse_fwd(
                q, kv, indices, out, maximum, lse, layer.scaling, False,
                indices.shape[-1], None, None, None, None, None, None, 0, -1, False,
            )
            kernel = "flash_mla_sparse_fwd"
        else:
            if packed_cp:
                # One LoD segment per interleaved query, in rank-local order.
                q_lod_cpu = metadata.dsa_cu_seqlens_q_cpu[: live_rows + 1]
                q_lod = metadata.dsa_cu_seqlens_q[: live_rows + 1]
                kv_lod_cpu, kv_lod = self._cp_prefill_kv_lod
            else:
                # VERIFY groups consecutive query positions within each request.
                q_lod_cpu = (
                    metadata.cum_q_lod_cpu if packed_generation else metadata.cu_seqlens_q_cpu
                )
                q_lod = metadata.cum_q_lod if packed_generation else metadata.cu_seqlens_q
                kv_lod_cpu, kv_lod = metadata.cu_seqlens_k_cpu, metadata.cu_seqlens_k
            rc = sparse_prefill_fwd_opt_kunlun(
                q=q,
                kv=kv,
                indices=indices.unsqueeze(1),
                out=out,
                max_logits=maximum,
                lse=lse,
                sm_scale=layer.scaling,
                qlod_cpu=q_lod_cpu,
                qlod_xpu=q_lod,
                kvlod_cpu=kv_lod_cpu,
                kvlod_xpu=kv_lod,
                is_causal=True,
                op=self._native_packed_mla,
            )
            kernel = "sparse_prefill_fwd_opt"
        if isinstance(rc, int) and rc != 0:
            raise RuntimeError(f"ERNIE sparse MLA failed with status {rc}")
        if packed_generation:
            requests = forward_batch.req_pool_indices
            empty = (requests == 0).repeat_interleave(q.shape[0] // requests.numel())
            empty = empty.view(-1, 1, 1)
        else:
            empty = (indices < 0).all(dim=-1).view(-1, 1, 1)
        if attn_sink is not None:
            log_normalizer = maximum + lse.clamp_min(1e-20).log() if packed_decode else lse
            gate = torch.sigmoid(log_normalizer.unsqueeze(-1) - attn_sink.view(1, -1, 1))
            out = (out.float() * gate).to(q.dtype)
        out.masked_fill_(empty, 0)
        mode = (forward_batch.forward_mode.name, _capturing(), kernel)
        if mode not in self._reported_sparse_modes:
            self._reported_sparse_modes.add(mode)
            logger.info(
                "ERNIE55 windowed sparse MLA succeeded mode=%s capture=%s kernel=%s width=%s dtype=%s",
                *mode, indices.shape[-1], q.dtype,
            )
        if output_rows != q.shape[0]:
            out = torch.nn.functional.pad(out, (0, 0, 0, 0, 0, output_rows - q.shape[0]))
        return out

    @contextlib.contextmanager
    def read_rows(self, rows, num_rows):
        """Enter the row-read scope without pruning any row.

        Every row is always computed here, so unlike base this is a no-op.
        KUNLUN_TODO(ERNIE55): prune rows whose output is unread, as base does.
        """
        yield

    _SINK_WARNED = False

    def _prepare_attn_sink(self, attn_sink):
        """Pass ERNIE's learnable MLA sink through as fp32.

        The parent folds it into the output post-hoc from the kernel's
        natural-log normalizer (prefill lse / decode max_logits+p_sums), so the
        sink is no longer dropped. Cast to fp32 to match the lse dtype.
        """
        if attn_sink is None:
            return None
        if not KunlunErnie55MlaAttnBackend._SINK_WARNED:
            KunlunErnie55MlaAttnBackend._SINK_WARNED = True
            logger.info(
                "ERNIE55: folding the MLA learnable attention sink post-hoc "
                "(sigmoid(lse - sink))."
            )
        return attn_sink.to(torch.float32)

    def _cast_to_cache_dtype(self, args, kwargs):
        """Cast float attention inputs to the latent cache dtype.

        The MLA latent cache is bf16 (base pins it); the Kunlun DSA kernels
        reject a mixed q/kv dtype, so under an fp16 model the attention inputs
        (q, k, v, q_rope, k_rope) are cast to the cache dtype. Returns the
        rewritten (args, kwargs) and the original input dtype to restore on out.
        """
        cache_dtype = self.token_to_kv_pool.dtype
        orig_dtype = (
            args[0].dtype if args and isinstance(args[0], torch.Tensor) else None
        )

        def cast(t):
            """Cast a float tensor to the cache dtype, else pass it through."""
            if (
                isinstance(t, torch.Tensor)
                and t.is_floating_point()
                and t.dtype != cache_dtype
            ):
                return t.to(cache_dtype)
            return t

        args = tuple(cast(a) for a in args)
        for name in ("q_rope", "k_rope"):
            if name in kwargs:
                kwargs[name] = cast(kwargs[name])
        return args, kwargs, orig_dtype

    def forward_extend(self, *args, attn_sink=None, **kwargs):
        """Run the DSA extend kernel on cache-dtype inputs, then restore out dtype."""
        args, kwargs, orig_dtype = self._cast_to_cache_dtype(args, kwargs)
        out = super().forward_extend(
            *args, attn_sink=self._prepare_attn_sink(attn_sink), **kwargs
        )
        if orig_dtype is not None and out.dtype != orig_dtype:
            out = out.to(orig_dtype)
        return out

    def forward_decode(self, *args, attn_sink=None, **kwargs):
        """Run the DSA decode kernel on cache-dtype inputs, then restore out dtype."""
        args, kwargs, orig_dtype = self._cast_to_cache_dtype(args, kwargs)
        out = super().forward_decode(
            *args, attn_sink=self._prepare_attn_sink(attn_sink), **kwargs
        )
        if orig_dtype is not None and out.dtype != orig_dtype:
            out = out.to(orig_dtype)
        return out


class KunlunErnie55AttnBackend(KunlunDeepseekV4AttnBackend):
    """ERNIE 5.5: reuse the Kunlun DSV4 compressed-MLA backend for the HCA
    layers, and drive the MLA layers through a DSA sub-backend selected per
    layer by ``mla_layer_context`` -- mirroring base ``Ernie5_5AttnBackend``."""

    core_attn_metadata_cls = KunlunErnie55AttnMetadata

    def __init__(self, model_runner: "ModelRunner", **kwargs):
        super().__init__(model_runner, **kwargs)
        # No MLA layers in range (e.g. a layer-reduced model that is pure HCA)
        # means a plain DSV4 pool with no latent sub-pool; the model never enters
        # mla_layer_context, so run without the sub-backend.
        mla_kv_pool = getattr(self.token_to_kv_pool, "mla_kv_pool", None)
        if mla_kv_pool is None:
            self.mla_attn_backend = None
            return
        # Base keeps HCA metadata on a width it accepts (no C4 layer here).
        self.index_topk = DEFAULT_INDEX_TOPK

        hf_config = model_runner.model_config.hf_config
        mla_model_config = _MlaSubBackendView(
            model_runner.model_config,
            num_attention_heads=hf_config.hybrid_mla_num_attention_heads,
            qk_nope_head_dim=hf_config.hybrid_mla_qk_nope_head_dim,
            qk_rope_head_dim=hf_config.hybrid_mla_qk_rope_head_dim,
            kv_lora_rank=hf_config.hybrid_mla_kv_lora_rank,
        )
        self.mla_attn_backend = KunlunErnie55MlaAttnBackend(
            _MlaSubBackendView(
                model_runner,
                model_config=mla_model_config,
                token_to_kv_pool=mla_kv_pool,
                page_size=DSA_PAGE_SIZE,
            ),
            window=hf_config.sliding_window,
            # A multi-step draft step reads its own slice of the shared KV locs.
            speculative_step_id=kwargs.get("speculative_step_id", 0),
            topk=kwargs.get("topk", 0),
            speculative_num_steps=kwargs.get("speculative_num_steps", 0),
        )
        self.mla_attn_backend.prefill_attention_backend_str = "dsa"
        self.mla_attn_backend.decode_attention_backend_str = "dsa"

    @contextlib.contextmanager
    def mla_layer_context(self):
        """Run an MLA layer: publish the MLA sub-backend as the forward-context
        backend, which the DSA attention and indexer read directly."""
        if self.mla_attn_backend is None:
            yield
            return
        with forward_context(
            dataclasses.replace(
                get_forward_context(), attn_backend=self.mla_attn_backend
            )
        ):
            yield

    @contextlib.contextmanager
    def read_rows(self, rows, num_rows):
        """Delegate the row-read scope to the MLA sub-backend, if any."""
        if self.mla_attn_backend is None:
            yield
            return
        with self.mla_attn_backend.read_rows(rows, num_rows):
            yield

    def _dispatch_sub(self, name: str, *args, **kwargs) -> None:
        """Forward a metadata/graph-lifecycle call to the MLA sub-backend if it
        exists and exposes the method (its surface tracks the Kunlun DSA backend)."""
        if self.mla_attn_backend is None:
            return
        fn = getattr(self.mla_attn_backend, name, None)
        if fn is not None:
            fn(*args, **kwargs)

    def init_forward_metadata(self, forward_batch: "ForwardBatch") -> None:
        """Build HCA metadata, then the MLA sub-backend's metadata."""
        super().init_forward_metadata(forward_batch)
        self._dispatch_sub("init_forward_metadata", forward_batch)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        """Allocate graph state for both the HCA and MLA sub-backends."""
        super().init_cuda_graph_state(max_bs, max_num_tokens)
        self._dispatch_sub("init_cuda_graph_state", max_bs, max_num_tokens)

    def init_forward_metadata_out_graph(
        self, forward_batch: "ForwardBatch", in_capture: bool = False
    ) -> None:
        """Refresh out-graph metadata on both the HCA and MLA sub-backends."""
        super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)
        self._dispatch_sub(
            "init_forward_metadata_out_graph", forward_batch, in_capture=in_capture
        )

    def init_forward_metadata_in_graph(self, forward_batch: "ForwardBatch") -> None:
        """Refresh in-graph metadata on both the HCA and MLA sub-backends."""
        super().init_forward_metadata_in_graph(forward_batch)
        self._dispatch_sub("init_forward_metadata_in_graph", forward_batch)

    def init_forward_metadata_for_breakable_cuda_graph_capture(
        self, forward_batch: "ForwardBatch"
    ):
        """Build HCA metadata with the captured-metadata contract, and rebuild
        the MLA sub-backend's metadata eagerly.

        The HCA path needs ``use_prefill_cuda_graph=True`` so its compression
        metadata is shaped by the captured out_cache_loc bucket (DSV4's BCG
        contract). The MLA sub-backend has no captured-metadata contract, but
        its attention/indexer are eager BCG breaks, so freshly built metadata
        is exactly what replay reads.
        """
        metadata = super().init_forward_metadata_for_breakable_cuda_graph_capture(
            forward_batch
        )
        self._dispatch_sub("init_forward_metadata", forward_batch)
        return metadata

    def prepare_forward_metadata_for_breakable_cuda_graph_replay(
        self,
        capture_metadata,
        forward_batch: "ForwardBatch",
        *,
        static_forward_batch=None,
    ) -> None:
        """Refresh the HCA metadata in place, rebuild the MLA metadata eagerly."""
        super().prepare_forward_metadata_for_breakable_cuda_graph_replay(
            capture_metadata,
            forward_batch,
            static_forward_batch=static_forward_batch,
        )
        replay_batch = (
            static_forward_batch if static_forward_batch is not None else forward_batch
        )
        # One int32 seq_lens mirror per step, not per layer: the attention body
        # reads it 43 times per step and the values cannot change inside a step.
        try:
            from sglang_kunlun.hooks.layers.attention.kunlun_deepseek_v4_backend import (
                bump_seqlens_epoch,
            )

            bump_seqlens_epoch(replay_batch)
        except (AssertionError, AttributeError, ImportError, RuntimeError, ValueError):
            # Without the epoch the mirror falls back to copying per attention
            # call (correct, just slower) -- say so instead of failing silently.
            logger.warning(
                "[bcg] seq_lens mirror epoch not bumped; falling back to a "
                "per-layer copy",
                exc_info=True,
            )
        self._dispatch_sub("init_forward_metadata", replay_batch)

    def get_indexer_metadata(
        self, layer_id: int, forward_batch: "ForwardBatch"
    ) -> Optional[Any]:
        """Resolve the MLA layers' indexer metadata through the DSA sub-backend.

        Within a breakable prefill graph the indexer runs as an eager break, so
        the forward context carries this top-level backend rather than the
        sub-backend ``mla_layer_context`` published on the eager path. The HCA
        path never asks this method for its (separate) indexer.
        """
        if self.mla_attn_backend is None:
            return None
        return self.mla_attn_backend.get_indexer_metadata(layer_id, forward_batch)

    def shared_read_ends(self, fm):
        """Return the later read end of the HCA path and the MLA sub-backend."""
        from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds

        ends = [super().shared_read_ends(fm)]
        sub = getattr(self.mla_attn_backend, "shared_read_ends", None)
        if sub is not None:
            ends.append(sub(fm))
        return SharedReadEnds.max_of(tuple(ends))


class KunlunErnie55MultiStepBackend(KunlunDeepseekV4MultiStepBackend):
    """EAGLE self-draft multi-step backend for ERNIE 5.5.

    Same Kunlun DSV4 multi-step orchestration (per-step out/in-graph metadata),
    but each draft step is a ``KunlunErnie55AttnBackend`` so the MTP/NextN
    draft's MLA layer runs through the HCA + MLA/DSA dual-backend. Mirrors base
    ``Ernie5_5MultiStepBackend``.
    """

    def __init__(
        self, model_runner: "ModelRunner", topk: int, speculative_num_steps: int
    ):
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            DeepseekV4AttnBackend,
        )

        # Same container init as KunlunDeepseekV4MultiStepBackend, then build
        # ERNIE step backends instead of DSV4 ones.
        DeepseekV4AttnBackend.__init__(self, model_runner)
        self.model_runner = model_runner
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.attn_backends = [
            KunlunErnie55AttnBackend(
                model_runner,
                speculative_step_id=i,
                topk=topk,
                speculative_num_steps=speculative_num_steps,
            )
            for i in range(speculative_num_steps)
        ]
        self._mtp_probe_replay_calls = 0
