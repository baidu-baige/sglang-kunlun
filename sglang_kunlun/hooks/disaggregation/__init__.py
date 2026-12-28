"""Disaggregation patches for Kunlun (P800).

Source: kunlun-0.5.10-mimo: sgl-kernel/.../patch/disaggregation/__init__.py

The community decode/prefill code sets ``kv_args.kv_data_lens`` /
``state_data_lens`` directly from the kv-pool buffer infos. On Kunlun, RDMA
registration requires 2MiB-aligned lengths, so we round each entry up before
``KVManager`` is built. This wraps ``get_contiguous_buf_infos`` /
``get_state_buf_infos`` on the kv-pool instances right before
``_init_kv_manager`` is invoked.

Implementation note: this patch wraps an instance-level method bound at
runtime (after ``self.token_to_kv_pool`` exists), not a class-level method.
The plugin framework's REPLACE works on class targets only, so we install
this with an AROUND hook on the queue's ``_init_kv_manager`` class method.

The MR *start* needs the same alignment; that half lives in
``mooncake/conn.py``, which reuses ``ALIGNMENT_2M`` from here.
"""

from __future__ import annotations

import logging

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

ALIGNMENT_2M = 2 * 1024 * 1024


def _align(values):
    return [(x + ALIGNMENT_2M - 1) // ALIGNMENT_2M * ALIGNMENT_2M for x in values]


def _wrap_buf_infos(orig):
    def _wrapped(*args, **kwargs):
        ptrs, lens, items = orig(*args, **kwargs)
        return ptrs, _align(lens), items

    return _wrapped


def _patch_pool(pool):
    if pool is None:
        return
    # Hybrid pools also need their PD ``end_layer`` set here; do it before the
    # 2MiB-alignment early-return so it is never skipped for an already-aligned
    # pool. Idempotent + no-op on non-hybrid pools.
    _ensure_hybrid_pd_layer_range(pool)
    if getattr(pool, "_kunlun_2m_aligned", False):
        return
    if hasattr(pool, "get_contiguous_buf_infos"):
        pool.get_contiguous_buf_infos = _wrap_buf_infos(pool.get_contiguous_buf_infos)
    if hasattr(pool, "get_state_buf_infos"):
        pool.get_state_buf_infos = _wrap_buf_infos(pool.get_state_buf_infos)
    # MiniMax sparse pools ship the block-selector K cache on the state channel
    # through this third name (``MiniMaxSparseKVPool.get_index_k_state_buf_infos``
    # -> StateType.MINIMAX_INDEX_K); it never goes through the two methods above,
    # so without this wrap its lengths stay unaligned and the decode side selects
    # sparse blocks from a corrupted index-K cache.
    if hasattr(pool, "get_index_k_state_buf_infos"):
        pool.get_index_k_state_buf_infos = _wrap_buf_infos(
            pool.get_index_k_state_buf_infos
        )
    pool._kunlun_2m_aligned = True


def _ensure_hybrid_pd_layer_range(pool):
    """PD fix: give HybridLinearKVPool the ``end_layer`` the prefill
    KVManager expects.

    Upstream ``disaggregation/prefill.py`` builds the KVArgs with
    ``prefill_start_layer`` via ``_transfer_start_layer`` (a *full-attention-
    relative* index for hybrid pools) but reads ``prefill_end_layer`` straight
    off ``pool.end_layer``. HybridLinearKVPool (Kimi-Linear: only the full-attn
    / MLA layers keep KV, the KDA/linear layers use recurrent state) never
    defines ``end_layer`` -> AttributeError at init.

    To stay consistent with ``_transfer_start_layer`` we set ``end_layer`` in the
    same full-attention-relative space:
        (# full-attn layers with id < start_layer) + full_layer_nums
    which brackets exactly the full-attn KV layer groups this rank transfers.
    """
    if pool is None:
        return
    try:
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
    except Exception:
        return
    if isinstance(pool, HybridLinearKVPool) and not hasattr(pool, "end_layer"):
        start = getattr(pool, "start_layer", 0) or 0
        mapping = getattr(pool, "full_attention_layer_id_mapping", {})
        n_before = sum(1 for lid in mapping if lid < start)
        pool.end_layer = n_before + pool.full_layer_nums
        logger.info(
            "sglang-kunlun: set HybridLinearKVPool.end_layer=%d "
            "(start_layer=%d, full_layer_nums=%d) for PD prefill KVManager",
            pool.end_layer,
            start,
            pool.full_layer_nums,
        )


def _kunlun_init_kv_manager_around(original_fn, self):
    """AROUND wrapper: align kv-pool buf-infos to 2MiB before init."""
    _patch_pool(getattr(self, "token_to_kv_pool", None))
    _patch_pool(getattr(self, "draft_token_to_kv_pool", None))
    if getattr(self, "scheduler", None) is not None and getattr(
        self.scheduler, "enable_hisparse", False
    ):
        _patch_pool(self.scheduler.hisparse_coordinator.mem_pool_host)
    return original_fn(self)


# Register AROUND on both decode and prefill queues
plugin_hook(
    "sglang.srt.disaggregation.decode.DecodePreallocQueue._init_kv_manager",
    type=HookType.AROUND,
)(_kunlun_init_kv_manager_around)

plugin_hook(
    "sglang.srt.disaggregation.prefill.PrefillBootstrapQueue._init_kv_manager",
    type=HookType.AROUND,
)(_kunlun_init_kv_manager_around)


# ---------------------------------------------------------------------------
# HiSparse + real-PD decode warmup
#
# The boot-time PD disaggregation warmup posts ``dp_size`` fake-bootstrap
# requests (``FAKE_BOOTSTRAP_HOST``) straight into the decode transfer queue.
# With ``--enable-hisparse`` those requests hit ``admit_request_direct`` /
# ``_preload_to_device_buffer``, which assume a real RDMA'd host-pool entry; a
# fake request has none, so some DP ranks never produce their warmup token and
# the DP-attention all_gather in ``get_next_disagg_decode_batch_to_run``
# dead-locks (py-spy 2026-10-03: ranks split between ``all_gather`` and
# ``recv_requests``, ``num_running_reqs == 0``, zero warmup POSTs completed).
#
# The decode CUDA graph is already captured before warmup runs, so the only
# thing the warmup still does is flip ``server_status`` to ``Up``.  When
# ``DSV4_HS_SKIP_PD_WARMUP=1`` we return success without sending the fake
# requests; readiness is then proven by the pipeline's real router smoke
# (a genuine prefill -> decode request), which is a stronger gate than the
# fake-bootstrap self-warmup it replaces.
# ---------------------------------------------------------------------------
@plugin_hook(
    "sglang.srt.entrypoints.http_server._send_disaggregation_warmup_requests",
    type=HookType.AROUND,
)
async def _skip_hisparse_pd_warmup(original_fn, *args, **kwargs):
    # Decide from the http-server process's own global state, which is where
    # this warmup runs. Env vars do not propagate to sglang's tokenizer workers
    # (verified 2026-10-03), and the ``memory`` runtime namespace may not be
    # published in that process, so read enable_hisparse off the live
    # TokenizerManager's server_args, with get_memory() as a fallback.
    enabled = False
    try:
        from sglang.srt.entrypoints import http_server as _hs

        gs = getattr(_hs, "_global_state", None)
        sa = getattr(getattr(gs, "tokenizer_manager", None), "server_args", None)
        if sa is not None:
            enabled = bool(getattr(sa, "enable_hisparse", False))
    except Exception:
        enabled = False
    if not enabled:
        try:
            from sglang.srt.runtime_context import get_memory

            enabled = bool(get_memory().enable_hisparse)
        except Exception:
            enabled = False
    if enabled:
        from sglang.srt.runtime_context import get_parallel

        dp_size = get_parallel().dp_size
        logger.warning(
            "sglang-kunlun: skipping fake-bootstrap PD warmup for HiSparse "
            "decode (graph already captured); router smoke will gate readiness."
        )
        return [200] * dp_size
    return await original_fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# Tail-graph startup warmup
#
# The prefill late-layer tail graph captures lazily on its first eligible
# prefill (after RowBucketGraphRunner's warm gate).  The normal PD warmup only
# sends a 4-token request, so the graph capture otherwise lands on the first
# real 32K request.  When tail graph is enabled, add one full-prefill-size
# synthetic request to the PD warmup so the buckets are captured before the
# server is marked ready.  Set SGLANG_KUNLUN_PREFILL_TAIL_GRAPH_WARMUP=0 to
# restore the old lazy-capture behavior.
# ---------------------------------------------------------------------------
def _tail_graph_warmup_enabled() -> bool:
    import os

    tail_enabled = os.environ.get("SGLANG_KUNLUN_PREFILL_TAIL_GRAPH", "1")
    if tail_enabled.strip().lower() in ("0", "false", "no", "off"):
        return False
    warmup_enabled = os.environ.get("SGLANG_KUNLUN_PREFILL_TAIL_GRAPH_WARMUP", "1")
    if warmup_enabled.strip().lower() in ("0", "false", "no", "off"):
        return False
    try:
        from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel

        if get_disagg().disaggregation_mode != "prefill":
            return False
        if not get_exec().features.enable_decoder_swa_bounded_replay:
            return False
        if get_parallel().attn_cp_size <= 1:
            # The CP tail hook is the optimization this warmup targets.
            return False
    except Exception:
        return False
    return True


def _tail_graph_warmup_tokens() -> int:
    try:
        from sglang.srt.runtime_context import get_schedule

        schedule = get_schedule()
        tokens = getattr(schedule, "max_prefill_tokens", None)
        if tokens is None:
            tokens = getattr(schedule, "chunked_prefill_size", None)
        tokens = int(tokens or 32768)
        return max(1, tokens)
    except Exception:
        return 32768


async def _send_tail_graph_warmup_requests(url, headers, ssl_verify, timeout):
    import ssl

    import aiohttp

    from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
    from sglang.srt.runtime_context import get_parallel

    ssl_context = (
        ssl_verify
        if isinstance(ssl_verify, bool)
        else ssl.create_default_context(cafile=ssl_verify)
    )
    num_tokens = _tail_graph_warmup_tokens()
    # Four cycling valid text token ids; the content is irrelevant to shape and
    # graph capture, only the request length matters.
    input_ids = ([10, 11, 12, 13] * ((num_tokens + 3) // 4))[:num_tokens]
    logger.warning(
        "sglang-kunlun: sending %d-token prefill warmup request to capture tail graph",
        num_tokens,
    )

    async def send_one(session, dp_rank):
        payload = {
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": 1,
                "ignore_eos": True,
            },
            "bootstrap_host": FAKE_BOOTSTRAP_HOST,
            "bootstrap_room": dp_rank,
            "input_ids": input_ids,
            "routed_dp_rank": dp_rank,
        }
        async with session.post(
            url + "/generate", json=payload, ssl=ssl_context
        ) as response:
            await response.read()
            return response.status

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=timeout), headers=headers
    ) as session:
        for dp_rank in range(get_parallel().num_dp_ranks):
            status = await send_one(session, dp_rank)
            if status != 200:
                logger.warning(
                    "sglang-kunlun: tail graph warmup request failed: "
                    "dp_rank=%s status=%s",
                    dp_rank,
                    status,
                )


@plugin_hook(
    "sglang.srt.entrypoints.http_server._send_disaggregation_warmup_requests",
    type=HookType.AROUND,
)
async def _warmup_tail_graph_kunlun(
    original_fn, url, headers, ssl_verify, timeout
):
    status_codes = await original_fn(url, headers, ssl_verify, timeout)
    if _tail_graph_warmup_enabled():
        try:
            await _send_tail_graph_warmup_requests(url, headers, ssl_verify, timeout)
        except Exception:
            logger.exception("sglang-kunlun: tail graph warmup request failed")
    return status_codes


# Imported here so their hooks register with the rest of the package. Must stay
# at the bottom: ``mooncake.conn`` reads ``ALIGNMENT_2M`` from this module.
# The DSPARK draft seed across the PD boundary lives in its own module; importing
# it here registers its hooks with the rest of the disaggregation package.
from sglang_kunlun.hooks.disaggregation import dspark_hidden_states  # noqa: E402,F401
from sglang_kunlun.hooks.disaggregation import fake_send_noop  # noqa: E402,F401
from sglang_kunlun.hooks.disaggregation import mooncake  # noqa: E402,F401
