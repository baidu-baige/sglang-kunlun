# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""HTTP entrypoint hooks for Kunlun (P800).

The clean upstream sglang 0.5.14 ``http_server`` only registers ``/health`` and
``/health_generate``. The Kunlun plugin adds three deployment-facing
interfaces that the k8s gateway / PD orchestrator relies on:

* ``/ready``            – readiness probe that flips to 507 while the process is
                          being drained via an external stop signal.
* ``/health_forward``   – alias of the health-generate probe for existing clients.
* ``/get_instance_info``– instance topology / live load snapshot consumed by the
                          gateway to route PD traffic.

We cannot edit the sglang tree. Routes are installed onto the module-level
FastAPI ``app`` by :func:`install_routes`, which is invoked from two places so
it works in every process topology:

* ``launch_server`` AROUND hook (below) — covers the single-process HTTP server.
* the ``sitecustomize`` meta-path finder — covers ``--tokenizer-worker-num N``
  where uvicorn spawns *fresh* worker processes that re-import ``http_server``
  without ever running ``launch_server``/``load_plugins``. Runtime mutation in
  the parent does not propagate to those workers, so the routes must be
  (re)attached at module-import time in each worker.

:func:`install_routes` is idempotent (it drops the managed paths before
re-adding), so running it from both entry points is safe.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import time
import uuid

from fastapi import Request
from fastapi.responses import Response

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

# All health paths are served by the single shutdown-aware handler below,
# matching the deployment routes (``@app.get("/ready"|"/health"|"/health_forward"
# |"/health_generate")``).
_HEALTH_PATHS = ("/ready", "/health", "/health_forward", "/health_generate")
_INSTANCE_INFO_PATH = "/get_instance_info"
# /server_info + its deprecated /get_server_info alias await
# tokenizer_manager.get_internal_state(), a scheduler round-trip that never
# settles on a disaggregation-prefill server, so the smg router's
# discover_metadata probe times out and the prefill worker never registers.
# We serve both from a bounded handler below.
_SERVER_INFO_PATHS = ("/server_info", "/get_server_info")


def _stopped_by_external() -> bool:
    """Return True when an external drainer asked this instance to stop.

    The orchestrator writes ``stop`` into the file pointed to by
    ``SGLANG_STOP_SIGNAL_DIR`` (default ``/run/sglang/stop``) to gracefully take
    the instance out of rotation; ``/ready`` then reports 507 so the gateway
    stops routing new traffic to it.
    """
    signal_path = os.environ.get("SGLANG_STOP_SIGNAL_DIR", "/run/sglang/stop")
    if not signal_path:
        return False
    try:
        if os.path.exists(signal_path):
            with open(signal_path, "r") as f:
                return f.read().strip().lower() == "stop"
    except Exception as e:  # noqa: BLE001 - probe must never raise
        logger.info("Error reading stop signal file: %s", e)
    return False


def install_routes(hs=None) -> None:
    """Add the health/ready/instance-info routes onto sglang's ``app``.

    ``hs`` is the ``sglang.srt.entrypoints.http_server`` module. When called from
    the ``sitecustomize`` import hook the freshly-executed module is passed in
    directly (it is not yet published in ``sys.modules`` for a plain import);
    when called from the ``launch_server`` hook it is imported here.

    ``Request``/``Response`` are imported at module scope (not locally) so that
    FastAPI can resolve the ``request: Request`` annotation of the handler
    closures — under ``from __future__ import annotations`` the annotation is a
    string resolved against the *module* globals, not the local namespace.
    """
    if hs is None:
        from sglang.srt.entrypoints import http_server as hs

    app = getattr(hs, "app", None)
    if app is None:
        return

    async def health_generate(request: Request) -> Response:
        """Shutdown-aware health and readiness probe."""
        tm = hs._global_state.tokenizer_manager

        # Readiness: report 507 while being drained so the gateway de-routes us.
        if request.url.path.rstrip("/") == "/ready" and _stopped_by_external():
            logger.warning("Server is shutting down")
            return Response(content="Server is shutting down", status_code=507)

        if tm.gracefully_exit:
            logger.info("Health check request received during shutdown. Returning 503.")
            return Response(status_code=503)

        if tm.server_status == hs.ServerStatus.Starting:
            return Response(status_code=503)

        # /health and /ready are pure liveness probes and must never depend on a
        # generate round-trip. On a disaggregation-prefill server the health
        # generate below only settles via the (fake-bootstrap) decode hand-off,
        # so gating /health on it makes the probe hang whenever the prefill
        # engine is warming up, busy, or wedged. Generation-based probing stays
        # on /health_generate and /health_forward.
        if request.url.path.rstrip("/") in ("/health", "/ready"):
            return Response(status_code=200)

        sampling_params = {"max_new_tokens": 1, "temperature": 0.0}
        rid = f"{hs.HEALTH_CHECK_RID_PREFIX}_{uuid.uuid4().hex}"

        if getattr(tm, "is_image_gen", False):
            gri = tm.get_image_gen_health_check_request(rid, sampling_params)
        elif tm.is_generation:
            gri = hs.GenerateReqInput(
                rid=rid,
                input_ids=[0],
                sampling_params=sampling_params,
                log_metrics=False,
            )
            if tm.server_args.disaggregation_mode != hs.DisaggregationMode.NULL.value:
                gri.bootstrap_host = hs.FAKE_BOOTSTRAP_HOST
                gri.bootstrap_room = 0
        else:
            gri = hs.EmbeddingReqInput(
                rid=rid,
                input_ids=[0],
                sampling_params=sampling_params,
                log_metrics=False,
            )

        async def gen():
            async for _ in tm.generate_request(gri, request):
                break

        task = asyncio.create_task(gen())

        # Any response from the detokenizer/scheduler => server is healthy.
        tic = time.time()
        while time.time() < tic + hs.HEALTH_CHECK_TIMEOUT:
            await asyncio.sleep(1)
            if tm.last_receive_tstamp > tic:
                task.cancel()
                tm.rid_to_state.pop(rid, None)
                tm.server_status = hs.ServerStatus.Up
                return Response(status_code=200)

        task.cancel()
        tic_time = time.strftime("%H:%M:%S", time.localtime(tic))
        last_receive_time = time.strftime(
            "%H:%M:%S", time.localtime(tm.last_receive_tstamp)
        )
        logger.error(
            "Health check failed. Server couldn't get a response from detokenizer "
            "for last %s seconds. tic start time: %s. last_heartbeat time: %s",
            hs.HEALTH_CHECK_TIMEOUT,
            tic_time,
            last_receive_time,
        )
        tm.rid_to_state.pop(rid, None)
        tm.server_status = hs.ServerStatus.UnHealthy
        return Response(status_code=503)

    async def get_instance_info():
        """Return instance topology + live load, as consumed by the gateway."""
        tm = hs._global_state.tokenizer_manager
        server_args = tm.server_args

        chunked_prefill_enabled = server_args.chunked_prefill_size != -1

        current_input_tokens = 0
        for state in tm.rid_to_state.values():
            obj = getattr(state, "obj", None)
            input_ids = getattr(obj, "input_ids", None)
            if isinstance(input_ids, list):
                current_input_tokens += len(input_ids)

        max_running_requests = None
        if server_args.max_running_requests:
            max_running_requests = (
                server_args.max_running_requests * server_args.dp_size
            )

        return {
            "kv_role": server_args.disaggregation_mode,
            "dp_ranks": list(range(server_args.dp_size)),
            "dp_size": server_args.dp_size,
            "tp_size": server_args.tp_size,
            "nnodes": server_args.nnodes,
            "chunked_prefill_enabled": chunked_prefill_enabled,
            "chunked_prefill_size": server_args.chunked_prefill_size,
            "active_request_count": len(tm.rid_to_state),
            "max_running_requests": max_running_requests,
            "current_input_tokens": current_input_tokens,
        }

    async def server_info():
        """server_info / get_server_info without the hanging internal-state wait.

        Upstream ``server_info`` awaits ``get_internal_state()`` unconditionally;
        that scheduler round-trip never settles on a disaggregation-prefill
        server, so the smg router's ``discover_metadata`` probe times out and the
        prefill worker never registers. Bound the wait and fall back to an empty
        per-DP state so the metadata (server_args + scheduler_info) always
        returns quickly.
        """
        import dataclasses

        tm = hs._global_state.tokenizer_manager
        server_args = tm.server_args
        try:
            internal_states = await asyncio.wait_for(
                tm.get_internal_state(), timeout=2.0
            )
        except Exception:  # noqa: BLE001 - probe must never hang or raise
            internal_states = []
        payload = {
            **dataclasses.asdict(server_args),
            **hs._global_state.scheduler_info,
            "internal_states": internal_states,
            "version": hs.__version__,
        }
        try:
            payload["kv_events"] = server_args.describe_kv_events_publisher()
        except Exception:  # noqa: BLE001 - optional field
            pass
        return hs.msgspec_to_builtins(payload)

    # Drop any pre-existing routes we are about to (re)define so the
    # shutdown-aware handler is authoritative and we don't leave duplicates.
    managed = set(_HEALTH_PATHS) | {_INSTANCE_INFO_PATH} | set(_SERVER_INFO_PATHS)
    app.router.routes = [
        r for r in app.router.routes if getattr(r, "path", None) not in managed
    ]

    for path in _HEALTH_PATHS:
        app.add_api_route(path, health_generate, methods=["GET"])
    app.add_api_route(_INSTANCE_INFO_PATH, get_instance_info, methods=["GET"])
    for path in _SERVER_INFO_PATHS:
        app.add_api_route(path, server_info, methods=["GET"])

    logger.info(
        "sglang-kunlun: installed HTTP routes %s (pid=%s)",
        list(_HEALTH_PATHS) + [_INSTANCE_INFO_PATH],
        os.getpid(),
    )


def _ephemeral_port_floor() -> int:
    """Lowest port the kernel may hand out for an ephemeral bind."""
    try:
        with open("/proc/sys/net/ipv4/ip_local_port_range") as f:
            return int(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        return 32768


def pin_nccl_port(server_args) -> None:
    """Pin ``nccl_port`` below the ephemeral range for dp-attention servers.

    sglang picks ``nccl_port`` with ``get_free_port()`` (bind port 0, then close)
    and the ``DataParallelController`` allocates its per-worker ZMQ ports the
    same way a moment later. Linux hands out the *same* just-released ephemeral
    port again, so the controller keeps binding exactly the port the rank-0
    scheduler is about to use for its TCPStore, and startup dies with
    ``EADDRINUSE`` on that port. Choosing a free port below
    ``ip_local_port_range`` makes the collision impossible: no ephemeral bind
    can ever land there.
    """
    if server_args.nccl_port is not None or not server_args.enable_dp_attention:
        return
    reserved = {server_args.port, server_args.disaggregation_bootstrap_port}
    for port in range(_ephemeral_port_floor() - 1, 1024, -1):
        if port in reserved:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("", port))
            except OSError:
                continue
        if hasattr(server_args, "override"):
            server_args.override("sglang-kunlun:pin_nccl_port", nccl_port=port)
        else:
            server_args.nccl_port = port
        logger.info("sglang-kunlun: pinned nccl_port to %d", port)
        return
    logger.warning("sglang-kunlun: found no free port below the ephemeral range")


_WARMUP_TOKENS_ENV = "SGLANG_KUNLUN_WARMUP_TOKENS"
_DEFAULT_WARMUP_TOKENS = 16384


def long_context_prefill_warmup(server_args) -> None:
    """Run one long synthetic prefill before the server accepts traffic.

    The stock disaggregation warm-up only pushes four tokens through the model,
    which never touches the long-context prefill path (NSA context parallelism,
    the paged compress/indexer caches, the MoE dispatch workspaces). Those
    buffers are allocated lazily and are read past the region the first request
    fills, so on a fresh process the first *long* request reads uninitialised
    device memory (NaN) and degenerates into an empty / BOS-only answer, while
    every later request is fine. Pushing one long prompt through here makes the
    first real request behave like the second one.
    """
    if server_args.disaggregation_mode != "prefill":
        return
    num_tokens = int(os.environ.get(_WARMUP_TOKENS_ENV, _DEFAULT_WARMUP_TOKENS))
    if num_tokens <= 0:
        return
    if server_args.max_prefill_tokens:
        num_tokens = min(num_tokens, server_args.max_prefill_tokens)
    # The warm-up request carries FAKE_BOOTSTRAP_HOST, i.e. it is served by the
    # fake KV sender, which only converges on a request that fits in ONE prefill
    # chunk.  A multi-chunk prompt (16384 tokens > chunked_prefill_size 8192) is
    # re-prefilled from scratch on every scheduler pass: #cached-token stays 0,
    # the KV of each failed attempt is never released, and the pool walks to
    # 100% until alloc_extend is handed an empty free-page list and the XPU
    # alloc kernel aborts the whole server ([ASSERT-FAIL] "0 Tensor length").
    # Cap the warm-up to a single chunk so it still touches the long-context
    # prefill path but completes in one forward.
    chunk = server_args.chunked_prefill_size
    if chunk and num_tokens > chunk:
        logger.info(
            "sglang-kunlun: long-context warmup capped %d -> %d tokens "
            "(one prefill chunk; a fake-bootstrap warm-up does not converge "
            "across chunks)",
            num_tokens,
            chunk,
        )
        num_tokens = chunk

    import requests
    from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST

    dp_size = max(server_args.dp_size, 1)
    # Deterministic spread of token ids so the MoE routing touches many experts.
    input_ids = [(i * 7919) % 60000 + 16 for i in range(num_tokens)]
    payload = {
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": 1,
            "ignore_eos": True,
        },
        "bootstrap_host": [FAKE_BOOTSTRAP_HOST] * dp_size,
        "bootstrap_room": [
            i * (2**63 // dp_size) + (i % max(server_args.tp_size, 1)) + 1
            for i in range(dp_size)
        ],
        "input_ids": [input_ids] * dp_size,
    }
    headers = {}
    if server_args.api_key:
        headers["Authorization"] = f"Bearer {server_args.api_key}"
    t0 = time.time()
    res = requests.post(
        server_args.url() + "/generate",
        json=payload,
        headers=headers,
        timeout=1800,
        verify=server_args.ssl_verify(),
    )
    logger.info(
        "sglang-kunlun: long-context warmup (%d tokens) -> %s in %.1fs",
        num_tokens,
        res.status_code,
        time.time() - t0,
    )


def start_long_context_warmup(server_args) -> None:
    """Fire :func:`long_context_prefill_warmup` once the server is up.

    Runs in a background thread so it cannot block ``launch_server``; it waits
    for the health endpoint (which only answers after sglang's own warm-up) and
    then pushes one long prompt through the model.
    """
    import threading

    if server_args.disaggregation_mode != "prefill":
        return

    def runner():
        import requests

        url = server_args.url()
        deadline = time.time() + 1800
        while time.time() < deadline:
            try:
                res = requests.get(
                    url + "/health_generate", timeout=60, verify=server_args.ssl_verify()
                )
                if res.status_code == 200:
                    break
            except Exception:  # noqa: BLE001 - server not up yet
                pass
            time.sleep(5)
        else:
            logger.warning(
                "sglang-kunlun: long-context warmup skipped (server not ready)"
            )
            return
        try:
            long_context_prefill_warmup(server_args)
        except Exception:  # noqa: BLE001 - warm-up must never break serving
            logger.exception("sglang-kunlun: long-context warmup failed")

    threading.Thread(target=runner, name="kunlun-long-warmup", daemon=True).start()
    logger.info("sglang-kunlun: long-context warmup thread started")


@plugin_hook(
    "sglang.srt.entrypoints.http_server.launch_server",
    type=HookType.AROUND,
)
def launch_server_kunlun(original_fn, *args, **kwargs):
    """Install the deployment routes onto ``app`` before uvicorn starts.

    Covers the single-process HTTP server. For ``--tokenizer-worker-num N`` the
    worker processes are handled by the ``sitecustomize`` import hook instead.
    """
    try:
        install_routes()
    except Exception:  # noqa: BLE001 - never block server launch
        logger.exception("sglang-kunlun: failed to install health/instance routes")
    server_args = kwargs.get("server_args") or (args[0] if args else None)
    if server_args is not None:
        pin_nccl_port(server_args)
        try:
            start_long_context_warmup(server_args)
        except Exception:  # noqa: BLE001 - never block server launch
            logger.exception("sglang-kunlun: failed to start long-context warmup")
    return original_fn(*args, **kwargs)


def patch_completion_request_is_warmup() -> None:
    """Declare ``is_warmup`` on ``CompletionRequest``.

    ``OpenAIServingCompletion._convert_to_internal_request`` reads
    ``request.is_warmup`` unconditionally, but only the warmup path in
    ``http_server`` injects that key and the field is missing from the
    ``CompletionRequest`` schema, so every ``/v1/completions`` call fails with
    ``AttributeError``. A class-level default keeps the attribute lookup working
    without touching the request schema.
    """
    from sglang.srt.entrypoints.openai.protocol import CompletionRequest

    if getattr(CompletionRequest, "is_warmup", None) is None:
        CompletionRequest.is_warmup = False
        logger.info("sglang-kunlun: defaulted CompletionRequest.is_warmup to False")


def patch_generate_req_input_extra_kwargs() -> None:
    """Let ``GenerateReqInput`` tolerate request fields it does not declare.

    ``OpenAIServingCompletion`` forwards ``is_warmup`` to ``GenerateReqInput``,
    which has no such field, so every ``/v1/completions`` call raises
    ``TypeError``. Unknown keywords are stored as plain attributes instead of
    aborting the request.
    """
    import inspect

    from sglang.srt.managers.io_struct import GenerateReqInput

    if getattr(GenerateReqInput, "_kunlun_tolerates_extra_kwargs", False):
        return

    original_init = GenerateReqInput.__init__
    accepted = set(inspect.signature(original_init).parameters) - {"self"}

    def __init__(self, *args, **kwargs):
        extras = {k: kwargs.pop(k) for k in list(kwargs) if k not in accepted}
        original_init(self, *args, **kwargs)
        for name, value in extras.items():
            object.__setattr__(self, name, value)

    GenerateReqInput.__init__ = __init__
    GenerateReqInput._kunlun_tolerates_extra_kwargs = True
    logger.info("sglang-kunlun: GenerateReqInput now ignores undeclared fields")


def patch_function_call_parser_legacy_tag_alias() -> None:
    """Alias the misspelled ``FunctionCallParser._get_legacy_structural_tag``.

    ``FunctionCallParser.get_structure_tag`` calls
    ``self._get_legacy_structural_tag()``, but the method is defined as
    ``get_legacy_structural_tag`` (no leading underscore), so every
    ``tool_choice="auto"`` request served by a structural-tag-capable detector
    fails with ``AttributeError``. Installing the underscored name as an alias
    keeps that call site working, and it is a no-op once upstream renames either
    side.
    """
    try:
        from sglang.srt.function_call.function_call_parser import FunctionCallParser
    except Exception as exc:  # noqa: BLE001 - optional upstream module
        logger.warning("sglang-kunlun: function call parser import skipped (%s)", exc)
        return

    if hasattr(FunctionCallParser, "_get_legacy_structural_tag"):
        return

    target = getattr(FunctionCallParser, "get_legacy_structural_tag", None)
    if target is None:
        logger.warning(
            "sglang-kunlun: no get_legacy_structural_tag to alias; upstream layout changed"
        )
        return

    FunctionCallParser._get_legacy_structural_tag = target
    logger.info(
        "sglang-kunlun: aliased FunctionCallParser._get_legacy_structural_tag "
        "-> get_legacy_structural_tag"
    )
