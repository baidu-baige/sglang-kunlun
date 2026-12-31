# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Optional Python-side dtype/shape probe for selected Kunlun operators."""

from __future__ import annotations

import atexit
import functools
import json
import os
import threading
import time
from collections import defaultdict
from typing import Any, Callable

KUNLUN_OPS = (
    "causal_conv1d_fn",
    "quant2d",
    "moe_fc",
    "rmsnorm",
    "moe_pre_sorted",
    "reduce_sum",
    "kimi_delta_attention",
    "set_mla_kv_buffer_triton",
    "prefill_attention",
    "gen_block_statistic",
)

XSPEEDGATE_OPS = (
    "attn_res",
    "situ_and_mul",
    "l2norm_fwd",
    "moe_route_radix",
    "layer_norm_gated_fwd",
    "write_req_to_token_pool",
    "compute_position_kernel",
)

_records: dict[tuple[str, tuple[str, ...], tuple[Any, ...], tuple[Any, ...]], int] = defaultdict(int)
_lock = threading.Lock()
_installed = False


def _scalar_meta(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return type(value).__name__


def _tensor_meta(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[str, ...], tuple[Any, ...], tuple[Any, ...]]:
    import torch

    dtypes: list[str] = []
    shapes: list[Any] = []
    scalars: list[Any] = []
    for value in args:
        if isinstance(value, torch.Tensor):
            dtypes.append(str(value.dtype))
            shapes.append(tuple(int(dim) for dim in value.shape))
        else:
            scalars.append(_scalar_meta(value))
    for name, value in kwargs.items():
        if isinstance(value, torch.Tensor):
            dtypes.append(f"{name}={value.dtype}")
            shapes.append((name, tuple(int(dim) for dim in value.shape)))
        else:
            scalars.append((name, _scalar_meta(value)))
    return tuple(dtypes), tuple(shapes), tuple(scalars)


def _wrap(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            dtypes, shapes, scalars = _tensor_meta(args, kwargs)
            with _lock:
                _records[(name, dtypes, shapes, scalars)] += 1
        except Exception:
            pass
        return fn(*args, **kwargs)

    return wrapper


def _dump(path: str) -> None:
    with _lock:
        rows = [
            {
                "op": key[0],
                "dtypes": list(key[1]),
                "shapes": [list(shape) if isinstance(shape, tuple) else shape for shape in key[2]],
                "scalars": list(key[3]),
                "count": count,
            }
            for key, count in _records.items()
        ]
    tmp_path = f"{path}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as stream:
            json.dump(rows, stream, ensure_ascii=False, indent=1, default=str)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def install_op_probe() -> None:
    """Install the optional wrappers when the probe environment switch is enabled."""
    global _installed
    if _installed or os.environ.get("SGLANG_KUNLUN_OP_PROBE", "0").lower() not in {"1", "true"}:
        return
    _installed = True

    import kunlun_ops
    import xspeedgate_ops

    patched: list[str] = []
    for name in KUNLUN_OPS:
        fn = getattr(kunlun_ops, name, None)
        if fn is None:
            continue
        setattr(kunlun_ops, name, _wrap(f"kunlun_ops.{name}", fn))
        patched.append(f"kunlun_ops.{name}")

    namespace = xspeedgate_ops.ops
    for name in XSPEEDGATE_OPS:
        fn = getattr(namespace, name, None)
        if fn is None:
            continue
        setattr(namespace, name, _wrap(f"xspeedgate_ops.{name}", fn))
        patched.append(f"xspeedgate_ops.{name}")

    rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or str(os.getpid())
    path = os.environ.get("SGLANG_KUNLUN_OP_PROBE_OUT", f"/tmp/k3_op_probe_rank{rank}.json")
    atexit.register(_dump, path)

    def periodic_dump() -> None:
        while True:
            time.sleep(30)
            _dump(path)

    threading.Thread(target=periodic_dump, daemon=True, name="k3-op-probe").start()
    print(f"[op_probe] installed {len(patched)}/17 -> {path}", flush=True)
