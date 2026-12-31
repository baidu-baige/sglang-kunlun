# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun pre-import shim for CUDA-compatible runtime behavior."""

from __future__ import annotations

import threading


_FLOAT16_KV_PATCH_LOCK = threading.Lock()


def _patch_fla_utils_if_loaded() -> None:
    import sys
    import torch

    module = sys.modules.get("sglang.srt.layers.attention.fla.utils")
    if module is None:
        return

    def get_available_device() -> str:
        return "cuda"

    def _check_platform() -> str:
        return "nvidia"

    module.get_available_device = get_available_device
    module._check_platform = _check_platform
    module.device = "cuda"
    module.device_torch_lib = torch.cuda
    module.device_platform = "nvidia"
    module.is_amd = False
    module.is_intel = False
    module.is_nvidia = True
    module.is_intel_alchemist = False
    module.is_nvidia_hopper = False



def _patch_torch_cuda_symm_mem_apis() -> None:
    """Provide no-op stubs for pynccl symmetric-memory CUDA private APIs.

    ``sglang.srt.distributed.device_communicators.pynccl_allocator`` does a
    top-level ``from torch.cuda.memory import (..., _cuda_beginAllocateCurrentThreadToPool,
    _cuda_endAllocateToPool, _cuda_releasePool)``. These private CUDA-graph
    mempool helpers only exist on newer upstream torch (2.6+); the Kunlun
    runtime ships an older torch (2.5.x) that lacks them, so the import crashes
    even though Kunlun never enables pynccl symmetric memory.

    We add no-op stubs so the import succeeds. They are only ever *called* from
    ``SymmetricMemoryContext`` (guarded by ``enable_symm_mem``, which Kunlun
    does not turn on), so these stubs never run on the hot path.
    """
    import torch

    mem = getattr(torch.cuda, "memory", None)
    if mem is None:
        return

    for name in (
        "_cuda_beginAllocateCurrentThreadToPool",
        "_cuda_endAllocateToPool",
        "_cuda_releasePool",
    ):
        if not hasattr(mem, name):

            def _unsupported(*_a, _name=name, **_kw):
                raise NotImplementedError(
                    f"torch.cuda.memory.{_name} is not available on the Kunlun "
                    "runtime; pynccl symmetric memory (enable_symm_mem) is "
                    "unsupported on XPU."
                )

            setattr(mem, name, _unsupported)

    # Mirror onto torch._C so the ``after_2_8_0`` branch in pynccl_allocator
    # (which calls torch._C._cuda_*) also resolves to a stub if reached.
    _C = getattr(torch, "_C", None)
    if _C is not None:
        for name in (
            "_cuda_beginAllocateCurrentThreadToPool",
            "_cuda_beginAllocateToPool",
            "_cuda_endAllocateToPool",
            "_cuda_endAllocateCurrentStreamToPool",
            "_cuda_releasePool",
        ):
            if not hasattr(_C, name):

                def _unsupported_c(*_a, _name=name, **_kw):
                    raise NotImplementedError(
                        f"torch._C.{_name} is not available on the Kunlun runtime."
                    )

                setattr(_C, name, _unsupported_c)


def _patch_flashinfer_optional_symbols() -> None:
    """Inject stubs for optional flashinfer symbols imported at sglang import time.

    Several sglang 0.5.14 modules do *top-level* ``from flashinfer.X import Y``
    inside their ``if _is_cuda:`` block (e.g.
    ``sglang/srt/layers/attention/vision.py`` imports
    ``cudnn_batch_prefill_with_kv_cache``). Because Kunlun masquerades as CUDA
    (``is_cuda()`` -> True), these imports run, but the Kunlun-side flashinfer
    build lacks the symbol, so the import crashes before any plugin hook (which
    is registered later via ``register_all()``) can patch it.

    We pre-inject no-op-raising stubs here so the top-level import succeeds.
    They only raise if actually *called* on the Kunlun path (which doesn't use
    these CUDA-only flashinfer kernels).
    """
    import importlib

    symbols = [
        ("flashinfer.prefill", "cudnn_batch_prefill_with_kv_cache"),
        ("flashinfer.gemm", "mm_M1_16_K7168_N256"),
    ]
    for module_path, symbol_name in symbols:
        try:
            module = importlib.import_module(module_path)
        except Exception:
            continue
        if not hasattr(module, symbol_name):

            def _unsupported(*_a, _name=symbol_name, **_kw):
                raise RuntimeError(
                    f"flashinfer.{_name} is not supported by the Kunlun backend"
                )

            setattr(module, symbol_name, _unsupported)


def _patch_triton_jit_unknown_kwargs() -> None:
    """Make ``triton.jit`` tolerate decorator kwargs this Triton build lacks.

    The runtime pins Triton 3.0.0, whose ``jit`` signature is
    ``(fn, version, repr, launch_metadata, do_not_specialize, debug, noinline)``.
    SGLang's kernel modules are written against Triton >= 3.2 and pass newer
    *specialisation hints* such as ``do_not_specialize_on_alignment`` (e.g.
    ``sglang/kernels/ops/attention/dsa/transform_index.py``).  Those are
    performance hints only, but the ``TypeError`` is raised at **import time**,
    so a module whose device kernels are never launched on Kunlun still takes
    the whole attention backend down with it.

    Dropping unknown kwargs is therefore the minimal fix: no kernel semantics
    change (the kernels remain non-runnable on XPU and are shimmed separately),
    and every dropped name is logged once as evidence.
    """
    import inspect
    import logging

    try:
        import triton
    except Exception:
        return

    original = getattr(triton, "jit", None)
    if original is None or getattr(original, "_kunlun_tolerant_kwargs", False):
        return

    try:
        allowed = set(inspect.signature(original).parameters) - {"fn"}
    except (TypeError, ValueError):
        return

    logger = logging.getLogger(__name__)
    dropped_names = set()

    def jit(fn=None, **kwargs):
        dropped = [name for name in kwargs if name not in allowed]
        for name in dropped:
            kwargs.pop(name)
            if name not in dropped_names:
                dropped_names.add(name)
                logger.info(
                    "sglang-kunlun: triton.jit does not accept %r on this "
                    "runtime; hint dropped at decoration time",
                    name,
                )
        if fn is None:
            return original(**kwargs)
        return original(fn, **kwargs)

    jit._kunlun_tolerant_kwargs = True
    jit._kunlun_original = original
    triton.jit = jit


def _install_deep_gemm_stub() -> None:
    """Materialise a ``deep_gemm`` module before any DSA module imports it.

    ``sglang/srt/layers/attention/dsa/dsa_indexer.py`` does, at **module scope**::

        if _is_cuda:
            try:
                import deep_gemm
            except ImportError as e:
                deep_gemm = e

    Kunlun reports ``_is_cuda == True``, so hiding behind that constant is not an
    option: with no ``deep_gemm`` installed the module-level name is frozen to the
    ``ImportError`` instance, and every later ``deep_gemm.<op>()`` (first hit:
    ``self.sm_count = deep_gemm.get_num_sms()`` in ``Indexer.__init__``) raises
    ``AttributeError: 'ModuleNotFoundError' object has no attribute ...``.

    Two parts, both required:

    * create the stub module — for every ``dsa_*`` module imported *after* this;
    * repair module globals that already captured the exception — for the module
      imported *before* it.  Only ``ImportError`` values are rewritten, so no
      unrelated ``None``/sentinel global can be clobbered.

    The real symbols are supplied later by ``kernels/deep_geem_hook.py`` (which
    registers ``get_num_sms`` / ``get_paged_mqa_logits_metadata``) and by the
    glm53 shim batch (``fp8_mqa_logits`` / ``fp8_paged_mqa_logits``); this only
    guarantees the module exists and that the value is a module, never an
    exception.
    """
    import importlib
    import logging
    import sys
    import types

    module = sys.modules.get("deep_gemm")
    if not isinstance(module, types.ModuleType):
        try:
            module = importlib.import_module("deep_gemm")
        except Exception:
            module = None
    if not isinstance(module, types.ModuleType):
        module = types.ModuleType("deep_gemm")
        sys.modules["deep_gemm"] = module

    if not hasattr(module, "get_num_sms"):

        def get_num_sms() -> int:
            """Kunlun SM/cluster count used by the NSA indexer scheduler."""
            return 32

        module.get_num_sms = get_num_sms

    if not hasattr(module, "get_paged_mqa_logits_metadata"):

        def get_paged_mqa_logits_metadata(seqlens=None, *args, **kwargs):
            """Empty (single-launch) DeepGEMM tile schedule."""
            import torch

            device = seqlens.device if isinstance(seqlens, torch.Tensor) else None
            return torch.empty(0, dtype=torch.int32, device=device)

        module.get_paged_mqa_logits_metadata = get_paged_mqa_logits_metadata

    repaired = 0
    for name, mod in list(sys.modules.items()):
        if mod is None or not (name == "sglang" or name.startswith("sglang.")):
            continue
        namespace = getattr(mod, "__dict__", None)
        if not namespace or namespace.get("deep_gemm") is module:
            continue
        if isinstance(namespace.get("deep_gemm"), ImportError):
            try:
                setattr(mod, "deep_gemm", module)
                repaired += 1
            except Exception:  # noqa: BLE001 - module may reject attribute writes
                continue

    if repaired:
        logging.getLogger(__name__).info(
            "sglang-kunlun: repaired %d module(s) that captured a failed "
            "'import deep_gemm' at import time",
            repaired,
        )


def _patch_optional_tilelang_import() -> None:
    """Convert missing TileLang shared-library failures into optional imports."""
    import builtins
    import functools

    current_import = builtins.__import__
    if getattr(current_import, "_kunlun_optional_tilelang", False):
        return

    @functools.wraps(current_import)
    def optional_tilelang_import(name, globals=None, locals=None, fromlist=(), level=0):
        try:
            return current_import(name, globals, locals, fromlist, level)
        except OSError as error:
            if name == "tilelang" or name.startswith("tilelang."):
                raise ModuleNotFoundError(
                    f"Optional TileLang runtime is unavailable: {error}"
                ) from error
            raise

    optional_tilelang_import._kunlun_optional_tilelang = True
    builtins.__import__ = optional_tilelang_import


def _kunlun_pre_shim() -> None:
    """Force triton's active driver to advertise ``backend == "cuda"``."""
    import os
    import sys

    is_kunlun = (
        "torch_xmlir" in sys.modules
        or "xpytorch_import_hook" in sys.modules
        or os.path.exists("/usr/local/xre")
    )
    if not is_kunlun:
        return

    try:
        _patch_triton_jit_unknown_kwargs()
    except Exception:
        pass

    try:
        _install_deep_gemm_stub()
    except Exception:
        pass

    try:
        _patch_torch_cuda_symm_mem_apis()
    except Exception:
        pass

    try:
        _patch_flashinfer_optional_symbols()
    except Exception:
        pass

    try:
        from sglang_kunlun.bootstrap import sgl_kernel_stub
        sgl_kernel_stub.install()
    except Exception:
        pass

    try:
        from sglang_kunlun.bootstrap import module_alias
        module_alias.install()
    except Exception:
        pass

    try:
        from sglang_kunlun.bootstrap.op_probe import install_op_probe

        install_op_probe()
    except Exception:
        pass

    try:
        import triton.runtime.driver as _driver_cfg
    except Exception:
        return

    _driver_mod = sys.modules.get("triton.runtime.driver")
    if _driver_mod is None or not hasattr(_driver_mod, "_create_driver"):
        return

    class _CudaTarget:
        backend = "cuda"

    def _patch_driver(drv):
        try:
            drv.get_current_target = lambda: _CudaTarget()
        except Exception:
            pass
        return drv

    try:
        if not getattr(_driver_mod, "_kunlun_create_wrapped", False):
            _orig_create = _driver_mod._create_driver

            def _wrapped_create():
                return _patch_driver(_orig_create())

            _driver_mod._create_driver = _wrapped_create
            _driver_mod._kunlun_create_wrapped = True

            try:
                active = _driver_cfg.active
                if active is not None and getattr(active, "_obj", None) is None:
                    active._init_fn = _wrapped_create
            except Exception:
                pass
    except Exception:
        pass

    try:
        active = _driver_cfg.active
        if active is not None:
            active.get_current_target = lambda: _CudaTarget()
            if getattr(active, "_obj", None) is not None:
                _patch_driver(active._obj)
    except Exception:
        pass

    try:
        import torch as _torch

        if hasattr(_torch, "cuda") and not getattr(_torch.cuda, "_kunlun_stubbed", False):
            _torch.cuda.get_device_name = lambda *_a, **_kw: "Kunlun-XPU"
            _torch.cuda.get_device_capability = lambda *_a, **_kw: (8, 0)
            _torch.cuda._kunlun_stubbed = True
    except Exception:
        pass

    try:
        _patch_fla_utils_if_loaded()
    except Exception:
        pass


def patch_float16_kv_cache() -> None:
    """Enable float16 KV cache for DeepSeek V4 on the Kunlun torch stack."""
    import torch
    from sglang.srt.arg_groups import deepseek_v4_hook
    from sglang.srt.model_executor import model_runner
    from sglang.srt.server_args import ServerArgs

    with _FLOAT16_KV_PATCH_LOCK:
        if getattr(ServerArgs, "_kunlun_float16_kv_patched", False):
            return

        original_add_cli_args = ServerArgs.add_cli_args
        original_set_default_dsa_kv_cache_dtype = (
            ServerArgs._set_default_dsa_kv_cache_dtype
        )
        original_configure_kv_cache_dtype = (
            model_runner.ModelRunner.configure_kv_cache_dtype
        )
        original_apply_deepseek_v4_defaults = (
            deepseek_v4_hook.apply_deepseek_v4_defaults
        )

        def add_cli_args(parser):
            result = original_add_cli_args(parser)
            for action in getattr(parser, "_actions", []):
                if getattr(action, "dest", None) == "kv_cache_dtype" and action.choices:
                    choices = list(action.choices)
                    for dtype in ("float16", "half", "int8"):
                        if dtype not in choices:
                            choices.append(dtype)
                    action.choices = choices
            return result

        def set_default_dsa_kv_cache_dtype(self, major, quantization):
            if self.kv_cache_dtype in ("float16", "half"):
                self.kv_cache_dtype = "float16"
                return
            if self.kv_cache_dtype == "int8":
                # Keep an explicit int8 request verbatim; the upstream
                # defaulting machinery has no int8 branch of its own.
                return
            return original_set_default_dsa_kv_cache_dtype(
                self, major, quantization
            )

        def configure_kv_cache_dtype(self):
            if self.server_args.kv_cache_dtype in ("float16", "half"):
                self.kv_cache_dtype = torch.float16
                # Upstream also publishes the *resolved* dtype string; attention
                # backends and ``init_kv_cache_configurator`` read
                # ``self.kv_cache_dtype_str`` directly, so the early return must
                # set it too (otherwise: AttributeError at memory-pool alloc).
                self.kv_cache_dtype_str = "float16"
                return
            if self.server_args.kv_cache_dtype == "int8":
                # Mixed INT8 latent rows (KunlunNSATokenToKVPool.mixed_int8_kv):
                # the 656B row carries its own fp32 scales, so the pool dtype is
                # plain int8 and the per-group scales live inside the row.
                self.kv_cache_dtype = torch.int8
                self.kv_cache_dtype_str = "int8"
                return
            return original_configure_kv_cache_dtype(self)

        def apply_deepseek_v4_defaults(server_args, model_arch):
            original_dtype = server_args.kv_cache_dtype
            forced_float16 = original_dtype in ("float16", "half")
            if forced_float16:
                server_args.kv_cache_dtype = "bfloat16"
            succeeded = False
            try:
                original_apply_deepseek_v4_defaults(server_args, model_arch)
                succeeded = True
            finally:
                if forced_float16:
                    server_args.kv_cache_dtype = (
                        "float16" if succeeded else original_dtype
                    )

        replacements = (
            (ServerArgs, "add_cli_args", staticmethod(add_cli_args)),
            (
                ServerArgs,
                "_set_default_dsa_kv_cache_dtype",
                set_default_dsa_kv_cache_dtype,
            ),
            (
                model_runner.ModelRunner,
                "configure_kv_cache_dtype",
                configure_kv_cache_dtype,
            ),
            (
                deepseek_v4_hook,
                "apply_deepseek_v4_defaults",
                apply_deepseek_v4_defaults,
            ),
        )
        originals = (
            (ServerArgs, "add_cli_args", staticmethod(original_add_cli_args)),
            (
                ServerArgs,
                "_set_default_dsa_kv_cache_dtype",
                original_set_default_dsa_kv_cache_dtype,
            ),
            (
                model_runner.ModelRunner,
                "configure_kv_cache_dtype",
                original_configure_kv_cache_dtype,
            ),
            (
                deepseek_v4_hook,
                "apply_deepseek_v4_defaults",
                original_apply_deepseek_v4_defaults,
            ),
        )
        try:
            for owner, name, replacement in replacements:
                setattr(owner, name, replacement)
            ServerArgs._kunlun_float16_kv_patched = True
        except Exception:
            for owner, name, original in reversed(originals):
                setattr(owner, name, original)
            raise

_INT8_KV_PATCH_LOCK = threading.Lock()


def _int8_row_dims(row: int, kv_lora_rank: int) -> "tuple[int, int]":
    from sglang_kunlun.hooks.mem_cache.int8_kv import dims_from_row

    rank, rope = dims_from_row(row, kv_lora_rank)
    if rope <= 0:
        raise ValueError(
            f"int8 MLA row {row} is not a mixed row for rank {kv_lora_rank}")
    return rank, rope


def _rebase_page_table(page_table):
    """``0..N-1`` for valid slots, ``-1`` holes preserved."""
    import torch as _torch

    flat = page_table.reshape(-1)
    pos = _torch.arange(
        flat.numel(), dtype=_torch.int32, device=flat.device)
    rebased = _torch.where(flat >= 0, pos, _torch.full_like(pos, -1))
    return rebased.view_as(page_table)


def patch_int8_dsa_backend(module) -> None:
    """Teach a freshly imported ``dsa_backend`` to read int8 mixed rows.

    ``--kv-cache-dtype int8`` on this tree stores
    ``[int8 nope(512) | fp32 scales(16B) | bf16 rope(128B)]`` per slot:

    * decode ``_forward_fa3``: gather and dequantise rows named by ``page_table``,
      then rebase the table (``-1`` stays ``-1``);
    * prefill/extend ``dequantize_k_cache_paged``: gather over the flattened
      prefix page table and keep packed rows for native INT8 SFA when supported.

    Registered as a ``sitecustomize`` post-exec hook, not called from
    ``launch.py``: the scheduler and TP workers are ``spawn``ed, so a patch
    applied in the parent never reaches them.
    """
    try:
        backend = module.DeepseekSparseAttnBackend
    except AttributeError:
        return
    with _INT8_KV_PATCH_LOCK:
        if getattr(backend, "_kunlun_int8_forward_patched", False):
            return

        original_fa3 = backend._forward_fa3

        def _forward_fa3(self, q_rope, kv_cache, v_head_dim, q_nope,
                         page_table, cache_seqlens, cu_seqlens_q,
                         cu_seqlens_k, max_seqlen_q, sm_scale,
                         logit_cap, page_size):
            import torch as _torch

            if (isinstance(kv_cache, _torch.Tensor)
                    and kv_cache.dtype == _torch.int8
                    and page_table is not None):
                from sglang_kunlun.hooks.mem_cache.int8_kv import (
                    gather_dequant,
                )

                rank, rope = _int8_row_dims(
                    int(kv_cache.shape[-1]), int(v_head_dim))
                q_dtype = (q_nope if q_nope is not None else q_rope).dtype
                rows = gather_dequant(
                    kv_cache, page_table, rank, rope, q_dtype)
                kv_cache = rows.unsqueeze(1)
                page_table = _rebase_page_table(page_table)
            return original_fa3(
                self, q_rope, kv_cache, v_head_dim, q_nope, page_table,
                cache_seqlens, cu_seqlens_q, cu_seqlens_k,
                max_seqlen_q, sm_scale, logit_cap, page_size)

        backend._forward_fa3 = _forward_fa3

        original_dequant = getattr(module, "dequantize_k_cache_paged", None)
        if original_dequant is not None:
            from sglang_kunlun.bootstrap import ragged_mla

            def dequantize_k_cache_paged(kv_cache, page_table_1_flattened,
                                         group_size=128):
                import torch as _torch

                if not (isinstance(kv_cache, _torch.Tensor)
                        and kv_cache.dtype == _torch.int8):
                    return original_dequant(
                        kv_cache, page_table_1_flattened, group_size)
                rank, rope = _int8_row_dims(int(kv_cache.shape[-1]), 512)
                return ragged_mla.gather_paged_rows(
                    kv_cache, page_table_1_flattened, rank, rope
                ).unsqueeze(1)

            module.dequantize_k_cache_paged = dequantize_k_cache_paged
            ragged_mla.install(module)
        backend._kunlun_int8_forward_patched = True


def patch_int8_pool_cell_size(module) -> None:
    """Price the int8 mixed row in the parent-side KV token budget.

    ``_compute_cell_size`` charges an int8 MLA latent
    ``(kv_lora_rank + qk_rope_head_dim) * layers`` = 576 B, but the pool
    allocates the 656 B mixed row (the 16 B fp32 scales and the bf16 rope are
    missing from its estimate).  Without this correction the sizer hands out
    ~14% more tokens than the memory budget allows.
    """
    try:
        from sglang.srt.configs.model_config import is_deepseek_dsa
        from sglang.srt.layers.cp.utils import (
            get_glm_dsa_layer_split_effective_num_layers,
        )
    except Exception:
        return

    targets = [
        obj for obj in vars(module).values()
        if isinstance(obj, type) and "_compute_cell_size" in obj.__dict__
    ]
    if not targets:
        return

    def _wrap(cls):
        if getattr(cls, "_kunlun_int8_cell_patched", False):
            return
        original = cls.__dict__["_compute_cell_size"]

        def _compute_cell_size(self, kvc, num_layers):
            rv = original(self, kvc, num_layers)
            try:
                from sglang_kunlun.hooks.mem_cache.int8_kv import row_dim

                if (kvc.server_args.kv_cache_dtype == "int8"
                        and kvc.use_mla_backend
                        and is_deepseek_dsa(kvc.model_config.hf_config)):
                    base = (
                        kvc.model_config.kv_lora_rank
                        + kvc.model_config.qk_rope_head_dim
                    )
                    mixed = row_dim(
                        kvc.model_config.kv_lora_rank,
                        kvc.model_config.qk_rope_head_dim,
                    )
                    eff = get_glm_dsa_layer_split_effective_num_layers(
                        kvc, num_layers)
                    return rv + (mixed - base) * eff
            except Exception:  # noqa: BLE001 - never break pool sizing
                pass
            return rv

        cls._compute_cell_size = _compute_cell_size
        cls._kunlun_int8_cell_patched = True

    for cls in targets:
        _wrap(cls)
