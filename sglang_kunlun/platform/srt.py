"""KunlunSRTPlatform — registered under entry_point ``kunlun``.

Activation contract (see ``sglang.srt.platforms._resolve_platform``):
  * ``activate()`` returns the fully-qualified class name as a string when
    the host machine has Kunlun hardware (i.e. ``torch_xmlir`` importable).
  * Returns ``None`` otherwise so the platform discovery falls back.

Phase 3 (Wave 1) scope:
  * ``KunlunDeviceMixin`` — device identity (``device_name="kunlun"``,
    ``device_type="cuda"``, ``PlatformEnum.OOT``).
  * ``KunlunSRTPlatform.__init__`` — runs ``_kunlun_pre_shim()`` and
    extends ``ATTENTION_BACKEND_CHOICES``.
  * ``apply_server_args_defaults`` — default ``page_size = 128``.
  * ``get_default_attention_backend`` — ``"flashattention"``.
  * ``get_mha_kv_pool_cls`` / ``get_mla_kv_pool_cls`` / ``get_nsa_kv_pool_cls``
    — return Kunlun KV-pool subclasses.
  * ``get_paged_allocator_cls`` — returns ``KunlunPagedTokenToKVPoolAllocator``.
"""

from __future__ import annotations

import logging

from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform

from .device import KunlunDeviceMixin


class KunlunSRTPlatform(KunlunDeviceMixin, SRTPlatform):
    supported_quantization = ["int8", "w8a8_int8", "compressed-tensors"]

    # 0.5.22 新增的平台能力声明（0.5.19 完全没有这个结构），**每个字段默认 False**，
    # 而 core 在构造之前就读它来选代码路径。不声明的后果是静默降级，没有任何日志：
    #
    #   * ``graph_capture``：``cuda_graph_setup.capture_cuda_graphs`` 在
    #     ``if current_platform.capabilities.graph_capture:`` 下才调
    #     ``capture_decode_graph``。默认 False ⇒ decode / target_verify /
    #     draft_decode 三个图**一个都不抓**，启动日志里
    #     ``cuda_graph={...}`` 全是 0.00、每个 batch 都是 ``cuda graph: False``，
    #     整个服务退化成 eager。0.5.19 的归档基线是 target_verify=44.94s、
    #     draft_decode=151.95s、371 个 decode batch 全部 ``cuda graph: True``，
    #     所以这是必须打开的一项——否则精度/性能都不是验收口径。
    #   * ``supports_triton``：保持 False。昆仑起不了 triton（整个
    #     ``kernels/kernel_ops.py`` 替换层就是为这件事存在的），
    #     ``allocator/paged.py`` 据此改用 torch-native 分配器，正是我们要的。
    #   * ``piecewise_graph``：保持 False，昆仑没有 torch.compile 捕获路径
    #     （见 hooks/server_args.py 把 tc_piecewise 降级成 breakable）。
    #   * ``hicache_device_kernels``：保持 False。插件自己用
    #     ``hooks/mem_cache/kunlun_hicache.py`` 接管传输，host pool 跳过上游的
    #     staging buffer 是正确的；本部署也没开 hicache。
    #   * ``supports_pynccl``（0.5.23 新增）：保持 False，并且**显式写出来**。
    #     ``parallel_state.init_model_parallel_group`` 在 0.5.23 新增了
    #     ``if platform.is_out_of_tree() and not capabilities.supports_pynccl:
    #     use_pynccl = False``。插件的
    #     ``hooks/distributed/parallel_state.py`` 本来就把 ``use_pynccl`` 写死成
    #     False（昆仑没有 pynccl），所以语义一致；写出来是为了下一版默认值翻转时
    #     不再重演 0.5.22 ``graph_capture`` 那次静默降级。
    capabilities = PlatformCapabilities(
        supports_triton=False,
        graph_capture=True,
        piecewise_graph=False,
        hicache_device_kernels=False,
        supports_pynccl=False,
    )

    def __init__(self) -> None:
        super().__init__()
        # Must run before any sglang.kernels.ops.attention.fla import.
        from sglang_kunlun.bootstrap import _kunlun_pre_shim

        _kunlun_pre_shim()
        self._extend_attention_backend_choices()

    def init_backend(self):
        """Initialize Kunlun backend registrations."""
        super().init_backend()
        # Must happen here, not in __init__: this is the point upstream reserves
        # for it (``model_runner.py:248`` calls init_backend, and the
        # chunked-prefix gate runs later in the same function at ``:394``).
        # __init__ is too early -- it fires while sglang.srt.server_args is
        # still executing, before CHUNKED_PREFIX_CACHE_SUPPORTED_ATTENTION_BACKENDS
        # exists -- and launch.py is too narrow, because the scheduler
        # subprocesses are spawned fresh and never run it.
        self._extend_attention_backend_choices()

    @staticmethod
    def _extend_attention_backend_choices() -> None:
        """Register the public Kunlun attention backend choices."""
        try:
            import sglang.srt.server_args as server_args

            choices = getattr(server_args, "ATTENTION_BACKEND_CHOICES", None)
            if choices is not None:
                for backend in ("kunlun", "kunlun_compressed"):
                    if backend not in choices:
                        choices.append(backend)

            # Declare that the Kunlun MLA path reads the chunked prefix-cache
            # layout. Without this, `maybe_disable_chunked_prefix_cache`
            # (``model_runner_components/misc_utils.py:40``) silently forces
            # ``disable_chunked_prefix_cache=True`` because "kunlun" is not in
            # the whitelist, ``ForwardBatch.attn_attend_prefix_cache`` stays
            # None, and any prompt longer than --chunked-prefill-size dies in
            # ``KunlunK3MLAAttnBackend._forward_extend_mla`` with "query LOD
            # total != KV LOD total outside the chunked-prefix path".
            # ``add_chunked_prefix_cache_attention_backend`` (``server_args.py:231``)
            # is the extension point upstream documents for OOT platforms.
            add_backend = getattr(
                server_args, "add_chunked_prefix_cache_attention_backend", None
            )
            supported = getattr(
                server_args, "CHUNKED_PREFIX_CACHE_SUPPORTED_ATTENTION_BACKENDS", None
            )
            if add_backend is not None and supported is not None:
                for backend in ("kunlun", "kunlun_compressed"):
                    if backend not in supported:
                        add_backend(backend)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Configuration lifecycle
    # ------------------------------------------------------------------

    def apply_server_args_defaults(self, server_args) -> None:
        """Apply Kunlun-specific defaults.

        Replaces the old ``hooks/server_args.py`` page-size REPLACE hook.
        """
        if getattr(server_args, "page_size", None) is None:
            server_args.page_size = 128

        # ERNIE 5.5: allow an fp16 KV cache. The in-tree override's validator
        # only lists auto/fp8_e4m3/bfloat16; Kunlun also serves fp16 (faster than
        # bf16), so widen the allow-list. No-op unless --kv-cache-dtype fp16.
        try:
            from sglang.srt.arg_groups.model_overrides import ernie55 as _ernie55_ov

            if "fp16" not in _ernie55_ov._SUPPORTED_KV_CACHE_DTYPES:
                _ernie55_ov._SUPPORTED_KV_CACHE_DTYPES = (
                    *_ernie55_ov._SUPPORTED_KV_CACHE_DTYPES,
                    "fp16",
                )
        except Exception:
            pass

        # The device-side swap-in has landed: ``move_cold_pool_to_device``
        # re-homes the hisparse cold pool onto the XPU, so planning, LRU and the
        # copy are all plain device indexing and the decode graph can capture
        # them.  Forcing eager here would ALSO break the swap-in: the fast
        # ``hisparse_copy_items`` XPU op requires ``src.device == dst.device``,
        # and the torch fallback indexes with plan rows that the eager path
        # leaves uninitialised (observed 2026-10-03 as
        # ``IndexError: index 99186171877734160 is out of bounds`` inside
        # ``copy_items``).  Keep the captured path, which is what the HiSparse
        # work summary validated (cuda graph=True, 64/64 concurrent prompts).
        if getattr(server_args, "enable_hisparse", False) and getattr(
            server_args, "disable_decode_cuda_graph", False
        ):
            logging.getLogger(__name__).warning(
                "sglang-kunlun: --enable-hisparse with --disable-decode-cuda-graph is "
                "unsupported; the device-resident cold pool swap-in needs the "
                "captured decode graph."
            )

        # Preserve public Kunlun backend and fp16/int8 KV dtype across upstream DSV4 defaults.
        if getattr(server_args, "attention_backend", None) == "kunlun_compressed":
            from sglang.srt.arg_groups import deepseek_v4_hook

            original = deepseek_v4_hook.apply_deepseek_v4_defaults
            if not getattr(original, "_kunlun_compressed", False):
                def apply_deepseek_v4_defaults(args, model_arch):
                    # Declare resolutions via stash rather than mutating server_args directly.
                    from sglang.srt.arg_groups.overrides import (
                        declare_resolution,
                        resolving_view,
                    )

                    requested = args.attention_backend
                    requested_kv_dtype = args.kv_cache_dtype
                    if requested != "kunlun_compressed":
                        original(args, model_arch)
                        return

                    if requested_kv_dtype in ("fp16", "int8"):
                        # Upstream validator only accepts fp8_e4m3/bfloat16; stash bfloat16 first.
                        declare_resolution(
                            args,
                            "kunlun_compressed",
                            kv_cache_dtype="bfloat16",
                        )

                    original(args, model_arch)

                    cfg = resolving_view(args)
                    declared = {
                        "attention_backend": requested,
                        "kv_cache_dtype": requested_kv_dtype,
                    }
                    if cfg.prefill_attention_backend in (None, "dsv4"):
                        declared["prefill_attention_backend"] = requested
                    if cfg.decode_attention_backend in (None, "dsv4"):
                        declared["decode_attention_backend"] = requested
                    declare_resolution(args, "kunlun_compressed", **declared)

                apply_deepseek_v4_defaults._kunlun_compressed = True
                deepseek_v4_hook.apply_deepseek_v4_defaults = apply_deepseek_v4_defaults

    # ------------------------------------------------------------------
    # Subsystem factory methods
    # ------------------------------------------------------------------

    def get_default_attention_backend(self) -> str:
        return "kunlun"

    def supports_speculative_algorithm(self, algorithm) -> bool:
        """Allow the EAGLE family on Kunlun.
        """
        name = getattr(algorithm, "name", algorithm)
        return str(name).upper() in ("EAGLE", "EAGLE3", "NEXTN")

    def get_quantization_config(self, quantization: str):
        """Route ``compressed-tensors`` to the Kunlun config subclass.

        上游在 ``layers/quantization/__init__.py`` 里对 out-of-tree 平台会先问
        ``current_platform.get_quantization_config(quantization)``，返回 None 才回落到
        ``QUANTIZATION_METHODS``。不接这个口子的话 compressed-tensors 会走上游实现，
        W4A8/W8A8 的 int8 fused MoE 在那边只有 NPU 分支、直接抛 NotImplementedError。
        """
        if quantization == "compressed-tensors":
            from sglang_kunlun.hooks.layers.quantization.compressed_tensors import (
                KunlunCompressedTensorsConfig,
            )

            return KunlunCompressedTensorsConfig
        return None

    def get_draft_prefill_attention_backend_cls(self) -> type | None:
        """Return the Kunlun draft prefill attention backend class."""
        from sglang_kunlun.hooks.layers.attention.kunlun_backend import KunlunAttentionBackend

        return KunlunAttentionBackend

    def get_draft_decode_attention_backend_cls(self) -> type | None:
        """Return the Kunlun draft decode attention backend class."""
        from sglang_kunlun.hooks.layers.attention.kunlun_backend import (
            KunlunFlashAttentionMultiStepBackend,
        )

        return KunlunFlashAttentionMultiStepBackend

    def get_default_speculative_draft_attention_backend(self, algorithm: str) -> str:
        """Return the default Kunlun draft attention backend for speculative decoding."""
        return "kunlun"

    def get_kv_pool_cls(self, *, kind: str) -> type | None:
        """Return the Kunlun KV pool class for ``kind`` ('mha', 'mla', or 'dsa')."""
        from sglang_kunlun.hooks.mem_cache.kunlun_pools import (
            KunlunMHATokenToKVPool,
            KunlunMLATokenToKVPool,
            KunlunNSATokenToKVPool,
        )

        pool_map = {
            "mha": KunlunMHATokenToKVPool,
            "mla": KunlunMLATokenToKVPool,
            "dsa": KunlunNSATokenToKVPool,
        }
        return pool_map.get(kind)

    def get_group_coordinator_device(self, local_rank: int):
        """Bind GroupCoordinator to the rank's CUDA-mapped Kunlun device."""
        import torch
        from sglang.srt.environ import envs

        device_id = (
            0 if envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.get() else local_rank
        )
        return torch.device(f"cuda:{device_id}")

    def get_graph_runner_cls(self) -> type:
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )

        return DecodeCudaGraphRunner

    def get_paged_allocator_cls(self) -> type:
        from sglang_kunlun.hooks.mem_cache.kunlun_allocator import KunlunPagedTokenToKVPoolAllocator

        return KunlunPagedTokenToKVPoolAllocator

    def supports_speculative_algorithm(self, algorithm: str) -> bool:
        """Declare which speculative algorithms this platform carries.

        0.5.23 added an out-of-tree allow-list: `_check_oot_speculative_algorithm`
        (`arg_groups/speculative_hook.py:1062`) raises as soon as
        `current_platform.is_out_of_tree()` and this returns False, and
        `PlatformInterface.supports_speculative_algorithm` defaults to False
        (`platforms/interface.py:225-227`). So an OOT platform that says nothing
        is read as "no speculative decoding at all", and the GLM-5.3 w4a8 decode
        node dies in arg resolution with
        `ValueError: EAGLE speculative decoding is not supported by
        KunlunSRTPlatform on device 'cuda'.` before a single weight loads.

        EAGLE is the production contract on this platform: the plugin carries
        the whole worker path for it (`hooks/speculative/eagle_worker_v2.py`,
        `hooks/mtp_production.py`, `hooks/ragged_draft_extend.py`), and the
        0.5.8 fork serves GLM-5.3 with `--speculative-algorithm EAGLE
        --speculative-num-steps 3 --speculative-eagle-topk 1
        --speculative-num-draft-tokens 4`. EAGLE3 shares that worker. DSPARK
        and DFLASH have their own hook families here as well.

        Everything not named stays False, which is the point of the allow-list:
        a new upstream algorithm then fails loudly in arg resolution rather
        than silently running an unported draft path.
        """
        return algorithm in ("EAGLE", "EAGLE3", "DSPARK", "DFLASH")

    def supports_speculative_draft_attention_backend(
        self, algorithm: str, backend: str
    ) -> bool:
        """Which draft attention backends pair with which algorithm here.

        Same default-False trap as above (`platforms/interface.py:229-233`),
        consumed by `_resolve_dflash_draft_attention_backend`
        (`arg_groups/speculative_hook.py:898`). The draft worker runs the same
        Kunlun backends as the target: `nsa` is what GLM-5.3 uses on both, and
        the plugin's `KunlunDSAAttnBackend` is admitted into the draft-extend
        graph backend list by `hooks/mtp_production.py`.
        """
        if not self.supports_speculative_algorithm(algorithm):
            return False
        return backend in ("nsa", "kunlun", "flashattention")

    def get_piecewise_backend_cls(self) -> type:
        from sglang.srt.compilation.backend import SGLangBackend

        return SGLangBackend


def activate() -> str | None:
    """Entry-point activator.

    Returns the fully-qualified class name string for ``KunlunSRTPlatform``
    when ``torch_xmlir`` is importable. Returns ``None`` on non-Kunlun
    machines so the platform discovery treats the plugin as unavailable.
    """
    try:
        import torch_xmlir  # noqa: F401
    except Exception:
        return None
    return "sglang_kunlun.platform:KunlunSRTPlatform"
