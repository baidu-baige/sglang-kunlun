"""Kunlun hooks for ERNIE 5.5 (`sglang.srt.models.ernie55`)."""

from __future__ import annotations

import functools
import logging
import os

import torch

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)

# MegaMoE symmetric buffer is all-to-all scratch reused every forward, so one
# buffer is shared across all MoE layers (keyed by its dims); otherwise each of
# the ~42 ERNIE MoE layers would allocate its own ~1.7GB buffer.
_MEGA_SYMM_BUFFERS = {}


_MEGA_FP16_OUT = os.environ.get("ERNIE55_MEGA_FP16_OUT", "0") != "0"


def _mega_moe_cap():
    """Per-rank token capacity of the symmetric buffer (the op rounds it up).
    """
    try:
        return max(1, int(os.environ.get("SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK", "384")))
    except ValueError:
        return 384

# T gate. Decode is 1 (draft) or 2 (MTP target-verify); in prefill T is the
# prompt length and the block diagonal grows as T^2, so fall back above it.
# At nh=64, hd=512, fp16 the block-diagonal mm still beats vha_postmix at T=5
# (20.8 vs 23.7 us), so the block-diagonal window ends at 5.
_VHA_MAX_T = 5
# The kernel op pays a launch plus whole-token SM staging, so it only wins while
# the per-rank token count is small; above this bound fall back to upstream.
_VHA_KOP_MAX_T = int(os.environ.get("EB5_VHA_KOP_MAX_T", "8"))
# The fused postmix+RoPE launch versus the two launches it replaces, measured
# the way the model actually runs them -- inside a CUDA graph, where the two
# torch launches carry no dispatch cost (that is what made the API-microsecond
# numbers look 3x better than reality). Per layer, nh=64, head_dim=512,
# fused / unfused: fp16 T=1 0.89x, T=2 0.67x, T=4 0.61x, T=8 0.80x,
# T=12 0.84x, T=16 1.32x; bf16 T=1 0.60x, T=4 0.48x, T=16 0.98x. T=1 wins
# because the kernel splits a lone token's output rows across four clusters when
# there are fewer tokens than clusters (more shards duplicate the whole-token
# staging and lose that gain). Past T=12 one cluster per token runs out of
# clusters. Both bounds stay overridable.
_VHA_ROPE_MIN_T = int(os.environ.get("EB5_VHA_ROPE_MIN_T", "1"))
_VHA_ROPE_MAX_T = int(os.environ.get("EB5_VHA_ROPE_MAX_T", "12"))


def _probe_vha_kop():
    """``kunlun_ops`` when it exports the VHA postmix kernel, else None.

    Resolved at import time, before any forward or CUDA graph capture: importing
    a torch extension from the first forward would run inside the captured
    region and could leave a transient failure cached for the process.
    """
    try:
        import kunlun_ops
    except Exception:  # noqa: BLE001 - older installs must still serve
        return None
    return (
        kunlun_ops
        if all(
            hasattr(kunlun_ops, n)
            for n in ("vha_postmix", "vha_postmix_supported")
        )
        else False
    )


_VHA_KOP = _probe_vha_kop()
_VHA_KOP_LOGGED = False


def _vha_kop():
    """Cached ``kunlun_ops`` capability probe; see :func:`_probe_vha_kop`."""
    return _VHA_KOP or None


_VHA_ROPE_DIAG = {"done": False}


def _rope_diag(msg, *args):
    """One-shot diagnostic: why the rope fold was or was not taken."""
    if _VHA_ROPE_DIAG["done"]:
        return
    _VHA_ROPE_DIAG["done"] = True
    logger.info("sglang-kunlun: VHA rope fusion: " + msg, *args)


def _typed_mix(self, dtype) -> torch.Tensor:
    """``self.mix`` in ``dtype``, cached on the module and cleared by ``fold``.

    The buffer is created as fp32 and ``fold`` writes it in place, so the kernel
    (which needs mix in the activation dtype) cannot read it directly.
    """
    cache = getattr(self, "_kl_mix", None)
    if cache is None:
        cache = self._kl_mix = {}
    mix = cache.get(dtype)
    if mix is None:
        mix = cache[dtype] = self.mix.to(dtype)
    return mix


def _block_diag(self, mix: torch.Tensor, t: int, dtype) -> torch.Tensor:
    """``diag(mix, ..., mix)``, cached on the module and cleared by ``fold``.

    Cached in ``o.dtype`` because ``torch.mm`` rejects the fp32 ``mix`` against
    a bf16 ``o`` (upstream's ``matmul`` silently runs the bf16 kernel); the copy
    is within 1 ULP, while promoting both sides to fp32 is twice as slow.
    """
    cache = getattr(self, "_kl_bd", None)
    if cache is None:
        cache = self._kl_bd = {}
    key = (t, dtype)
    bd = cache.get(key)
    if bd is None:
        h = mix.shape[0]
        bd = torch.zeros(t * h, t * h, dtype=dtype, device=mix.device)
        src = mix.to(dtype)
        for i in range(t):
            bd[i * h : (i + 1) * h, i * h : (i + 1) * h] = src
        cache[key] = bd
    return bd


@plugin_hook(
    "sglang.srt.models.ernie55.VhaPostMix.forward",
    type=HookType.AROUND,
)
def vha_postmix_forward_kunlun(original_fn, self, o: torch.Tensor):
    """One block-diagonal 2-D mm instead of a stride-0 broadcast bmm.

    Upstream's ``torch.matmul(mix, heads)`` expands a 2-D ``mix`` to
    ``[T, H, H]`` with stride 0 and becomes a batched GEMM: ~78 us on 8 MFLOP at
    T=2. ``out[t,i,d] = sum_j mix[i,j] o[t,j,d]`` is the same result as one 2-D
    mm against ``diag(mix, ..., mix)``. Anything unexpected falls back.
    """

    t, nh = o.shape[0], self.num_heads
    if (
        self.sharded
        or not 0 < t <= _VHA_KOP_MAX_T
        or o.numel() % (t * nh)
        or o.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return original_fn(self, o)

    if t <= _VHA_MAX_T:
        # Measured at T=5, nh=64, hd=512 fp16: block-diagonal mm 20.8 us,
        # vha_postmix 23.7 us, upstream broadcast bmm 36.2 us. So the kernel op
        # only earns its launch above the block-diagonal window.
        try:
            bd = _block_diag(self, self.mix, t, o.dtype)
            return torch.mm(bd, o.reshape(t * nh, -1)).reshape(o.shape)
        except Exception:  # noqa: BLE001 - never take the engine down for a perf path
            logger.exception(
                "sglang-kunlun: VhaPostMix block-diagonal failed (o=%s %s); "
                "falling back to upstream",
                tuple(o.shape),
                o.dtype,
            )
            return original_fn(self, o)


    kop = _vha_kop()
    if kop is not None:
        # With one group the head order is the flat order, so the kernel's
        # group/head split is the identity and any x.view(T, 1, -1) works.
        x = o.reshape(t, 1, -1)
        mix = _typed_mix(self, o.dtype)
        if kop.vha_postmix_supported(x, mix):
            try:
                out = kop.vha_postmix(x, mix)
            except Exception:  # noqa: BLE001 - never take the engine down for a perf path
                logger.exception(
                    "sglang-kunlun: VhaPostMix kernel failed (o=%s %s); "
                    "falling back to upstream",
                    tuple(o.shape),
                    o.dtype,
                )
                return original_fn(self, o)
            global _VHA_KOP_LOGGED
            if not _VHA_KOP_LOGGED:
                _VHA_KOP_LOGGED = True
                logger.info(
                    "sglang-kunlun: VHA postmix -> kunlun_ops.vha_postmix "
                    "(T=%d nh=%d %s)",
                    t,
                    nh,
                    o.dtype,
                )
            return out.reshape(o.shape)

    return original_fn(self, o)


@plugin_hook(
    "sglang.srt.models.ernie55.VhaPostMix.fold",
    type=HookType.AROUND,
)
def vha_postmix_fold_kunlun(original_fn, self, *args, **kwargs):
    """``fold`` rewrites ``mix`` in place, so the cached block diagonal dies."""
    out = original_fn(self, *args, **kwargs)
    if getattr(self, "_kl_bd", None):
        self._kl_bd.clear()
    if getattr(self, "_kl_mix", None):
        self._kl_mix.clear()
    return out


def fused_postmix_rope(attn, o, positions):
    """postmix + inverse RoPE in one launch, or None to keep the two passes.

    The live HCA forward is the REPLACE hook in deepseek_v4_precision, which
    calls ``self.postmix(o)`` and then ``fused_rope_inplace`` inline -- it never
    reaches ``Ernie5_5HcaAttention._project_wo_a``, so this is the only place
    the fold can attach.
    """
    kop = _vha_kop()
    if (
        kop is None
        or not hasattr(kop, "vha_postmix_rope")
        or not hasattr(kop, "vha_postmix_rope_supported")
    ):
        return None
    pm = getattr(attn, "postmix", None)
    if pm is None or pm.sharded:
        return None
    t = o.shape[0]
    if not (_VHA_ROPE_MIN_T <= t <= _VHA_ROPE_MAX_T):
        _rope_diag("window miss: t=%d", t)
        return None
    if o.dtype not in (torch.bfloat16, torch.float16):
        _rope_diag("dtype miss: %s", o.dtype)
        return None
    rope_dim = int(attn.qk_rope_head_dim)
    mix = _typed_mix(pm, o.dtype)
    x = o.reshape(t, 1, -1)
    if not kop.vha_postmix_rope_supported(x, mix, rope_dim):
        _rope_diag("contract miss: x=%s rope=%d", tuple(x.shape), rope_dim)
        return None
    try:
        out = kop.vha_postmix_rope(x, mix, attn.freqs_cis, positions)
    except Exception:  # noqa: BLE001 - keep the two-pass fallback
        logger.exception(
            "sglang-kunlun: VHA postmix+rope kernel failed (x=%s %s); "
            "falling back to two passes",
            tuple(x.shape),
            o.dtype,
        )
        return None
    _rope_diag("applied t=%d nh=%d rope=%d", t, mix.shape[0], rope_dim)
    return out.reshape(o.shape)


def _ernie55_mega_init_weights(module):
    """Convert an Ernie5_5Moe layer's expert weights to the MegaMoE SiTU layout,
    once, writing the result back into the existing Parameters so the experts keep a
    SINGLE copy (reassigning ``.data`` frees the pre-conversion tensors; only a
    transient coexists during the call). This is the DeepSeek-V4 Kunlun path's reason
    for in-place conversion -- the experts are far too large to hold twice.

    Runs on the first forward rather than at model post-load: at post-load the Kunlun
    W4A8 process-weights step has NOT run yet, so the experts are still the raw GPTQ
    layout (int32 ``[E, hidden//8, 2*ffn]``); by the first forward they are the
    processed ``[E, 2*ffn, hidden//2]`` int8 + ``[E, 2*ffn, 1]`` x7 scale that
    ``transform_weights_for_mega_moe`` consumes. Idempotent via
    ``experts._mega_moe_layout``.
    """
    from hydrax.xaccelerator.mega_moe import transform_weights_for_mega_moe

    experts = module.experts
    if getattr(experts, "_mega_moe_layout", False):
        return
    module._mega_beta = float(experts.moe_runner_config.gemm1_alpha)
    module._mega_linear_beta = float(experts.moe_runner_config.gemm1_clamp_limit)
    # dsv41's klx_megamoe hook (process_weights_after_loading AFTER-hook) already
    # interleaved gate/up in place and prepared megamoe_l1/l2_weights with the
    # w4-scaled fp32 scales; transform_weights_for_mega_moe would reject the
    # already-packed weights. Reuse that layout.
    if getattr(experts, "_megamoe_weights_built", False):
        experts._mega_moe_layout = True
        return
    l1, l2 = transform_weights_for_mega_moe(
        (experts.w13_weight_packed.data, experts.w13_weight_scale.data.squeeze(-1)),
        (experts.w2_weight_packed.data, experts.w2_weight_scale.data.squeeze(-1)),
        activation="situ",
    )
    experts.w13_weight_packed.data, experts.w13_weight_scale.data = l1
    experts.w2_weight_packed.data, experts.w2_weight_scale.data = l2
    experts._mega_moe_layout = True


class _MegaExpertsShim:
    """Stand-in for ``Ernie5_5Moe.experts`` that runs the Kunlun MegaMoE path.

    1.0 removed the ``_run_experts`` extension point (and its ``_use_mega_moe``
    flag); ``Ernie5_5Moe.forward`` now always calls ``self.experts(latent,
    topk_output)``. Swapping that attribute for the duration of one forward
    keeps 1.0's routing / fc2_latent_proj / shared-expert logic intact while
    the routed experts run through hydrax ``int8_int4_mega_moe``.
    """

    def __init__(self, owner, inner):
        self._owner = owner
        self._inner = inner

    def __call__(self, latent, topk_output):
        return _ernie55_mega_experts(self._owner, latent, topk_output)

    def __getattr__(self, name):
        return getattr(self._inner, name)


@plugin_hook(
    "sglang.srt.models.ernie55.Ernie5_5Moe.forward",
    type=HookType.AROUND,
)
def ernie55_forward_megamoe_experts_kunlun(original_fn, self, hidden_states):
    """Kunlun MegaMoE expert path for ERNIE 5.5.

    W4A8: int8-per-token activations (``kunlun_ops.quant2d``) x int4 experts,
    fused all-to-all + grouped GEMM + SiTU + combine via hydrax
    ``int8_int4_mega_moe`` over an xshmem symmetric buffer. Expert weights are
    converted to the MegaMoE SiTU layout in place at load (gate/up interleave),
    so the kernel reads the FusedMoE's packed-int4 tensors directly. Runs in the
    ``moe_latent_size`` space; 1.0's forward wraps the result with
    ``fc2_latent_proj`` + ``latent_norm`` and adds the shared expert.

    1.0 removed the ``_run_experts`` extension point, so this hook swaps
    ``self.experts`` for one forward and delegates everything else to the
    original.
    """
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    if not get_moe_a2a_backend().is_megamoe():
        return original_fn(self, hidden_states)
    inner = self.experts
    # object.__setattr__: nn.Module refuses a non-Module child, and the swap
    # must not touch the module registry (it lasts one forward only).
    object.__setattr__(self, "experts", _MegaExpertsShim(self, inner))
    try:
        return original_fn(self, hidden_states)
    finally:
        object.__setattr__(self, "experts", inner)


def _ernie55_mega_experts(self, latent, topk_output):
    """Run the routed experts through the Kunlun hydrax MegaMoE kernel."""
    import kunlun_ops
    import torch
    from hydrax.xaccelerator.mega_moe_fusion import (
        get_symm_buffer,
        int8_int4_mega_moe,
    )

    # KUNLUN_PERF(ERNIE55 1121): the wheel also ships
    # ``int8_int4_mega_moe_fully_overlapped``; measured on the decode path it produced an
    # identical kernel mix (171.3 vs 170.4 ms/step, same dispatch/combine relay), so this
    # stays on the plain call.
    _mega_fn = int8_int4_mega_moe

    from sglang.srt.distributed.parallel_state import get_moe_ep_group

    experts = self.experts
    if not getattr(experts, "_mega_moe_layout", False):
        # One-time weight conversion, on the first forward (during warmup, before
        # CUDA-graph capture); guarded so later/captured forwards never re-run it.
        _ernie55_mega_init_weights(self)
    buf = getattr(self, "_mega_buf", None)
    if buf is None:
        # All-to-all scratch buffer: layer-shared (keyed by dims), lazily built on
        # the first forward when xshmem is ready.
        cap = self._mega_cap = _mega_moe_cap()
        # Physical slots (logical experts + EPLB replicas): the kernel checks
        # the weight's leading dim against buffer.num_experts / ep_size, and
        # dispatches physical ids, so both must use the experts' count.
        num_physical_experts = experts.num_experts
        key = (
            num_physical_experts,
            cap,
            experts.top_k,
            latent.shape[-1],
            experts.w13_weight_packed.shape[1] // 2,
        )
        buf = _MEGA_SYMM_BUFFERS.get(key)
        if buf is None:
            buf = _MEGA_SYMM_BUFFERS[key] = get_symm_buffer(
                group=get_moe_ep_group().device_group,
                num_experts=num_physical_experts,
                num_max_tokens_per_rank=cap,
                num_topk=experts.top_k,
                hidden=key[3],
                intermediate_hidden=key[4],
                num_shared_experts=0,  # ERNIE runs the shared expert outside the kernel
                use_fp8_dispatch=False,
                activation="situ",
                w8_group_mode=0,
            )
        self._mega_buf = buf

    hidden = latent.shape[-1]
    rows = latent.shape[0]
    if rows > self._mega_cap:
        raise RuntimeError(
            f"ERNIE MegaMoE got {rows} rows/rank but the symmetric buffer holds "
            f"{self._mega_cap}; keep per-rank tokens <= cap (CHUNKED_PREFILL<=cap "
            "or raise SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK)."
        )
    q = torch.empty((rows, hidden), dtype=torch.int8, device=latent.device)
    absmax = torch.empty((rows, 1), dtype=torch.float32, device=latent.device)
    if rows:
        # Per-token INT8 activation quant (the "A8"); 0-row idle a2a ranks skip it.
        kunlun_ops.quant2d(latent, q, absmax, force_sdnn=True)
    x_sf = absmax.view(-1)
    # topk comes from TopK in the dtypes the kernel wants on this model; convert
    # only if it ever differs (avoids a per-forward copy).
    topk_ids = topk_output.topk_ids
    if topk_ids.dtype != torch.int64:
        topk_ids = topk_ids.to(torch.int64)
    topk_weights = topk_output.topk_weights
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(torch.float32)

    # KUNLUN_PERF(ERNIE55 1121): the output buffer was pinned to bf16 while the server
    # runs --dtype float16, so every MoE layer paid a bf16->fp16 cast on the way out
    # (cluster_cast_kl3, ~1.1 ms/step for the three cast kernels in the decode trace).
    # ERNIE55_MEGA_FP16_OUT=1 allocates it in the activation dtype instead; off by
    # default until the numbers and the accuracy gate are in.
    _y_dtype = latent.dtype if _MEGA_FP16_OUT else torch.bfloat16
    y = torch.empty((rows, hidden), dtype=_y_dtype, device=latent.device)
    _mega_fn(
        y,
        x=q,
        x_sf=x_sf,
        topk_idx=topk_ids,
        topk_weights=topk_weights,
        l1_weights=getattr(experts, "megamoe_l1_weights", None)
        or (experts.w13_weight_packed.data, experts.w13_weight_scale.data),
        l2_weights=getattr(experts, "megamoe_l2_weights", None)
        or (experts.w2_weight_packed.data, experts.w2_weight_scale.data),
        sym_buffer=buf,
        activation="situ",
        situ_beta=self._mega_beta,
        situ_linear_beta=self._mega_linear_beta,
    )
    return y if y.dtype == latent.dtype else y.to(latent.dtype)


_FP16_DTYPE_NAMES = frozenset(("fp16", "float16", "half"))


@plugin_hook(
    "sglang.srt.models.ernie55.Ernie5_5Moe.__init__",
    type=HookType.AFTER,
)
def ernie55_gate_weight_dtype_kunlun(result, self, *args, **kwargs):
    """Hold the router weight in the serving dtype instead of upstream's bf16.

    Upstream pins ``gate_weight`` to bf16 while every other dense weight follows
    ``--dtype``. Under fp16 serving that leaves the router GEMM with a mixed
    fp16 x bf16 pair, which kunlun_ops has no kernel for, so ``linear_bf16_fp32``
    promoted both sides to fp32 on every forward: a 17.8 us / 25 MB weight cast
    plus an activation cast plus an fp32 GEMM, per MoE layer per step.

    Matching the activation dtype collapses that to a single fp16 x fp16 GEMM
    with no cast at all, and it is also *more* accurate. The checkpoint ships
    this weight in fp32 and its range is narrow (max |w| = 0.33 in STEP24000),
    so fp16's 3 extra mantissa bits beat bf16's wider exponent: measured against
    the fp32 checkpoint, bf16 storage moves the top-10 expert set for 183 of
    8224 tokens where fp16 storage moves 24.

    Runs at ``__init__``, before the loader fills the parameter, so the
    conversion is free and ``param.data.copy_()`` does the fp32 -> fp16 rounding
    itself -- there is never an fp32 copy of the weight on device. In place via
    ``.data`` so the stacked ``_MOE_STACKED`` loader keeps the attributes
    upstream attached to the Parameter.
    """
    from sglang_kunlun.compat import server_arg

    if server_arg("dtype", None) not in _FP16_DTYPE_NAMES:
        return result
    weight = getattr(self, "gate_weight", None)
    if weight is not None and weight.dtype is torch.bfloat16:
        weight.data = weight.data.to(torch.float16)
    return result


# ---------------------------------------------------------------------------
# --ep-dispatch-algorithm dynamic / fake with redundant experts.
#
# Upstream's ERNIE 5.5 router has no expert-location support: it sizes the
# experts by the logical count, never tells the recorder which layer is
# routing, and rejects any non-trivial --init-expert-location. The three hooks
# below add what the EP machinery needs; the logical-to-physical id remap
# itself is already done by ``_post_process_topk_ids`` in the TopK hook.
# ---------------------------------------------------------------------------


@plugin_hook(
    "sglang.srt.models.ernie55.Ernie5_5Moe.__init__",
    type=HookType.AROUND,
)
def ernie55_moe_redundant_experts_kunlun(original_fn, self, *args, **kwargs):
    """Size the routed experts by physical slots: logical experts plus replicas.

    ``__init__`` passes ``num_experts=self.num_experts`` to the MoE factory, and
    the experts object must exist by the time it returns, so the only seam is
    the factory lookup: for the duration of ``__init__`` the ernie55 module's
    ``get_moe_impl_class`` binding returns a constructor that adds the
    redundant-expert count. Routing stays logical (TopK keeps the logical
    count); the Kunlun MegaMoE hook sizes its symmetric buffer by the experts'
    physical count.

    Draft layers get no dispatch info, so they take no replicas.
    """
    import sys

    from sglang.srt.runtime_context import get_exec

    num_redundant = get_exec().moe.ep_num_redundant_experts
    if num_redundant <= 0:
        return original_fn(self, *args, **kwargs)
    module = sys.modules["sglang.srt.models.ernie55"]
    original_factory = module.get_moe_impl_class

    def factory_with_replicas(quant_config):
        """Wrap one MoE class so its constructor takes the physical count."""
        moe_cls = original_factory(quant_config)

        def build(*build_args, **build_kwargs):
            """Construct the experts, adding replicas for a non-draft layer."""
            if not self.topk.is_draft:
                if build_args:
                    build_args = (build_args[0] + num_redundant, *build_args[1:])
                else:
                    build_kwargs["num_experts"] += num_redundant
            return moe_cls(*build_args, **build_kwargs)

        return build

    module.get_moe_impl_class = factory_with_replicas
    try:
        return original_fn(self, *args, **kwargs)
    finally:
        module.get_moe_impl_class = original_factory


@plugin_hook(
    "sglang.srt.models.ernie55.Ernie5_5Moe._route",
    type=HookType.AROUND,
)
def ernie55_route_fake_dispatch_kunlun(
    original_fn, self, hidden_states, gating_output, topk, renormalize
):
    """Zero the router's own correction bias while fake dispatch is active.

    Fake dispatch overwrites the logits with U(5, 10), whose summed sigmoids
    span ~0.01, and zeroes only the TopK-level bias, which this router never
    reads. Left in, ``e_score_correction_bias`` would pick the top-k. The bias
    is an ``nn.Parameter``, so it is swapped for a zero Parameter rather than
    reassigned as a tensor, and restored afterwards.
    """
    from sglang.srt.runtime_context import get_exec

    if get_exec().moe.ep_dispatch_algorithm != "fake" or self.topk.is_draft:
        return original_fn(self, hidden_states, gating_output, topk, renormalize)
    original_bias = self.e_score_correction_bias
    self.e_score_correction_bias = torch.nn.Parameter(
        torch.zeros_like(original_bias), requires_grad=False
    )
    try:
        return original_fn(self, hidden_states, gating_output, topk, renormalize)
    finally:
        self.e_score_correction_bias = original_bias


@plugin_hook(
    "sglang.srt.models.ernie55.Ernie5_5Moe.forward",
    type=HookType.AROUND,
)
def ernie55_forward_record_layer_kunlun(original_fn, self, hidden_states):
    """Name this layer for the expert-distribution recorder.

    ``TopK`` reports the selected ids to the global recorder, which keys them
    by the current layer; without a current layer the record is dropped.
    """
    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )

    with get_global_expert_distribution_recorder().with_current_layer(self.layer_id):
        return original_fn(self, hidden_states)


@plugin_hook(
    "sglang.srt.eplb.expert_location.ModelConfigForExpertLocation.from_model_config",
    type=HookType.AROUND,
)
def ernie55_expert_location_model_config_kunlun(original_fn, model_config):
    """Give ERNIE 5.5 Flash the expert-location layout its model does not define.

    Upstream's model has no ``get_model_config_for_expert_location``, so
    ``from_model_config`` returns None and no expert-location metadata is
    built. Return the layout here instead; other models are unaffected.
    """
    model_config_for_expert_location = original_fn(model_config)
    if model_config_for_expert_location is not None:
        return model_config_for_expert_location

    from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
    from sglang.srt.model_loader import get_model_architecture
    from sglang.srt.models.ernie55 import Ernie5_5_MoeForCausalLM

    model_class, _ = get_model_architecture(model_config)
    if not isinstance(model_class, type) or not issubclass(
        model_class, Ernie5_5_MoeForCausalLM
    ):
        return model_config_for_expert_location
    hf_config = model_config.hf_config
    # The checkpoint pins n_group to 1: no group routing to balance within.
    return ModelConfigForExpertLocation(
        num_layers=hf_config.num_hidden_layers,
        num_logical_experts=hf_config.n_routed_experts,
        num_groups=None,
    )
# ---------------------------------------------------------------------------
# Prefill breakable CUDA graph: where the graph has to break.
#
# The HCA/DSA attention bodies cannot be captured on XPU at all (capture ends in
# "unrecognized error code"), so they stay eager breaks. The MLA layers need one
# step more: capturing their pre-attention segment (the fused qkv/MQA
# projections) lets startup pass, but the first replay after the previous MoE
# break faults inside that XPU GEMM. Breaking at the layer boundary instead
# keeps the whole MLA forward between two captured segments.
#
# The result is copied into a module-owned buffer: a graph-pool output would be
# reused by the next captured segment while the tail of this layer still reads
# it.
# ---------------------------------------------------------------------------
def _ernie_mla_forward_bcg_impl(
    original, self, positions, hidden_states, zero_allocator, out
):
    from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch

    # Eager callbacks retain their capture arguments, not the current request.
    out.copy_(
        original(self, positions, hidden_states, get_forward_batch(), zero_allocator)
    )


_ernie_mla_forward_eager = None


def _get_ernie_mla_forward_eager():
    global _ernie_mla_forward_eager
    if _ernie_mla_forward_eager is None:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            eager_on_graph,
        )

        _ernie_mla_forward_eager = eager_on_graph(True)(_ernie_mla_forward_bcg_impl)
    return _ernie_mla_forward_eager


def _bcg_mla_output_buffer(self, hidden_states):
    """The layer's output buffer, kept outside the graph pool.

    Keep one owner per captured layout. Replay callbacks hold non-owning tensor
    aliases, so capturing another bucket must not release the old storage.
    """
    cache = getattr(self, "_bcg_mla_out_cache", None)
    if cache is None:
        cache = self._bcg_mla_out_cache = {}
    key = (tuple(hidden_states.shape), hidden_states.dtype, hidden_states.device)
    buf = cache.get(key)
    if buf is None:
        buf = torch.empty_like(hidden_states)
        cache[key] = buf
    return buf


@plugin_hook(
    "sglang.srt.models.ernie55.Ernie5_5MlaAttention.forward",
    type=HookType.AROUND,
)
def ernie_mla_forward_bcg_kunlun(
    original, self, positions, hidden_states, forward_batch, zero_allocator
):
    """Run the whole MLA layer (projections + DSA attention) as an eager break.

    Only for the non-CP DP body: under CP the layer geometry is already owned by
    the CP prefill path and this break would fight it. A zero-row call (idle DP
    rank) stays inside the graph so it can still take part in the a2a.

    Args:
        original: upstream ``Ernie5_5MlaAttention.forward``.
        self: the MLA layer module.
        positions: token positions for this forward.
        hidden_states: layer input.
        forward_batch: the replay batch.
        zero_allocator: upstream's zero-filled allocator.

    Returns:
        The layer output, either upstream's tensor or a copy in this module's
        buffer outside the graph pool.
    """
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.runtime_context import get_parallel

    if (
        is_in_breakable_cuda_graph()
        and getattr(get_parallel(), "attn_cp_size", 1) == 1
        and hidden_states.shape[0] > 0
    ):
        out = _bcg_mla_output_buffer(self, hidden_states)
        _get_ernie_mla_forward_eager()(
            original,
            self,
            positions,
            hidden_states,
            zero_allocator,
            out,
        )
        return out
    return original(self, positions, hidden_states, forward_batch, zero_allocator)


@plugin_hook(
    "sglang_kunlun.hooks.layers.attention.kunlun_ernie55_backend."
    "KunlunErnie55MlaAttnBackend._forward_windowed_sparse_mla",
    type=HookType.AROUND,
)
def _skip_windowed_sparse_mla_in_bcg_kunlun(
    original_fn, self, q, kv_cache, slots, layer, forward_batch, attn_sink
):
    """Keep the prefill breakable-graph path on the plain sparse-prefill kernel.

    The windowed/packed sparse-MLA path was added upstream to cut DSA indexer
    memory. It refuses the whole breakable-graph scope (its ``_use_packed_prefill``
    requires ``not _capturing()``, and ``get_is_capture_mode()`` stays True for
    capture *and* replay), and forcing it through anyway costs 46% input
    throughput at 64K/c8 (15.8K vs 29.2K tok/s). Returning None lets
    ``KunlunDSAAttnBackend.forward_extend`` fall through to its original
    ``sparse_prefill_fwd_opt`` call, which is what the prefill graph was
    validated against. Decode and TARGET_VERIFY keep the windowed path.
    """
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        is_in_breakable_cuda_graph,
    )

    if is_in_breakable_cuda_graph() and forward_batch.forward_mode.is_extend():
        return None
    return original_fn(self, q, kv_cache, slots, layer, forward_batch, attn_sink)


def _install_radix_attention_mla_context():
    """Keep RadixAttention's BCG eager break inside ``mla_layer_context``.

    Non-CP prefill graphs make the whole ``Ernie5_5MlaAttention.forward`` an
    eager break, so its attention already runs inside the model layer's
    ``mla_layer_context()``. Under CP the layer stays in the captured body and
    ``RadixAttention._eager_attention`` itself is the break; BCG replays that
    break from the runner's forward context, outside the model layer. The
    active backend is then the top-level HCA backend, so an MLA layer writes
    through the HCA SWA pool and asks ``Ernie5_5TokenToKVPool`` for a layer
    without an SWA buffer (``KeyError: 7`` on the first MLA layer). Rebuild the
    decorator around a body that re-enters ``mla_layer_context`` when the
    active backend publishes a sub-backend for this layer. Backends without
    that context, and HCA layers, keep the original call.
    """
    try:
        from sglang.srt.layers.radix_attention import RadixAttention
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            eager_on_graph,
        )
    except (AttributeError, ImportError):
        logger.warning(
            "[bcg] RadixAttention MLA context patch skipped: imports unavailable",
            exc_info=True,
        )
        return

    decorated = RadixAttention.__dict__.get("_eager_attention")
    inner = getattr(decorated, "_eager_call", None)
    if inner is None or getattr(inner, "_kl_mla_layer_context", False):
        return

    @functools.wraps(inner)
    def _eager_attention_with_mla_context(self, *args, **kwargs):
        from contextlib import nullcontext

        from sglang.srt.model_executor.forward_context import get_forward_context

        backend = get_forward_context().attn_backend
        mla_context = getattr(backend, "mla_layer_context", None)
        pool = getattr(backend, "token_to_kv_pool", None)
        mla_layer_ids = getattr(pool, "_mla_layer_ids", None)
        if (
            callable(mla_context)
            and getattr(backend, "mla_attn_backend", None) is not None
            and getattr(self, "layer_id", None) in (mla_layer_ids or ())
        ):
            context = mla_context()
        else:
            context = nullcontext()
        with context:
            return inner(self, *args, **kwargs)

    _eager_attention_with_mla_context._kl_mla_layer_context = True
    RadixAttention._eager_attention = eager_on_graph(True)(
        _eager_attention_with_mla_context
    )


_install_radix_attention_mla_context()
