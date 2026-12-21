"""Expose CP batch modality to vision routing; the runner prepares embeddings."""

from __future__ import annotations

import contextlib

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

from sglang_kunlun.kernels.batch_mm_state import BATCH_HAS_MM, batch_has_mm


@contextlib.contextmanager
def _ernie55_cp_body_contract(model, body):
    """Reshape ERNIE 5.5's model-body output to the base CP tail's contract.

    `EagerRunner._execute_extend_cp` follows the DeepSeek-V4 body contract: with
    aux capture on it unpacks ``(hidden_states, aux_hidden_states)``; off it
    unpacks ``(hidden_states, hidden_states_before_norm)``. ``Ernie5_5Model``
    instead returns a flat 3-tuple ``(hidden_states, pre_hc_head,
    aux_hidden_states)``, so the base unpack raises ``too many values to
    unpack``. Patch the body forward for the duration of the CP call so the base
    tail sees the 2-tuple it expects; leave ``Ernie5_5_MoeForCausalLM.forward``
    (which consumes the raw 3-tuple) untouched.
    """
    orig_forward = body.forward

    def _wrapped(*args, **kwargs):
        """" """
        out = orig_forward(*args, **kwargs)
        if not (isinstance(out, tuple) and len(out) == 3):
            # PPProxyTensors on a non-last PP stage: pass through unchanged.
            return out
        hidden_states, pre_hc_head, aux_hidden_states = out
        if getattr(model, "capture_aux_hidden_states", False):
            # Mirror Ernie5_5_MoeForCausalLM.forward with aux on: drop pre_hc_head
            # so the base passes aux_hidden_states straight to the logits step.
            return hidden_states, aux_hidden_states
        # Base reads the 2-tuple as (hidden_states, hidden_states_before_norm).
        return hidden_states, pre_hc_head

    object.__setattr__(body, "forward", _wrapped)
    try:
        yield
    finally:
        try:
            object.__delattr__(body, "forward")
        except AttributeError:
            object.__setattr__(body, "forward", orig_forward)


def _has_mm_items(forward_batch) -> bool:
    """Return whether the batch contains at least one multimodal input."""
    mm_inputs = getattr(forward_batch, "mm_inputs", None)
    if not mm_inputs:
        return False
    return any(item is not None for item in mm_inputs)


@plugin_hook(
    "sglang.srt.model_executor.runner.eager_runner.EagerRunner._execute_extend_cp",
    type=HookType.AROUND,
)
def cp_extend_with_mm_embeds(original_fn, self, forward_batch, kwargs):
    """Let EagerRunner merge vision inputs exactly once, before CP sharding.

    ERNIE 5.5's model body returns a flat 3-tuple; reshape it to the DSV4
    2-tuple contract the base CP tail expects, then hand the batch to the
    runner, which prepares the vision inputs itself.
    """
    model = self.model_runner.model
    body = getattr(model, "model", None)
    token = BATCH_HAS_MM.set(_has_mm_items(forward_batch))
    try:
        if body is not None and hasattr(body, "dspark_layers_to_capture"):
            with _ernie55_cp_body_contract(model, body):
                return original_fn(self, forward_batch, kwargs)
        return original_fn(self, forward_batch, kwargs)
    finally:
        BATCH_HAS_MM.reset(token)


@plugin_hook(
    "sglang.srt.model_executor.runner.eager_runner.EagerRunner.execute",
    type=HookType.AROUND,
)
def eager_publish_batch_mm_kunlun(original_fn, self, forward_batch, *args, **kwargs):
    """Publish whether this eager forward can carry image tokens.

    Only an extend-shaped batch (EXTEND / MIXED, speculative verify excluded) can
    contain prompt image placeholders, so only it consults ``mm_inputs``. Decode,
    target-verify, draft-extend and idle feed generated tokens, which are never
    ``image_token_id`` -- publishing False there lets ``forward_megamoe_deepseek``
    route through ``moe.topk`` exactly like the pre-1.0 plugin did, instead of
    running the VL gate twice per layer.
    """
    mode = forward_batch.forward_mode
    has_mm = (
        _has_mm_items(forward_batch)
        if mode.is_extend_without_speculative()
        else False
    )
    token = BATCH_HAS_MM.set(has_mm)
    try:
        return original_fn(self, forward_batch, *args, **kwargs)
    finally:
        BATCH_HAS_MM.reset(token)


@plugin_hook(
    "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.capture",
    type=HookType.AROUND,
)
def decode_capture_is_text_only_kunlun(original_fn, self, *args, **kwargs):
    """Capture every decode graph as text-only.

    The captured batch is a synthetic dummy with no ``mm_inputs``, and the gate
    branch chosen here is what every later replay executes -- nothing Python runs
    inside a replay. ``capture`` is the frame that covers ``warmup`` plus every
    ``capture_one_shape`` -> ``run_once`` -> ``forward``.
    """
    token = BATCH_HAS_MM.set(False)
    try:
        return original_fn(self, *args, **kwargs)
    finally:
        BATCH_HAS_MM.reset(token)


@plugin_hook(
    "sglang.srt.multimodal.dsv41.vl_routing.vision_topk",
    type=HookType.AROUND,
)
def vision_topk_text_only_kunlun(original_fn, moe, logits, input_ids, *args, **kwargs):
    """Skip VL alternative bias evaluation on CP batches with no multimodal items."""
    if input_ids is not None and not batch_has_mm():
        input_ids = None
    return original_fn(moe, logits, input_ids, *args, **kwargs)
