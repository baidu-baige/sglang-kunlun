"""Per-forward "can this batch carry image tokens?" flag for DSV4.1.

Pure state, no ``@plugin_hook``: importing it never registers anything, so it
can be imported from kernel modules without perturbing hook-registration order.
That is why it lives under ``sglang_kunlun.kernels`` (whose ``__init__`` is
empty) rather than under ``sglang_kunlun.hooks.layers.moe`` -- importing that
package imports ``topk`` / ``megamoe`` / ``fused_moe_triton`` and registers
their hooks.

``cp_mm_embeds`` publishes it; ``klx_megamoe``, ``vision_topk_text_only_kunlun``
and the engram gate read it.
"""

from __future__ import annotations

import contextvars

# Defaults to True: any forward path that does not publish keeps upstream
# behaviour. Failing closed would silently route image tokens with the text bias.
BATCH_HAS_MM = contextvars.ContextVar("kunlun_dsv41_batch_has_mm", default=True)


def batch_has_mm() -> bool:
    """Whether the batch currently being forwarded can contain image tokens."""
    return BATCH_HAS_MM.get()
