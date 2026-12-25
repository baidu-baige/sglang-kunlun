"""Kunlun layer hooks.

Importing this package registers all layer-level ``@plugin_hook`` targets.
"""

import importlib as _importlib
import logging
import os

import torch
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.utils.device import is_npu

logger = logging.getLogger(__name__)

_FUSED_VOCAB_EMBED_ENV = "SGLANG_KUNLUN_FUSED_VOCAB_EMBED"
_xspeedgate_checked = False
_xspeedgate_available = False
_fused_logged = False


def _fused_vocab_embedding_op_available() -> bool:
    """Whether ``xspeedgate_ops.vocab_parallel_embedding`` can be dispatched.

    ``kernel_ops.install()`` swaps the Triton launcher
    ``sglang.kernels.ops.embeddings.vocab_parallel_embedding`` for
    ``vocab_parallel_embedding_kunlun``, whose body is that XSpeedGate op, so
    the only thing missing is the gate below. Importing ``xspeedgate_ops`` is
    what registers the ``torch.ops.xspeedgate_ops`` namespace.
    """
    global _xspeedgate_checked, _xspeedgate_available
    if not _xspeedgate_checked:
        _xspeedgate_checked = True
        try:
            import xspeedgate_ops  # noqa: F401  # registers the op namespace
            _xspeedgate_available = hasattr(
                torch.ops.xspeedgate_ops, "vocab_parallel_embedding"
            )
        except Exception:  # noqa: BLE001 - no XPU runtime on this host
            _xspeedgate_available = False
    return _xspeedgate_available


_importlib.import_module("sglang.srt.layers.vocab_parallel_embedding")
_importlib.import_module("sglang.srt.layers.rotary_embedding.base")


@plugin_hook(
    "sglang.srt.layers.vocab_parallel_embedding.VocabParallelEmbedding."
    "_use_triton_embedding",
    type=HookType.REPLACE,
)
def _use_fused_vocab_embedding(self, input_) -> bool:
    """Select the fused XPU shard lookup instead of CUDA Triton.

    Returning True routes ``_embed_local_shard`` to
    ``fused_vocab_parallel_embedding``. The module symbol has been replaced by
    ``vocab_parallel_embedding_kunlun`` (``kernels/kernel_ops.py``), so the
    token->local-id remap, the out-of-shard zeroing and the gather all happen
    in one kernel -- the same single-pass semantics as upstream's Triton
    ``_vocab_parallel_embedding_kernel``. Everything the upstream gate also
    checked (TP>1, unquantized method, contiguous int ids, row-contiguous
    weight) is kept here; the ``is_cuda`` checks are dropped because Kunlun
    reports ``device_type == "cuda"`` for a non-CUDA device.

    ``SGLANG_KUNLUN_FUSED_VOCAB_EMBED=0`` restores the eager mask path.
    """
    if os.environ.get(_FUSED_VOCAB_EMBED_ENV, "1") == "0":
        return False
    if is_npu() or self.tp_size <= 1:
        return False
    if not isinstance(self.quant_method, UnquantizedEmbeddingMethod):
        return False
    if not (torch.is_tensor(input_) and input_.is_contiguous()):
        return False
    if input_.dtype not in (torch.int32, torch.int64):
        return False
    weight = getattr(self, "weight", None)
    if not torch.is_tensor(weight):
        return False
    if weight.ndim != 2 or weight.stride(1) != 1:
        return False
    if input_.device.type != "cuda" or weight.device != input_.device:
        return False
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if not _fused_vocab_embedding_op_available():
        return False
    global _fused_logged
    if not _fused_logged:
        _fused_logged = True
        logger.info(
            "[kunlun] VocabParallelEmbedding: fused xpu lookup enabled (tp_size=%d)",
            self.tp_size,
        )
    return True


@plugin_hook(
    "sglang.kernels.ops.sampling.argmax_jit.can_argmax",
    type=HookType.REPLACE,
)
def _disable_jit_argmax_kunlun(logits):
    """Force greedy sampling onto the Torch ``argmax`` fallback on Kunlun.
    """
    return False


from . import linear  # noqa: F401,E402
from . import logits_processor  # noqa: F401,E402
from . import mhc  # noqa: F401
from . import quantization  # noqa: F401
from . import moe  # noqa: F401
from . import cp  # noqa: F401,E402
from . import rotary_embedding  # noqa: F401,E402

# Must be imported before upstream resolves attention backend modules.
from . import attention  # noqa: F401,E402

# Kimi-K3 layer hooks. ``embedding`` is deliberately absent: the
# ``_use_triton_embedding`` REPLACE above is the inlined equivalent, and a second
# registration on the same target would conflict.
from . import kda  # noqa: F401,E402
from . import activation  # noqa: F401,E402
from . import attn_residual  # noqa: F401,E402
