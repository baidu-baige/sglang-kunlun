# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Guard KimiTokenizer.convert_tokens_to_string against None tokens.

Kimi-K3's remote tokenizer implements ``_convert_id_to_token`` as
``self.decoder.get(index)``, which returns ``None`` for any id absent from the
vocab (special ids, or a top-k logprob index that is out of range). Its
``convert_tokens_to_string`` then does ``''.join(tokens)`` and raises
``TypeError: sequence item 0: expected str instance, NoneType found``.

That exception is raised on the tokenizer-manager process while it detokenizes
the top-k logprobs of a completion (``detokenize_logprob_tokens`` ->
``tokenizer.batch_decode``). It kills the request task mid-flight, so the
scheduler ranks block forever in ``broadcast_pyobj`` waiting for a request that
never arrives, the watchdog declares the server hung and SIGKILLs every rank.
A single ``logprobs>0`` completion is enough to take the whole deployment down.

Drop the None entries before joining. The surrounding byte-decode already uses
``errors='replace'``, so a missing piece degrades to a replacement char instead
of crashing the process.
"""

from __future__ import annotations

_PATCHED = False


def install() -> bool:
    """Install the None-token guard on the tokenizer factory functions."""
    global _PATCHED
    if _PATCHED:
        return True
    # Kimi-K3 is multimodal, so TokenizerManager builds its tokenizer through
    # get_tokenizer_from_processor, not get_tokenizer. Wrap both, and patch the
    # names tokenizer_manager already bound at import time.
    targets = []
    try:
        import sglang.srt.utils.hf_transformers_utils as hf_utils

        targets.append((hf_utils, "get_tokenizer"))
    except Exception as exc:  # pragma: no cover
        print(f"[kunlun] tokenizer None-guard: no get_tokenizer: {exc}", flush=True)
    try:
        import sglang.srt.utils.hf_transformers.common as hf_common

        targets.append((hf_common, "get_tokenizer_from_processor"))
    except Exception as exc:  # pragma: no cover
        print(f"[kunlun] tokenizer None-guard: no get_tokenizer_from_processor: {exc}", flush=True)
    if not targets:
        return False

    def _guard(tokenizer):
        """Wrap a tokenizer so None tokens survive convert_tokens_to_string."""
        convert = getattr(tokenizer, "convert_tokens_to_string", None)
        if convert is None or getattr(convert, "_kunlun_none_guard", False):
            return tokenizer

        def _safe_convert(tokens, *args, **kwargs):
            """Replace None tokens with empty strings before joining."""
            if isinstance(tokens, (list, tuple)) and any(t is None for t in tokens):
                tokens = [("" if t is None else t) for t in tokens]
            return convert(tokens, *args, **kwargs)

        _safe_convert._kunlun_none_guard = True
        tokenizer.convert_tokens_to_string = _safe_convert
        return tokenizer

    originals = {}
    for mod, name in targets:
        fn = getattr(mod, name, None)
        if fn is None:
            continue
        originals[name] = fn

        def _wrap(fn=fn):
            """Return a wrapper that guards the tokenizer a factory returns."""

            def _wrapped(*args, **kwargs):
                """Call the original factory and guard the tokenizer it returns."""
                return _guard(fn(*args, **kwargs))

            return _wrapped

        setattr(mod, name, _wrap())

    try:
        import sglang.srt.managers.tokenizer_manager as tm

        for name, fn in originals.items():
            if getattr(tm, name, None) is fn:
                setattr(tm, name, getattr(
                    next(m for m, n in targets if n == name), name))
    except Exception:
        pass

    _PATCHED = True
    print("[kunlun] tokenizer None-token guard installed", flush=True)
    return True
