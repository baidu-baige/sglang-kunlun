# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""GLM-5.3 OpenAI reasoning compatibility, entirely inside the plugin.

Patch Python objects in memory, never engine files. Import interception covers
fresh tokenizer/uvicorn workers; ``install`` also repairs already-loaded modules.
Only glm_moe_dsa chat instances enable OpenAI separation. Parser compatibility is
limited to Glm45Detector; the shared base and other detector classes stay intact.
"""

from __future__ import annotations

import functools
import importlib.abc
import importlib.machinery
import inspect
import logging
import sys
import threading

logger = logging.getLogger(__name__)
_MODEL_TYPE = "glm_moe_dsa"
_NO_THINK_TEMPLATE_MARKER = "{# kunlun:glm53-explicit-no-think-v1 #}"
_MARKER = "_kunlun_glm53_reasoning_hook"
_MISSING = object()
_LOCK = threading.RLock()
_PATCHES = []
_FINDER = None


def _is_glm53(chat):
    """Return whether the serving instance uses the GLM-5.3 model type."""
    config = getattr(chat.tokenizer_manager.model_config, "hf_config", None)
    return getattr(config, "model_type", None) == _MODEL_TYPE


def _wrap_method(cls, name, factory):
    """Wrap one class method once and record its previous implementation."""
    original = getattr(cls, name, None)
    if original is None:
        logger.warning(
            "sglang-kunlun: reasoning hook missing %s.%s", cls.__name__, name
        )
        return 0
    if getattr(original, _MARKER, False):
        return 0
    wrapper = factory(original)
    setattr(wrapper, _MARKER, True)
    previous_local = cls.__dict__.get(name, _MISSING)
    setattr(cls, name, wrapper)
    _PATCHES.append((cls, name, previous_local, wrapper))
    return 1


def _chat_init(original):
    """Build an initializer wrapper that enables GLM-5.3 reasoning parsing."""
    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        """Initialize the serving object and set its model-specific state."""
        original(self, *args, **kwargs)
        if _is_glm53(self):
            self.mocked_disable_reasoning_parser = False

    return wrapped


def _chat_stream(original):
    """Build a streaming wrapper that filters raw reasoning token pieces."""
    signature = inspect.signature(original)

    @functools.wraps(original)
    async def wrapped(self, *args, **kwargs):
        """Generate streaming content through the original implementation."""
        bound = signature.bind(self, *args, **kwargs)
        request = bound.arguments["request"]
        if (
            _is_glm53(self)
            and self.reasoning_parser
            and request.separate_reasoning
            and not self.mocked_disable_reasoning_parser
        ):
            # Raw speculative token pieces include reasoning and delimiters.
            # Keep cumulative text/metadata and shared token-accounting state,
            # but let the original method emit only its parsed text delta.
            content = bound.arguments["content"]
            if content.get("per_token_strs"):
                content = dict(content)
                content.pop("per_token_strs", None)
                bound.arguments["content"] = content
        async for chunk in original(*bound.args, **bound.kwargs):
            yield chunk

    return wrapped


def _chat_reasoning_mode(original):
    """Keep parser state aligned with the opted-in GLM-5.3 template."""
    @functools.wraps(original)
    def wrapped(self, request):
        if _is_glm53(self) and self.reasoning_parser == "glm45":
            tokenizer = getattr(self.tokenizer_manager, "tokenizer", None)
            template = getattr(tokenizer, "chat_template", None)
            if isinstance(template, str) and _NO_THINK_TEMPLATE_MARKER in template:
                # Match the template's OR rule: explicit off wins. The engine
                # merges request kwargs over server defaults before rendering
                # and can move nested reasoning_effort onto the request object.
                options = {
                    **(getattr(self, "default_chat_template_kwargs", None) or {}),
                    **(request.chat_template_kwargs or {}),
                }
                effort = options.get("reasoning_effort", request.reasoning_effort)
                if (
                    options.get("thinking") is False
                    or options.get("enable_thinking") is False
                    or effort == "none"
                ):
                    return False
        return original(self, request)

    return wrapped


def patch_serving_chat(module):
    """Install model-gated instance initialization and SSE wrappers."""
    cls = getattr(module, "OpenAIServingChat", None)
    if cls is None:
        return 0
    with _LOCK:
        changed = _wrap_method(cls, "__init__", _chat_init)
        changed += _wrap_method(cls, "_generate_stream_content", _chat_stream)
        changed += _wrap_method(cls, "_get_reasoning_from_request", _chat_reasoning_mode)
        return changed


def _continuation_init(original):
    """Build a parser initializer wrapper for continuation requests."""
    @functools.wraps(original)
    def wrapped(
        self, *args, continue_final_message=False, previous_content="", **kwargs
    ):
        """Initialize the parser and restore continuation reasoning state."""
        original(self, *args, **kwargs)
        if continue_final_message:
            # Mirror the base constructor's continuation state without changing
            # its implementation or passing unsupported kwargs to old GLM45.
            self.continue_final_message = True
            self.previous_content = previous_content
            self.previous_count = len(previous_content)
            if self.think_start_token in previous_content:
                self._in_reasoning = True
            if self.think_end_token in previous_content:
                self._in_reasoning = False

    return wrapped


def _partial_suffix_len(text, markers):
    """Return the longest suffix that prefixes one of the marker strings."""
    best = 0
    for marker in markers:
        for length in range(min(len(marker) - 1, len(text)), best, -1):
            if text.endswith(marker[:length]):
                best = length
                break
    return best


def _glm45_stream(original):
    """Build a stream parser wrapper that preserves partial reasoning markers."""
    @functools.wraps(original)
    def wrapped(self, new_text):
        """Parse one incremental text fragment with marker buffering."""
        result = original(self, new_text)
        if (
            self._in_reasoning
            and self.stream_reasoning
            and result.reasoning_text
            and not self._buffer
        ):
            markers = [
                self.think_start_token + getattr(self, "think_start_self_label", ""),
                self.think_end_token,
            ]
            if self.tool_start_token:
                markers.append(self.tool_start_token)
            holdback = _partial_suffix_len(result.reasoning_text, markers)
            if holdback:
                # Old engines clear the buffer when emitting reasoning. If a
                # newer engine already retained a suffix, leave its result and
                # buffer unchanged (including literal text preceding that tag).
                suffix = result.reasoning_text[-holdback:]
                result.reasoning_text = result.reasoning_text[:-holdback]
                self._buffer = suffix
        return result

    return wrapped


def patch_reasoning_parser(module):
    """Repair GLM45 only; leave BaseReasoningFormatDetector and finish intact."""
    cls = getattr(module, "Glm45Detector", None)
    if cls is None:
        return 0
    with _LOCK:
        changed = 0
        parameters = inspect.signature(cls.__init__).parameters
        if not {"continue_final_message", "previous_content"} <= parameters.keys():
            changed += _wrap_method(cls, "__init__", _continuation_init)
        changed += _wrap_method(cls, "_parse_streaming_increment_impl", _glm45_stream)
        return changed


_CALLBACKS = {
    "sglang.srt.parser.reasoning_parser": patch_reasoning_parser,
    "sglang.srt.entrypoints.openai.serving_chat": patch_serving_chat,
}


class _ReasoningLoader(importlib.abc.Loader):
    """Apply a reasoning patch after loading selected SGLang modules."""

    def __init__(self, wrapped, callback):
        """Store the original loader and module callback."""
        self._wrapped = wrapped
        self._callback = callback

    def create_module(self, spec):
        """Create a module through the wrapped import loader when supported."""
        create = getattr(self._wrapped, "create_module", None)
        return create(spec) if create else None

    def exec_module(self, module):
        """Execute the module and apply the reasoning compatibility callback."""
        self._wrapped.exec_module(module)
        self._callback(module)


class _ReasoningFinder(importlib.abc.MetaPathFinder):
    """Intercept imports of SGLang modules requiring reasoning patches."""

    def find_spec(self, fullname, path=None, target=None):
        """Find and wrap a target module's standard filesystem import spec."""
        callback = _CALLBACKS.get(fullname)
        if callback is None:
            return None
        # Do not recurse through meta_path: sitecustomize's Kunlun finder may
        # already be asking us for this spec. These two engine modules are
        # ordinary filesystem modules, not plugin aliases or native extensions.
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = _ReasoningLoader(spec.loader, callback)
        return spec


def install():
    """Enable future-import hooks and repair loaded modules (idempotent)."""
    global _FINDER
    with _LOCK:
        if _FINDER is None:
            _FINDER = _ReasoningFinder()
        if _FINDER not in sys.meta_path:
            sys.meta_path.insert(0, _FINDER)
        changed = 0
        for name, callback in _CALLBACKS.items():
            module = sys.modules.get(name)
            if module is not None:
                changed += callback(module)
        if changed:
            logger.info("sglang-kunlun: installed %d GLM53 reasoning wrappers", changed)
        return changed


def uninstall():
    """Restore only objects still owned by this hook, for tests/rollback."""
    global _FINDER
    with _LOCK:
        if _FINDER in sys.meta_path:
            sys.meta_path.remove(_FINDER)
        _FINDER = None
        restored = 0
        for cls, name, previous_local, wrapper in reversed(_PATCHES):
            if cls.__dict__.get(name) is not wrapper:
                continue  # Do not overwrite a subsequent third-party patch.
            if previous_local is _MISSING:
                delattr(cls, name)
            else:
                setattr(cls, name, previous_local)
            restored += 1
        _PATCHES.clear()
        return restored
