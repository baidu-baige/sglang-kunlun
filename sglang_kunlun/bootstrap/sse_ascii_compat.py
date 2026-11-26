r"""Pure-ASCII SSE JSON compatibility shim for streaming endpoints.

Why this exists
---------------
Older OpenAI benchmark clients (notably legacy ``vllm bench serve`` releases)
read SSE HTTP streams via ``aiohttp`` ``response.content.iter_any()`` and call
``chunk_bytes.decode("utf-8")`` directly on arbitrary TCP segments instead of
using ``codecs.getincrementaldecoder("utf-8")``.

Under high-concurrency streaming (especially with ``--ignore-eos`` and random
token prompts where the model emits multi-byte CJK / ``U+FFFD`` characters and
streaming chunks coalesce across TCP segments), a 3- or 4-byte UTF-8 sequence
frequently straddles a TCP read boundary, crashing the client with::

    UnicodeDecodeError: 'utf-8' codec can't decode bytes in position ...:
    unexpected end of data

Escaping all non-ASCII code points (``>= 0x80``) in outgoing SSE ``data:`` JSON
frames to standard RFC 8259 ``\uXXXX`` (or UTF-16 surrogate pairs for non-BMP
code points) guarantees every wire byte in the SSE stream is ``< 0x7f``. No TCP
segment boundary can ever split a multi-byte UTF-8 sequence, while every
compliant ``json.loads()`` consumer decodes the ``\uXXXX`` escapes back to the
exact original Unicode string transparently.

In addition, empty ``data:`` SSE frames (``"data:\n\n"`` / ``"data: \n\n"``)
are dropped so legacy clients that pass unguarded empty payloads to
``json.loads("")`` do not fail with ``JSONDecodeError``.

Set ``SGLANG_KUNLUN_ASCII_SSE=0`` to disable this shim if raw UTF-8 SSE bytes
are explicitly desired.
"""

from __future__ import annotations

import importlib.abc
import logging
import os
import re
import sys
from typing import AsyncGenerator

logger = logging.getLogger(__name__)

_NON_ASCII_STR_RE = re.compile(r"[^\x00-\x7f]")
_NON_ASCII_BYTES_RE = re.compile(rb"[^\x00-\x7f]")


def _escape_char_to_json_ascii(match: re.Match[str]) -> str:
    cp = ord(match.group(0))
    if cp <= 0xFFFF:
        return f"\\u{cp:04x}"
    cp -= 0x10000
    high = 0xD800 + (cp >> 10)
    low = 0xDC00 + (cp & 0x3FF)
    return f"\\u{high:04x}\\u{low:04x}"


def ensure_ascii_sse_str(chunk: str) -> str:
    """Escape non-ASCII characters in an SSE ``str`` frame using JSON ``\uXXXX``."""
    if not chunk or chunk.isascii():
        return chunk
    return _NON_ASCII_STR_RE.sub(_escape_char_to_json_ascii, chunk)


def ensure_ascii_sse_bytes(chunk: bytes) -> bytes:
    """Escape non-ASCII UTF-8 sequences in an SSE ``bytes`` frame using JSON ``\uXXXX``."""
    if not chunk or _NON_ASCII_BYTES_RE.search(chunk) is None:
        return chunk
    text = chunk.decode("utf-8", errors="replace")
    return _NON_ASCII_STR_RE.sub(_escape_char_to_json_ascii, text).encode("ascii")


def is_empty_sse_data_frame(chunk: str | bytes) -> bool:
    """Return True if ``chunk`` is an SSE frame with an empty ``data:`` payload."""
    if isinstance(chunk, bytes):
        stripped = chunk.strip()
        if not stripped:
            return True
        if stripped.startswith(b"data:"):
            return len(stripped[5:].strip()) == 0
        return False
    stripped_str = chunk.strip()
    if not stripped_str:
        return True
    if stripped_str.startswith("data:"):
        return len(stripped_str[5:].strip()) == 0
    return False


def _is_enabled() -> bool:
    val = os.environ.get("SGLANG_KUNLUN_ASCII_SSE", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def patch_sse_utils_module(module) -> None:
    """Patch build_sse_content in sse_utils module."""
    if getattr(module, "_kunlun_ascii_sse_patched", False):
        return
    orig_build = getattr(module, "build_sse_content", None)
    if orig_build is None:
        return

    def build_sse_content_ascii(*args, **kwargs) -> str:
        res = orig_build(*args, **kwargs)
        if _is_enabled():
            return ensure_ascii_sse_str(res)
        return res

    build_sse_content_ascii._kunlun_wrapped = True
    module.build_sse_content = build_sse_content_ascii
    module._kunlun_ascii_sse_patched = True


def _wrap_str_async_gen_method(cls, method_name: str) -> bool:
    orig_method = getattr(cls, method_name, None)
    if orig_method is None or getattr(orig_method, "_kunlun_ascii_sse_wrapped", False):
        return False

    async def _wrapped(self, *args, **kwargs) -> AsyncGenerator[str, None]:
        enabled = _is_enabled()
        async for chunk in orig_method(self, *args, **kwargs):
            if not enabled:
                yield chunk
                continue
            if isinstance(chunk, str):
                if is_empty_sse_data_frame(chunk):
                    continue
                yield ensure_ascii_sse_str(chunk)
            elif isinstance(chunk, bytes):
                if is_empty_sse_data_frame(chunk):
                    continue
                yield ensure_ascii_sse_bytes(chunk)
            else:
                yield chunk

    _wrapped._kunlun_ascii_sse_wrapped = True
    setattr(cls, method_name, _wrapped)
    return True


def patch_serving_chat_module(module) -> None:
    """Patch OpenAIServingChat in serving_chat module."""
    if getattr(module, "_kunlun_ascii_sse_patched", False):
        return
    cls = getattr(module, "OpenAIServingChat", None)
    if cls is not None:
        _wrap_str_async_gen_method(cls, "_generate_chat_stream")
        module._kunlun_ascii_sse_patched = True
        logger.info("sglang-kunlun: installed ASCII SSE shim on OpenAIServingChat")


def patch_serving_completions_module(module) -> None:
    """Patch OpenAIServingCompletion in serving_completions module."""
    if getattr(module, "_kunlun_ascii_sse_patched", False):
        return
    cls = getattr(module, "OpenAIServingCompletion", None)
    if cls is not None:
        _wrap_str_async_gen_method(cls, "_generate_completion_stream")
        module._kunlun_ascii_sse_patched = True
        logger.info("sglang-kunlun: installed ASCII SSE shim on OpenAIServingCompletion")


def patch_http_server_module(module) -> None:
    """Patch dumps_json in http_server module."""
    if getattr(module, "_kunlun_ascii_sse_patched", False):
        return
    orig_dumps = getattr(module, "dumps_json", None)
    if orig_dumps is not None and not getattr(orig_dumps, "_kunlun_ascii_sse_wrapped", False):

        def dumps_json_ascii(obj) -> bytes:
            raw = orig_dumps(obj)
            if _is_enabled() and isinstance(raw, bytes):
                return ensure_ascii_sse_bytes(raw)
            return raw

        dumps_json_ascii._kunlun_ascii_sse_wrapped = True
        module.dumps_json = dumps_json_ascii

    # Ensure already-imported serving modules in this process are also patched.
    for mod_name, patcher in _TARGET_PATCHERS.items():
        if mod_name != "sglang.srt.entrypoints.http_server" and mod_name in sys.modules:
            patcher(sys.modules[mod_name])

    module._kunlun_ascii_sse_patched = True
    logger.info(
        "sglang-kunlun: installed ASCII SSE streaming compatibility shim (pid=%d)",
        os.getpid(),
    )


_TARGET_PATCHERS = {
    "sglang.srt.entrypoints.openai.sse_utils": patch_sse_utils_module,
    "sglang.srt.entrypoints.openai.serving_chat": patch_serving_chat_module,
    "sglang.srt.entrypoints.openai.serving_completions": patch_serving_completions_module,
    "sglang.srt.entrypoints.http_server": patch_http_server_module,
}


class _SseCompatLoader(importlib.abc.Loader):
    def __init__(self, wrapped, patcher):
        self._wrapped = wrapped
        self._patcher = patcher

    def create_module(self, spec):
        """Create patched module."""
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module) -> None:
        """Execute patched module."""
        self._wrapped.exec_module(module)
        self._patcher(module)


class _SseCompatFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._in_progress: set[str] = set()

    def find_spec(self, fullname, path=None, target=None):
        """Find spec"""
        patcher = _TARGET_PATCHERS.get(fullname)
        if patcher is None or fullname in self._in_progress:
            return None
        self._in_progress.add(fullname)
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    if not isinstance(spec.loader, _SseCompatLoader):
                        spec.loader = _SseCompatLoader(spec.loader, patcher)
                    return spec
            return None
        finally:
            self._in_progress.discard(fullname)


def install() -> None:
    """Install MetaPathFinder and patch any already-imported OpenAI SSE modules."""
    if not _is_enabled():
        return

    if not any(isinstance(f, _SseCompatFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _SseCompatFinder())

    for mod_name, patcher in _TARGET_PATCHERS.items():
        mod = sys.modules.get(mod_name)
        if mod is not None:
            patcher(mod)
