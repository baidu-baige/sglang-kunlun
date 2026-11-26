"""Pure-ASCII JSON escaping and empty-frame filtering for OpenAI SSE streams."""

from __future__ import annotations

import os
import re
from typing import Any, AsyncGenerator

from sglang.srt.plugins.hook_registry import HookType, plugin_hook

_NON_ASCII_STR_RE = re.compile(r"[^\x00-\x7f]")
_NON_ASCII_BYTES_RE = re.compile(rb"[^\x00-\x7f]")


def _escape_char_to_json_ascii(match: re.Match[str]) -> str:
    """Escape a single non-ASCII character into RFC 8259 \\uXXXX form."""
    cp = ord(match.group(0))
    if cp <= 0xFFFF:
        return f"\\u{cp:04x}"
    cp -= 0x10000
    high = 0xD800 + (cp >> 10)
    low = 0xDC00 + (cp & 0x3FF)
    return f"\\u{high:04x}\\u{low:04x}"


def ensure_ascii_sse_str(chunk: str) -> str:
    """Escape non-ASCII characters in an SSE str frame using JSON escapes."""
    if not chunk or chunk.isascii():
        return chunk
    return _NON_ASCII_STR_RE.sub(_escape_char_to_json_ascii, chunk)


def ensure_ascii_sse_bytes(chunk: bytes) -> bytes:
    """Escape non-ASCII UTF-8 sequences in an SSE bytes frame using JSON escapes."""
    if not chunk or _NON_ASCII_BYTES_RE.search(chunk) is None:
        return chunk
    text = chunk.decode("utf-8", errors="replace")
    return _NON_ASCII_STR_RE.sub(_escape_char_to_json_ascii, text).encode("ascii")


def is_empty_sse_data_frame(chunk: str | bytes) -> bool:
    """Return True if chunk is an SSE frame with an empty data: payload."""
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
    """Whether the ASCII/empty-frame shim is active; off only when explicitly disabled.

    ``SGLANG_KUNLUN_ASCII_SSE=0`` restores upstream's frames verbatim, which is the
    only way to tell an escaping bug apart from a genuine payload difference.
    """
    val = os.environ.get("SGLANG_KUNLUN_ASCII_SSE", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


@plugin_hook(
    "sglang.srt.entrypoints.openai.sse_utils.build_sse_content",
    type=HookType.AROUND,
)
def build_sse_content_ascii(original_fn, *args, **kwargs) -> str:
    """Escape non-ASCII characters in SSE content strings."""
    res = original_fn(*args, **kwargs)
    if not _is_enabled() or not isinstance(res, str):
        return res
    return ensure_ascii_sse_str(res)


@plugin_hook(
    "sglang.srt.utils.json_response.dumps_json",
    type=HookType.AROUND,
)
def dumps_json_ascii(original_fn, content: Any) -> bytes:
    """Escape non-ASCII UTF-8 sequences in ORJSON HTTP payloads."""
    raw = original_fn(content)
    return ensure_ascii_sse_bytes(raw) if isinstance(raw, bytes) else raw


async def _filter_sse_stream(
    stream: AsyncGenerator[Any, None],
) -> AsyncGenerator[Any, None]:
    """Drop empty SSE data frames and escape non-ASCII payloads."""
    async for chunk in stream:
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


@plugin_hook(
    "sglang.srt.entrypoints.openai.serving_chat.OpenAIServingChat._generate_chat_stream",
    type=HookType.AROUND,
)
def generate_chat_stream_ascii(original_fn, self, *args, **kwargs):
    """Wrap OpenAI chat SSE generator with ASCII escaping and empty-frame filtering."""
    stream = original_fn(self, *args, **kwargs)
    return _filter_sse_stream(stream) if _is_enabled() else stream


@plugin_hook(
    "sglang.srt.entrypoints.openai.serving_completions.OpenAIServingCompletion._generate_completion_stream",
    type=HookType.AROUND,
)
def generate_completion_stream_ascii(original_fn, self, *args, **kwargs):
    """Wrap OpenAI completion SSE generator with ASCII escaping and empty-frame filtering."""
    stream = original_fn(self, *args, **kwargs)
    return _filter_sse_stream(stream) if _is_enabled() else stream
