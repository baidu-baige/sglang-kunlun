# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Host-only checks for the DSA metadata dtype guards.

Upstream ``ForwardBatch.seq_lens`` is int64 (``schedule_batch.py``), and the
cuda-graph buffer registry allocates the replay ``seq_lens`` slot as int64 as
well, so every one of the three fused metadata shims sees an int64 vector.

What the delivered operator accepts, as of ``xspeedgate_ops 1.8.0+31b71cf``:

* all three metadata ops ship ``<int>`` and ``<long>`` kernel instantiations, so
  an int64 ``seq_lens`` is a valid ABI input and the kernel narrows like the
  upstream ``.to(torch.int32)``;
* ``fused_dsa_decode_metadata`` still narrows in its own body before calling,
  which stays valid for both dtypes and for older wheels that only have the
  int32 instantiation.

These tests pin the predicate the target-verify and draft-extend guards use, so
they cannot silently go back to ``int32``-only and send the op through the torch
body again.
"""

import importlib.util
import pathlib
import sys

import torch

REPO = pathlib.Path(__file__).resolve().parents[1]


def _load_shim():
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location(
        "glm53_meta_under_test", REPO / "sglang_kunlun/shims/glm53_meta.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_target_verify_guard_accepts_both_int_dtypes():
    meta = _load_shim()
    contiguous_int32 = torch.arange(4, dtype=torch.int32)
    contiguous_int64 = torch.arange(4, dtype=torch.int64)

    assert meta._int32_or_int64_contig(contiguous_int32)
    assert meta._int32_or_int64_contig(contiguous_int64)
    # The int32-only predicate still rejects the upstream vector, which is the
    # reason target verify used to fall back to the torch body.
    assert not meta._int32_contig(contiguous_int64)


def test_target_verify_guard_rejects_other_dtypes_and_layouts():
    meta = _load_shim()

    assert not meta._int32_or_int64_contig(torch.zeros(4, dtype=torch.float32))
    assert not meta._int32_or_int64_contig(torch.zeros(4, dtype=torch.int16))
    non_contiguous = torch.arange(8, dtype=torch.int64)[::2]
    assert not non_contiguous.is_contiguous()
    assert not meta._int32_or_int64_contig(non_contiguous)
    assert not meta._int32_or_int64_contig(None)
    assert not meta._int32_or_int64_contig([1, 2, 3, 4])


def test_draft_extend_passes_seq_lens_through():
    """Draft extend accepts int32/int64 directly; no narrowed copy is made."""

    source = (REPO / "sglang_kunlun/shims/glm53_meta.py").read_text()
    body_start = source.index("def draft_extend_metadata_body")
    body = source[body_start : body_start + 4000]
    assert "_int32_or_int64_contig(seq_lens)" in body
    assert "seq_lens_native" not in body
    # The native call takes the caller's vector.
    assert "native(\n                seq_lens," in body


def test_all_three_guards_accept_int64():
    """The int64-capable predicate must gate decode/verify/extend alike."""

    source = (REPO / "sglang_kunlun/shims/glm53_meta.py").read_text()
    for body_name in (
        "target_verify_metadata_body",
        "draft_extend_metadata_body",
    ):
        body = source[source.index(f"def {body_name}") :]
        body = body[:4000]
        assert "_int32_or_int64_contig(seq_lens)" in body, body_name
