"""Numerical contract of the fused Kunlun vocab-parallel embedding lookup.

The fused kernel must reproduce ``get_masked_input_and_mask`` + ``embedding``
+ ``masked_fill`` exactly: tokens outside this rank's org/added vocab windows
map to row 0 for the gather and are zeroed afterwards, added-vocab rows are
offset by the base-shard width plus padding, and the returned dtype is the
weight dtype. The tests below compare the XSpeedGate op against a plain-torch
reference; they skip on hosts without the Kunlun runtime.
"""

import os
import types
import unittest
from unittest import mock

import torch

from sglang.srt.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
    pad_vocab_size,
)


def _has_fused_op() -> bool:
    try:
        import xspeedgate_ops  # noqa: F401  # registers torch.ops.xspeedgate_ops
    except Exception:  # noqa: BLE001 - not a Kunlun host
        return False
    return hasattr(torch.ops.xspeedgate_ops, "vocab_parallel_embedding")


def _masked_reference(ids, weight, shard):
    """Eager equivalent of the out-of-shard mask plus gather."""
    org_mask = (ids >= shard.org_vocab_start_index) & (
        ids < shard.org_vocab_end_index
    )
    added_mask = (ids >= shard.added_vocab_start_index) & (
        ids < shard.added_vocab_end_index
    )
    added_offset = (
        shard.added_vocab_start_index
        - (shard.org_vocab_end_index - shard.org_vocab_start_index)
        - shard.num_org_vocab_padding
    )
    valid_offset = (shard.org_vocab_start_index * org_mask) + (
        added_offset * added_mask
    )
    valid = org_mask | added_mask
    masked_input = valid * (ids - valid_offset)
    out = torch.nn.functional.embedding(masked_input.long(), weight)
    return out.masked_fill(~valid.unsqueeze(-1), 0)


@unittest.skipUnless(
    _has_fused_op() and torch.cuda.is_available(), "Kunlun fused op unavailable"
)
class FusedVocabEmbeddingTest(unittest.TestCase):
    # Same layout as the class docstring: org=1010, added=16, padding to 64,
    # TP2 -> 544 local rows.
    ORG_VOCAB = 1010
    ADDED_VOCAB = 16
    TP_SIZE = 2
    HIDDEN = 256

    def _shards(self):
        num_embeddings = self.ORG_VOCAB + self.ADDED_VOCAB
        org_padded = pad_vocab_size(self.ORG_VOCAB, 64)
        num_padded = pad_vocab_size(org_padded + self.ADDED_VOCAB, 64)
        rows = num_padded // self.TP_SIZE
        return [
            VocabParallelEmbedding._get_indices(
                num_padded,
                org_padded,
                num_embeddings,
                self.ORG_VOCAB,
                rank,
                self.TP_SIZE,
            )
            for rank in range(self.TP_SIZE)
        ], rows

    def _token_ids(self, device):
        # Window boundaries, the LoRA range, tokens owned by the other rank and
        # out-of-range sentinels.
        fixed = [
            0,
            1,
            511,
            512,
            1009,
            1010,
            1025,
            1026,
            2048,
            -1,
        ]
        random = torch.randint(
            0, self.ORG_VOCAB + self.ADDED_VOCAB, (4096 - len(fixed),)
        ).tolist()
        return torch.tensor(fixed + random, dtype=torch.int64, device=device)

    def _run(self, dtype, id_dtype):
        from sglang_kunlun.kernels.kernel_ops import (
            vocab_parallel_embedding_kunlun,
        )

        device = torch.device("cuda")
        shards, rows = self._shards()
        ids = self._token_ids(device).to(id_dtype)
        weights = [
            torch.randn(rows, self.HIDDEN, dtype=dtype, device=device)
            for _ in range(self.TP_SIZE)
        ]

        partials = []
        for shard, weight in zip(shards, weights):
            expected = _masked_reference(ids, weight, shard)
            actual = vocab_parallel_embedding_kunlun(
                ids,
                weight,
                shard.org_vocab_start_index,
                shard.org_vocab_end_index,
                shard.num_org_vocab_padding,
                shard.added_vocab_start_index,
                shard.added_vocab_end_index,
            )
            self.assertEqual(actual.dtype, dtype)
            self.assertEqual(actual.shape, expected.shape)
            self.assertTrue(torch.equal(actual, expected))
            partials.append(actual)

        # The TP all-reduce sums the per-rank contributions; the result must be
        # the full-vocabulary lookup.
        full_table = torch.empty(
            self.ORG_VOCAB + self.ADDED_VOCAB,
            self.HIDDEN,
            dtype=dtype,
            device=device,
        )
        org_width = shards[0].org_vocab_end_index - shards[0].org_vocab_start_index
        full_table[:org_width] = weights[0][:org_width]
        second_width = shards[1].org_vocab_end_index - shards[1].org_vocab_start_index
        full_table[org_width : self.ORG_VOCAB] = weights[1][:second_width]
        full_table[self.ORG_VOCAB :] = weights[0][
            org_width : org_width + self.ADDED_VOCAB
        ]
        summed = partials[0] + partials[1]
        # F.embedding rejects the negative / past-vocab sentinels, so gather the
        # valid rows and reproduce the zeroing explicitly.
        valid = (ids >= 0) & (ids < self.ORG_VOCAB + self.ADDED_VOCAB)
        safe_ids = torch.where(valid, ids, torch.zeros_like(ids))
        reference = torch.nn.functional.embedding(safe_ids.long(), full_table)
        reference = reference.masked_fill(~valid.unsqueeze(-1), 0)
        self.assertTrue(torch.equal(summed, reference))

    def test_fp16_int64(self):
        self._run(torch.float16, torch.int64)

    def test_bf16_int32(self):
        self._run(torch.bfloat16, torch.int32)


class FusedVocabEmbeddingGateTest(unittest.TestCase):
    """The REPLACE hook must only select the fused op where it is safe."""

    ENV = "SGLANG_KUNLUN_FUSED_VOCAB_EMBED"

    def _module(self):
        try:
            from sglang_kunlun.hooks.layers import (
                _FUSED_VOCAB_EMBED_ENV,
                _use_fused_vocab_embedding,
            )
        except Exception as exc:  # noqa: BLE001 - CPU-only host
            raise unittest.SkipTest(f"kunlun hooks unavailable: {exc}")
        self.assertEqual(_FUSED_VOCAB_EMBED_ENV, self.ENV)
        return _use_fused_vocab_embedding

    def _fake(self, *, tp_size=8, quantized=False, dtype=torch.float16, device="cpu"):
        from sglang.srt.layers.quantization.unquant import (
            UnquantizedEmbeddingMethod,
        )

        return types.SimpleNamespace(
            tp_size=tp_size,
            quant_method=object() if quantized else UnquantizedEmbeddingMethod(),
            weight=torch.zeros(8, 4, dtype=dtype, device=device),
        )

    def test_env_switch_disables(self):
        gate = self._module()
        with mock.patch.dict(os.environ, {self.ENV: "0"}):
            self.assertFalse(gate(self._fake(), torch.zeros(4, dtype=torch.int64)))

    def test_disabled_cases(self):
        gate = self._module()
        ids = torch.zeros(4, dtype=torch.int64)
        with mock.patch.dict(os.environ, {self.ENV: "1"}):
            self.assertFalse(gate(self._fake(tp_size=1), ids))
            self.assertFalse(gate(self._fake(quantized=True), ids))
            self.assertFalse(gate(self._fake(dtype=torch.int8), ids))
            self.assertFalse(gate(self._fake(), torch.zeros(4, dtype=torch.float32)))
            # Non-contiguous ids are rejected; any shape is fine otherwise.
            self.assertFalse(
                gate(self._fake(), torch.zeros(4, 2, dtype=torch.int64).t())
            )

    @unittest.skipUnless(torch.cuda.is_available(), "no XPU device")
    def test_enabled_when_op_present(self):
        gate = self._module()
        with mock.patch.dict(os.environ, {self.ENV: "1"}), mock.patch(
            "sglang_kunlun.hooks.layers._fused_vocab_embedding_op_available",
            return_value=True,
        ):
            self.assertTrue(
                gate(
                    self._fake(device="cuda"),
                    torch.zeros(4, dtype=torch.int64, device="cuda"),
                )
            )


if __name__ == "__main__":
    unittest.main()
