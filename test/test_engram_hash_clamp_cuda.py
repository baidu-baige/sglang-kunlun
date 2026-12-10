"""The eager engram hash must not pay a host sync to validate ids.

``_engram_hash_ids_op_args`` used to reduce ``(0 <= id < vocab)`` and call
``bool(...)`` on the result -- one device->host sync per eager hash.  That
verdict only selected between the vendor op and the torch fallback, and the
fallback hashes ``tok.clamp(0, numel - 1)``; clamping up front is therefore
numerically neutral while removing the sync.

These tests pin both old branches on device:

* True  branch (every id in range): clamped dispatch == raw vendor dispatch.
* False branch (some id out of range): clamped dispatch == ``_engram_hash_ids_torch``.

They also pin the multimodal escape (ids >= mm_pad_shift survive untouched) and
assert the ``is_nonzero`` sync no longer appears on the eager path.
"""

import unittest

import torch

from sglang_kunlun.kernels import dsv41_low_ratio

_VENDOR = (
    hasattr(torch.ops, "xspeedgate_ops")
    and hasattr(torch.ops.xspeedgate_ops, "engram_hash_ids")
)
_SKIP = "requires the XPU/CUDA device and the xspeedgate engram_hash_ids op"

PAD_ID = 2
NGRAM = 4
HEADS = 8
LAYERS = 2


def _fixture(device, *, vocab=2048, total=8, hist_rows=8):
    """Deterministic tensors in the ABI ``_engram_hash_ids_op_args`` expects."""
    gen = torch.Generator()
    gen.manual_seed(7)
    token_map = torch.arange(vocab, dtype=torch.int64, device=device)
    multipliers = (
        torch.arange(LAYERS * NGRAM, dtype=torch.int64, device=device) * 6 + 1
    ).view(LAYERS, NGRAM)
    primes = (
        torch.arange(
            LAYERS * (NGRAM - 1) * HEADS, dtype=torch.int64, device=device
        )
        + 4001
    ).view(LAYERS, NGRAM - 1, HEADS)
    offsets = torch.zeros(
        LAYERS, (NGRAM - 1) * HEADS, dtype=torch.int64, device=device
    )
    return {
        "token_map": token_map,
        "multipliers": multipliers,
        "primes": primes,
        "offsets": offsets,
        "history": torch.randint(
            0, vocab, (hist_rows, NGRAM - 1), dtype=torch.int32, generator=gen
        ).to(device),
        "input_ids": torch.randint(
            0, vocab, (total,), dtype=torch.int64, generator=gen
        ).to(device),
        "positions": torch.randint(
            0, 32, (total,), dtype=torch.int64, generator=gen
        ).to(device),
        "req_slots": torch.arange(total, dtype=torch.int64, device=device),
    }


def _op_args(fx, *, image_token_id=None, mm_pad_shift=0):
    return dsv41_low_ratio._engram_hash_ids_op_args(
        fx["input_ids"],
        fx["positions"],
        mode=0,
        history=fx["history"],
        token_map=fx["token_map"],
        multipliers=fx["multipliers"],
        primes=fx["primes"],
        offsets=fx["offsets"],
        num_real=fx["input_ids"].numel(),
        req_slots=fx["req_slots"],
        block=1,
        row=None,
        starts=None,
        image_token_id=image_token_id,
        mm_pad_shift=mm_pad_shift,
    )


def _old_true_branch(fx):
    """The old accepted-inputs normalization: identical, without any clamp."""
    total = fx["input_ids"].numel()
    dtype = torch.promote_types(fx["input_ids"].dtype, fx["history"].dtype)
    slots = fx["req_slots"][:total].to(torch.int64).contiguous()
    return (
        fx["input_ids"].to(dtype).contiguous(),
        fx["positions"].clamp(-1, NGRAM - 1).to(torch.int32).contiguous(),
        fx["history"].index_select(0, slots).to(dtype).contiguous(),
        None,
        None,
        None,
    )


def _vendor(args, fx, *, image_token_id=None, mm_pad_shift=0):
    ids, pos, hist, slots, row_i, starts_i = args
    out = torch.ops.xspeedgate_ops.engram_hash_ids(
        ids,
        pos,
        0,
        hist,
        fx["token_map"],
        fx["multipliers"],
        fx["primes"],
        fx["offsets"],
        PAD_ID,
        fx["input_ids"].numel(),
        slots,
        1,
        row_i,
        starts_i,
        image_token_id,
        mm_pad_shift,
    )
    return out[0] if isinstance(out, tuple) else out


def _torch_reference(fx, *, image_token_id=None, mm_pad_shift=0):
    out, _tokens = dsv41_low_ratio._engram_hash_ids_torch(
        fx["input_ids"],
        fx["positions"],
        mode=0,
        history=fx["history"],
        token_map=fx["token_map"],
        multipliers=fx["multipliers"],
        primes=fx["primes"],
        offsets=fx["offsets"],
        pad_id=PAD_ID,
        num_real=fx["input_ids"].numel(),
        req_slots=fx["req_slots"],
        block=1,
        row=None,
        starts=None,
        image_token_id=image_token_id,
        mm_pad_shift=mm_pad_shift,
    )
    return out


@unittest.skipUnless(
    torch.cuda.is_available() and _VENDOR, _SKIP
)
class EngramHashClampTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda", torch.cuda.current_device())

    def _fixture(self, **kwargs):
        return _fixture(self.device, **kwargs)

    def test_true_branch_bitwise_identical_to_raw_vendor(self):
        """Old ``bool`` verdict True -> vendor; clamped path must be bitwise equal."""
        fx = self._fixture()
        new_out = _vendor(_op_args(fx), fx)
        old_out = _vendor(_old_true_branch(fx), fx)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(new_out, old_out))

    def test_false_branch_matches_torch_fallback(self):
        """Old ``bool`` verdict False -> torch fallback; clamped path must match it."""
        fx = self._fixture()
        vocab = fx["token_map"].numel()
        fx["input_ids"] = fx["input_ids"].clone()
        fx["input_ids"][0] = -3
        fx["input_ids"][3] = vocab + 7
        fx["history"] = fx["history"].clone()
        fx["history"][1, 0] = -1
        fx["history"][2, -1] = vocab + 11

        args = _op_args(fx)
        # The new implementation never declines; it clamps and stays on vendor.
        self.assertIsNotNone(args)
        new_out = _vendor(args, fx)
        expected = _torch_reference(fx)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(new_out, expected))

    def test_mm_pad_ids_survive_clamp(self):
        """Old False branch excluded ``id >= mm_pad_shift``; they must pass through."""
        fx = self._fixture()
        vocab = fx["token_map"].numel()
        image_token_id = vocab - 2
        shift = 1_000_000
        fx["input_ids"] = fx["input_ids"].clone()
        fx["input_ids"][2] = shift + 5
        fx["history"] = fx["history"].clone()
        fx["history"][0, -1] = shift + 9

        args = _op_args(fx, image_token_id=image_token_id, mm_pad_shift=shift)
        self.assertIsNotNone(args)
        self.assertTrue(bool((args[0] >= shift).any()), "mm pad ids were clamped away")
        self.assertTrue(bool((args[2] >= shift).any()), "history mm ids were clamped away")
        new_out = _vendor(
            args, fx, image_token_id=image_token_id, mm_pad_shift=shift
        )
        old_out = _vendor(
            _old_true_branch(fx), fx, image_token_id=image_token_id, mm_pad_shift=shift
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(new_out, old_out))

    def test_mm_midrange_garbage_matches_torch_fallback(self):
        """``vocab <= id < mm_pad_shift`` was invalid even with mm on -> fallback."""
        fx = self._fixture()
        vocab = fx["token_map"].numel()
        image_token_id = vocab - 2
        shift = 1_000_000
        fx["input_ids"] = fx["input_ids"].clone()
        fx["input_ids"][1] = vocab + 5

        args = _op_args(fx, image_token_id=image_token_id, mm_pad_shift=shift)
        self.assertIsNotNone(args)
        new_out = _vendor(
            args, fx, image_token_id=image_token_id, mm_pad_shift=shift
        )
        expected = _torch_reference(
            fx, image_token_id=image_token_id, mm_pad_shift=shift
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(new_out, expected))

    def test_no_host_sync_on_eager_path(self):
        """The removed ``bool(...)`` must not survive as any scalar readback."""
        fx = self._fixture()
        from torch.profiler import ProfilerActivity, profile

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
        ) as prof:
            _op_args(fx)
            torch.cuda.synchronize()
        keys = [event.key for event in prof.key_averages()]
        for banned in ("aten::is_nonzero", "aten::item", "aten::_local_scalar_dense"):
            self.assertFalse(
                any(banned in key for key in keys), f"{banned} still runs: {keys}"
            )

    def test_out_of_range_slots_are_clamped_not_crash(self):
        """A slot past the history rows was UB before; the clamp must make it safe."""
        fx = self._fixture(hist_rows=8)
        fx["req_slots"] = fx["req_slots"].clone()
        fx["req_slots"][2] = 999  # beyond history.shape[0]
        args = _op_args(fx)
        self.assertIsNotNone(args)

        fx_ref = dict(fx)
        fx_ref["req_slots"] = fx["req_slots"].clamp(0, fx["history"].shape[0] - 1)
        ref_args = _op_args(fx_ref)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(_vendor(args, fx), _vendor(ref_args, fx_ref)))

    def test_metadata_fallbacks_still_return_none(self):
        """Layout contract checks are untouched: bad metadata still declines."""
        fx = self._fixture()
        fx["history"] = fx["history"].transpose(0, 1)  # non-contiguous columns
        self.assertIsNone(_op_args(fx))

        fx = self._fixture()
        fx["input_ids"] = fx["input_ids"].to(torch.int16)  # unsupported dtype
        self.assertIsNone(_op_args(fx))

    def test_wrapper_routes_invalid_inputs_through_vendor_clamp(self):
        """End to end: ``engram_hash_ids_kunlun`` keeps the torch-fallback numbers."""
        fx = self._fixture()
        fx["input_ids"] = fx["input_ids"].clone()
        fx["input_ids"][-1] = -9
        hash_ids, _tokens = dsv41_low_ratio.engram_hash_ids_kunlun(
            fx["input_ids"],
            fx["positions"],
            mode=0,
            history=fx["history"],
            token_map=fx["token_map"],
            multipliers=fx["multipliers"],
            primes=fx["primes"],
            offsets=fx["offsets"],
            pad_id=PAD_ID,
            num_real=fx["input_ids"].numel(),
            req_slots=fx["req_slots"],
            block=1,
            row=None,
            starts=None,
        )
        expected = _torch_reference(fx)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(hash_ids, expected))


if __name__ == "__main__":
    unittest.main()