# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kimi-K3 MoE radix router (moe_route_radix) — Kunlun XPU correctness tests.

Replaces ``sglang.kernels.ops.moe.moe_route_radix.route_radix`` with
``xspeedgate_ops.moe_route_radix`` (registered in
``sglang_kunlun/kernels/kernel_ops.py``).

Semantics (sigmoid scoring, matches upstream Triton ``_router_triton_kernel``
and ``moe_route_radix.py``):

    act    = sigmoid(scores)                 # weight source, bias-free
    biased = act + bias                      # ranking key (NaN -> -1e30 floor)
    ids    = argTopK(biased, k=16)           # ties: lowest expert id wins
    w      = act[ids]
    if renormalize: w /= (sum > 0 ? sum : 1)
    if apply_scale: w *= routed_scaling_factor
    sorted=False -> ids in expert-id ascending order (production default)

Device is "cuda" (torch_xmlir maps XPU onto torch.cuda). Skip via
torch.cuda.is_available() (NOT torch.xpu — it is always False on XPU).

The oracle uses ``torch.argsort(descending=True, stable=True)`` (== lowest-id
tie-break) plus the same NaN-floor as upstream, matching the XSpeedGate
official reference ``reference_op``. Tolerance follows the official suite:
winner set compared with a ranking-key tie tolerance (the SIMD sigmoid's
``1/(1+2^(-x*log2e))`` differs from ``torch.sigmoid`` in the last bit), weights
at rtol=1e-2 / atol=1e-3.

Two upstream-kernel bugs are pinned as ``expectedFailure`` below (they are
XSpeedGate bugs, NOT wrapper bugs — the wrapper is a pass-through):
  - "all-16-lanes-tie" quantisation collapse: when high-scoring experts cover
    all 16 SIMD lanes (row_max == qL1), the ranking-key quantiser explodes and
    the top-16 degenerates (all_equal / few_values).
  - NaN scores are NOT floored to -1e30 by the kernel; NaN experts get selected
    (upstream Triton floors them).

Run on a healthy P800 card:

    CUDA_VISIBLE_DEVICES=0 python3 -m pytest test/test_moe_route_radix.py -q
"""

import unittest

import torch
import torch_xmlir  # noqa: F401  (must precede torch cuda init; pod-only dep)

NUM_EXPERTS = 896
TOPK = 16
KEY_TIE_TOL = 1e-6  # ranking-key tolerance for the last-bit sigmoid divergence


def _route_radix_ref(
    scores, bias, topk, renormalize, routed_scaling_factor, apply_scale, sorted_out
):
    """fp32 torch oracle, mirrors XSpeedGate official ``reference_op``."""
    inp = scores.cpu().float()
    b = bias.cpu().float()
    act = torch.sigmoid(inp)
    biased = act + b.unsqueeze(0)
    biased = torch.where(torch.isnan(biased), torch.full_like(biased, -1e30), biased)
    # stable descending sort: ties keep input order (lowest expert id first)
    order = torch.argsort(biased, dim=-1, descending=True, stable=True)
    ids = order[:, :topk]
    w = act.gather(1, ids)
    s = w.sum(-1, keepdim=True)
    if renormalize:
        w = w / torch.where(s > 0, s, torch.ones_like(s))
    if apply_scale:
        w = w * routed_scaling_factor
    if not sorted_out:
        ids, perm = ids.sort(dim=-1)
        w = w.gather(1, perm)
    return w.float(), ids.int()


def _biased_ref(scores, bias):
    act = torch.sigmoid(scores.cpu().float())
    biased = act + bias.cpu().float().unsqueeze(0)
    return torch.where(torch.isnan(biased), torch.full_like(biased, -1e30), biased)


def _assert_topk(kernel_w, kernel_i, ref_w, ref_i, biased, sorted_out, tag):
    """Compare winner set (with KEY_TIE_TOL) + weights (on common ids)."""
    ki = kernel_i.cpu().int()
    ri = ref_i.cpu().int()
    kw = kernel_w.cpu().float()
    rw = ref_w.cpu().float()

    # output ordering contract
    if ki.numel() > 0:
        if sorted_out:
            bk = biased.gather(1, ki.long())
            gaps = bk[:, :-1] - bk[:, 1:]
            assert torch.all(gaps >= -1e-6), f"{tag}: sorted=True order violated"
        else:
            assert torch.all(ki[:, 1:] > ki[:, :-1]), f"{tag}: sorted=False not ascending"

    ki_sorted, ki_order = ki.sort(dim=-1)
    ri_sorted, ri_order = ri.sort(dim=-1)
    kw_by_id = kw.gather(1, ki_order)
    rw_by_id = rw.gather(1, ri_order)

    row_ok = (ki_sorted == ri_sorted).all(dim=-1)
    if not bool(row_ok.all()):
        for r in (~row_ok).nonzero().flatten().tolist():
            k_only = sorted(set(ki_sorted[r].tolist()) - set(ri_sorted[r].tolist()))
            r_only = sorted(set(ri_sorted[r].tolist()) - set(ki_sorted[r].tolist()))
            assert len(k_only) == len(r_only), f"{tag}: duplicate ids row {r}"
            kv = [biased[r, e].item() for e in k_only]
            rv = [biased[r, e].item() for e in r_only]
            for a, b in zip(sorted(kv, reverse=True), sorted(rv, reverse=True)):
                assert abs(a - b) <= KEY_TIE_TOL, (
                    f"{tag}: id mismatch beyond tie tolerance row {r}: "
                    f"{k_only}/{r_only} keys {a!r} vs {b!r}"
                )

    if bool(row_ok.all()):
        torch.testing.assert_close(kw_by_id, rw_by_id, rtol=1e-2, atol=1e-3, msg=tag)
    else:
        common = ki_sorted.unsqueeze(-1) == ri_sorted.unsqueeze(-2)
        kmask = common.any(dim=-1)
        rmask = common.any(dim=-2)
        torch.testing.assert_close(
            kw_by_id[kmask], rw_by_id[rmask], rtol=1e-2, atol=1e-3, msg=tag
        )


def _run_case(num_tokens, dtype, renormalize, rsf, apply_scale, sorted_out, seed):
    torch.manual_seed(seed)
    scores = torch.randn(num_tokens, NUM_EXPERTS, dtype=dtype, device="cuda")
    bias = torch.randn(NUM_EXPERTS, dtype=torch.float32, device="cuda") * 0.1

    from sglang_kunlun.kernels import kernel_ops

    w, i = kernel_ops.route_radix(
        scores, bias, TOPK, renormalize, rsf, apply_scale, sorted=sorted_out
    )
    ref_w, ref_i = _route_radix_ref(
        scores, bias, TOPK, renormalize, rsf, apply_scale, sorted_out
    )
    biased = _biased_ref(scores, bias)
    _assert_topk(w, i, ref_w, ref_i, biased, sorted_out, "route_radix")


class TestMoeRouteRadix(unittest.TestCase):
    def test_bf16_decode(self):
        _run_case(64, torch.bfloat16, True, 1.0, False, False, 0)

    def test_fp32_decode(self):
        _run_case(64, torch.float32, True, 1.0, False, False, 1)

    def test_fp32_sorted(self):
        _run_case(64, torch.float32, True, 1.0, False, True, 2)

    def test_bf16_scale_only(self):
        _run_case(16, torch.bfloat16, False, 2.872, True, False, 3)

    def test_fp32_no_renorm_no_scale(self):
        _run_case(256, torch.float32, False, 1.0, False, False, 4)

    def test_single_token(self):
        _run_case(1, torch.bfloat16, True, 2.872, True, False, 5)

    def test_large_prefill(self):
        _run_case(2048, torch.bfloat16, True, 1.0, False, False, 6)

    def test_all_equal_min_id(self):
        """896-way exact tie: lowest-id tie-break picks experts 0..15.

        (The quantised-key degeneracy described below is harmless here: with
        every key equal, "lowest id wins" IS the correct answer.)
        """
        scores = torch.full((2, NUM_EXPERTS), 0.5, dtype=torch.bfloat16, device="cuda")
        bias = torch.zeros(NUM_EXPERTS, dtype=torch.float32, device="cuda")
        from sglang_kunlun.kernels import kernel_ops

        w, i = kernel_ops.route_radix(scores, bias, TOPK, True, 2.5, True, False)
        expected = torch.arange(TOPK, dtype=torch.int32, device="cuda")
        self.assertTrue(torch.equal(i, expected.expand(2, -1)))


class TestMoeRouteRadixAutoDispatch(unittest.TestCase):
    """End-to-end: moe_fused_gate's radix path must reach the XPU kernel."""

    def test_dispatch_reaches_xpu_unsorted(self):
        from sglang_kunlun.kernels import kernel_ops

        kernel_ops.install()
        from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

        torch.manual_seed(0)
        scores = torch.randn(4, NUM_EXPERTS, dtype=torch.bfloat16, device="cuda")
        bias = torch.randn(NUM_EXPERTS, dtype=torch.float32, device="cuda") * 0.1
        common = dict(
            topk=TOPK,
            scoring_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=2.5,
            apply_routed_scaling_factor_on_output=True,
        )
        ref_w, ref_i = moe_fused_gate(scores.float(), bias, **common)
        w, i = moe_fused_gate(scores, bias, **common)
        self.assertTrue(torch.equal(i, i.sort(dim=-1).values))
        ref_order = ref_i.argsort(dim=-1)
        biased = _biased_ref(scores, bias)
        _assert_topk(w, i, ref_w, ref_i, biased, False, "auto_dispatch")


# ---------------------------------------------------------------------------
# XSpeedGate kernel bugs (NOT wrapper bugs). Pinned so a future wheel fix flips
# them to pass and the guard stays documented.
# ---------------------------------------------------------------------------

class TestMoeRouteRadixKernelBugs(unittest.TestCase):
    @unittest.expectedFailure
    def test_few_values_tie_collapse(self):
        """Kernel bug: bf16-discretised high experts covering all lanes drop out."""
        torch.manual_seed(8)
        scores = (
            torch.randint(0, 8, (8, NUM_EXPERTS), device="cuda").to(torch.bfloat16)
            * 0.125
        )
        bias = torch.zeros(NUM_EXPERTS, dtype=torch.float32, device="cuda")
        from sglang_kunlun.kernels import kernel_ops

        w, i = kernel_ops.route_radix(scores, bias, TOPK, False, 1.0, False, False)
        ref_w, ref_i = _route_radix_ref(
            scores, bias, TOPK, False, 1.0, False, False
        )
        self.assertTrue(torch.equal(i.cpu().int(), ref_i.cpu().int()))

    @unittest.expectedFailure
    def test_nan_not_floored(self):
        """Kernel bug: NaN scores are selected instead of floored to -1e30."""
        torch.manual_seed(1)
        scores = torch.randn(8, NUM_EXPERTS, dtype=torch.bfloat16, device="cuda")
        scores[:, ::3] = float("nan")
        bias = torch.zeros(NUM_EXPERTS, dtype=torch.float32, device="cuda")
        from sglang_kunlun.kernels import kernel_ops

        w, i = kernel_ops.route_radix(scores, bias, TOPK, True, 1.0, False, False)
        # NaN experts (id % 3 == 0) must never be selected
        self.assertFalse(any(e % 3 == 0 for e in i.cpu().tolist()[0]))


if __name__ == "__main__":
    unittest.main(verbosity=1)
