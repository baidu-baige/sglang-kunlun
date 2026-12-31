# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kimi-K3 chunk-intra prefill + attn-residual aggregation — Kunlun XPU tests.

Covers the wrappers registered in ``sglang_kunlun/kernels/kernel_ops.py``
(batch 3):

  1. chunk_kda_fwd_intra     -> xspeedgate_ops.kda_chunk_intra_A_fwd
                                 + xspeedgate_ops.solve_tril_ns
                                 + kunlun_ops.recompute_w_u_fwd (recompute leg)
  2. _aggregate              -> xspeedgate_ops.attn_res (delta=None path)
  3. _aggregate_fused_add    -> xspeedgate_ops.attn_res (delta path)

Oracles are fp32 pure-torch, lifted from the upstream Triton math
(chunk_intra.py token_parallel + inter_solve_fused; attn_residual.py
aggregate_stream_torch). Device is "cuda" (torch_xmlir maps XPU onto
torch.cuda).

Run on a healthy P800 card:

    CUDA_VISIBLE_DEVICES=0 python3 test/test_k3_chunk_attnres_ops.py
"""

import math
import unittest

import torch
import torch_xmlir  # noqa: F401  (must precede torch cuda init; pod-only dep)

RCP_LN2 = 1.4426950216293335
CHUNK = 64


# ---------------------------------------------------------------------------
# Oracles (fp32, CPU)
# ---------------------------------------------------------------------------

def _chunk_bounds(seq_lens, chunk=CHUNK):
    """Yield (pos, c0, c1) per (sequence, chunk)."""
    pos = 0
    for L in seq_lens:
        for c0 in range(0, L, chunk):
            yield pos, c0, min(c0 + chunk, L)
        pos += L


def chunk_intra_ref(q, k, g, beta, scale, seq_lens, chunk=CHUNK):
    """Aqk (causal incl. diagonal) and Akk = (I + strict_lower(Akk_raw))^{-1}.

    q/k [1,T,H,K] (pre-l2norm values are already normalized by caller);
    g [1,T,H,K] log2-domain chunk-local cumsum; beta [1,T,H] fp32 in (0,1).
    Row-packed layout: row i holds columns [0..chunk) of the owning chunk.
    """
    q, k, g, beta = (t.cpu().float() for t in (q, k, g, beta))
    _, T, H, K = q.shape
    Aqk = torch.zeros(1, T, H, chunk)
    Akk = torch.zeros(1, T, H, chunk)
    for pos, c0, c1 in _chunk_bounds(seq_lens, chunk):
        l = c1 - c0
        for h in range(H):
            qq = q[0, pos + c0 : pos + c1, h]  # (l, K)
            kk = k[0, pos + c0 : pos + c1, h]
            gg = g[0, pos + c0 : pos + c1, h]
            bb = beta[0, pos + c0 : pos + c1, h]
            # gated products, exact identity for any reference row g_ref
            qg = qq * torch.exp2(gg)
            kg_pos = kk * torch.exp2(gg)
            kg_neg = kk * torch.exp2(-gg)
            a_qk = (qg @ kg_neg.T) * scale  # (l, l)
            a_kk = (kg_pos @ kg_neg.T) * bb[:, None]
            m_qk = torch.tril(torch.ones(l, l), diagonal=0)
            m_kk = torch.tril(torch.ones(l, l), diagonal=-1)
            Aqk[0, pos + c0 : pos + c1, h, :l] = a_qk * m_qk
            Akk[0, pos + c0 : pos + c1, h, :l] = a_kk * m_kk
    # forward substitution: X = (I + A_strict)^{-1}, exact inverse incl. I
    Akk_inv = torch.zeros_like(Akk)
    for pos, c0, c1 in _chunk_bounds(seq_lens, chunk):
        l = c1 - c0
        for h in range(H):
            a = Akk[0, pos + c0 : pos + c1, h, :l]  # (l, l) strict lower
            eye = torch.eye(l)
            Akk_inv[0, pos + c0 : pos + c1, h, :l] = torch.linalg.solve_triangular(
                eye + a, eye, upper=False
            )
    return Aqk, Akk_inv


def recompute_w_u_ref(k, v, beta, A, gk, seq_lens, chunk=CHUNK):
    """w = A@(k*beta*exp2(gk)); u = A@(v*beta); kg = k*exp2(gk_last-gk)."""
    k, v, beta, A, gk = (t.cpu() for t in (k, v, beta, A, gk))
    _, T, H, K = k.shape
    V = v.shape[-1]
    w = torch.zeros_like(k.float())
    u = torch.zeros_like(v.float())
    kg = torch.zeros_like(k.float())
    for pos, c0, c1 in _chunk_bounds(seq_lens, chunk):
        l = c1 - c0
        for h in range(H):
            a = A[0, pos + c0 : pos + c1, h, :l].float()  # (l, l) inverse
            kk = k[0, pos + c0 : pos + c1, h].float()
            vv = v[0, pos + c0 : pos + c1, h].float()
            bb = beta[0, pos + c0 : pos + c1, h].float()
            gg = gk[0, pos + c0 : pos + c1, h].float()
            bb_col = bb.unsqueeze(-1)  # (l,1) 广播到 (l,K)/(l,V)
            w[0, pos + c0 : pos + c1, h] = a @ (kk * bb_col * torch.exp2(gg))
            u[0, pos + c0 : pos + c1, h] = a @ (vv * bb_col)
            kg[0, pos + c0 : pos + c1, h] = kk * torch.exp2(gg[-1] - gg)
    return w, u, kg


def _l2norm_rows(x, eps=1e-6):
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def _make_gate_cumsum(forget_gate_raw, seq_lens, A_log, dt_bias, lower_bound=None):
    """chunk-local cumsum of activated gate * RCP_LN2, log2 domain (fp32)."""
    a = A_log.view(1, 1, -1, 1).float().exp().cpu()
    x = forget_gate_raw.cpu().float() + dt_bias.view(1, 1, 1, -1).cpu().float()
    if lower_bound is not None:
        gate = lower_bound * torch.sigmoid(a * x)
    else:
        gate = -a * torch.nn.functional.softplus(x)
    out = torch.zeros_like(gate)
    pos = 0
    for L in seq_lens:
        n = (L + CHUNK - 1) // CHUNK
        seg = torch.zeros(1, n * CHUNK, *gate.shape[2:])
        seg[:, :L] = gate[:, pos : pos + L]
        seg = seg.view(1, n, CHUNK, *gate.shape[2:]).cumsum(2).view(1, n * CHUNK, *gate.shape[2:])
        out[:, pos : pos + L] = seg[:, :L]
        pos += L
    return out * RCP_LN2


def attn_res_ref(prefix, delta, bank, norm_w, qk_w, out_norm_w, nvb,
                 eps, out_norm_eps, write_idx=-1):
    """Eager reference of the XPU attn_res op (and of upstream _aggregate).

    Mirrors xspeedgate_ops attn_res: optional in-place delta add (rounded to
    input dtype), optional bank row snapshot, per-source RMSNorm score *
    fused (norm_w*qk_w) vector, softmax over [prefix, bank[:, :nvb]],
    weighted sum, optional output RMSNorm.
    """
    pf = prefix.cpu()
    dk = delta.cpu() if delta is not None else None
    bank = bank.cpu()
    if dk is not None:
        updated = (pf.float() + dk.float()).to(pf.dtype).float()
        pf.copy_(updated.to(pf.dtype))
    else:
        updated = pf.float()
    if write_idx >= 0:
        bank[:, write_idx] = updated.to(bank.dtype)
    if nvb == 0:
        mixed = updated
    else:
        sources = torch.cat((updated.unsqueeze(1), bank[:, :nvb].float()), dim=1)
        rstd = torch.rsqrt(sources.square().mean(-1) + eps)
        logits = (sources * (norm_w.cpu().float() * qk_w.cpu().float())).sum(-1) * rstd
        mixed = (torch.softmax(logits, dim=1).unsqueeze(-1) * sources).sum(1)
    if out_norm_w is not None:
        rstd = torch.rsqrt(mixed.square().mean(-1, keepdim=True) + out_norm_eps)
        mixed = mixed * rstd * out_norm_w.cpu().float()
    return mixed.to(prefix.dtype)


class _FakeProj:
    """ReplicatedLinear stand-in: weight [H,1] like the real module."""

    def __init__(self, weight):
        self.weight = weight


class _FakeNorm:
    def __init__(self, weight, eps):
        self.weight = weight
        self.variance_epsilon = eps


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestChunkKdaFwdIntra(unittest.TestCase):
    def _run(self, T, H, K, V, seq_lens, dtype=torch.bfloat16, fuse_recompute=False):
        device = "cuda"
        torch.manual_seed(100 + T)
        q = _l2norm_rows(0.5 * torch.randn(1, T, H, K)).to(dtype).to(device)
        k = _l2norm_rows(0.5 * torch.randn(1, T, H, K)).to(dtype).to(device)
        v = (0.5 * torch.randn(1, T, H, V)).to(dtype).to(device)
        beta = torch.sigmoid(torch.randn(1, T, H, device=device)).float()
        # g: activated-gate chunk-local cumsum in log2 domain (negative)
        raw_g = -torch.rand(1, T, H, K) * 3
        # A_log 是 per-head log-scale（decay rate），真实 K3 为负值且足够负
        # （exp(A_log)<1）。若接近 0，exp(A_log)≈1，gate 经 chunk cumsum 后
        # 幅度可达 -19，而 kda_chunk_intra_A_fwd 内核内部用 fp16 计算
        # exp2(-g)（fp16 max≈65504），exp2(19) 溢出产生 NaN。这里限制在
        # [-4,-2]（exp∈[0.018,0.135]），gate 幅度落在 fp16 安全范围。
        A_log = -2.0 - torch.rand(1, 1, H, 1) * 2
        dt_bias = torch.randn(1, 1, 1, K) * 0.05
        g = _make_gate_cumsum(raw_g, seq_lens, A_log, dt_bias).to(device)
        cu = torch.tensor([0] + list(torch.tensor(seq_lens).cumsum(0)),
                          dtype=torch.int32, device=device)
        scale = K ** -0.5

        from sglang_kunlun.kernels import kernel_ops

        w, u, _, kg, Aqk, Akk = kernel_ops.chunk_kda_fwd_intra(
            q, k, v, gk=g, beta=beta, scale=scale, cu_seqlens=cu,
            chunk_size=CHUNK, fuse_recompute=fuse_recompute,
        )
        torch.cuda.synchronize()

        Aqk_ref, Akk_ref = chunk_intra_ref(q, k, g, beta, scale, seq_lens)
        w_ref, u_ref, kg_ref = recompute_w_u_ref(k, v, beta, Akk_ref, g, seq_lens)

        # Aqk/Akk: fp16 kernel outputs cast to input dtype; tolerance for
        # fp16 accumulation + gate exp dynamic range.
        tol_a = 3e-2
        self.assertTrue(Aqk.shape == Aqk_ref.shape)
        torch.testing.assert_close(
            Aqk.float().cpu(), Aqk_ref.to(Aqk.dtype).float(), atol=tol_a, rtol=tol_a)
        # fuse_recompute=True 时 wrapper 按上游契约返回 Akk=None（fold 进
        # solve 内核，不再单独返回逆矩阵），此时跳过 Akk 的数值断言。
        if not fuse_recompute:
            torch.testing.assert_close(
                Akk.float().cpu(), Akk_ref.to(Akk.dtype).float(), atol=tol_a, rtol=tol_a)
        # tail-block padding 列（超出有效长度 l 的 [l:CHUNK] 列）严格为 0；
        # 有效 token 行的 [0:l] 列是真实计算结果，不能断言为 0。
        for pos, c0, c1 in _chunk_bounds(seq_lens):
            l = c1 - c0
            if l < CHUNK:
                self.assertEqual(
                    float(Aqk[0, pos + c0 : pos + c1, :, l:].abs().max()), 0.0
                )
                if not fuse_recompute:
                    self.assertEqual(
                        float(Akk[0, pos + c0 : pos + c1, :, l:].abs().max()), 0.0
                    )
        # w/u/kg present on both branches (recompute leg)
        tol_w = 5e-2
        torch.testing.assert_close(
            w.float().cpu(), w_ref.to(w.dtype).float(), atol=tol_w, rtol=tol_w)
        torch.testing.assert_close(
            u.float().cpu(), u_ref.to(u.dtype).float(), atol=tol_w, rtol=tol_w)
        torch.testing.assert_close(
            kg.float().cpu(), kg_ref.to(kg.dtype).float(), atol=tol_w, rtol=tol_w)

    def test_single_chunk_bf16(self):
        self._run(48, 4, 128, 128, [48])

    def test_multi_chunk_multi_seq_bf16(self):
        self._run(150, 4, 128, 128, [64, 86])  # 2 seqs, 3 chunks, tail=22

    def test_fp16_io(self):
        self._run(100, 2, 128, 128, [100], dtype=torch.float16)

    def test_fuse_recompute_branch(self):
        self._run(130, 4, 128, 128, [130], fuse_recompute=True)

    def test_requires_cu_seqlens(self):
        from sglang_kunlun.kernels import kernel_ops

        q = torch.zeros(1, 8, 4, 128, dtype=torch.bfloat16, device="cuda")
        with self.assertRaises(NotImplementedError):
            kernel_ops.chunk_kda_fwd_intra(
                q, q, q, gk=q.float(), beta=q[..., 0].float(), scale=0.1,
                cu_seqlens=None)


class TestAttnResAggregate(unittest.TestCase):
    def _make(self, T, H, nvb, capacity, dtype=torch.bfloat16, seed=7):
        device = "cuda"
        torch.manual_seed(seed)
        prefix = (0.5 * torch.randn(T, H)).to(dtype).to(device)
        bank = (0.5 * torch.randn(T, capacity, H)).to(dtype).to(device)
        norm_w = (1 + 0.1 * torch.randn(H)).to(dtype).to(device)
        proj_w = (0.02 * torch.randn(H, 1)).to(dtype).to(device)
        out_w = (1 + 0.1 * torch.randn(H)).to(dtype).to(device)
        return (prefix, bank, _FakeNorm(norm_w, 1e-6),
                _FakeProj(proj_w), _FakeNorm(out_w, 1e-6))

    def test_aggregate_basic(self):
        from sglang_kunlun.kernels import kernel_ops

        T, H, nvb = 33, 512, 4
        prefix, bank, sn, sp, on = self._make(T, H, nvb, nvb)
        prefix_before = prefix.clone()
        out = kernel_ops._aggregate(prefix, bank, nvb, sp, sn, on)
        torch.cuda.synchronize()
        ref = attn_res_ref(prefix_before, None, bank, sn.weight,
                           sp.weight.squeeze(), on.weight, nvb, 1e-6, 1e-6)
        tol = 3e-2
        torch.testing.assert_close(out.float().cpu(), ref.float(), atol=tol, rtol=tol)
        # upstream _aggregate never mutates prefix
        self.assertTrue(torch.equal(prefix, prefix_before))

    def test_aggregate_write_bank_row(self):
        from sglang_kunlun.kernels import kernel_ops

        T, H, nvb = 17, 1024, 3
        prefix, bank, sn, sp, on = self._make(T, H, nvb, nvb + 1)
        bank_before = bank.clone()
        out = kernel_ops._aggregate(prefix, bank, nvb, sp, sn, on,
                                    write_bank_row=True)
        torch.cuda.synchronize()
        ref = attn_res_ref(prefix.clone(), None, bank_before, sn.weight,
                           sp.weight.squeeze(), on.weight, nvb, 1e-6, 1e-6,
                           write_idx=nvb)
        tol = 3e-2
        torch.testing.assert_close(out.float().cpu(), ref.float(), atol=tol, rtol=tol)
        # rows < nvb untouched
        self.assertTrue(torch.equal(bank[:, :nvb].cpu(), bank_before[:, :nvb].cpu()))
        # the written row equals the (dtype-rounded) prefix sum
        torch.testing.assert_close(
            bank[:, nvb].float().cpu(), prefix.float().cpu(), atol=tol, rtol=tol
        )

    def test_aggregate_fused_add(self):
        from sglang_kunlun.kernels import kernel_ops

        T, H, nvb = 25, 7168, 2  # K3 hidden size
        prefix, bank, sn, sp, on = self._make(T, H, nvb, nvb)
        delta = (0.2 * torch.randn(T, H)).to(prefix.dtype).to("cuda")
        expected_prefix = prefix + delta
        normed, mat = kernel_ops._aggregate_fused_add(
            prefix, delta, bank, nvb, sp, sn, on)
        torch.cuda.synchronize()
        # prefix_a is updated in place == prefix_a + prefix_b (dtype-rounded)
        torch.testing.assert_close(
            prefix.float().cpu(), expected_prefix.float().cpu(), atol=1e-2, rtol=1e-2)
        self.assertIs(mat, prefix)
        ref = attn_res_ref(expected_prefix.clone(), None, bank, sn.weight,
                           sp.weight.squeeze(), on.weight, nvb, 1e-6, 1e-6)
        tol = 3e-2
        torch.testing.assert_close(normed.float().cpu(), ref.float(), atol=tol, rtol=tol)

    def test_aggregate_fp32(self):
        from sglang_kunlun.kernels import kernel_ops

        T, H, nvb = 9, 256, 5
        prefix, bank, sn, sp, on = self._make(T, H, nvb, nvb, dtype=torch.float32)
        out = kernel_ops._aggregate(prefix, bank, nvb, sp, sn, on)
        torch.cuda.synchronize()
        ref = attn_res_ref(prefix.clone(), None, bank, sn.weight,
                           sp.weight.squeeze(), on.weight, nvb, 1e-6, 1e-6)
        torch.testing.assert_close(out.cpu(), ref, atol=1e-4, rtol=1e-4)

    def test_patch_targets_resolve(self):
        """install() must patch both modules (upstream binding swap)."""
        try:
            from sglang.kernels.ops.attention.fla import chunk_intra
            from sglang.srt.layers import attn_residual
        except Exception:
            self.skipTest("sglang not importable on this PYTHONPATH")
        from sglang_kunlun.kernels import kernel_ops

        kernel_ops.install()
        # __module__ string check (is-identity fails when this test file and
        # the plugin live on separately-imported module objects)
        self.assertEqual(
            chunk_intra.chunk_kda_fwd_intra.__module__,
            "sglang_kunlun.kernels.kernel_ops",
        )
        self.assertEqual(
            attn_residual._aggregate.__module__,
            "sglang_kunlun.kernels.kernel_ops")
        self.assertEqual(
            attn_residual._aggregate_fused_add.__module__,
            "sglang_kunlun.kernels.kernel_ops",
        )


if __name__ == "__main__":
    unittest.main()
