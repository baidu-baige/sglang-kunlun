# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""KDA chunk gated delta-rule H stage (chunk_gated_delta_rule_fwd_h) wrapper test.

Covers the wrapper registered in ``sglang_kunlun/kernels/kernel_ops.py``:

    chunk_gated_delta_rule_fwd_h
        -> xspeedgate_ops.kda_chunk_gated_delta_rule_fwd_h  (cocopod)

This is the KDA per-channel-gate (USE_GK) branch of upstream
``fla/chunk_delta_h.py::chunk_gated_delta_rule_fwd_kernel_h_blockdim64``, called
by ``chunk_kda_fwd`` (fla/kda.py:1162) with ``gk=g`` (log2-domain cumsum) and
``use_exp2=True``. The GDN scalar-gate (USE_G) branch is NOT routed here.

Oracle is fp32 pure-torch, lifted line-by-line from the upstream Triton USE_GK
branch. Device is "cuda" (torch_xmlir maps XPU onto torch.cuda).

Run on a healthy P800 card:

    CUDA_VISIBLE_DEVICES=4 SGLANG_IS_FLASHINFER_AVAILABLE=False \
        python3 test/test_kda_chunk_delta_h.py
"""

import unittest

import torch
import torch_xmlir  # noqa: F401  (must precede torch cuda init; pod-only dep)

CHUNK_SIZE = 64


def _prepare_chunk_indices(cu_seqlens, chunk_size):
    seq_lens = cu_seqlens[1:] - cu_seqlens[:-1]
    indices = torch.cat(
        [torch.arange((n + chunk_size - 1) // chunk_size) for n in seq_lens.tolist()]
    )
    return (
        torch.stack([indices.eq(0).cumsum(0) - 1, indices], 1)
        .to(torch.int32)
        .to(cu_seqlens.device)
    )


def _prepare_chunk_offsets(cu_seqlens, chunk_size):
    seq_lens = cu_seqlens[1:] - cu_seqlens[:-1]
    return torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=cu_seqlens.device),
            (seq_lens + chunk_size - 1) // chunk_size,
        ]
    ).cumsum(-1)


def chunk_gated_delta_rule_h_ref(k, w, u, gk, h0, state_indices, seq_lens,
                                 chunk_size=64):
    """USE_GK branch math, fp32, CPU. Returns (h, v_new, h0_after).

    Per chunk (per seq, per head), with ``state`` in [V, K] (V-first)::

        h[chunk]     = state                    # state at chunk START
        v_new[chunk] = u - w @ state^T          # [l, V] = [l, K] @ [K, V]
        state        = state * exp2(gk_last)    # per-channel decay by chunk-end gate
        state        = state + v_new^T @ k      # k here is the pre-gated kg

    The final state is written back into ``h0[slot]`` in place (INPLACE_UPDATE),
    matching the upstream envelope-strided pool contract.
    """
    k, w, u, gk, h0 = (t.cpu() for t in (k, w, u, gk, h0))
    state_indices = state_indices.cpu()
    B, T, H, K = k.shape
    V = u.shape[-1]
    nt = sum((n + chunk_size - 1) // chunk_size for n in seq_lens)
    h = torch.zeros(B, nt, H, V, K, dtype=torch.float32)
    v_new = torch.zeros(B, T, H, V, dtype=torch.float32)
    h0_after = h0.float().clone()  # [pool, H, V, K]
    pos = 0
    ci = 0
    for si, L in enumerate(seq_lens):
        slot = int(state_indices[si])
        state = h0_after[slot].clone()  # [H, V, K]
        for c0 in range(0, L, chunk_size):
            c1 = min(c0 + chunk_size, L)
            for hd in range(H):
                hh = state[hd].clone()  # [V, K]
                h[0, ci, hd] = hh
                w_chunk = w[0, pos + c0:pos + c1, hd].float()  # [l, K]
                u_chunk = u[0, pos + c0:pos + c1, hd].float()  # [l, V]
                vn = u_chunk - w_chunk @ hh.T  # [l, V]
                v_new[0, pos + c0:pos + c1, hd] = vn
                gk_last = gk[0, pos + c1 - 1, hd].float()  # [K]
                hh = hh * torch.exp2(gk_last)[None, :]  # [V, K]
                k_chunk = k[0, pos + c0:pos + c1, hd].float()  # [l, K]
                hh = hh + vn.T @ k_chunk  # [V, K]
                state[hd] = hh
            ci += 1
        h0_after[slot] = state
        pos += L
    return h, v_new, h0_after


class TestKdaChunkGatedDeltaRuleH(unittest.TestCase):
    def _run(self, H, K, V, seq_lens, k_dtype, h0_dtype, gk_dtype=torch.float32):
        """k/u/w in ``k_dtype``, h0 in ``h0_dtype``, gk in ``gk_dtype`` (fp32).

        Runs on CPU-oracle vs the XPU wrapper, comparing h, v_new, and the
        in-place final-state write-back.
        """
        device = "cuda"
        torch.manual_seed(900 + H * 100 + K)
        T = sum(seq_lens)
        B = 1
        num_slots = len(seq_lens) + 2
        k = (0.1 * torch.randn(B, T, H, K)).to(k_dtype).to(device)
        w = (0.1 * torch.randn(B, T, H, K)).to(k_dtype).to(device)
        u = (0.1 * torch.randn(B, T, H, V)).to(k_dtype).to(device)
        # log2-domain per-channel gate; per-seq chunk-local cumsum (negative so
        # exp2(gk) stays bounded).
        gk = -torch.rand(B, T, H, K, device=device) * 0.5
        pos = 0
        for L in seq_lens:
            gk[0, pos:pos + L] = gk[0, pos:pos + L].cumsum(0)
            pos += L
        gk = gk.to(gk_dtype).contiguous()
        h0 = (0.05 * torch.randn(num_slots, H, V, K)).to(h0_dtype).to(device)
        state_indices = torch.arange(1, 1 + len(seq_lens), dtype=torch.int32, device=device)
        cu = torch.tensor(
            [0] + list(torch.tensor(seq_lens).cumsum(0)), dtype=torch.int32, device=device
        )

        from sglang_kunlun.kernels import kernel_ops

        h0_run = h0.clone()
        h, v_new = kernel_ops.chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            gk=gk,
            initial_state=h0_run,
            initial_state_indices=state_indices,
            cu_seqlens=cu,
            use_exp2=True,
        )
        h_ref, v_new_ref, h0_ref = chunk_gated_delta_rule_h_ref(
            k, w, u, gk, h0, state_indices, seq_lens
        )
        tol = 5e-2
        torch.testing.assert_close(
            h.float().cpu(), h_ref.to(h.dtype).float(), atol=tol, rtol=tol
        )
        torch.testing.assert_close(
            v_new.float().cpu(), v_new_ref.to(v_new.dtype).float(), atol=tol, rtol=tol
        )
        # final state written back in place into h0_run
        torch.testing.assert_close(
            h0_run.float().cpu(), h0_ref.to(h0_run.dtype).float(), atol=tol, rtol=tol
        )

    def test_fp16_single_chunk(self):
        self._run(H=2, K=32, V=32, seq_lens=[48], k_dtype=torch.float16, h0_dtype=torch.float16)

    def test_fp16_multi_chunk_2seq(self):
        self._run(H=2, K=64, V=64, seq_lens=[64, 36], k_dtype=torch.float16, h0_dtype=torch.float16)

    def test_fp16_k128(self):
        self._run(H=2, K=128, V=128, seq_lens=[100], k_dtype=torch.float16, h0_dtype=torch.float16)

    def test_bf16_k128(self):
        # sglang K3 prefill actual dtype (bf16 k/u/w)
        self._run(H=2, K=128, V=128, seq_lens=[100], k_dtype=torch.bfloat16, h0_dtype=torch.float16)

    def test_fp32_state(self):
        # upstream temporal state pool is fp32
        self._run(H=2, K=64, V=64, seq_lens=[64, 36], k_dtype=torch.float16, h0_dtype=torch.float32)


if __name__ == "__main__":
    unittest.main(verbosity=1)
