# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Kunlun XPU replacements for the KDA linear-attention Triton kernels.

Correctness tests for the two wrappers registered in
``sglang_kunlun/kernels/kernel_ops.py``:

* ``fused_recurrent_kda_packed_decode``  -> xspeedgate_ops kernel (packed T=1 decode)
* ``fused_sigmoid_gating_delta_rule_update`` -> xspeedgate_ops kernel (split decode)

The oracle is a pure-torch per-token recurrence lifted from the upstream
Triton kernel math (fused_recurrent.py / fused_sigmoid_gating_recurrent.py in
the sglang tree), run in fp32.

Run on a healthy P800 card (torch_xmlir maps XPU onto the ``torch.cuda``
namespace, so the device is "cuda"):

    CUDA_VISIBLE_DEVICES=0 python -m pytest test/test_kda_kunlun_ops.py -q
"""

import unittest

import torch
import torch_xmlir  # noqa: F401  (must precede torch cuda init; pod-only dep)

torch.manual_seed(1234)


def _l2norm(x, dim=-1):
    return x / torch.sqrt((x * x).sum(dim=dim, keepdim=True) + 1e-6)


def _softplus(x, threshold=20.0):
    return torch.where(
        x <= threshold, torch.log1p(torch.exp(x)), x
    )


class KdaOracle:
    """fp32 reference for both kernels' math.

    gate g = -exp(A_log) * softplus(a + dt_bias)   (KDA: per-K vector)
    step:  h *= exp(g); v' = (v - h k) * sigmoid(b); h += k (x) v'; o = h q
    """

    @staticmethod
    def packed_decode(mixed_qkv, a, b, A_log, dt_bias, scale, h0, indices):
        """mixed_qkv [B, 2HK+HV*V]; h0 [S, HV, V, K]; returns (o [B,1,HV,V], h)."""
        B = mixed_qkv.shape[0]
        HV, V, K = h0.shape[-3:]
        H = (mixed_qkv.shape[1] - HV * V) // (2 * K)
        h = h0.clone()
        o = torch.zeros(B, 1, HV, V, dtype=mixed_qkv.dtype, device=mixed_qkv.device)
        for i in range(B):
            idx = int(indices[i])
            if idx <= 0:
                # Slot 0 is the pool's dummy slot (allocator free-list starts
                # at 1); the XPU kernel treats idx <= 0 as padding, so does
                # this oracle. Upstream Triton skips only idx < 0 — the two
                # agree on every live request since slot 0 is never allocated.
                continue
            row = mixed_qkv[i].float()
            for hv in range(HV):
                hh = h[idx, hv]  # [V, K]
                kh = hv // (HV // H)
                q = _l2norm(row[kh * K : (kh + 1) * K]) * scale
                kq = _l2norm(row[H * K + kh * K : H * K + (kh + 1) * K])
                v = row[2 * H * K + hv * V : 2 * H * K + (hv + 1) * V]
                g = -torch.exp(A_log[hv].float()) * _softplus(
                    a[i, hv * K : (hv + 1) * K].float()
                    + dt_bias[hv * K : (hv + 1) * K].float()
                )
                beta = torch.sigmoid(b[i, hv].float())
                hh = hh * torch.exp(g)[None, :]
                v = (v - (hh * kq[None, :]).sum(1)) * beta
                hh = hh + v[:, None] * kq[None, :]
                o[i, 0, hv] = (hh * q[None, :]).sum(1)
                h[idx, hv] = hh
        return o, h

    @staticmethod
    def sigmoid_gating_decode(
        A_log, a, dt_bias, q, k, v, b, h0, indices, scale, is_kda
    ):
        """q/k [B,T,H,K]; v [B,T,HV,V]; h0 [S,HV,K,V]; returns (o, h)."""
        B, T, H, K = k.shape
        HV, V = v.shape[2], v.shape[3]
        h = h0.clone()
        o = torch.zeros(B, T, HV, V, dtype=v.dtype, device=v.device)
        for n in range(B):
            idx = int(indices[n])
            if idx <= 0:
                continue  # dummy slot 0 / padding: zero-init state, no write-back
            for t in range(T):
                for hv in range(HV):
                    hh = h[idx, hv] if idx >= 0 else torch.zeros(K, V, device=v.device)
                    kh = hv // (HV // H)
                    qt = q[n, t, kh].float()
                    kt = k[n, t, kh].float()
                    vt = v[n, t, hv].float()
                    if is_kda:
                        g = -torch.exp(A_log[hv].float()) * _softplus(
                            a[n, t, hv * K : (hv + 1) * K].float()
                            + dt_bias[hv * K : (hv + 1) * K].float()
                        )
                    else:
                        g = -torch.exp(A_log[hv].float()) * _softplus(
                            a[n, t, hv].float().reshape(()) + dt_bias[hv].float()
                        )
                    beta = torch.sigmoid(b[n, t, hv].float())
                    qn = _l2norm(qt) * scale
                    kn = _l2norm(kt)
                    if is_kda:
                        hh = hh * torch.exp(g)[:, None]
                    else:
                        hh = hh * torch.exp(g)
                    vt = (vt - (hh * kn[:, None]).sum(0)) * beta
                    hh = hh + kn[:, None] * vt[None, :]
                    o[n, t, hv] = (hh * qn[:, None]).sum(0)
                    if idx >= 0:
                        h[idx, hv] = hh
        return o, h


def _make_packed_case(B, H, K, V, num_slots, dtype, device, lb_slots=False):
    HV = H
    torch.manual_seed(1234 + B)
    mixed = (
        0.1 * torch.randn(B, 2 * H * K + HV * V, dtype=torch.float32)
    ).to(dtype).to(device)
    a = (0.1 * torch.randn(B, HV * K, dtype=torch.float32)).to(dtype).to(device)
    b = (0.1 * torch.randn(B, HV, dtype=torch.float32)).to(dtype).to(device)
    A_log = (0.1 * torch.randn(HV, dtype=torch.float32)).to(device)
    dt_bias = (0.1 * torch.randn(HV * K, dtype=torch.float32)).to(device)
    state = (0.05 * torch.randn(num_slots, HV, V, K, dtype=torch.float32)).to(device)
    indices = torch.arange(1, B + 1, dtype=torch.int32, device=device)
    indices[-1] = -1  # padding row
    if lb_slots and B >= 3:
        indices[2] = 0  # dummy slot 0 -> zero output, no state write
    return mixed, a, b, A_log, dt_bias, state, indices


class TestKdaPackedDecode(unittest.TestCase):
    def _run(self, B, H, K, V, dtype):
        device = "cuda"
        scale = K**-0.5
        mixed, a, b, A_log, dt_bias, state, indices = _make_packed_case(
            B, H, K, V, B + 2, dtype, device, lb_slots=True
        )
        from sglang_kunlun.kernels import kernel_ops

        # Wrapper under test: caller-owned [B,1,HV,V] out buffer + in-place state.
        out = mixed.new_empty(B, 1, H, V)
        state_run = state.clone()
        ret_out, ret_state = kernel_ops.fused_recurrent_kda_packed_decode(
            mixed_qkv=mixed,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=state_run,
            out=out,
            ssm_state_indices=indices,
            use_qk_l2norm_in_kernel=True,
        )
        self.assertIs(ret_out, out)
        self.assertIs(ret_state, state_run)

        # Padding rows must be zero.
        self.assertTrue(torch.all(out[indices < 0] == 0).item())

        o_ref, h_ref = KdaOracle.packed_decode(
            mixed.float(), a.float(), b.float(), A_log, dt_bias, scale,
            state.float(), indices,
        )
        tol, stol = 2e-2, 2e-2
        torch.testing.assert_close(out.float(), o_ref.float(), atol=tol, rtol=tol)
        torch.testing.assert_close(state_run.float(), h_ref.float(), atol=stol, rtol=stol)

    def test_b1_k128_v128_bf16(self):
        self._run(1, 4, 128, 128, torch.bfloat16)

    def test_b17_k128_v128_bf16(self):
        self._run(17, 4, 128, 128, torch.bfloat16)

    def test_b8_k128_v128_fp32(self):
        self._run(8, 4, 128, 128, torch.float32)

    def test_b8_k64_v64_bf16(self):
        self._run(8, 8, 64, 64, torch.bfloat16)


class TestSigmoidGatingUpdate(unittest.TestCase):
    def _run(self, B, T, H, HV, K, V, dtype, is_kda=True):
        device = "cuda"
        scale = K**-0.5
        torch.manual_seed(4321 + B * 10 + T)
        q = (0.1 * torch.randn(B, T, H, K)).to(dtype).to(device)
        k = (0.1 * torch.randn(B, T, H, K)).to(dtype).to(device)
        v = (0.1 * torch.randn(B, T, HV, V)).to(dtype).to(device)
        b = (0.1 * torch.randn(B, T, HV)).to(dtype).to(device)
        if is_kda:
            a = (0.1 * torch.randn(B, T, HV * K)).to(dtype).to(device)
            dt_bias = (0.1 * torch.randn(HV * K)).to(device)
        else:
            a = (0.1 * torch.randn(B, T, HV)).to(dtype).to(device)
            dt_bias = (0.1 * torch.randn(HV)).to(device)
        A_log = (0.1 * torch.randn(HV)).to(device)
        state = (0.05 * torch.randn(B + 2, HV, K, V)).to(device)
        indices = torch.arange(1, B + 1, dtype=torch.int32, device=device)
        indices[-1] = -1

        from sglang_kunlun.kernels import kernel_ops

        state_run = state.clone()
        o = kernel_ops.fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=q,
            k=k,
            v=v,
            b=b,
            initial_state_source=state_run,
            initial_state_indices=indices,
            cu_seqlens=None,
            use_qk_l2norm_in_kernel=True,
            is_kda=is_kda,
        )

        o_ref, h_ref = KdaOracle.sigmoid_gating_decode(
            A_log,
            a.float().reshape(B, T, -1) if a.dim() == 3 else a.float(),
            dt_bias,
            q.float(),
            k.float(),
            v.float(),
            b.float(),
            state.float(),
            indices,
            scale,
            is_kda,
        )
        tol = 2e-2
        torch.testing.assert_close(o.float(), o_ref.float(), atol=tol, rtol=tol)
        torch.testing.assert_close(
            state_run.float(), h_ref.float(), atol=tol, rtol=tol
        )

    def test_kda_decode_t1_b4(self):
        self._run(4, 1, 4, 4, 128, 128, torch.bfloat16, is_kda=True)

    def test_kda_decode_t1_b32(self):
        self._run(32, 1, 8, 8, 128, 128, torch.bfloat16, is_kda=True)

    def test_kda_decode_t1_b8_fp32(self):
        self._run(8, 1, 4, 4, 128, 128, torch.float32, is_kda=True)

    def test_gdn_decode_t1_b4(self):
        self._run(4, 1, 4, 4, 64, 64, torch.bfloat16, is_kda=False)

    def test_kda_multi_token_t4(self):
        self._run(2, 4, 4, 4, 128, 128, torch.bfloat16, is_kda=True)


class TestUnsupportedPathsRaise(unittest.TestCase):
    """Verify the wrapper fails loudly on features the XPU kernel lacks."""

    def test_lower_bound_raises(self):
        from sglang_kunlun.kernels import kernel_ops

        self.assertRaises(
            NotImplementedError,
            lambda: kernel_ops.fused_sigmoid_gating_delta_rule_update(
                A_log=torch.zeros(4, device="cuda"),
                a=torch.zeros(1, 1, 4, 128, device="cuda"),
                dt_bias=torch.zeros(512, device="cuda"),
                softplus_beta=1.0,
                softplus_threshold=20.0,
                q=torch.zeros(1, 1, 4, 128, device="cuda"),
                k=torch.zeros(1, 1, 4, 128, device="cuda"),
                v=torch.zeros(1, 1, 4, 128, device="cuda"),
                b=torch.zeros(1, 1, 4, device="cuda"),
                initial_state_source=torch.zeros(2, 4, 128, 128, device="cuda"),
                initial_state_indices=torch.ones(1, dtype=torch.int32, device="cuda"),
                lower_bound=-5.0,
            ),
        )


if __name__ == "__main__":
    unittest.main()
