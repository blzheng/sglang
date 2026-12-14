import unittest

import sgl_kernel  # noqa: F401
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import parametrize
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="extra-test-cpu-intel")

torch.manual_seed(1234)

ACTS = {
    0: lambda v: v,
    1: F.silu,
    2: torch.sigmoid,
    3: lambda v: 2 * torch.sigmoid(v),
}


class TestHcLinear(CustomTestCase):
    @parametrize(
        M=[1, 3, 4, 8, 9, 33, 100, 1000],
        N=[4, 256, 8192],
        K=[256, 8192],
        act=[0, 1, 2, 3],
    )
    def test_hc_linear(self, M, N, K, act):
        x = torch.randn(M, K, dtype=torch.bfloat16)
        w = torch.randn(N, K, dtype=torch.bfloat16) * 0.05
        scale = 0.25
        wp = torch.ops.sgl_kernel.hc_pack_weight(w)
        out = torch.ops.sgl_kernel.hc_linear_cpu(x, wp, N, act, scale)
        ref = ACTS[act](x.float() @ w.float().t() * scale).to(torch.bfloat16)
        self.assertEqual(out.shape, (M, N))
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    @parametrize(M=[1, 3, 8, 9, 33, 1000], n2=[4, 5], K=[256, 8192])
    def test_hc_linear_split(self, M, n2, K):
        n1 = 256
        x = torch.randn(M, K, dtype=torch.bfloat16)
        w1 = torch.randn(n1, K, dtype=torch.bfloat16) * 0.05
        w2 = torch.randn(n2, K, dtype=torch.bfloat16) * 0.05
        wp = torch.ops.sgl_kernel.hc_pack_weight(torch.cat([w1, w2]))
        o1, o2 = torch.ops.sgl_kernel.hc_linear_split_cpu(
            x, wp, n1, 1, 0.25, n2, 3, 0.25
        )
        ref1 = torch.ops.sgl_kernel.hc_linear_cpu(
            x, torch.ops.sgl_kernel.hc_pack_weight(w1), n1, 1, 0.25
        )
        ref2 = torch.ops.sgl_kernel.hc_linear_cpu(
            x, torch.ops.sgl_kernel.hc_pack_weight(w2), n2, 3, 0.25
        )
        self.assertEqual(o1.shape, (M, n1))
        self.assertEqual(o2.shape, (M, n2))
        torch.testing.assert_close(o1, ref1, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(o2, ref2, atol=2e-2, rtol=2e-2)

    @parametrize(M=[1, 3, 8, 9, 33, 128], hc=[4, 5], K=[64, 256])
    def test_hc_linear_mix(self, M, hc, K):
        hs = 256
        x = torch.randn(M, K, dtype=torch.bfloat16)
        xn = torch.randn(M, hc * hs, dtype=torch.bfloat16)
        w = torch.randn(hc * hs, K, dtype=torch.bfloat16) * 0.05
        out = torch.ops.sgl_kernel.hc_linear_mix_cpu(
            x, torch.ops.sgl_kernel.hc_pack_weight_mix(w, hc), xn, hc, 1.0
        )
        gate = torch.ops.sgl_kernel.hc_linear_cpu(
            x, torch.ops.sgl_kernel.hc_pack_weight(w), hc * hs, 2, 1.0
        )
        ref = (
            (gate.float() * xn.float()).unflatten(-1, (hc, hs)).mean(-2)
        ).to(torch.bfloat16)
        self.assertEqual(out.shape, (M, hs))
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    @parametrize(M=[1, 7, 128], hc=[4, 5], w_dtype=[torch.bfloat16, torch.float32])
    def test_hc_combine_apply_norm(self, M, hc, w_dtype):
        hs, eps = 256, 1e-6
        block = torch.randn(M, hs, dtype=torch.bfloat16)
        res = torch.randn(M, hc * hs, dtype=torch.bfloat16)
        inj = torch.rand(M, hc, dtype=torch.bfloat16) * 2
        weight = (torch.randn(hc * hs) * 0.1).to(w_dtype)
        combined, normed = torch.ops.sgl_kernel.hc_combine_apply_norm_cpu(
            block, res, inj, weight, eps
        )
        ref = torch.ops.sgl_kernel.hc_combine_apply_cpu(block, res, inj)
        ref_normed = torch.ops.sgl_kernel.grouped_gemma_rmsnorm_cpu(
            ref, weight, hs, eps
        )
        torch.testing.assert_close(combined, ref, atol=0, rtol=0)
        torch.testing.assert_close(normed, ref_normed, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    unittest.main()
