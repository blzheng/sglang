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


if __name__ == "__main__":
    unittest.main()
