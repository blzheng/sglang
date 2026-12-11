import unittest

import torch
import torch.nn.functional as F
import sgl_kernel  # noqa: F401

from sglang.test.test_utils import CustomTestCase


def _reference(ids, weight, scale, mask):
    values = F.embedding(ids, weight.view(torch.uint8)).view(torch.float8_e4m3fn)
    scales = F.embedding(ids, scale)
    out = values.float().unflatten(-1, (-1, 32)) * torch.exp2(
        scales.float() - 127
    ).unsqueeze(-1)
    out = out.flatten(-2).to(torch.bfloat16)
    out.masked_fill_(mask.unsqueeze(-1), 0)
    return out


class TestMxfp8Embedding(CustomTestCase):
    def test_matches_reference(self):
        torch.manual_seed(0)
        rows, dim = 5000, 128
        weight = (torch.randn(rows, dim) * 3).to(torch.float8_e4m3fn)
        scale = torch.randint(60, 200, (rows, dim // 32), dtype=torch.uint8)
        ids = torch.randint(0, rows, (37, 16))
        mask = torch.rand(37, 16) < 0.2
        out = torch.ops.sgl_kernel.mxfp8_embedding_cpu(ids, weight, scale, mask)
        torch.testing.assert_close(
            out.float(), _reference(ids, weight, scale, mask).float(), atol=0, rtol=0
        )


if __name__ == "__main__":
    unittest.main()
