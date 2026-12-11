import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.test.test_utils import CustomTestCase

try:
    from compressed_tensors.quantization import QuantizationArgs

    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsWNA16CPUMoE,
    )
except ImportError:
    CompressedTensorsWNA16CPUMoE = None


def _pack_k(q: torch.Tensor) -> torch.Tensor:
    """q: int values in [-8, 7] shaped [E, K, N]; packs 8 consecutive k into one int32."""
    E, K, N = q.shape
    u = (q + 8).to(torch.int64).view(E, K // 8, 8, N)
    out = torch.zeros(E, K // 8, N, dtype=torch.int64)
    for i in range(8):
        out |= u[:, :, i, :] << (4 * i)
    out = torch.where(out >= 2**31, out - 2**32, out)
    return out.to(torch.int32)


@unittest.skipIf(CompressedTensorsWNA16CPUMoE is None, "compressed_tensors missing")
class TestCompressedTensorsWNA16CPUMoE(CustomTestCase):
    def test_matches_dequant_reference(self):
        torch.manual_seed(0)
        E, K, I, G, topk, M = 8, 256, 128, 128, 2, 24
        cfg = SimpleNamespace(quant_format="pack-quantized")
        args = QuantizationArgs(
            num_bits=4, type="int", symmetric=True, group_size=G, strategy="group"
        )
        scheme = CompressedTensorsWNA16CPUMoE(cfg, args)

        q13 = torch.randint(-8, 8, (E, K, 2 * I))
        q2 = torch.randint(-8, 8, (E, I, K))
        s13 = (torch.rand(E, K // G, 2 * I) * 0.02 + 0.005).to(torch.bfloat16)
        s2 = (torch.rand(E, I // G, K) * 0.02 + 0.005).to(torch.bfloat16)

        layer = torch.nn.Module()
        layer.w13_weight_packed = torch.nn.Parameter(_pack_k(q13), requires_grad=False)
        layer.w2_weight_packed = torch.nn.Parameter(_pack_k(q2), requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(s13, requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(s2, requires_grad=False)
        scheme.process_weights_after_loading(layer)
        scheme.create_moe_runner(layer, MoeRunnerConfig(activation="silu"))

        x = torch.randn(M, K, dtype=torch.bfloat16)
        topk_ids = torch.stack([torch.randperm(E)[:topk] for _ in range(M)]).to(
            torch.int32
        )
        topk_w = torch.softmax(torch.randn(M, topk), dim=-1).float()

        w13 = q13.float() * s13.float().repeat_interleave(G, dim=1)
        w2 = q2.float() * s2.float().repeat_interleave(G, dim=1)
        ref = torch.zeros(M, K)
        for m in range(M):
            for j in range(topk):
                e = int(topk_ids[m, j])
                h = x[m].float() @ w13[e]
                act = F.silu(h[:I]) * h[I:]
                ref[m] += topk_w[m, j] * (act @ w2[e])

        dispatch = SimpleNamespace(
            hidden_states=x, topk_output=(topk_w, topk_ids, None)
        )
        out = scheme.apply_weights(layer, dispatch).hidden_states.float()
        rel = (out - ref).norm() / ref.norm()
        self.assertLess(rel.item(), 0.05)


if __name__ == "__main__":
    unittest.main()
