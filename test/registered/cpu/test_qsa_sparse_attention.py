import unittest

import sgl_kernel  # noqa: F401
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="extra-test-cpu-intel")

torch.manual_seed(1234)


def _reference(q, k, v, slots, scale):
    rows, num_heads, _ = q.shape
    repeats = num_heads // k.shape[1]
    out = torch.zeros(rows, num_heads, v.shape[-1], dtype=torch.float32)
    for r in range(rows):
        sel = slots[r][slots[r] >= 0].long()
        if sel.numel() == 0:
            continue
        keys = k[sel].float().repeat_interleave(repeats, dim=1)
        values = v[sel].float().repeat_interleave(repeats, dim=1)
        scores = torch.einsum("hd,nhd->hn", q[r].float(), keys) * scale
        out[r] = torch.einsum("hn,nhd->hd", torch.softmax(scores, dim=-1), values)
    return out


class TestQSASparseAttention(CustomTestCase):
    def _run(
        self,
        rows,
        topk,
        num_heads=16,
        num_kv_heads=2,
        head_dim=128,
        num_tokens=4096,
        invalid_ratio=0.0,
        dtype=torch.bfloat16,
        index_dtype=torch.int32,
    ):
        q = torch.randn(rows, num_heads, head_dim, dtype=dtype)
        k = torch.randn(num_tokens, num_kv_heads, head_dim, dtype=dtype)
        v = torch.randn(num_tokens, num_kv_heads, head_dim, dtype=dtype)
        slots = torch.stack(
            [torch.randperm(num_tokens)[:topk] for _ in range(rows)]
        ).to(index_dtype)
        slots[torch.rand(rows, topk) < invalid_ratio] = -1
        scale = head_dim**-0.5

        out = torch.ops.sgl_kernel.qsa_sparse_attention_cpu(q, k, v, slots, scale)

        self.assertEqual(out.shape, (rows, num_heads, head_dim))
        self.assertFalse(torch.isnan(out).any())
        torch.testing.assert_close(
            out.float(), _reference(q, k, v, slots, scale), atol=2e-2, rtol=2e-2
        )
        return out, slots

    def test_single_split(self):
        self._run(rows=3, topk=100)

    def test_multi_split_few_rows(self):
        # Few rows with a long list: the kernel splits the slots across threads.
        self._run(rows=1, topk=2048)

    def test_many_rows(self):
        self._run(rows=64, topk=512)

    def test_invalid_slots_in_the_middle(self):
        self._run(rows=8, topk=512, invalid_ratio=0.5)

    def test_row_without_valid_slot_is_zero(self):
        q = torch.randn(2, 8, 64, dtype=torch.bfloat16)
        k = torch.randn(128, 2, 64, dtype=torch.bfloat16)
        v = torch.randn(128, 2, 64, dtype=torch.bfloat16)
        slots = torch.full((2, 16), -1, dtype=torch.int32)
        slots[1, :4] = torch.arange(4)
        out = torch.ops.sgl_kernel.qsa_sparse_attention_cpu(q, k, v, slots, 0.125)
        self.assertEqual(out[0].abs().max().item(), 0.0)
        torch.testing.assert_close(
            out.float(), _reference(q, k, v, slots, 0.125), atol=2e-2, rtol=2e-2
        )

    def test_int64_slots_and_fp16(self):
        self._run(rows=4, topk=300, dtype=torch.float16, index_dtype=torch.int64)

    def test_different_head_dim_and_mha(self):
        self._run(rows=4, topk=200, num_heads=4, num_kv_heads=4, head_dim=64)

    def test_does_not_modify_slots(self):
        _, slots = self._run(rows=4, topk=300, invalid_ratio=0.3)
        self.assertTrue(((slots < 0).sum(1) > 0).any())
        # Entries stay in their original positions: the kernel works on a copy.
        q = torch.randn(1, 8, 64, dtype=torch.bfloat16)
        k = torch.randn(64, 2, 64, dtype=torch.bfloat16)
        v = torch.randn(64, 2, 64, dtype=torch.bfloat16)
        s = torch.tensor([[-1, 5, -1, 7]], dtype=torch.int32)
        before = s.clone()
        torch.ops.sgl_kernel.qsa_sparse_attention_cpu(q, k, v, s, 0.125)
        self.assertTrue(torch.equal(s, before))


if __name__ == "__main__":
    unittest.main()
