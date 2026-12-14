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

    def test_reference_with_fp8_kv_cache(self):
        from sglang.srt.layers.attention.qsa.kernel import (
            qsa_sparse_attention_reference,
        )

        q = torch.randn(3, 8, 64, dtype=torch.bfloat16)
        k = torch.randn(128, 2, 64).to(torch.float8_e4m3fn)
        v = torch.randn(128, 2, 64).to(torch.float8_e4m3fn)
        slots = torch.randint(0, 128, (3, 16), dtype=torch.int32)
        slots[1, ::3] = -1
        out = qsa_sparse_attention_reference(q, k, v, slots, 0.125)
        torch.testing.assert_close(
            out.float(), _reference(q, k, v, slots, 0.125), atol=2e-2, rtol=2e-2
        )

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


class TestQSAIndexerSelection(CustomTestCase):
    def test_topk_matches_torch_topk_sets(self):
        rows, width, topk = 7, 3000, 512
        logits = torch.randn(rows, width)
        starts = torch.randint(0, 100, (rows,), dtype=torch.int32)
        lengths = torch.tensor([0, 5, 512, 513, 1000, 2000, 2900], dtype=torch.int32)
        out = torch.ops.sgl_kernel.qsa_topk_cpu(logits, starts, lengths, topk)
        self.assertEqual(out.shape, (rows, topk))
        for r in range(rows):
            n, s = int(lengths[r]), int(starts[r])
            width_r = min(n, topk)
            expect = torch.topk(logits[r, s : s + n], width_r).indices if n else None
            got = out[r][out[r] >= 0].long()
            self.assertEqual(got.numel(), width_r)
            if n:
                self.assertEqual(set(got.tolist()), set(expect.tolist()))
            self.assertTrue(torch.all(out[r, width_r:] == -1))

    def test_mqa_prefill_matches_torch_reference(self):
        from sglang.srt.layers.attention.qsa.mqa import torch_qsa_mqa_prefill

        for dtype in (torch.bfloat16, torch.float32):
            for heads in (1, 4):
                rows, keys, dim = 70, 90, 128
                q = torch.randn(rows, heads, dim, dtype=dtype)
                k = torch.randn(keys, 1, dim, dtype=dtype)
                starts = torch.randint(0, 20, (rows,), dtype=torch.int32)
                ends = torch.randint(0, keys + 10, (rows,), dtype=torch.int32)
                ref = torch_qsa_mqa_prefill(q, k, starts, ends)
                out = torch.ops.sgl_kernel.qsa_mqa_prefill_cpu(
                    q, k, starts, ends, dim**0.5
                )
                self.assertTrue(
                    torch.equal(torch.isinf(ref), torch.isinf(out)), (dtype, heads)
                )
                finite = ~torch.isinf(ref)
                torch.testing.assert_close(
                    out[finite], ref[finite], atol=1e-4, rtol=1e-5
                )

    def test_mqa_decode_matches_torch_reference(self):
        from sglang.srt.layers.attention.qsa.mqa import torch_qsa_mqa_decode

        for dtype in (torch.bfloat16, torch.float32, torch.float8_e4m3fn):
            for heads in (1, 4):
                rows, pages, ps, dim, max_pages = 9, 40, 16, 128, 12
                q = torch.randn(rows, heads, dim).to(dtype)
                cache = torch.randn(pages, ps, 1, dim).to(dtype)
                table = torch.randint(0, pages, (rows, max_pages), dtype=torch.int32)
                table[0, 5:] = -1
                lens = torch.randint(0, max_pages * ps + 1, (rows,), dtype=torch.int32)
                lens[0] = 5 * ps
                for max_len in (max_pages * ps + 20, max_pages * ps - 7):
                    ref = torch_qsa_mqa_decode(q, cache, table, lens, max_len)
                    out = torch.ops.sgl_kernel.qsa_mqa_decode_cpu(
                        q, cache, table, lens, max_len, dim**0.5
                    )
                    self.assertTrue(
                        torch.equal(torch.isinf(ref), torch.isinf(out)), (dtype, heads)
                    )
                    finite = ~torch.isinf(ref)
                    torch.testing.assert_close(
                        out[finite], ref[finite], atol=1e-4, rtol=1e-5
                    )

    def test_logical_to_physical_matches_torch_reference(self):
        batch, width, rows, topk = 3, 200, 40, 64
        for table_dtype in (torch.int32, torch.int64):
            table = torch.randint(0, 10000, (batch, width), dtype=table_dtype)
            lens = torch.tensor([200, 50, 120], dtype=torch.int32)
            seq_ids = torch.randint(0, batch, (rows,))
            logical = torch.randint(-3, 210, (rows, topk), dtype=torch.int32)
            out = torch.ops.sgl_kernel.qsa_logical_to_physical_cpu(
                logical, seq_ids, lens, table
            )
            row_lens = lens.index_select(0, seq_ids)
            valid = (logical >= 0) & (logical < row_lens.unsqueeze(1))
            slots = table[seq_ids[:, None], logical.clamp(0, width - 1).long()]
            ref = torch.where(valid, slots, torch.full_like(slots, -1)).to(torch.int32)
            self.assertTrue(torch.equal(out, ref))

    def test_topk_ignores_neg_inf_outside_window(self):
        logits = torch.full((1, 40), float("-inf"))
        logits[0, 10:30] = torch.arange(20, dtype=torch.float32)
        out = torch.ops.sgl_kernel.qsa_topk_cpu(
            logits,
            torch.tensor([10], dtype=torch.int32),
            torch.tensor([20], dtype=torch.int32),
            4,
        )
        self.assertEqual(out[0].tolist(), [16, 17, 18, 19])

    def test_topk_ties_nan_and_signed_zero_match_stable_reference(self):
        rows, n, topk = 6, 700, 100
        logits = torch.randint(-3, 4, (rows, n)).float()
        logits[1] = 0.0
        logits[1, ::3] = -0.0
        logits[2, ::5] = float("nan")
        logits[3, ::7] = float("inf")
        logits[3, 1::7] = float("-inf")
        logits[4] = float("nan")
        logits[5] = torch.randn(n)
        starts = torch.zeros(rows, dtype=torch.int32)
        lengths = torch.full((rows,), n, dtype=torch.int32)
        out = torch.ops.sgl_kernel.qsa_topk_cpu(logits, starts, lengths, topk)
        for r in range(rows):
            x = torch.where(logits[r].isnan(), float("-inf"), logits[r]) + 0.0
            order = sorted(range(n), key=lambda i: (-x[i].item(), i))[:topk]
            self.assertEqual(out[r].tolist(), sorted(order), r)

    def test_expand_matches_torch_reference(self):
        from sglang.srt.layers.attention.qsa.kernel import (
            torch_expand_qsa_block_indices,
        )

        ratio, token_topk, rows = 4, 2048, 9
        block_topk = (token_topk + ratio - 1) // ratio
        blocks = torch.randint(0, 900, (rows, block_topk), dtype=torch.int32)
        blocks[0, 100:] = -1
        blocks[3, ::2] = -1
        positions = torch.randint(0, 3600, (rows,), dtype=torch.int64)
        seq_lens = positions + 1 + torch.randint(0, 3, (rows,), dtype=torch.int64)
        got = torch.ops.sgl_kernel.qsa_expand_block_indices_cpu(
            blocks, positions, seq_lens, ratio, token_topk
        )
        expect = torch_expand_qsa_block_indices(
            blocks, positions, seq_lens, ratio, token_topk
        )
        self.assertTrue(torch.equal(got, expect))
        got_i32 = torch.ops.sgl_kernel.qsa_expand_block_indices_cpu(
            blocks, positions.int(), seq_lens.int(), ratio, token_topk
        )
        self.assertTrue(torch.equal(got_i32, expect))


class TestGroupedGemmaRMSNorm(CustomTestCase):
    def test_matches_torch_reference(self):
        rows, groups, group_size, eps = 5, 4, 2560, 1e-6
        x = torch.randn(rows, groups * group_size, dtype=torch.bfloat16) * 3
        weight = torch.randn(groups * group_size) * 0.1
        out = torch.ops.sgl_kernel.grouped_gemma_rmsnorm_cpu(x, weight, group_size, eps)
        xg = x.float().reshape(rows, groups, group_size)
        ref = xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + eps)
        ref = (ref.flatten(-2) * (1.0 + weight)).to(torch.bfloat16)
        torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=1e-2)

    def test_odd_group_size_tail(self):
        x = torch.randn(3, 2 * 75, dtype=torch.float16)
        weight = torch.randn(150)
        out = torch.ops.sgl_kernel.grouped_gemma_rmsnorm_cpu(x, weight, 75, 1e-6)
        xg = x.float().reshape(3, 2, 75)
        ref = (xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + 1e-6)).flatten(-2)
        ref = (ref * (1.0 + weight)).to(torch.float16)
        torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)

    def test_same_dtype_weight(self):
        for group_size in (2560, 75):
            x = torch.randn(3, 2 * group_size, dtype=torch.bfloat16)
            weight = (torch.randn(2 * group_size) * 0.1).to(torch.bfloat16)
            out = torch.ops.sgl_kernel.grouped_gemma_rmsnorm_cpu(
                x, weight, group_size, 1e-6
            )
            ref = torch.ops.sgl_kernel.grouped_gemma_rmsnorm_cpu(
                x, weight.float(), group_size, 1e-6
            )
            torch.testing.assert_close(out, ref, atol=0, rtol=0)


class TestCompileFakeOps(CustomTestCase):
    def test_fake_shapes_match_real(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        from sglang.srt.model_executor.cpu_graph_runner import register_fake_ops

        register_fake_ops(1)
        op = torch.ops.sgl_kernel
        cases = [
            (
                op.qsa_topk_cpu,
                (
                    torch.randn(3, 100),
                    torch.zeros(3, dtype=torch.int32),
                    torch.full((3,), 100, dtype=torch.int32),
                    16,
                ),
            ),
            (
                op.qsa_expand_block_indices_cpu,
                (
                    torch.randint(0, 5, (3, 8), dtype=torch.int32),
                    torch.arange(3),
                    torch.full((3,), 50, dtype=torch.int32),
                    4,
                    32,
                ),
            ),
            (
                op.qsa_sparse_attention_cpu,
                (
                    torch.randn(2, 4, 256, dtype=torch.bfloat16),
                    torch.randint(0, 255, (10, 1, 144), dtype=torch.uint8),
                    torch.randint(0, 255, (10, 1, 144), dtype=torch.uint8),
                    torch.zeros(2, 8, dtype=torch.int32),
                    0.1,
                ),
            ),
        ]
        for fn, args in cases:
            real = fn(*args)
            with FakeTensorMode(allow_non_fake_inputs=True):
                fake = fn(*[a.clone() if torch.is_tensor(a) else a for a in args])
            self.assertEqual(real.shape, fake.shape)
            self.assertEqual(real.dtype, fake.dtype)


class TestKVFP4RoundTrip(CustomTestCase):
    def test_matches_torch_fake_quant_bitwise(self):
        from sglang.kernels.ops.quantization.fp4_fake_quant import (
            fake_quant_compressed_kv,
        )

        torch.manual_seed(0)
        x = torch.randn(37, 512) * torch.logspace(-6, 3, 37).unsqueeze(1)
        x[3] = 0.0
        x[5, :16] = 1e-12
        x[6, 16:32] = 5000.0
        x[7, ::5] = -0.0
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            xd = x.to(dtype)
            out = torch.ops.sgl_kernel.kv_fp4_round_trip_cpu(xd)
            ref = fake_quant_compressed_kv(xd)
            self.assertEqual(out.dtype, dtype)
            # Compare bits so that -0 vs +0 also counts as a mismatch.
            bits = torch.int32 if dtype == torch.float32 else torch.int16
            self.assertTrue(torch.equal(out.view(bits), ref.view(bits)), dtype)


if __name__ == "__main__":
    unittest.main()
