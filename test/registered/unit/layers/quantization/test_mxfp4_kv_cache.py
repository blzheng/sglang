import unittest

import torch

from sglang.kernels.ops.quantization.mxfp4_kv_cache import (
    MXFP4_KV_ROW_BYTES,
    dequantize_kv_mxfp4,
    quantize_kv_mxfp4_reference,
    store_kv_mxfp4,
)
from sglang.srt.layers.attention.qsa.kernel import (
    qsa_sparse_attention,
    qsa_sparse_attention_chunked,
)
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    MXFP4KVCacheMethod,
    get_kv_cache_quant_method,
    resolve_kv_cache_quant,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


class TestMXFP4KVCacheRows(CustomTestCase):
    """The 144-byte OCP MXFP4 row deepklox's QSA kernel reads."""

    def test_layout_and_exact_values(self):
        # Group g holds +/- the E2M1 grid times 2**(g - 3), so every value is
        # exactly representable and group g's scale code is 127 + g - 3.
        groups = []
        for g in range(8):
            grid = torch.cat((_E2M1, -_E2M1, _E2M1, -_E2M1))
            groups.append(grid * 2.0 ** (g - 3))
        x = torch.stack(groups).reshape(1, 256).to(torch.bfloat16)
        rows = quantize_kv_mxfp4_reference(x)
        self.assertEqual(rows.shape, (1, MXFP4_KV_ROW_BYTES))
        self.assertEqual(rows.dtype, torch.uint8)
        self.assertEqual(rows[0, 128:136].tolist(), [124 + g for g in range(8)])
        self.assertTrue(torch.all(rows[0, 136:] == 0))
        # Element 0 (+0) in the low nibble, element 1 (+0.5 -> code 1) high.
        self.assertEqual(int(rows[0, 0]), 0x10)
        torch.testing.assert_close(dequantize_kv_mxfp4(rows), x, atol=0, rtol=0)

    def test_round_half_to_even_and_zero_group(self):
        # Scale 1 (amax 6): ties between E2M1 neighbours go to the even code.
        values = torch.zeros(256)
        values[:8] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
        values[32:] = 0.0  # groups 1..7 are all zero
        rows = quantize_kv_mxfp4_reference(values.to(torch.bfloat16)[None])
        out = dequantize_kv_mxfp4(rows, torch.float32)[0]
        torch.testing.assert_close(
            out[:8], torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0])
        )
        self.assertEqual(rows[0, 129:136].tolist(), [0] * 7)
        self.assertTrue(torch.all(out[32:] == 0))

    def test_round_trip_error_is_bounded(self):
        torch.manual_seed(0)
        x = torch.randn(64, 2, 256, dtype=torch.bfloat16) * 3
        out = dequantize_kv_mxfp4(quantize_kv_mxfp4_reference(x), torch.float32)
        groups = x.float().reshape(64, 2, 8, 32)
        # Each group's scale is the power of two that puts amax at <= 6, so the
        # E2M1 rounding error is at most half a step of 2 (at magnitude 4..6)
        # times scale, i.e. amax / 3.
        bound = groups.abs().amax(-1, keepdim=True) / 3
        err = (out.reshape_as(groups) - groups).abs()
        self.assertTrue(torch.all(err <= bound + 1e-6))


class TestMXFP4CpuStore(CustomTestCase):
    def test_cpu_kernel_matches_reference(self):
        import sgl_kernel  # noqa: F401

        torch.manual_seed(0)
        for dtype in (torch.bfloat16, torch.float16):
            k = (torch.randn(7, 2, 256) * 4).to(dtype)
            v = (torch.randn(7, 2, 256) * 0.1).to(dtype)
            k[1].zero_()
            loc = torch.tensor([3, 0, -1, 9, 5, 6, 1], dtype=torch.int32)
            kc = torch.full((10, 2, 144), 7, dtype=torch.uint8)
            vc = kc.clone()
            store_kv_mxfp4(k, v, loc, kc, vc)
            valid = loc >= 0
            slots = loc[valid].long()
            self.assertTrue(
                torch.equal(kc[slots], quantize_kv_mxfp4_reference(k[valid]))
            )
            self.assertTrue(
                torch.equal(vc[slots], quantize_kv_mxfp4_reference(v[valid]))
            )
            untouched = torch.tensor([2, 4, 7, 8])
            self.assertTrue((kc[untouched] == 7).all())


class TestMXFP4SparseAttentionFallback(CustomTestCase):
    def test_matches_dequantized_cache(self):
        torch.manual_seed(0)
        rows, q_heads, kv_heads, slots, topk = 9, 16, 2, 70, 11
        q = torch.randn(rows, q_heads, 256, dtype=torch.bfloat16)
        k = torch.randn(slots, kv_heads, 256, dtype=torch.bfloat16)
        v = torch.randn(slots, kv_heads, 256, dtype=torch.bfloat16)
        k_rows, v_rows = quantize_kv_mxfp4_reference(k), quantize_kv_mxfp4_reference(v)
        token_slots = torch.randint(0, slots, (rows, topk), dtype=torch.int32)
        token_slots[:, -2:] = -1
        out = qsa_sparse_attention(q, k_rows, v_rows, token_slots, 0.0625)
        ref = qsa_sparse_attention_chunked(
            q,
            dequantize_kv_mxfp4(k_rows),
            dequantize_kv_mxfp4(v_rows),
            token_slots,
            0.0625,
        )
        torch.testing.assert_close(out.float(), ref.float(), atol=2e-3, rtol=0)

    def test_cpu_kernel_multi_block_and_empty_rows(self):
        torch.manual_seed(1)
        rows, kv_heads, slots, topk = 3, 1, 700, 600
        q = torch.randn(rows, 8, 256, dtype=torch.bfloat16)
        k_rows = quantize_kv_mxfp4_reference(torch.randn(slots, kv_heads, 256))
        v_rows = quantize_kv_mxfp4_reference(torch.randn(slots, kv_heads, 256))
        token_slots = torch.randint(0, slots, (rows, topk), dtype=torch.int32)
        token_slots[0, ::3] = -1
        token_slots[2] = -1
        out = qsa_sparse_attention(q, k_rows, v_rows, token_slots, 0.0625)
        ref = qsa_sparse_attention_chunked(q, k_rows, v_rows, token_slots, 0.0625)
        torch.testing.assert_close(out.float(), ref.float(), atol=3e-3, rtol=0)
        self.assertEqual(out[2].abs().max().item(), 0.0)

    def test_cpu_kernel_many_rows_dedup_matches_row_chunks(self):
        # rows >= 64 take the dequantize-once path; row chunks below 64 take the per-row path.
        torch.manual_seed(2)
        rows, kv_heads, slots, topk = 130, 2, 900, 300
        q = torch.randn(rows, 16, 256, dtype=torch.bfloat16)
        k_rows = quantize_kv_mxfp4_reference(torch.randn(slots, kv_heads, 256))
        v_rows = quantize_kv_mxfp4_reference(torch.randn(slots, kv_heads, 256))
        token_slots = torch.randint(100, slots, (rows, topk), dtype=torch.int32)
        token_slots[::2, ::3] = -1
        token_slots[5] = -1
        out = qsa_sparse_attention(q, k_rows, v_rows, token_slots, 0.0625)
        ref = torch.cat(
            [
                qsa_sparse_attention(
                    q[i : i + 32], k_rows, v_rows, token_slots[i : i + 32], 0.0625
                )
                for i in range(0, rows, 32)
            ]
        )
        torch.testing.assert_close(out.float(), ref.float(), atol=3e-3, rtol=0)
        self.assertEqual(out[5].abs().max().item(), 0.0)

    def test_cpu_kernel_prefill_rows_match_reference(self):
        # Causal prefill rows selecting 4-token blocks plus the partial tail take the grouped AMX path.
        torch.manual_seed(3)
        rows, keys, heads, ratio, topk_blocks = 200, 1200, 8, 4, 64
        q = torch.randn(rows, heads, 256, dtype=torch.bfloat16)
        k_rows = quantize_kv_mxfp4_reference(torch.randn(keys, 1, 256))
        v_rows = quantize_kv_mxfp4_reference(torch.randn(keys, 1, 256))
        token_slots = torch.full(
            (rows, topk_blocks * ratio + ratio - 1), -1, dtype=torch.int32
        )
        for r in range(rows):
            visible = keys - rows + r + 1
            nb = visible // ratio
            blocks = torch.randperm(nb)[:topk_blocks]
            tok = (blocks[:, None] * ratio + torch.arange(ratio)).reshape(-1)
            sel = torch.cat([tok, torch.arange(nb * ratio, visible)])
            token_slots[r, : sel.numel()] = sel.int()
        token_slots[7] = -1
        out = qsa_sparse_attention(q, k_rows, v_rows, token_slots, 0.0625)
        kd = dequantize_kv_mxfp4(k_rows).float()[:, 0]
        vd = dequantize_kv_mxfp4(v_rows).float()[:, 0]
        ref = torch.zeros(rows, heads, 256)
        for r in range(rows):
            sel = token_slots[r][token_slots[r] >= 0].long()
            if sel.numel():
                p = torch.softmax(q[r].float() @ kd[sel].t() * 0.0625, -1)
                ref[r] = p @ vd[sel]
        torch.testing.assert_close(out.float(), ref, atol=3e-3, rtol=0)
        self.assertEqual(out[7].abs().max().item(), 0.0)

    def test_cpu_kernel_multi_request_rows_match_reference(self):
        # MTP verify style: 4 adjacent rows per request with overlapping slots, requests far apart in the pool.
        torch.manual_seed(4)
        reqs, per_req, heads, pool, ctx, topk = 6, 4, 8, 40000, 600, 256
        rows = reqs * per_req
        q = torch.randn(rows, heads, 256, dtype=torch.bfloat16)
        k_rows = quantize_kv_mxfp4_reference(torch.randn(pool, 1, 256))
        v_rows = quantize_kv_mxfp4_reference(torch.randn(pool, 1, 256))
        token_slots = torch.full((rows, topk), -1, dtype=torch.int32)
        for i in range(reqs):
            base = i * 6000 + 17
            shared = torch.randperm(ctx)[: topk - 40]
            for t in range(per_req):
                own = torch.randperm(ctx)[:40]
                sel = torch.cat([shared, own]).unique()
                sel = sel[torch.randperm(sel.numel())]
                token_slots[i * per_req + t, : sel.numel()] = (base + sel).int()
        token_slots[5] = -1
        out = qsa_sparse_attention(q, k_rows, v_rows, token_slots, 0.0625)
        kd = dequantize_kv_mxfp4(k_rows).float()[:, 0]
        vd = dequantize_kv_mxfp4(v_rows).float()[:, 0]
        ref = torch.zeros(rows, heads, 256)
        for r in range(rows):
            sel = token_slots[r][token_slots[r] >= 0].long()
            if sel.numel():
                p = torch.softmax(q[r].float() @ kd[sel].t() * 0.0625, -1)
                ref[r] = p @ vd[sel]
        torch.testing.assert_close(out.float(), ref, atol=3e-3, rtol=0)
        self.assertEqual(out[5].abs().max().item(), 0.0)

    def test_rejects_non_mxfp4_uint8_cache(self):
        q = torch.randn(1, 8, 256, dtype=torch.bfloat16)
        cache = torch.zeros(4, 1, 128, dtype=torch.uint8)
        slots = torch.zeros(1, 2, dtype=torch.int32)
        with self.assertRaises(ValueError):
            qsa_sparse_attention(q, cache, cache, slots)


class TestMXFP4KVCacheMethod(CustomTestCase):
    def test_registered_and_sized(self):
        self.assertEqual(resolve_kv_cache_quant("mxfp4"), "mxfp4")
        method = get_kv_cache_quant_method("mxfp4", num_layers=2)
        self.assertIsInstance(method, MXFP4KVCacheMethod)
        self.assertEqual(method.kv_storage_dtype(), torch.uint8)
        self.assertFalse(method.needs_dequant_workspace())
        buffers = method.create_buffers(10, 2, 256, 3, "cpu")
        self.assertEqual(len(buffers["k_buffer"]), 3)
        self.assertEqual(buffers["k_buffer"][0].shape, (10, 2, MXFP4_KV_ROW_BYTES))
        self.assertIsNone(buffers["k_scale_buffer"])
        # K and V, 144 bytes per head, per layer.
        self.assertEqual(method.compute_cell_size(2, 256, 3, 1), 2 * 144 * 3 * 2)

    def test_plain_reads_dequantize(self):
        x = torch.randn(5, 2, 256, dtype=torch.bfloat16)
        rows = quantize_kv_mxfp4_reference(x)
        method = MXFP4KVCacheMethod()
        torch.testing.assert_close(
            method.dequantize_kv_tensor(rows, None, 0), dequantize_kv_mxfp4(rows)
        )


if __name__ == "__main__":
    unittest.main()
