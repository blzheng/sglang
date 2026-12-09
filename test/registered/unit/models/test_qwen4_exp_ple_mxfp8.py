"""MXFP8 (fp8 e4m3 + E8M0 group-32 scales) PLE table of Qwen4-Exp.

Covers the table detection from the compressed-tensors target map, the
dequantizing lookup (single rank and a TP shard that masks foreign rows), and
the checkpoint loader copying `shard_N.weight` / `shard_N.weight_scale` rows
into the right local rows.
"""

import types
import unittest
from unittest import mock

import torch
import torch.nn as nn
from compressed_tensors.quantization import QuantizationType

from sglang.srt.layers import vocab_parallel_embedding as vpe
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.models import qwen4_exp
from sglang.srt.models.qwen4_exp import (
    MXFP8_GROUP_SIZE,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpMxfp8Embedding,
    Qwen4ExpNGramEmbedding,
    _ple_table_is_mxfp8,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PREFIX = "model.layers.1.ple.ple_embedding.ngram_embedding"
DIM = 64


def _ct_config(
    prefix, type_=QuantizationType.FLOAT, num_bits=8, group_size=32, scale_dtype=None
):
    weights = types.SimpleNamespace(
        type=type_, num_bits=num_bits, group_size=group_size, scale_dtype=scale_dtype
    )
    config = mock.Mock(spec=CompressedTensorsConfig)
    config.target_scheme_map = {prefix: {"weights": weights}}
    return config


def _tp_embedding(vocab, tp_rank=0, tp_size=1, dim=DIM):
    group = types.SimpleNamespace(tp_rank=tp_rank, tp_size=tp_size)
    with (
        mock.patch.object(vpe, "get_parallel", return_value=group),
        mock.patch.object(vpe, "_resolve_linear_group", return_value=None),
    ):
        return Qwen4ExpMxfp8Embedding(
            vocab,
            dim,
            params_dtype=torch.float8_e4m3fn,
            output_dtype=torch.bfloat16,
            padding_size=1,
        )


def _random_table(rows, dim=DIM):
    values = (torch.randn(rows, dim) * 4).to(torch.float8_e4m3fn)
    scales = torch.randint(120, 135, (rows, dim // MXFP8_GROUP_SIZE), dtype=torch.uint8)
    return values, scales


def _dequant_reference(values, scales):
    grouped = values.float().reshape(values.shape[0], -1, MXFP8_GROUP_SIZE)
    factor = torch.pow(2.0, scales.float() - 127).unsqueeze(-1)
    return (grouped * factor).reshape(values.shape)


class TestPleTableIsMxfp8(CustomTestCase):
    def test_group32_fp8_target_is_mxfp8(self):
        self.assertTrue(_ple_table_is_mxfp8(_ct_config(PREFIX), PREFIX))

    def test_declared_scale_dtype_must_be_e8m0(self):
        e8m0 = _ct_config(PREFIX, scale_dtype=torch.float8_e8m0fnu)
        self.assertTrue(_ple_table_is_mxfp8(e8m0, PREFIX))
        raw_e8m0 = _ct_config(PREFIX, scale_dtype=torch.uint8)
        self.assertTrue(_ple_table_is_mxfp8(raw_e8m0, PREFIX))
        bf16 = _ct_config(PREFIX, scale_dtype=torch.bfloat16)
        self.assertFalse(_ple_table_is_mxfp8(bf16, PREFIX))

    def test_other_group_size_is_not(self):
        config = _ct_config(PREFIX, group_size=128)
        self.assertFalse(_ple_table_is_mxfp8(config, PREFIX))

    def test_other_bits_or_type_is_not(self):
        self.assertFalse(_ple_table_is_mxfp8(_ct_config(PREFIX, num_bits=4), PREFIX))
        self.assertFalse(
            _ple_table_is_mxfp8(_ct_config(PREFIX, type_=QuantizationType.INT), PREFIX)
        )

    def test_regex_and_suffix_targets_match(self):
        self.assertTrue(
            _ple_table_is_mxfp8(
                _ct_config("re:.*ple_embedding.*ngram_embedding"), PREFIX
            )
        )
        self.assertTrue(_ple_table_is_mxfp8(_ct_config("ngram_embedding"), PREFIX))

    def test_ignored_prefix_is_not(self):
        config = _ct_config("re:.*ngram_embedding")
        config.ignore = [PREFIX]
        self.assertFalse(_ple_table_is_mxfp8(config, PREFIX))

    def test_shard_level_targets_and_ignores(self):
        exact = _ct_config(f"{PREFIX}.shard_0")
        exact.target_scheme_map.update(
            {
                f"{PREFIX}.shard_{i}": exact.target_scheme_map[f"{PREFIX}.shard_0"]
                for i in range(1, 4)
            }
        )
        self.assertTrue(_ple_table_is_mxfp8(exact, PREFIX, 4))
        anchored = _ct_config(r"re:.*ngram_embedding\.shard_\d+$")
        self.assertTrue(_ple_table_is_mxfp8(anchored, PREFIX, 4))
        anchored.ignore = [f"{PREFIX}.shard_2"]
        with self.assertRaises(ValueError):
            _ple_table_is_mxfp8(anchored, PREFIX, 4)
        anchored.ignore = [f"re:.*ngram_embedding\\.shard_\\d+$"]
        self.assertFalse(_ple_table_is_mxfp8(anchored, PREFIX, 4))

    def test_untargeted_prefix_is_not(self):
        self.assertFalse(_ple_table_is_mxfp8(_ct_config("other.prefix"), PREFIX))

    def test_no_or_foreign_quant_config_is_not(self):
        self.assertFalse(_ple_table_is_mxfp8(None, PREFIX))
        self.assertFalse(_ple_table_is_mxfp8(mock.Mock(), PREFIX))


class TestMxfp8Embedding(CustomTestCase):
    def test_scale_buffer_defaults_to_unit_scale(self):
        emb = _tp_embedding(8)
        self.assertEqual(emb.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(emb.weight_scale.shape), (8, DIM // MXFP8_GROUP_SIZE))
        self.assertTrue(bool((emb.weight_scale == 127).all()))

    def test_dim_must_be_a_multiple_of_the_group(self):
        with self.assertRaises(ValueError):
            _tp_embedding(8, dim=48)

    def test_lookup_matches_dequantized_reference(self):
        torch.manual_seed(0)
        emb = _tp_embedding(16)
        values, scales = _random_table(16)
        emb.weight.data.copy_(values)
        emb.weight_scale.copy_(scales)
        ids = torch.tensor([[0, 5, 15], [3, 3, 9]])
        out = emb._embed_local_shard(ids)
        self.assertEqual(out.dtype, torch.bfloat16)
        expected = _dequant_reference(values, scales)[ids].to(torch.bfloat16)
        self.assertTrue(torch.equal(out, expected))

    def test_tp_shard_zeroes_rows_owned_by_other_ranks(self):
        torch.manual_seed(1)
        emb = _tp_embedding(16, tp_rank=1, tp_size=2)
        self.assertEqual(emb.shard_indices.org_vocab_start_index, 8)
        values, scales = _random_table(8)
        emb.weight.data.copy_(values)
        emb.weight_scale.copy_(scales)
        ids = torch.tensor([1, 8, 15])
        with (
            mock.patch.object(qwen4_exp, "get_parallel"),
            mock.patch.object(qwen4_exp, "use_symmetric_memory") as symm,
        ):
            out = emb._embed_local_shard(ids)
        # The bf16 output is the all-reduce input, so it is allocated in the pool.
        symm.assert_called_once()
        reference = _dequant_reference(values, scales).to(torch.bfloat16)
        self.assertTrue(bool((out[0] == 0).all()))
        self.assertTrue(torch.equal(out[1], reference[0]))
        self.assertTrue(torch.equal(out[2], reference[7]))


class _LoaderHarness(nn.Module):
    """The slice of Qwen4ExpForConditionalGeneration that load_weights touches."""

    load_weights = Qwen4ExpForConditionalGeneration.load_weights

    def __init__(self, embedding, num_sync_shards):
        super().__init__()
        self.ple = Qwen4ExpNGramEmbedding.__new__(Qwen4ExpNGramEmbedding)
        nn.Module.__init__(self.ple)
        self.ple.ngram_embedding = embedding
        self.config = types.SimpleNamespace(
            num_experts=None,
            tie_word_embeddings=False,
            encoder_only=False,
            split_ngram_parts=num_sync_shards,
        )
        self.language_model_only = False
        self.start_layer = 0
        self.end_layer = 1000
        self.pp_group = types.SimpleNamespace(is_last_rank=True)

    def named_modules(self, *args, **kwargs):
        return iter([("model.layers.1.ple.ple_embedding", self.ple)])

    def _load_qwen4_exp_ple_buffer(self, *args):
        return False


class TestMxfp8ShardLoader(CustomTestCase):
    def _name(self, shard, scale=False):
        suffix = "weight_scale" if scale else "weight"
        return f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.{suffix}"

    def _load(self, harness, shard, values, scales):
        return harness.load_weights(
            [(self._name(shard), values), (self._name(shard, True), scales)]
        )

    def test_scale_dtypes_are_checked_before_copy(self):
        values, scales = _random_table(8)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                harness = _LoaderHarness(_tp_embedding(8), 1)
                with self.assertRaisesRegex(
                    ValueError, "shard_0.weight_scale.*expected"
                ):
                    self._load(harness, 0, values, scales.to(dtype))
                self.assertTrue(
                    torch.all(harness.ple.ngram_embedding.weight_scale == 127)
                )

    def test_weight_dtypes_are_checked_before_copy(self):
        _, scales = _random_table(8)
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float8_e5m2):
            with self.subTest(dtype=dtype):
                harness = _LoaderHarness(_tp_embedding(8), 1)
                values = torch.ones((8, DIM), dtype=dtype)
                with self.assertRaisesRegex(ValueError, "shard_0.weight.*expected"):
                    self._load(harness, 0, values, scales)

    def test_malformed_tensor_shapes_are_rejected(self):
        values, scales = _random_table(8)
        for name, tensor, expected in (
            (self._name(0), values.flatten(), "64"),
            (self._name(0), values[:, :32], "64"),
            (self._name(0, True), scales.flatten(), "2"),
            (self._name(0, True), scales[:, :1], "2"),
        ):
            with self.subTest(name=name, shape=tensor.shape):
                harness = _LoaderHarness(_tp_embedding(8), 1)
                with self.assertRaisesRegex(
                    ValueError, f"Invalid shape.*expected.*{expected}"
                ):
                    harness.load_weights([(name, tensor)])

    def test_row_mismatch_is_rejected_in_either_order(self):
        values, scales = _random_table(8)
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                harness = _LoaderHarness(_tp_embedding(8), 1)
                weights = [
                    (self._name(0), values),
                    (self._name(0, True), scales[:7]),
                ]
                with self.assertRaisesRegex(ValueError, "row mismatch.*shard_0"):
                    harness.load_weights(reversed(weights) if reverse else weights)

    def test_missing_shard_pair_is_rejected(self):
        values, scales = _random_table(8)
        for name, tensor, missing in (
            (self._name(0), values, "weight_scale"),
            (self._name(0, True), scales, "weight"),
        ):
            with self.subTest(name=name):
                harness = _LoaderHarness(_tp_embedding(8), 1)
                with self.assertRaisesRegex(
                    ValueError, f"Missing MXFP8 PLE {missing}.*shard_0"
                ):
                    harness.load_weights([(name, tensor)])

    def test_invalid_shard_bounds_are_rejected(self):
        values, _ = _random_table(8)
        for shard, tensor in (
            (1, values),
            (0, values[:0]),
            (0, torch.cat([values, values[:1]])),
        ):
            with self.subTest(shard=shard, rows=tensor.shape[0]):
                harness = _LoaderHarness(_tp_embedding(8), 1)
                with self.assertRaisesRegex(ValueError, "Invalid row range.*shard_"):
                    harness.load_weights([(self._name(shard), tensor)])

    def test_empty_or_other_pipeline_stage_load_is_allowed(self):
        harness = _LoaderHarness(_tp_embedding(8), 1)
        harness.end_layer = 1
        values, scales = _random_table(8)
        self.assertEqual(harness.load_weights([]), set())
        self.assertEqual(self._load(harness, 0, values, scales), set())

    def test_non_mxfp8_embedding_keeps_ordinary_conversion(self):
        group = types.SimpleNamespace(tp_rank=0, tp_size=1)
        with (
            mock.patch.object(vpe, "get_parallel", return_value=group),
            mock.patch.object(vpe, "_resolve_linear_group", return_value=None),
        ):
            emb = vpe.VocabParallelEmbedding(
                8, DIM, params_dtype=torch.bfloat16, padding_size=1
            )
        values = torch.randn(8, DIM, dtype=torch.float32)
        _LoaderHarness(emb, 1).load_weights([(self._name(0), values)])
        self.assertTrue(torch.equal(emb.weight, values.to(torch.bfloat16)))

    def test_weight_and_scale_can_arrive_in_any_order(self):
        values, scales = _random_table(8)
        harness = _LoaderHarness(_tp_embedding(8), 2)
        weights = [
            (self._name(1, True), scales[4:]),
            (self._name(0), values[:4]),
            (self._name(1), values[4:]),
            (self._name(0, True), scales[:4]),
        ]
        harness.load_weights(iter(weights))
        emb = harness.ple.ngram_embedding
        self.assertTrue(torch.equal(emb.weight_scale, scales))
        torch.testing.assert_close(
            emb._embed_local_shard(torch.tensor([0, 7])),
            _dequant_reference(values, scales)[[0, 7]].to(torch.bfloat16),
        )

    def test_shards_land_in_their_rows_with_their_scales(self):
        torch.manual_seed(2)
        vocab, num_shards = 16, 4
        values, scales = _random_table(vocab)
        harness = _LoaderHarness(_tp_embedding(vocab), num_shards)
        rows = vocab // num_shards
        loaded = set()
        # Out of order: row placement must come from the shard index.
        for shard in (2, 0, 3, 1):
            rows_slice = slice(shard * rows, (shard + 1) * rows)
            loaded |= self._load(harness, shard, values[rows_slice], scales[rows_slice])
        emb = harness.ple.ngram_embedding
        self.assertTrue(
            torch.equal(emb.weight.data.view(torch.uint8), values.view(torch.uint8))
        )
        self.assertTrue(torch.equal(emb.weight_scale, scales))
        self.assertEqual(
            loaded,
            {f"{PREFIX}.weight", f"{PREFIX}.weight_scale"},
        )

    def test_scale_shards_do_not_trigger_the_fp8_downcast_warning(self):
        values, scales = _random_table(8)
        harness = _LoaderHarness(_tp_embedding(8), 1)
        with self.assertNoLogs(level="WARNING"):
            self._load(harness, 0, values, scales)

    def test_native_e8m0_scale_bytes_are_preserved(self):
        values = torch.ones((8, DIM), dtype=torch.float8_e4m3fn)
        scales = torch.full((8, DIM // MXFP8_GROUP_SIZE), 127, dtype=torch.uint8)
        harness = _LoaderHarness(_tp_embedding(8), 2)
        for shard in range(2):
            rows = slice(shard * 4, (shard + 1) * 4)
            self._load(
                harness, shard, values[rows], scales[rows].view(torch.float8_e8m0fnu)
            )
        emb = harness.ple.ngram_embedding
        self.assertTrue(torch.equal(emb.weight_scale, scales))
        self.assertTrue(
            torch.equal(
                emb._embed_local_shard(torch.tensor([0, 7])),
                torch.ones((2, DIM), dtype=torch.bfloat16),
            )
        )

    def test_tp_rank_keeps_only_its_rows(self):
        torch.manual_seed(3)
        vocab, num_shards = 16, 2
        values, scales = _random_table(vocab)
        harness = _LoaderHarness(_tp_embedding(vocab, tp_rank=1, tp_size=2), num_shards)
        for shard in range(num_shards):
            rows_slice = slice(shard * 8, (shard + 1) * 8)
            self._load(harness, shard, values[rows_slice], scales[rows_slice])
        emb = harness.ple.ngram_embedding
        self.assertTrue(
            torch.equal(emb.weight.data.view(torch.uint8), values[8:].view(torch.uint8))
        )
        self.assertTrue(torch.equal(emb.weight_scale, scales[8:]))

    def test_short_last_shard_is_loaded_partially(self):
        torch.manual_seed(4)
        vocab, num_shards = 10, 4  # shard rows are ceil(10 / 4) = 3, last has 1
        values, scales = _random_table(vocab)
        harness = _LoaderHarness(_tp_embedding(vocab), num_shards)
        for shard, (start, end) in enumerate([(0, 3), (3, 6), (6, 9), (9, 10)]):
            self._load(harness, shard, values[start:end], scales[start:end])
        emb = harness.ple.ngram_embedding
        self.assertTrue(
            torch.equal(
                emb.weight.data[:vocab].view(torch.uint8), values.view(torch.uint8)
            )
        )
        self.assertTrue(torch.equal(emb.weight_scale[:vocab], scales))


if __name__ == "__main__":
    unittest.main()
