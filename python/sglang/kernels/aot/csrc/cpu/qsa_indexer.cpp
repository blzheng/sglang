#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "common.h"
#include "vec.h"

namespace {

inline float score_or_lowest(float x) {
  return std::isnan(x) ? -std::numeric_limits<float>::infinity() : x;
}

inline int64_t floor_div(int64_t a, int64_t b) {
  int64_t q = a / b;
  return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}

}  // anonymous namespace

/**
 * \brief Per-row top-k over the window logits[row, start : start + length].
 * \param logits  [rows, width] fp32, last dim contiguous.
 * \param starts  [rows] int32 window starts.
 * \param lengths [rows] int32 window lengths; start + length must not exceed width.
 * \param topk    Number of entries to keep.
 * \return [rows, topk] int32 indices relative to each row's start, in ascending order, with -1
 *         padding when a window has fewer than topk entries. Ties go to the lower index.
 */
at::Tensor qsa_topk_cpu(at::Tensor& logits, at::Tensor& starts, at::Tensor& lengths, int64_t topk) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(logits);
  CHECK_DIM(2, logits);
  TORCH_CHECK(logits.scalar_type() == at::kFloat, "qsa_topk: logits must be float32");
  TORCH_CHECK(
      starts.scalar_type() == at::kInt && lengths.scalar_type() == at::kInt, "qsa_topk: starts/lengths must be int32");
  TORCH_CHECK(topk > 0, "qsa_topk: topk must be positive");
  const int64_t rows = logits.size(0);
  const int64_t width = logits.size(1);
  const int64_t row_stride = logits.stride(0);
  CHECK_EQ(starts.numel(), rows);
  CHECK_EQ(lengths.numel(), rows);
  at::Tensor starts_c = starts.contiguous();
  at::Tensor lengths_c = lengths.contiguous();

  auto output = at::full({rows, topk}, -1, logits.options().dtype(at::kInt));
  const float* lg = logits.data_ptr<float>();
  const int* st = starts_c.data_ptr<int>();
  const int* ln = lengths_c.data_ptr<int>();
  int* out = output.data_ptr<int>();

  at::parallel_for(0, rows, 1, [&](int64_t begin, int64_t end) {
    std::vector<int> idx;
    for (int64_t r = begin; r < end; ++r) {
      const int64_t length = ln[r];
      if (length <= 0) continue;
      TORCH_CHECK(st[r] >= 0 && st[r] + length <= width, "qsa_topk: window out of range");
      const float* row = lg + r * row_stride + st[r];
      int* o = out + r * topk;
      if (length <= topk) {
        std::iota(o, o + length, 0);
        continue;
      }
      idx.resize(length);
      std::iota(idx.begin(), idx.end(), 0);
      auto better = [row](int a, int b) {
        const float x = score_or_lowest(row[a]);
        const float y = score_or_lowest(row[b]);
        return x > y || (x == y && a < b);
      };
      std::nth_element(idx.begin(), idx.begin() + topk, idx.end(), better);
      std::sort(idx.begin(), idx.begin() + topk);
      std::copy(idx.begin(), idx.begin() + topk, o);
    }
  });
  return output;
}

/**
 * \brief Expand compressed block indices into logical token indices plus the partial tail block.
 * \param block_indices   [rows, ceil(token_topk / ratio)] int32 block ids, -1 = unused.
 * \param query_positions [rows] int64 logical position of each query token.
 * \param seq_lens        [rows] int64 logical sequence length of each query's request.
 * \param compress_ratio  Tokens per compressed block.
 * \param token_topk      Maximum number of tokens taken from the selected blocks.
 * \return [rows, token_topk + ratio - 1] int32; valid entries first (in selection order, then the
 *         tail tokens of the query's open block), -1 padding after them.
 */
at::Tensor qsa_expand_block_indices_cpu(
    at::Tensor& block_indices,
    at::Tensor& query_positions,
    at::Tensor& seq_lens,
    int64_t compress_ratio,
    int64_t token_topk) {
  CHECK_INPUT(block_indices);
  CHECK_DIM(2, block_indices);
  TORCH_CHECK(block_indices.scalar_type() == at::kInt, "qsa_expand: block_indices must be int32");
  TORCH_CHECK(compress_ratio > 0 && token_topk > 0, "qsa_expand: invalid ratio/token_topk");
  const int64_t rows = block_indices.size(0);
  const int64_t block_topk = block_indices.size(1);
  CHECK_EQ(block_topk, (token_topk + compress_ratio - 1) / compress_ratio);
  CHECK_EQ(query_positions.numel(), rows);
  CHECK_EQ(seq_lens.numel(), rows);
  at::Tensor qpos = query_positions.to(at::kLong).contiguous();
  at::Tensor slen = seq_lens.to(at::kLong).contiguous();

  const int64_t final_topk = token_topk + compress_ratio - 1;
  auto output = at::full({rows, final_topk}, -1, block_indices.options());
  const int* blocks = block_indices.data_ptr<int>();
  const int64_t* qp = qpos.data_ptr<int64_t>();
  const int64_t* sl = slen.data_ptr<int64_t>();
  int* out = output.data_ptr<int>();

  at::parallel_for(0, rows, 16, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int* b = blocks + r * block_topk;
      int* o = out + r * final_topk;
      const int64_t seq_len = sl[r];
      int64_t n = 0;
      for (int64_t c = 0; c < token_topk; ++c) {
        const int64_t blk = b[c / compress_ratio];
        if (blk < 0) continue;
        const int64_t tok = blk * compress_ratio + c % compress_ratio;
        if (tok < seq_len) o[n++] = static_cast<int>(tok);
      }
      const int64_t visible = qp[r] + 1;
      const int64_t tail_start = floor_div(visible, compress_ratio) * compress_ratio;
      const int64_t tail_count = visible - tail_start;
      for (int64_t j = 0; j < compress_ratio - 1 && j < tail_count; ++j) {
        const int64_t tok = tail_start + j;
        if (tok >= 0 && tok < seq_len) o[n++] = static_cast<int>(tok);
      }
    }
  });
  return output;
}

/**
 * \brief Fused MQA prefill logits: logits[r, n] = sum_h relu(q[r, h] . k[n]) / divisor for n in
 *        [row_starts[r], row_ends[r]), -inf elsewhere. Matches the torch reference (fp32 math) without
 *        materializing the [rows, keys, heads] score tensor.
 * \param q [rows, heads, dim] bf16/fp16/fp32.  \param k [keys, 1, dim], same dtype family.
 * \return [rows, keys] fp32.
 */
at::Tensor qsa_mqa_prefill_cpu(
    at::Tensor& q, at::Tensor& k, at::Tensor& row_starts, at::Tensor& row_ends, double divisor) {
  CHECK_DIM(3, q);
  CHECK_DIM(3, k);
  TORCH_CHECK(k.size(1) == 1 && k.size(2) == q.size(2), "qsa_mqa_prefill_cpu: k must be [keys, 1, dim]");
  const int64_t rows = q.size(0), heads = q.size(1), dim = q.size(2), keys = k.size(0);
  at::Tensor qf = q.to(at::kFloat).contiguous();
  at::Tensor kf = k.select(1, 0).to(at::kFloat).contiguous();
  at::Tensor starts = row_starts.to(at::kInt).contiguous();
  at::Tensor ends = row_ends.to(at::kInt).contiguous();
  TORCH_CHECK(starts.numel() == rows && ends.numel() == rows, "qsa_mqa_prefill_cpu: bad row bounds");
  auto logits = at::empty({rows, keys}, qf.options());
  if (rows == 0 || keys == 0) {
    return logits.fill_(-std::numeric_limits<float>::infinity());
  }
  const float* qp = qf.data_ptr<float>();
  const float* kp = kf.data_ptr<float>();
  const int* sp = starts.data_ptr<int>();
  const int* ep = ends.data_ptr<int>();
  float* out = logits.data_ptr<float>();
  const float div = static_cast<float>(divisor);
  const float neg_inf = -std::numeric_limits<float>::infinity();
  using Vec = at::vec::Vectorized<float>;
  TORCH_CHECK(dim % Vec::size() == 0, "qsa_mqa_prefill_cpu: dim must be a multiple of the vector width");
  const int64_t nvec = dim / Vec::size();
  auto run = [&](auto h_tag) {
    constexpr int H = decltype(h_tag)::value;
    at::parallel_for(0, rows, 0, [&](int64_t begin, int64_t end) {
      for (int64_t r = begin; r < end; ++r) {
        const int64_t s = std::max<int64_t>(0, sp[r]), e = std::min<int64_t>(keys, ep[r]);
        float* o = out + r * keys;
        const float* qr = qp + r * H * dim;
        for (int64_t n = 0; n < std::min(s, keys); ++n) {
          o[n] = neg_inf;
        }
        for (int64_t n = std::max<int64_t>(e, 0); n < keys; ++n) {
          o[n] = neg_inf;
        }
        auto finish = [&](Vec (&acc)[H]) {
          float sum = 0.f;
          for (int h = 0; h < H; ++h) {
            sum += std::max(at::vec::vec_reduce_all([](Vec a, Vec b) { return a + b; }, acc[h]), 0.f);
          }
          return sum / div;
        };
        int64_t n = s;
        for (; n + 2 <= e; n += 2) {
          const float* k0 = kp + n * dim;
          const float* k1 = k0 + dim;
          Vec a0[H], a1[H];
          for (int h = 0; h < H; ++h) {
            a0[h] = Vec(0.f);
            a1[h] = Vec(0.f);
          }
          for (int64_t j = 0; j < nvec; ++j) {
            const Vec kv0 = Vec::loadu(k0 + j * Vec::size());
            const Vec kv1 = Vec::loadu(k1 + j * Vec::size());
            for (int h = 0; h < H; ++h) {
              const Vec qv = Vec::loadu(qr + h * dim + j * Vec::size());
              a0[h] = at::vec::fmadd(qv, kv0, a0[h]);
              a1[h] = at::vec::fmadd(qv, kv1, a1[h]);
            }
          }
          o[n] = finish(a0);
          o[n + 1] = finish(a1);
        }
        for (; n < e; ++n) {
          const float* k0 = kp + n * dim;
          Vec a0[H];
          for (int h = 0; h < H; ++h) {
            a0[h] = Vec(0.f);
          }
          for (int64_t j = 0; j < nvec; ++j) {
            const Vec kv0 = Vec::loadu(k0 + j * Vec::size());
            for (int h = 0; h < H; ++h) {
              a0[h] = at::vec::fmadd(Vec::loadu(qr + h * dim + j * Vec::size()), kv0, a0[h]);
            }
          }
          o[n] = finish(a0);
        }
      }
    });
  };
  if (heads == 4) {
    run(std::integral_constant<int, 4>{});
  } else if (heads == 8) {
    run(std::integral_constant<int, 8>{});
  } else if (heads == 2) {
    run(std::integral_constant<int, 2>{});
  } else if (heads == 1) {
    run(std::integral_constant<int, 1>{});
  } else {
    TORCH_CHECK(false, "qsa_mqa_prefill_cpu: unsupported head count ", heads);
  }
  return logits;
}

/**
 * \brief Map logical top-k token positions to physical KV slots:
 *        out[r, j] = table[seq_ids[r], logical[r, j]] if 0 <= logical < seq_lens[seq_ids[r]], else -1.
 * \param logical [rows, topk] int32/int64.  \param seq_ids [rows] int64.  \param seq_lens [batch] int32/int64.
 * \param table [batch, width] int32/int64 (last dim contiguous).
 * \return [rows, topk] int32.
 */
at::Tensor qsa_logical_to_physical_cpu(
    at::Tensor& logical, at::Tensor& seq_ids, at::Tensor& seq_lens, at::Tensor& table) {
  CHECK_INPUT(logical);
  CHECK_DIM(2, logical);
  CHECK_DIM(2, table);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(table);
  const int64_t rows = logical.size(0), topk = logical.size(1), width = table.size(1);
  TORCH_CHECK(seq_ids.numel() == rows, "qsa_logical_to_physical_cpu: seq_ids must have one entry per row");
  at::Tensor ids = seq_ids.to(at::kLong).contiguous();
  at::Tensor lens = seq_lens.to(at::kLong).contiguous();
  auto out = at::empty({rows, topk}, logical.options().dtype(at::kInt));
  const int64_t* idp = ids.data_ptr<int64_t>();
  const int64_t* lp = lens.data_ptr<int64_t>();
  const int64_t table_stride = table.stride(0);
  AT_DISPATCH_INDEX_TYPES(logical.scalar_type(), "qsa_l2p_logical", [&] {
    using logical_t = index_t;
    AT_DISPATCH_INDEX_TYPES(table.scalar_type(), "qsa_l2p_table", [&] {
      using table_t = index_t;
      const logical_t* src = logical.data_ptr<logical_t>();
      const table_t* tp = table.data_ptr<table_t>();
      int32_t* dst = out.data_ptr<int32_t>();
      at::parallel_for(0, rows, 0, [&](int64_t begin, int64_t end) {
        for (int64_t r = begin; r < end; ++r) {
          const table_t* trow = tp + idp[r] * table_stride;
          const int64_t len = lp[idp[r]];
          for (int64_t j = 0; j < topk; ++j) {
            const int64_t l = src[r * topk + j];
            dst[r * topk + j] = (l >= 0 && l < len && l < width) ? static_cast<int32_t>(trow[l]) : -1;
          }
        }
      });
    });
  });
  return out;
}
