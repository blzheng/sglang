#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <vector>

#include "common.h"
#include "vec.h"

namespace {

inline int64_t floor_div(int64_t a, int64_t b) {
  int64_t q = a / b;
  return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}


template <typename T>
inline void to_float_row(const T* src, float* dst, int64_t n) {
  for (int64_t i = 0; i < n; ++i) dst[i] = static_cast<float>(src[i]);
}

// e4m3fn byte -> fp32 exactly: place sign/exponent/mantissa into fp16 fields, widen, and rescale by 2^8
// (exponent bias 15 vs 7). Valid for every finite e4m3fn value including subnormals.
template <>
inline void to_float_row<at::Float8_e4m3fn>(const at::Float8_e4m3fn* src, float* dst, int64_t n) {
  int64_t i = 0;
#if defined(__AVX512F__)
  const __m512 scale = _mm512_set1_ps(256.f);
  for (; i + 16 <= n; i += 16) {
    const __m256i h = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
    const __m256i mag = _mm256_slli_epi16(_mm256_and_si256(h, _mm256_set1_epi16(0x7f)), 7);
    const __m256i sign = _mm256_slli_epi16(_mm256_and_si256(h, _mm256_set1_epi16(0x80)), 8);
    _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_cvtph_ps(_mm256_or_si256(mag, sign)), scale));
  }
#endif
  for (; i < n; ++i) dst[i] = static_cast<float>(src[i]);
}

// sum_h max(q[h] . k, 0) for H query heads against one key row (dim is a multiple of 16).
template <int H>
inline float relu_dot_sum(const float* q, const float* k, int64_t dim) {
  float sum = 0.f;
#if defined(__AVX512F__)
  __m512 acc[H];
  for (int h = 0; h < H; ++h) acc[h] = _mm512_setzero_ps();
  for (int64_t j = 0; j < dim; j += 16) {
    const __m512 kv = _mm512_loadu_ps(k + j);
    for (int h = 0; h < H; ++h) acc[h] = _mm512_fmadd_ps(_mm512_loadu_ps(q + h * dim + j), kv, acc[h]);
  }
  for (int h = 0; h < H; ++h) sum += std::max(_mm512_reduce_add_ps(acc[h]), 0.f);
#else
  for (int h = 0; h < H; ++h) {
    float a = 0.f;
    for (int64_t j = 0; j < dim; ++j) a += q[h * dim + j] * k[j];
    sum += std::max(a, 0.f);
  }
#endif
  return sum;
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

  auto output = at::empty({rows, topk}, logits.options().dtype(at::kInt));
  const float* lg = logits.data_ptr<float>();
  const int* st = starts_c.data_ptr<int>();
  const int* ln = lengths_c.data_ptr<int>();
  int* out = output.data_ptr<int>();

  at::parallel_for(0, rows, 1, [&](int64_t begin, int64_t end) {
    std::vector<uint32_t> keys;
    int64_t hist[2048];
    for (int64_t r = begin; r < end; ++r) {
      const int64_t length = ln[r];
      int* o = out + r * topk;
      if (length <= 0) {
        std::fill(o, o + topk, -1);
        continue;
      }
      TORCH_CHECK(st[r] >= 0 && st[r] + length <= width, "qsa_topk: window out of range");
      const float* row = lg + r * row_stride + st[r];
      if (length <= topk) {
        std::iota(o, o + length, 0);
        std::fill(o + length, o + topk, -1);
        continue;
      }
      // Radix select on order-preserving uint32 keys (NaN as -inf, -0 as +0): find the topk-th largest key, then
      // emit indices in ascending order, taking ties at the threshold from the lowest index up.
      keys.resize(length);
      for (int64_t i = 0; i < length; ++i) {
        const float x = row[i];
        const float y = (x != x) ? -std::numeric_limits<float>::infinity() : x + 0.f;
        uint32_t u;
        std::memcpy(&u, &y, sizeof(u));
        keys[i] = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
      }
      uint32_t prefix = 0, mask = 0;
      int64_t k = topk;
      constexpr int kShift[3] = {21, 10, 0};
      constexpr int kBits[3] = {11, 11, 10};
      for (int p = 0; p < 3; ++p) {
        const uint32_t nb = 1u << kBits[p];
        std::fill(hist, hist + nb, 0);
        const int sh = kShift[p];
        if (p == 0) {
          for (int64_t i = 0; i < length; ++i) ++hist[keys[i] >> sh];
        } else {
          for (int64_t i = 0; i < length; ++i) {
            const uint32_t key = keys[i];
            if ((key & mask) == prefix) ++hist[(key >> sh) & (nb - 1)];
          }
        }
        int64_t b = nb - 1;
        for (; b > 0 && hist[b] < k; --b) k -= hist[b];
        prefix |= static_cast<uint32_t>(b) << sh;
        mask |= (nb - 1) << sh;
      }
      // k ties at the threshold remain to be taken
      int64_t n = 0;
      for (int64_t i = 0; i < length; ++i) {
        const uint32_t key = keys[i];
        if (key > prefix || (key == prefix && k > 0)) {
          k -= (key == prefix);
          o[n++] = static_cast<int>(i);
        }
      }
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
  auto as_index = [](const at::Tensor& t) {
    return t.scalar_type() == at::kInt ? t.contiguous() : t.to(at::kLong).contiguous();
  };
  at::Tensor qpos = as_index(query_positions);
  at::Tensor slen = as_index(seq_lens);
  auto load = [](const at::Tensor& t) -> std::function<int64_t(int64_t)> {
    if (t.scalar_type() == at::kInt) {
      const int* p = t.data_ptr<int>();
      return [p](int64_t i) { return static_cast<int64_t>(p[i]); };
    }
    const int64_t* p = t.data_ptr<int64_t>();
    return [p](int64_t i) { return p[i]; };
  };

  const int64_t final_topk = token_topk + compress_ratio - 1;
  auto output = at::empty({rows, final_topk}, block_indices.options());
  const int* blocks = block_indices.data_ptr<int>();
  const auto qp = load(qpos);
  const auto sl = load(slen);
  int* out = output.data_ptr<int>();

  at::parallel_for(0, rows, 16, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int* b = blocks + r * block_topk;
      int* o = out + r * final_topk;
      const int64_t seq_len = sl(r);
      int64_t n = 0;
      for (int64_t c = 0; c < token_topk; ++c) {
        const int64_t blk = b[c / compress_ratio];
        if (blk < 0) continue;
        const int64_t tok = blk * compress_ratio + c % compress_ratio;
        if (tok < seq_len) o[n++] = static_cast<int>(tok);
      }
      const int64_t visible = qp(r) + 1;
      const int64_t tail_start = floor_div(visible, compress_ratio) * compress_ratio;
      const int64_t tail_count = visible - tail_start;
      for (int64_t j = 0; j < compress_ratio - 1 && j < tail_count; ++j) {
        const int64_t tok = tail_start + j;
        if (tok >= 0 && tok < seq_len) o[n++] = static_cast<int>(tok);
      }
      std::fill(o + n, o + final_topk, -1);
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
 * \brief Fused paged MQA decode logits: logits[r, n] = sum_h relu(q[r, h] . k_cache[page_table[r, n / ps], n % ps]) / divisor
 *        for n < context_lens[r], -inf for the rest of the row. Reads the paged cache in place instead of
 *        gathering a [rows, keys, dim] copy.
 * \param q [rows, heads, dim] bf16/fp32/fp8_e4m3fn.  \param k_cache [pages, page_size, 1, dim], same dtype as q.
 * \param page_table [rows, max_pages] int32/int64 (negative entries are never read for valid keys).
 * \param context_lens [rows].  \return [rows, max_model_len] fp32.
 */
at::Tensor qsa_mqa_decode_cpu(
    at::Tensor& q,
    at::Tensor& k_cache,
    at::Tensor& page_table,
    at::Tensor& context_lens,
    int64_t max_model_len,
    double divisor) {
  CHECK_DIM(3, q);
  CHECK_DIM(4, k_cache);
  CHECK_DIM(2, page_table);
  TORCH_CHECK(k_cache.size(2) == 1 && k_cache.size(3) == q.size(2), "qsa_mqa_decode_cpu: k_cache must be [pages, ps, 1, dim]");
  TORCH_CHECK(k_cache.scalar_type() == q.scalar_type(), "qsa_mqa_decode_cpu: q/k_cache dtype mismatch");
  TORCH_CHECK(k_cache.stride(3) == 1 && k_cache.stride(1) == k_cache.size(3), "qsa_mqa_decode_cpu: k_cache must be contiguous");
  const int64_t rows = q.size(0), heads = q.size(1), dim = q.size(2);
  const int64_t ps = k_cache.size(1), max_pages = page_table.size(1);
  TORCH_CHECK(page_table.size(0) == rows && context_lens.numel() == rows, "qsa_mqa_decode_cpu: bad row count");
  at::Tensor qc = q.contiguous();
  at::Tensor table = page_table.to(at::kLong).contiguous();
  at::Tensor lens = context_lens.to(at::kLong).contiguous();
  auto logits = at::empty({rows, max_model_len}, q.options().dtype(at::kFloat));
  if (rows == 0 || max_model_len == 0) {
    return logits;
  }
  const int64_t* tp = table.data_ptr<int64_t>();
  const int64_t* lp = lens.data_ptr<int64_t>();
  float* out = logits.data_ptr<float>();
  const float div = static_cast<float>(divisor);
  const float neg_inf = -std::numeric_limits<float>::infinity();
  TORCH_CHECK(dim % 16 == 0, "qsa_mqa_decode_cpu: dim must be a multiple of 16");
  constexpr int64_t kBlock = 128;
  const int64_t blocks_per_row = (max_model_len + kBlock - 1) / kBlock;

  auto run = [&](auto h_tag, auto dtype_tag) {
    constexpr int H = decltype(h_tag)::value;
    using scalar_t = decltype(dtype_tag);
    const scalar_t* qp = qc.data_ptr<scalar_t>();
    const scalar_t* kc = k_cache.data_ptr<scalar_t>();
    const int64_t page_stride = k_cache.stride(0);
    at::parallel_for(0, rows * blocks_per_row, 1, [&](int64_t begin, int64_t end) {
      std::vector<float> qf(H * dim), kf(dim);
      int64_t cur_row = -1;
      for (int64_t task = begin; task < end; ++task) {
        const int64_t r = task / blocks_per_row;
        const int64_t n0 = (task % blocks_per_row) * kBlock;
        const int64_t n1 = std::min(max_model_len, n0 + kBlock);
        const int64_t ctx = std::min({lp[r], max_model_len, max_pages * ps});
        float* o = out + r * max_model_len;
        const int64_t valid_end = std::min(n1, ctx);
        for (int64_t n = std::max(valid_end, n0); n < n1; ++n) {
          o[n] = neg_inf;
        }
        if (valid_end <= n0) continue;
        if (cur_row != r) {
          const scalar_t* qr = qp + r * H * dim;
          to_float_row(qr, qf.data(), H * dim);
          cur_row = r;
        }
        for (int64_t n = n0; n < valid_end; ++n) {
          const int64_t page = n / ps;
          const int64_t pid = tp[r * max_pages + page];
          const scalar_t* kr = kc + std::max<int64_t>(pid, 0) * page_stride + (n % ps) * dim;
          to_float_row(kr, kf.data(), dim);
          const float sum = relu_dot_sum<H>(qf.data(), kf.data(), dim);
          o[n] = sum / div;
        }
      }
    });
  };
  auto dispatch_heads = [&](auto dtype_tag) {
    if (heads == 4) {
      run(std::integral_constant<int, 4>{}, dtype_tag);
    } else if (heads == 8) {
      run(std::integral_constant<int, 8>{}, dtype_tag);
    } else if (heads == 2) {
      run(std::integral_constant<int, 2>{}, dtype_tag);
    } else if (heads == 1) {
      run(std::integral_constant<int, 1>{}, dtype_tag);
    } else {
      TORCH_CHECK(false, "qsa_mqa_decode_cpu: unsupported head count ", heads);
    }
  };
  if (q.scalar_type() == at::kBFloat16) {
    dispatch_heads(at::BFloat16());
  } else if (q.scalar_type() == at::kFloat) {
    dispatch_heads(float());
  } else if (q.scalar_type() == at::kFloat8_e4m3fn) {
    dispatch_heads(at::Float8_e4m3fn());
  } else {
    TORCH_CHECK(false, "qsa_mqa_decode_cpu: unsupported dtype ", q.scalar_type());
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
