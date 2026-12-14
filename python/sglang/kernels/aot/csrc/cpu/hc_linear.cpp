#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/native/CPUBlas.h>
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "common.h"
#include "gemm.h"
#include "vec.h"

namespace {

// Packed weight layout: output columns are grouped in blocks of 32 (the last block may hold 16),
// and each block is stored VNNI style as [K / 2][width][2], so one 512-bit load holds
// 16 columns x 2 consecutive k values, which is what vdpbf16ps consumes.
constexpr int64_t kBlockN = 32;
constexpr int64_t kPackAlign = 16;
constexpr int64_t kMaxGemvM = 8;
constexpr int64_t kBlockM = 32;
constexpr int64_t kMinBlockM = 16;
constexpr int64_t kBlockMMax = 128;

enum HcAct : int { kActNone = 0, kActSilu = 1, kActSigmoid = 2, kActTwoSigmoid = 3 };

inline int64_t block_width(int64_t npad, int64_t nb) {
  return std::min(kBlockN, npad - nb * kBlockN);
}

// fp32 -> scale -> activation -> single bf16 rounding for n columns of one row.
inline void
epilogue_store(const float* __restrict__ src, at::BFloat16* __restrict__ dst, int64_t n, int act, float scale) {
  using fVec = at::vec::Vectorized<float>;
  const fVec vscale(scale), one(1.f), zero(0.f), two(2.f);
  int64_t i = 0;
  for (; i + fVec::size() <= n; i += fVec::size()) {
    fVec v = fVec::loadu(src + i) * vscale;
    if (act == kActSilu) {
      v = v / (one + (zero - v).exp());
    } else if (act == kActSigmoid) {
      v = one / (one + (zero - v).exp());
    } else if (act == kActTwoSigmoid) {
      v = two / (one + (zero - v).exp());
    }
    store_from_float_ext<at::BFloat16>(dst + i, v);
  }
  for (; i < n; ++i) {
    float v = src[i] * scale;
    if (act == kActSilu) {
      v = v / (1.f + std::exp(-v));
    } else if (act == kActSigmoid) {
      v = 1.f / (1.f + std::exp(-v));
    } else if (act == kActTwoSigmoid) {
      v = 2.f / (1.f + std::exp(-v));
    }
    dst[i] = at::BFloat16(v);
  }
}

// Output columns [0, n1) go to o1 with (a1, s1); with o2 set, columns [n1, n1 + n2) go to o2 with (a2, s2).
// n1 is then a multiple of kBlockN so that no packed block straddles the two outputs.
struct HcOut {
  at::BFloat16* o1;
  int64_t n1;
  int a1;
  float s1;
  at::BFloat16* o2 = nullptr;
  int64_t n2 = 0;
  int a2 = kActNone;
  float s2 = 1.f;

  inline void store(const float* src, int64_t m, int64_t nb, int64_t width) const {
    const int64_t c0 = nb * kBlockN;
    if (c0 < n1) {
      epilogue_store(src, o1 + m * n1 + c0, std::min(width, n1 - c0), a1, s1);
    } else if (o2 != nullptr && c0 - n1 < n2) {
      epilogue_store(src, o2 + m * n2 + (c0 - n1), std::min(width, n2 - (c0 - n1)), a2, s2);
    }
  }
};

// Accumulates M rows of x against k pairs [kp_begin, kp_end) of one packed block into acc[M][32].
template <int M, int NV>
inline void gemv_block(
    const at::BFloat16* __restrict__ x,
    const at::BFloat16* __restrict__ wb,
    int64_t K,
    int64_t kp_begin,
    int64_t kp_end,
    float* __restrict__ acc) {
  constexpr int64_t kStride = NV * 32;  // bf16 elements per k pair in the block
  __m512 vc[M][NV];
  for (int m = 0; m < M; ++m) {
    for (int v = 0; v < NV; ++v) {
      vc[m][v] = _mm512_setzero_ps();
    }
  }
  const int32_t* x32 = reinterpret_cast<const int32_t*>(x);
  const int64_t ldx32 = K / 2;
  for (int64_t kp = kp_begin; kp < kp_end; ++kp) {
    __m512bh vb[NV];
    for (int v = 0; v < NV; ++v) {
      vb[v] = (__m512bh)_mm512_loadu_si512(wb + kp * kStride + v * 32);
    }
    _mm_prefetch(reinterpret_cast<const char*>(wb + (kp + 16) * kStride), _MM_HINT_T0);
    for (int m = 0; m < M; ++m) {
      __m512bh va = (__m512bh)_mm512_set1_epi32(x32[m * ldx32 + kp]);
      for (int v = 0; v < NV; ++v) {
        vc[m][v] = _mm512_dpbf16_ps(vc[m][v], va, vb[v]);
      }
    }
  }
  for (int m = 0; m < M; ++m) {
    for (int v = 0; v < NV; ++v) {
      _mm512_storeu_ps(acc + m * kBlockN + v * 16, vc[m][v]);
    }
  }
}

// Small-M path: split-K GEMV, every thread streams a slice of the packed weight.
template <int M>
void hc_gemv_impl(
    const HcOut& out, const at::BFloat16* x, const at::BFloat16* wp, float* part, int64_t npad, int64_t K, int64_t KS) {
  const int64_t NB = div_up(npad, kBlockN);
  const int64_t units = K / TILE_K;
  const int64_t tasks = NB * KS;
#pragma omp parallel
  {
    const int64_t nth = omp_get_num_threads();
    const int64_t ith = omp_get_thread_num();
    int64_t t0, t1;
    balance211(tasks, nth, ith, t0, t1);
    alignas(64) float acc[M * kBlockN];
    for (int64_t t = t0; t < t1; ++t) {
      const int64_t nb = t / KS;
      const int64_t ks = t % KS;
      const int64_t width = block_width(npad, nb);
      const int64_t kp_begin = (units * ks / KS) * (TILE_K / 2);
      const int64_t kp_end = (units * (ks + 1) / KS) * (TILE_K / 2);
      const at::BFloat16* wb = wp + nb * kBlockN * K;
      if (width == kBlockN) {
        gemv_block<M, 2>(x, wb, K, kp_begin, kp_end, acc);
      } else {
        gemv_block<M, 1>(x, wb, K, kp_begin, kp_end, acc);
      }
      if (KS == 1) {
        for (int m = 0; m < M; ++m) {
          out.store(acc + m * kBlockN, m, nb, width);
        }
      } else {
        std::copy(acc, acc + M * kBlockN, part + t * M * kBlockN);
      }
    }
    if (KS > 1) {
#pragma omp barrier
      int64_t b0, b1;
      balance211(NB, nth, ith, b0, b1);
      alignas(64) float sum[kBlockN];
      for (int64_t nb = b0; nb < b1; ++nb) {
        const int64_t width = block_width(npad, nb);
        for (int m = 0; m < M; ++m) {
          std::fill(sum, sum + kBlockN, 0.f);
          for (int64_t ks = 0; ks < KS; ++ks) {
            const float* p = part + ((nb * KS + ks) * M + m) * kBlockN;
            for (int c = 0; c < kBlockN; ++c) {
              sum[c] += p[c];
            }
          }
          out.store(sum, m, nb, width);
        }
      }
    }
  }
}

// Pick the row block BM and the K split KS for the brgemm paths. Each thread streams its tiles' x rows and
// weight columns, so minimize the bytes the busiest thread reads (plus a per-call overhead and, with KS > 1,
// the fp32 partial round trip) while keeping every thread busy when the shape allows it.
inline void choose_brgemm_split(
    int64_t M,
    int64_t NB,
    int64_t K,
    int64_t nth,
    int64_t width,
    bool allow_split_k,
    int64_t& BM_out,
    int64_t& KS_out) {
  constexpr double kCallBytes = 32 * 1024;  // rough fixed cost of one brgemm call, in streamed bytes
  const int64_t units = K / TILE_K;
  const int64_t mmax = std::min<int64_t>(kBlockMMax, div_up(M, kMinBlockM) * kMinBlockM);
  double best = -1;
  BM_out = mmax;
  KS_out = 1;
  for (int64_t BM = mmax; BM >= kMinBlockM; BM /= 2) {
    const int64_t base = div_up(M, BM) * NB;
    const int64_t KS = (!allow_split_k || base >= nth) ? 1 : std::min<int64_t>(units, div_up(nth, base));
    const int64_t rounds = div_up(base * KS, nth);
    const double klen = static_cast<double>(K) / KS;
    double cost = rounds * ((std::min(BM, M) + width) * klen * 2 + kCallBytes);
    if (KS > 1) {
      cost += 2.0 * M * NB * kBlockN * 4 * KS / nth;
    }
    if (best < 0 || cost < best) {
      best = cost;
      BM_out = BM;
      KS_out = KS;
    }
  }
}

// Row block for hc_brgemm_impl. With K = 8192 the 32-column weight block stays hot in L2 while small row blocks
// stream; measured 1.1-5x faster than larger row blocks or splitting K across threads for M = 9..8000.
inline int64_t hc_block_m(int64_t M) {
  return M <= 64 ? kMinBlockM : kBlockM;
}

// Large-M path: AMX brgemm over [M blocks, N blocks] with the epilogue on the fp32 tile.
void hc_brgemm_impl(
    const HcOut& out, const at::BFloat16* x, const at::BFloat16* wp, int64_t M, int64_t npad, int64_t K) {
  const int64_t NB = div_up(npad, kBlockN);
  const int64_t BM = hc_block_m(M);
  const int64_t MB = div_up(M, BM);
  parallel_2d(static_cast<int>(MB), static_cast<int>(NB), [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    alignas(64) float Ctmp[kBlockM * kBlockN];
    loop_2d<at::BFloat16>(mb0, mb1, nb0, nb1, kBlockN * K, [&](int64_t mb, int64_t nb, int64_t) {
      const int64_t m0 = mb * BM;
      const int64_t msize = std::min(M - m0, BM);
      const int64_t width = block_width(npad, nb);
      at::native::cpublas::brgemm(
          msize, width, K, K, width, kBlockN, /* add_C */ false, x + m0 * K, wp + nb * kBlockN * K, Ctmp);
      for (int64_t m = 0; m < msize; ++m) {
        out.store(Ctmp + m * kBlockN, m0 + m, nb, width);
      }
    });
    at::native::cpublas::brgemm_release();
  });
}

// Mix epilogue for one 32-column j block of one row: out[j] = mean_c(bf16(sigmoid(scale * acc[c][j])) * xn[c][j]).
// acc holds hc consecutive 32-float rows (stride acc_stride); xn points at x_normed[row, j0] (branch stride hs).
inline void mix_epilogue_store(
    const float* __restrict__ acc,
    int64_t acc_stride,
    const at::BFloat16* __restrict__ xn,
    int64_t hs,
    int64_t hc,
    float scale,
    at::BFloat16* __restrict__ dst) {
  const __m512 vscale = _mm512_set1_ps(scale);
  const __m512 one = _mm512_set1_ps(1.f);
  const __m512 inv = _mm512_set1_ps(1.f / static_cast<float>(hc));
  for (int64_t j = 0; j < kBlockN; j += 16) {
    __m512 sum = _mm512_setzero_ps();
    for (int64_t c = 0; c < hc; ++c) {
      const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(acc + c * acc_stride + j), vscale);
      // Same fp32 sigmoid + single bf16 rounding as epilogue_store(kActSigmoid).
      at::vec::Vectorized<float> e = at::vec::Vectorized<float>(_mm512_sub_ps(_mm512_setzero_ps(), v)).exp();
      __m512 g = _mm512_div_ps(one, _mm512_add_ps(one, __m512(e)));
      g = _mm512_castsi512_ps(
          _mm512_slli_epi32(_mm512_cvtepu16_epi32(reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(g))), 16));
      const __m512 x = _mm512_castsi512_ps(_mm512_slli_epi32(
          _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xn + c * hs + j))), 16));
      sum = _mm512_fmadd_ps(g, x, sum);
    }
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst + j), reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(_mm512_mul_ps(sum, inv))));
  }
}

constexpr int64_t kMaxMixHc = 8;

// Small-M mix path. The packed weight holds JB = hs / 32 groups of hc blocks (see hc_pack_weight_mix).
template <int M>
void hc_mix_gemv_impl(
    at::BFloat16* out,
    const at::BFloat16* x,
    const at::BFloat16* xn,
    const at::BFloat16* wp,
    float* part,
    int64_t hs,
    int64_t hc,
    int64_t K,
    int64_t KS,
    float scale) {
  const int64_t JB = hs / kBlockN;
  const int64_t units = K / TILE_K;
  const int64_t tasks = JB * KS;
#pragma omp parallel
  {
    const int64_t nth = omp_get_num_threads();
    const int64_t ith = omp_get_thread_num();
    int64_t t0, t1;
    balance211(tasks, nth, ith, t0, t1);
    alignas(64) float acc[kMaxMixHc * M * kBlockN];
    for (int64_t t = t0; t < t1; ++t) {
      const int64_t jb = t / KS;
      const int64_t ks = t % KS;
      const int64_t kp_begin = (units * ks / KS) * (TILE_K / 2);
      const int64_t kp_end = (units * (ks + 1) / KS) * (TILE_K / 2);
      for (int64_t c = 0; c < hc; ++c) {
        gemv_block<M, 2>(x, wp + (jb * hc + c) * kBlockN * K, K, kp_begin, kp_end, acc + c * M * kBlockN);
      }
      if (KS == 1) {
        for (int m = 0; m < M; ++m) {
          mix_epilogue_store(
              acc + m * kBlockN,
              M * kBlockN,
              xn + m * hc * hs + jb * kBlockN,
              hs,
              hc,
              scale,
              out + m * hs + jb * kBlockN);
        }
      } else {
        std::copy(acc, acc + hc * M * kBlockN, part + t * hc * M * kBlockN);
      }
    }
    if (KS > 1) {
#pragma omp barrier
      int64_t b0, b1;
      balance211(JB, nth, ith, b0, b1);
      for (int64_t jb = b0; jb < b1; ++jb) {
        std::fill(acc, acc + hc * M * kBlockN, 0.f);
        for (int64_t ks = 0; ks < KS; ++ks) {
          const float* p = part + (jb * KS + ks) * hc * M * kBlockN;
          for (int64_t e = 0; e < hc * M * kBlockN; ++e) {
            acc[e] += p[e];
          }
        }
        for (int m = 0; m < M; ++m) {
          mix_epilogue_store(
              acc + m * kBlockN,
              M * kBlockN,
              xn + m * hc * hs + jb * kBlockN,
              hs,
              hc,
              scale,
              out + m * hs + jb * kBlockN);
        }
      }
    }
  }
}

// Large-M mix path: AMX brgemm over [M blocks, j blocks], all hc branches of a j block in one task.
void hc_mix_brgemm_impl(
    at::BFloat16* out,
    const at::BFloat16* x,
    const at::BFloat16* xn,
    const at::BFloat16* wp,
    int64_t M,
    int64_t hs,
    int64_t hc,
    int64_t K,
    float scale) {
  const int64_t JB = hs / kBlockN;
  const int64_t nth = at::get_num_threads();
  int64_t BM, KS;
  choose_brgemm_split(M, JB, K, nth, hc * kBlockN, /* allow_split_k */ false, BM, KS);
  const int64_t MB = div_up(M, BM);
  parallel_2d(static_cast<int>(MB), static_cast<int>(JB), [&](int64_t mb0, int64_t mb1, int64_t jb0, int64_t jb1) {
    std::vector<float> ctmp(static_cast<size_t>(hc * BM * kBlockN));
    float* Ctmp = ctmp.data();
    for (int64_t mb = mb0; mb < mb1; ++mb) {
      for (int64_t jb = jb0; jb < jb1; ++jb) {
        const int64_t m0 = mb * BM;
        const int64_t msize = std::min(M - m0, BM);
        for (int64_t c = 0; c < hc; ++c) {
          at::native::cpublas::brgemm(
              msize,
              kBlockN,
              K,
              K,
              kBlockN,
              kBlockN,
              /* add_C */ false,
              x + m0 * K,
              wp + (jb * hc + c) * kBlockN * K,
              Ctmp + c * BM * kBlockN);
        }
        for (int64_t m = 0; m < msize; ++m) {
          mix_epilogue_store(
              Ctmp + m * kBlockN,
              BM * kBlockN,
              xn + (m0 + m) * hc * hs + jb * kBlockN,
              hs,
              hc,
              scale,
              out + (m0 + m) * hs + jb * kBlockN);
        }
      }
    }
    at::native::cpublas::brgemm_release();
  });
}

}  // namespace

/**
 * Packs a bf16 [N, K] linear weight for hc_linear_cpu.
 *
 * Output columns are zero padded to a multiple of 16. The result is a [N_pad, K] bf16 tensor whose memory holds
 * the VNNI blocks described at the top of this file.
 */
at::Tensor hc_pack_weight(const at::Tensor& w) {
  CHECK_DIM(2, w);
  CHECK_INPUT(w);
  TORCH_CHECK(w.scalar_type() == at::kBFloat16, "hc_pack_weight expects bf16");
  const int64_t N = w.size(0);
  const int64_t K = w.size(1);
  TORCH_CHECK(K % TILE_K == 0, "hc_pack_weight requires K % 32 == 0");
  const int64_t npad = div_up(N, kPackAlign) * kPackAlign;
  auto packed = at::zeros({npad, K}, w.options());
  const auto* src = w.data_ptr<at::BFloat16>();
  auto* dst = packed.data_ptr<at::BFloat16>();
  const int64_t NB = div_up(npad, kBlockN);
  at::parallel_for(0, NB, 1, [&](int64_t b0, int64_t b1) {
    for (int64_t nb = b0; nb < b1; ++nb) {
      const int64_t width = block_width(npad, nb);
      at::BFloat16* blk = dst + nb * kBlockN * K;
      for (int64_t c = 0; c < width; ++c) {
        const int64_t n = nb * kBlockN + c;
        if (n >= N) {
          continue;
        }
        for (int64_t k = 0; k < K; ++k) {
          blk[(k / 2) * width * 2 + c * 2 + (k % 2)] = src[n * K + k];
        }
      }
    }
  });
  return packed;
}

namespace {

void hc_linear_run(const HcOut& o, const at::Tensor& x, const at::Tensor& wp) {
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t npad = wp.size(0);
  if (M == 0) {
    return;
  }
  const auto* xp = x.data_ptr<at::BFloat16>();
  const auto* w = wp.data_ptr<at::BFloat16>();

  if (M > kMaxGemvM) {
    hc_brgemm_impl(o, xp, w, M, npad, K);
    return;
  }

  const int64_t nth = at::get_num_threads();
  const int64_t NB = div_up(npad, kBlockN);
  const int64_t units = K / TILE_K;
  const int64_t KS = NB >= nth ? 1 : std::min<int64_t>(units, div_up(nth, NB));
  auto part = at::empty({KS > 1 ? NB * KS * M * kBlockN : 0}, x.options().dtype(at::kFloat));
  float* pp = part.data_ptr<float>();
  switch (M) {
    case 1:
      hc_gemv_impl<1>(o, xp, w, pp, npad, K, KS);
      break;
    case 2:
      hc_gemv_impl<2>(o, xp, w, pp, npad, K, KS);
      break;
    case 3:
      hc_gemv_impl<3>(o, xp, w, pp, npad, K, KS);
      break;
    case 4:
      hc_gemv_impl<4>(o, xp, w, pp, npad, K, KS);
      break;
    case 5:
      hc_gemv_impl<5>(o, xp, w, pp, npad, K, KS);
      break;
    case 6:
      hc_gemv_impl<6>(o, xp, w, pp, npad, K, KS);
      break;
    case 7:
      hc_gemv_impl<7>(o, xp, w, pp, npad, K, KS);
      break;
    default:
      hc_gemv_impl<8>(o, xp, w, pp, npad, K, KS);
      break;
  }
}

void check_hc_linear_inputs(const at::Tensor& x, const at::Tensor& wp) {
  CHECK_DIM(2, x);
  CHECK_DIM(2, wp);
  CHECK_INPUT(x);
  CHECK_INPUT(wp);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && wp.scalar_type() == at::kBFloat16, "hc_linear_cpu expects bf16");
  TORCH_CHECK(wp.size(1) == x.size(1), "hc_linear_cpu: K mismatch");
  TORCH_CHECK(x.size(1) % TILE_K == 0, "hc_linear_cpu requires K % 32 == 0");
}

}  // namespace

/**
 * y = act(scale * (x @ w^T)) for any number of rows.
 *
 * x   : [M, K] bf16, contiguous
 * wp  : packed weight from hc_pack_weight, [N_pad, K]
 * n   : true number of output columns (n <= N_pad)
 * act : 0 none, 1 silu, 2 sigmoid, 3 2 * sigmoid
 *
 * Accumulation and the epilogue are fp32 and the result is rounded to bf16 once. M <= 8 uses a split-K GEMV that
 * occupies all threads even when N is tiny; larger M uses AMX brgemm.
 */
at::Tensor hc_linear_cpu(const at::Tensor& x, const at::Tensor& wp, int64_t n, int64_t act, double scale) {
  check_hc_linear_inputs(x, wp);
  TORCH_CHECK(n >= 1 && n <= wp.size(0), "hc_linear_cpu: invalid n");
  auto out = at::empty({x.size(0), n}, x.options());
  hc_linear_run({out.data_ptr<at::BFloat16>(), n, static_cast<int>(act), static_cast<float>(scale)}, x, wp);
  return out;
}

/**
 * Two hc_linear_cpu outputs from one pass over x, for weights stacked along N before hc_pack_weight:
 * y1 = act1(scale1 * (x @ w[:n1]^T)), y2 = act2(scale2 * (x @ w[n1:n1 + n2]^T)). n1 % 32 == 0.
 */
std::tuple<at::Tensor, at::Tensor> hc_linear_split_cpu(
    const at::Tensor& x,
    const at::Tensor& wp,
    int64_t n1,
    int64_t act1,
    double scale1,
    int64_t n2,
    int64_t act2,
    double scale2) {
  check_hc_linear_inputs(x, wp);
  TORCH_CHECK(n1 >= 1 && n1 % kBlockN == 0, "hc_linear_split_cpu: n1 must be a positive multiple of 32");
  TORCH_CHECK(n2 >= 1 && n1 + n2 <= wp.size(0), "hc_linear_split_cpu: invalid n2");
  auto y1 = at::empty({x.size(0), n1}, x.options());
  auto y2 = at::empty({x.size(0), n2}, x.options());
  HcOut o{y1.data_ptr<at::BFloat16>(), n1, static_cast<int>(act1), static_cast<float>(scale1)};
  o.o2 = y2.data_ptr<at::BFloat16>();
  o.n2 = n2;
  o.a2 = static_cast<int>(act2);
  o.s2 = static_cast<float>(scale2);
  hc_linear_run(o, x, wp);
  return {y1, y2};
}

/**
 * Packs the HC mix up-projection weight [hc * hs, K] for hc_linear_mix_cpu: rows are reordered to
 * [hs / 32][hc][32] so the hc branches of each 32-wide output block are adjacent, then packed like
 * hc_pack_weight.
 */
at::Tensor hc_pack_weight_mix(const at::Tensor& w, int64_t hc) {
  CHECK_DIM(2, w);
  const int64_t N = w.size(0);
  const int64_t hs = N / hc;
  TORCH_CHECK(hc >= 1 && hc <= kMaxMixHc && hs * hc == N && hs % kBlockN == 0, "hc_pack_weight_mix: bad shape");
  at::Tensor reordered =
      w.contiguous().view({hc, hs / kBlockN, kBlockN, w.size(1)}).transpose(0, 1).reshape({N, w.size(1)});
  return hc_pack_weight(reordered.contiguous());
}

/**
 * Fused HC mix up-projection: out = mean_c(sigmoid(scale * x @ w_c^T) * xn[:, c]) where w_c is the c-th
 * hs-row slice of the up weight. Equivalent to hc_linear_cpu(x, w, hc * hs, sigmoid, scale) followed by the
 * mix apply, without materializing the [M, hc * hs] gate.
 *
 * x  : [M, K] bf16 low-rank activations
 * wp : packed weight from hc_pack_weight_mix, [hc * hs, K]
 * xn : [M, hc * hs] bf16 normalized HC input
 * return [M, hs] bf16
 */
at::Tensor
hc_linear_mix_cpu(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& xn, int64_t hc, double scale) {
  CHECK_DIM(2, x);
  CHECK_DIM(2, wp);
  CHECK_DIM(2, xn);
  CHECK_INPUT(x);
  CHECK_INPUT(wp);
  CHECK_INPUT(xn);
  TORCH_CHECK(
      x.scalar_type() == at::kBFloat16 && wp.scalar_type() == at::kBFloat16 && xn.scalar_type() == at::kBFloat16,
      "hc_linear_mix_cpu expects bf16");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = wp.size(0);
  const int64_t hs = N / hc;
  TORCH_CHECK(hc >= 1 && hc <= kMaxMixHc && hs * hc == N && hs % kBlockN == 0, "hc_linear_mix_cpu: bad hc");
  TORCH_CHECK(wp.size(1) == K && K % TILE_K == 0, "hc_linear_mix_cpu: K mismatch");
  TORCH_CHECK(xn.size(0) == M && xn.size(1) == N, "hc_linear_mix_cpu: xn shape mismatch");

  auto out = at::empty({M, hs}, x.options());
  if (M == 0) {
    return out;
  }
  auto* o = out.data_ptr<at::BFloat16>();
  const auto* xp = x.data_ptr<at::BFloat16>();
  const auto* xnp = xn.data_ptr<at::BFloat16>();
  const auto* w = wp.data_ptr<at::BFloat16>();
  const float sc = static_cast<float>(scale);
  if (M > kMaxGemvM) {
    hc_mix_brgemm_impl(o, xp, xnp, w, M, hs, hc, K, sc);
    return out;
  }
  const int64_t nth = at::get_num_threads();
  const int64_t JB = hs / kBlockN;
  const int64_t units = K / TILE_K;
  const int64_t KS = JB >= nth ? 1 : std::min<int64_t>(units, div_up(nth, JB));
  auto part = at::empty({KS > 1 ? JB * KS * hc * M * kBlockN : 0}, x.options().dtype(at::kFloat));
  float* pp = part.data_ptr<float>();
  switch (M) {
#define HC_MIX_CASE(m)                                         \
  case m:                                                      \
    hc_mix_gemv_impl<m>(o, xp, xnp, w, pp, hs, hc, K, KS, sc); \
    break;
    HC_MIX_CASE(1)
    HC_MIX_CASE(2)
    HC_MIX_CASE(3)
    HC_MIX_CASE(4)
    HC_MIX_CASE(5)
    HC_MIX_CASE(6)
    HC_MIX_CASE(7)
    default:
      hc_mix_gemv_impl<8>(o, xp, xnp, w, pp, hs, hc, K, KS, sc);
      break;
#undef HC_MIX_CASE
  }
  return out;
}

namespace {

inline __m512 bf16_to_f32(const at::BFloat16* p) {
  return _mm512_castsi512_ps(
      _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
}

inline __m256i f32_to_bf16(__m512 v) {
  return reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(v));
}

// Round to bf16 and back, so fused math matches the unfused bf16 torch ops.
inline __m512 round_bf16(__m512 v) {
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(f32_to_bf16(v)), 16));
}

}  // namespace

/**
 * \brief Fused `(w * x).unflatten(-1, (hc, hs)).mean(-2)` in bf16 semantics.
 * \param w [M, hc * hs] bf16 mixing weights.
 * \param x [M, hc * hs] bf16 normalized HC input.
 * \param hc number of HC branches.
 * \return [M, hs] bf16.
 */
at::Tensor hc_mix_apply_cpu(const at::Tensor& w, const at::Tensor& x, int64_t hc) {
  CHECK_INPUT(w);
  CHECK_INPUT(x);
  TORCH_CHECK(w.scalar_type() == at::kBFloat16 && x.scalar_type() == at::kBFloat16, "hc_mix_apply_cpu: bf16 only");
  TORCH_CHECK(w.sizes() == x.sizes() && x.dim() == 2, "hc_mix_apply_cpu: shape mismatch");
  const int64_t M = x.size(0);
  const int64_t hs = x.size(1) / hc;
  TORCH_CHECK(hs * hc == x.size(1) && hs % 16 == 0, "hc_mix_apply_cpu: hs must be a multiple of 16");
  auto out = at::empty({M, hs}, x.options());
  const auto* wp = w.data_ptr<at::BFloat16>();
  const auto* xp = x.data_ptr<at::BFloat16>();
  auto* op = out.data_ptr<at::BFloat16>();
  const __m512 inv = _mm512_set1_ps(1.f / static_cast<float>(hc));
  at::parallel_for(0, M, 1, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const at::BFloat16* wr = wp + r * hc * hs;
      const at::BFloat16* xr = xp + r * hc * hs;
      for (int64_t j = 0; j < hs; j += 16) {
        __m512 acc = _mm512_setzero_ps();
        for (int64_t c = 0; c < hc; ++c) {
          acc =
              _mm512_add_ps(acc, round_bf16(_mm512_mul_ps(bf16_to_f32(wr + c * hs + j), bf16_to_f32(xr + c * hs + j))));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(op + r * hs + j), f32_to_bf16(_mm512_mul_ps(acc, inv)));
      }
    }
  });
  return out;
}

/**
 * \brief Fused `(R.unflatten(-1, (hc, hs)) + block.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)` in bf16 semantics.
 * \param block [M, hs] bf16 block output.
 * \param res [M, hc * hs] bf16 residual.
 * \param inj [M, hc] bf16 injection weights.
 * \return [M, hc * hs] bf16.
 */
at::Tensor hc_combine_apply_cpu(const at::Tensor& block, const at::Tensor& res, const at::Tensor& inj) {
  CHECK_INPUT(block);
  CHECK_INPUT(res);
  CHECK_INPUT(inj);
  TORCH_CHECK(
      block.scalar_type() == at::kBFloat16 && res.scalar_type() == at::kBFloat16 && inj.scalar_type() == at::kBFloat16,
      "hc_combine_apply_cpu: bf16 only");
  const int64_t M = res.size(0);
  const int64_t hc = inj.size(1);
  const int64_t hs = block.size(1);
  TORCH_CHECK(
      block.size(0) == M && inj.size(0) == M && res.size(1) == hc * hs && hs % 16 == 0,
      "hc_combine_apply_cpu: shape mismatch");
  auto out = at::empty_like(res);
  const auto* bp = block.data_ptr<at::BFloat16>();
  const auto* rp = res.data_ptr<at::BFloat16>();
  const auto* ip = inj.data_ptr<at::BFloat16>();
  auto* op = out.data_ptr<at::BFloat16>();
  at::parallel_for(0, M, 1, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      for (int64_t c = 0; c < hc; ++c) {
        const __m512 g = _mm512_set1_ps(static_cast<float>(ip[r * hc + c]));
        for (int64_t j = 0; j < hs; j += 16) {
          const __m512 t = round_bf16(_mm512_mul_ps(bf16_to_f32(bp + r * hs + j), g));
          const __m512 v = _mm512_add_ps(bf16_to_f32(rp + (r * hc + c) * hs + j), t);
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(op + (r * hc + c) * hs + j), f32_to_bf16(v));
        }
      }
    }
  });
  return out;
}

/**
 * \brief hc_combine_apply_cpu followed by a per-branch Gemma RMSNorm of the result
 *        (GroupedGemmaRMSNorm with group_size == hs), in one pass.
 * \param block [M, hs] bf16 block output.
 * \param res [M, hc * hs] bf16 residual.
 * \param inj [M, hc] bf16 injection weights.
 * \param norm_weight [hc * hs] bf16 or fp32 norm weight (scaled by 1 + w).
 * \param eps variance epsilon.
 * \return (combined, normalized), both [M, hc * hs] bf16.
 */
std::tuple<at::Tensor, at::Tensor> hc_combine_apply_norm_cpu(
    const at::Tensor& block, const at::Tensor& res, const at::Tensor& inj, const at::Tensor& norm_weight, double eps) {
  CHECK_INPUT(block);
  CHECK_INPUT(res);
  CHECK_INPUT(inj);
  CHECK_INPUT(norm_weight);
  TORCH_CHECK(
      block.scalar_type() == at::kBFloat16 && res.scalar_type() == at::kBFloat16 && inj.scalar_type() == at::kBFloat16,
      "hc_combine_apply_norm_cpu: bf16 only");
  const int64_t M = res.size(0);
  const int64_t hc = inj.size(1);
  const int64_t hs = block.size(1);
  TORCH_CHECK(
      block.size(0) == M && inj.size(0) == M && res.size(1) == hc * hs && hs % 16 == 0 &&
          norm_weight.numel() == hc * hs,
      "hc_combine_apply_norm_cpu: shape mismatch");
  const bool w_bf16 = norm_weight.scalar_type() == at::kBFloat16;
  TORCH_CHECK(w_bf16 || norm_weight.scalar_type() == at::kFloat, "hc_combine_apply_norm_cpu: bad weight dtype");
  auto out = at::empty_like(res);
  auto normed = at::empty_like(res);
  const auto* bp = block.data_ptr<at::BFloat16>();
  const auto* rp = res.data_ptr<at::BFloat16>();
  const auto* ip = inj.data_ptr<at::BFloat16>();
  auto* op = out.data_ptr<at::BFloat16>();
  auto* np = normed.data_ptr<at::BFloat16>();
  const void* wv = norm_weight.data_ptr();
  const float feps = static_cast<float>(eps);
  at::parallel_for(0, M * hc, 1, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const int64_t r = i / hc;
      const int64_t c = i % hc;
      const __m512 g = _mm512_set1_ps(static_cast<float>(ip[i]));
      const at::BFloat16* b = bp + r * hs;
      const at::BFloat16* x = rp + i * hs;
      at::BFloat16* y = op + i * hs;
      __m512 acc = _mm512_setzero_ps();
      for (int64_t j = 0; j < hs; j += 16) {
        const __m512 t = round_bf16(_mm512_mul_ps(bf16_to_f32(b + j), g));
        const __m512 v = round_bf16(_mm512_add_ps(bf16_to_f32(x + j), t));
        acc = _mm512_fmadd_ps(v, v, acc);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + j), f32_to_bf16(v));
      }
      const float inv_rms = 1.f / std::sqrt(_mm512_reduce_add_ps(acc) / static_cast<float>(hs) + feps);
      const __m512 scale = _mm512_set1_ps(inv_rms);
      const __m512 one = _mm512_set1_ps(1.f);
      at::BFloat16* z = np + i * hs;
      for (int64_t j = 0; j < hs; j += 16) {
        const __m512 w = w_bf16 ? bf16_to_f32(static_cast<const at::BFloat16*>(wv) + c * hs + j)
                                : _mm512_loadu_ps(static_cast<const float*>(wv) + c * hs + j);
        const __m512 v = _mm512_mul_ps(_mm512_mul_ps(bf16_to_f32(y + j), scale), _mm512_add_ps(one, w));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(z + j), f32_to_bf16(v));
      }
    }
  });
  return std::make_tuple(out, normed);
}
