#include <c10/util/Float8_e4m3fn.h>

#include <algorithm>
#include <cmath>

#include "common.h"
#include "vec.h"

namespace {

constexpr int64_t kBlock = 16;
constexpr float kFp4Max = 6.f;
constexpr float kScaleMin = 0.001953125f;  // 2^-9
constexpr float kScaleMax = 448.f;

// amax / 6 rounded to e4m3fn (ties to even), within the positive finite e4m3fn range
inline float block_scale(float amax) {
  const float s = std::min(std::max(amax * (1.f / kFp4Max), kScaleMin), kScaleMax);
  return static_cast<float>(c10::Float8_e4m3fn(s));
}

// e2m1 grid (step 0.5 below 2, 1 below 4, 2 above) with ties to even
inline float round_fp4(float v) {
  // the reference multiplies by sign(v), so a zero (of either sign) maps to +0
  if (v == 0.f) {
    return 0.f;
  }
  const float m = std::fabs(v);
  const float step = m < 2.f ? 0.5f : (m < 4.f ? 1.f : 2.f);
  return std::copysign(std::nearbyint(m / step) * step, v);
}

template <typename scalar_t>
void round_trip_block_ref(const scalar_t* __restrict__ src, scalar_t* __restrict__ dst) {
  float x[kBlock];
  float amax = 0.f;
  for (int64_t i = 0; i < kBlock; ++i) {
    x[i] = static_cast<float>(src[i]);
    amax = std::max(amax, std::fabs(x[i]));
  }
  const float scale = block_scale(amax);
  for (int64_t i = 0; i < kBlock; ++i) {
    const float s = std::min(std::max(x[i] / scale, -kFp4Max), kFp4Max);
    dst[i] = static_cast<scalar_t>(round_fp4(s) * scale);
  }
}

#if defined(CPU_CAPABILITY_AVX512)
inline void round_trip_block_bf16(const at::BFloat16* __restrict__ src, at::BFloat16* __restrict__ dst) {
  const __m512 x = _mm512_castsi512_ps(
      _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src))), 16));
  const __m512 ax = _mm512_abs_ps(x);
  const float scale = block_scale(_mm512_reduce_max_ps(ax));
  __m512 s = _mm512_div_ps(x, _mm512_set1_ps(scale));
  s = _mm512_min_ps(_mm512_max_ps(s, _mm512_set1_ps(-kFp4Max)), _mm512_set1_ps(kFp4Max));
  const __m512 m = _mm512_abs_ps(s);
  __m512 step = _mm512_set1_ps(2.f);
  step = _mm512_mask_mov_ps(step, _mm512_cmp_ps_mask(m, _mm512_set1_ps(4.f), _CMP_LT_OQ), _mm512_set1_ps(1.f));
  step = _mm512_mask_mov_ps(step, _mm512_cmp_ps_mask(m, _mm512_set1_ps(2.f), _CMP_LT_OQ), _mm512_set1_ps(0.5f));
  // step is a power of two: m / step and the product back are exact
  const __m512 q = _mm512_mul_ps(
      _mm512_roundscale_ps(_mm512_div_ps(m, step), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), step);
  const __m512 sign = _mm512_maskz_and_ps(
      _mm512_cmp_ps_mask(s, _mm512_setzero_ps(), _CMP_NEQ_UQ), s, _mm512_castsi512_ps(_mm512_set1_epi32(0x80000000)));
  const __m512 out = _mm512_mul_ps(_mm512_or_ps(q, sign), _mm512_set1_ps(scale));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), (__m256i)_mm512_cvtneps_pbh(out));
}
#endif

template <typename scalar_t>
inline void round_trip_block(const scalar_t* __restrict__ src, scalar_t* __restrict__ dst) {
#if defined(CPU_CAPABILITY_AVX512)
  if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
    round_trip_block_bf16(src, dst);
    return;
  }
#endif
  round_trip_block_ref<scalar_t>(src, dst);
}

}  // anonymous namespace

/**
 * \brief FP4 (e2m1) round trip with one e4m3fn scale per 16 elements, matching the torch reference
 *        fake_quant_compressed_kv: scale = e4m3(clamp(amax / 6, 2^-9, 448)), values rounded to the
 *        e2m1 grid with ties to even and scaled back.
 * \param x [..., N] bf16/fp16/fp32 with N % 16 == 0.
 * \return Tensor with x's shape and dtype.
 */
at::Tensor kv_fp4_round_trip_cpu(const at::Tensor& x) {
  TORCH_CHECK(x.dim() >= 1 && x.size(-1) % kBlock == 0, "kv_fp4_round_trip: last dim must be a multiple of 16");
  const at::Tensor xc = x.contiguous();
  at::Tensor out = at::empty_like(xc);
  const int64_t blocks = xc.numel() / kBlock;
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, xc.scalar_type(), "kv_fp4_round_trip", [&] {
    const scalar_t* src = xc.data_ptr<scalar_t>();
    scalar_t* dst = out.data_ptr<scalar_t>();
    at::parallel_for(0, blocks, 1024, [&](int64_t begin, int64_t end) {
      for (int64_t b = begin; b < end; ++b) {
        round_trip_block<scalar_t>(src + b * kBlock, dst + b * kBlock);
      }
    });
  });
  return out;
}
