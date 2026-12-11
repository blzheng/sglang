#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <immintrin.h>

#include <array>

#include "common.h"

namespace {

constexpr int64_t kGroup = 32;

const float* fp8_e4m3_lut() {
  static const std::array<float, 256> lut = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
      t[i] = static_cast<float>(c10::Float8_e4m3fn(static_cast<uint8_t>(i), c10::Float8_e4m3fn::from_bits()));
    }
    return t;
  }();
  return lut.data();
}

}  // namespace

/**
 * \brief Fused MXFP8 embedding lookup: gather fp8 rows and their E8M0 group scales, dequantize and round to bf16.
 * \param ids [...] int64 row ids (already shifted into the local table, masked rows hold any valid id).
 * \param weight [R, D] float8_e4m3fn table.
 * \param scale [R, D / 32] uint8 E8M0 scales (value 127 means 2^0).
 * \param mask [...] bool, true rows are written as zeros.
 * \return [..., D] bf16.
 */
at::Tensor
mxfp8_embedding_cpu(const at::Tensor& ids, const at::Tensor& weight, const at::Tensor& scale, const at::Tensor& mask) {
  CHECK_INPUT(ids);
  CHECK_INPUT(weight);
  CHECK_INPUT(scale);
  CHECK_INPUT(mask);
  TORCH_CHECK(ids.scalar_type() == at::kLong, "mxfp8_embedding_cpu: ids must be int64");
  TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn, "mxfp8_embedding_cpu: weight must be float8_e4m3fn");
  TORCH_CHECK(scale.scalar_type() == at::kByte, "mxfp8_embedding_cpu: scale must be uint8");
  TORCH_CHECK(mask.scalar_type() == at::kBool && mask.sizes() == ids.sizes(), "mxfp8_embedding_cpu: bad mask");
  const int64_t R = weight.size(0);
  const int64_t D = weight.size(1);
  TORCH_CHECK(D % kGroup == 0 && scale.size(0) == R && scale.size(1) == D / kGroup, "mxfp8_embedding_cpu: bad scale");
  std::vector<int64_t> out_sizes(ids.sizes().begin(), ids.sizes().end());
  out_sizes.push_back(D);
  auto out = at::empty(out_sizes, weight.options().dtype(at::kBFloat16));
  const int64_t n = ids.numel();
  const int64_t groups = D / kGroup;
  const float* lut = fp8_e4m3_lut();
  const int64_t* ip = ids.data_ptr<int64_t>();
  const bool* mp = mask.data_ptr<bool>();
  const auto* wp = reinterpret_cast<const uint8_t*>(weight.data_ptr());
  const uint8_t* sp = scale.data_ptr<uint8_t>();
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr<at::BFloat16>());
  at::parallel_for(0, n, 8, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      uint16_t* dst = op + r * D;
      if (mp[r]) {
        std::fill(dst, dst + D, static_cast<uint16_t>(0));
        continue;
      }
      const int64_t id = ip[r];
      TORCH_CHECK(id >= 0 && id < R, "mxfp8_embedding_cpu: id out of range");
      const uint8_t* wrow = wp + id * D;
      const uint8_t* srow = sp + id * groups;
      for (int64_t g = 0; g < groups; ++g) {
        const __m512 sf = _mm512_set1_ps(static_cast<float>(static_cast<int>(srow[g]) - 127));
        for (int64_t h = 0; h < kGroup; h += 16) {
          const __m512i code =
              _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + g * kGroup + h)));
          const __m512 v = _mm512_scalef_ps(_mm512_i32gather_ps(code, lut, 4), sf);
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + g * kGroup + h), (__m256i)_mm512_cvtneps_pbh(v));
        }
      }
    }
  });
  return out;
}
