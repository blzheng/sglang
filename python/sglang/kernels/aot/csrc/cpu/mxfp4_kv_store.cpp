#include <cmath>
#include <cstring>

#include "common.h"

namespace {

constexpr int64_t kHeadDim = 256;
constexpr int64_t kGroup = 32;
constexpr int64_t kGroups = kHeadDim / kGroup;
constexpr int64_t kDataBytes = kHeadDim / 2;
constexpr int64_t kRowBytes = 144;

inline int e2m1_code(float scaled) {
  const float a = std::fabs(scaled);
  int m = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
  return (scaled < 0.f ? 8 : 0) | m;
}

template <typename scalar_t>
inline void quantize_head(const scalar_t* __restrict__ src, uint8_t* __restrict__ dst) {
  uint8_t codes[kHeadDim];
  for (int64_t g = 0; g < kGroups; ++g) {
    float x[kGroup];
    float amax = 0.f;
    for (int64_t i = 0; i < kGroup; ++i) {
      x[i] = static_cast<float>(src[g * kGroup + i]);
      amax = std::max(amax, std::fabs(x[i]));
    }
    if (amax == 0.f) {
      dst[kDataBytes + g] = 0;
      for (int64_t i = 0; i < kGroup; ++i) {
        codes[g * kGroup + i] = 0;
      }
      continue;
    }
    // Smallest power of two with amax / scale <= 6, exact at powers of two.
    const float ratio = amax / 6.0f;
    uint32_t bits;
    std::memcpy(&bits, &ratio, sizeof(bits));
    int expo = static_cast<int>((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0 ? 1 : 0);
    expo = std::min(std::max(expo, -126), 127);
    dst[kDataBytes + g] = static_cast<uint8_t>(expo + 127);
    const float inv_scale = std::ldexp(1.0f, -expo);
    for (int64_t i = 0; i < kGroup; ++i) {
      codes[g * kGroup + i] = static_cast<uint8_t>(e2m1_code(x[i] * inv_scale));
    }
  }
  for (int64_t p = 0; p < kDataBytes; ++p) {
    dst[p] = static_cast<uint8_t>(codes[2 * p] | (codes[2 * p + 1] << 4));
  }
  std::memset(dst + kDataBytes + kGroups, 0, kRowBytes - kDataBytes - kGroups);
}

template <typename scalar_t>
void store_one(const at::Tensor& src, const at::Tensor& loc, at::Tensor& cache, int64_t tokens, int64_t heads) {
  const scalar_t* sp = src.data_ptr<scalar_t>();
  const int64_t* lp = loc.data_ptr<int64_t>();
  uint8_t* cp = cache.data_ptr<uint8_t>();
  const int64_t s_t = src.stride(0), s_h = src.stride(1);
  const int64_t c_s = cache.stride(0), c_h = cache.stride(1);
  at::parallel_for(0, tokens * heads, 1, [&](int64_t begin, int64_t end) {
    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t t = idx / heads, h = idx % heads;
      const int64_t slot = lp[t];
      if (slot < 0) {
        continue;
      }
      quantize_head<scalar_t>(sp + t * s_t + h * s_h, cp + slot * c_s + h * c_h);
    }
  });
}

}  // anonymous namespace

/**
 * \brief Quantize K or V heads to MXFP4 rows and write them into the KV cache.
 * \param src   [tokens, kv_heads, 256] bf16/fp16/fp32, last dim contiguous.
 * \param loc   [tokens] int64 destination slots; negative slots are skipped.
 * \param cache [slots, kv_heads, 144] uint8, last dim contiguous. Modified in place.
 */
void store_kv_mxfp4_cpu(at::Tensor& src, at::Tensor& loc, at::Tensor& cache) {
  CHECK_DIM(3, src);
  CHECK_DIM(3, cache);
  TORCH_CHECK(src.stride(2) == 1 && cache.stride(2) == 1, "store_kv_mxfp4: last dim must be contiguous");
  TORCH_CHECK(src.size(2) == kHeadDim && cache.size(2) == kRowBytes, "store_kv_mxfp4: bad head dim / row bytes");
  TORCH_CHECK(cache.scalar_type() == at::kByte, "store_kv_mxfp4: cache must be uint8");
  TORCH_CHECK(loc.scalar_type() == at::kLong && loc.is_contiguous(), "store_kv_mxfp4: loc must be contiguous int64");
  const int64_t tokens = loc.size(0);
  TORCH_CHECK(src.size(0) >= tokens && src.size(1) == cache.size(1), "store_kv_mxfp4: shape mismatch");
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, src.scalar_type(), "store_kv_mxfp4", [&] {
    store_one<scalar_t>(src, loc, cache, tokens, src.size(1));
  });
}
