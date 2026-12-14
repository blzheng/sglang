// QSA sparse attention for many query rows over a compact KV range (prefill).
//
// The per-row kernel in decode.cpp gathers every row's own topk slots and runs AVX512 dot products, so the
// K/V rows of a prefill chunk are re-read and re-multiplied once per query row. Here K/V are packed once
// into AMX VNNI chunks over the compact slot range, and groups of consecutive query rows (x heads of one KV
// head) run flash attention over the chunks any row of the group selects. A per-row selection bitmap masks
// the keys a row did not pick, so the result equals attention over each row's slot set.

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "common.h"
#include "flash_attn.h"
#include "gemm.h"
#include "vec.h"

namespace {

constexpr int kQsaBlockM = 128;
constexpr int kQsaBlockN = 256;
constexpr int kWordsPerChunk = kQsaBlockN / 64;

// s[0, n) <- -inf where the bit in `bits` is clear
inline void qsa_apply_bitmask(float* __restrict__ s, const uint64_t* __restrict__ bits, int n) {
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();
#if defined(CPU_CAPABILITY_AVX512)
  const __m512 vneg = _mm512_set1_ps(kNegInf);
  int j = 0;
  for (; j + 16 <= n; j += 16) {
    const __mmask16 mk = static_cast<__mmask16>(bits[j >> 6] >> (j & 63));
    _mm512_storeu_ps(s + j, _mm512_mask_mov_ps(vneg, mk, _mm512_loadu_ps(s + j)));
  }
  for (; j < n; ++j) {
    if (!((bits[j >> 6] >> (j & 63)) & 1)) s[j] = kNegInf;
  }
#else
  for (int j = 0; j < n; ++j) {
    if (!((bits[j >> 6] >> (j & 63)) & 1)) s[j] = kNegInf;
  }
#endif
}

template <typename scalar_t, typename index_t>
void qsa_prefill_amx_kernel(
    scalar_t* __restrict__ output,
    const scalar_t* __restrict__ query,
    const scalar_t* __restrict__ kp,
    const scalar_t* __restrict__ vp,
    const index_t* __restrict__ slots,
    const int64_t* __restrict__ valid_lens,
    int64_t rows,
    int64_t num_heads,
    int64_t num_heads_kv,
    int64_t head_size,
    int64_t head_size_v,
    int64_t topk,
    int64_t U,
    int64_t G,
    int64_t q_strideM,
    int64_t q_strideH,
    float sm_scale) {
  const int64_t ng = num_heads / num_heads_kv;
  const int64_t NC = div_up(U, static_cast<int64_t>(kQsaBlockN));
  const int64_t W = NC * kWordsPerChunk;
  const int64_t NG = div_up(rows, G);
  const int64_t Mmax = G * ng;
  const int64_t kp_chunk = head_size * kQsaBlockN;
  const int64_t vp_chunk = kQsaBlockN * head_size_v;

  at::parallel_for(0, num_heads_kv * NG, 0, [&](int64_t begin, int64_t end) {
    std::vector<uint64_t> bits(G * W);
    std::vector<scalar_t> a_tmp(Mmax * head_size);
    std::vector<float> s_i(Mmax * kQsaBlockN);
    std::vector<scalar_t> s_delta(Mmax * kQsaBlockN);
    std::vector<float> v_prime(Mmax * head_size_v);
    std::vector<float> s_prime(Mmax), m_prime(Mmax);
    std::vector<uint8_t> row_on(G);

    for (int64_t t = begin; t < end; ++t) {
      const int64_t h_kv = t / NG;
      const int64_t gi = t % NG;
      const int64_t r0 = gi * G;
      const int64_t gs = std::min(G, rows - r0);
      const int64_t M = gs * ng;

      std::fill(bits.begin(), bits.begin() + gs * W, 0);
      int64_t kmax = -1;
      for (int64_t g = 0; g < gs; ++g) {
        const index_t* rs = slots + (r0 + g) * topk;
        uint64_t* rb = bits.data() + g * W;
        for (int64_t j = 0; j < valid_lens[r0 + g]; ++j) {
          const int64_t s = rs[j];
          rb[s >> 6] |= uint64_t{1} << (s & 63);
          kmax = std::max(kmax, s);
        }
      }

      for (int64_t g = 0; g < gs; ++g) {
        for (int64_t hh = 0; hh < ng; ++hh) {
          std::memcpy(
              a_tmp.data() + (g * ng + hh) * head_size,
              query + (r0 + g) * q_strideM + (h_kv * ng + hh) * q_strideH,
              head_size * sizeof(scalar_t));
        }
      }
      fill_stub(v_prime.data(), 0.f, static_cast<int>(M * head_size_v));
      fill_stub(s_prime.data(), 0.f, static_cast<int>(M));
      fill_stub(m_prime.data(), -std::numeric_limits<float>::infinity(), static_cast<int>(M));

      const int64_t c_end = kmax < 0 ? 0 : kmax / kQsaBlockN + 1;
      for (int64_t c = 0; c < c_end; ++c) {
        bool any = false;
        for (int64_t g = 0; g < gs; ++g) {
          const uint64_t* w = bits.data() + g * W + c * kWordsPerChunk;
          row_on[g] = (w[0] | w[1] | w[2] | w[3]) != 0;
          any |= row_on[g];
        }
        if (!any) {
          continue;
        }
        const int n_size = static_cast<int>(std::min<int64_t>(kQsaBlockN, U - c * kQsaBlockN));
        const int padded_n = div_up(n_size, TILE_K) * TILE_K;

        at::native::cpublas::brgemm(
            M, n_size, head_size, head_size, kQsaBlockN, kQsaBlockN, /* add_C */ false, a_tmp.data(),
            kp + (h_kv * NC + c) * kp_chunk, s_i.data());

        for (int64_t g = 0; g < gs; ++g) {
          for (int64_t hh = 0; hh < ng; ++hh) {
            const int64_t m = g * ng + hh;
            if (!row_on[g]) {
              // this row selects nothing in the chunk: contribute zero weights and keep its softmax state
              fill_stub(s_delta.data() + m * kQsaBlockN, 0.f, padded_n);
              continue;
            }
            qsa_apply_bitmask(s_i.data() + m * kQsaBlockN, bits.data() + g * W + c * kWordsPerChunk, n_size);
            flash_attn_softmax<scalar_t, kQsaBlockM, kQsaBlockN>::apply(
                s_i.data(), s_delta.data(), v_prime.data(), s_prime.data(), m_prime.data(), M, n_size, padded_n,
                head_size_v, sm_scale, m);
          }
        }

        at::native::cpublas::brgemm(
            M, head_size_v, padded_n, kQsaBlockN, head_size_v, head_size_v, /* add_C */ true, s_delta.data(),
            vp + (h_kv * NC + c) * vp_chunk, v_prime.data());
      }

      for (int64_t g = 0; g < gs; ++g) {
        for (int64_t hh = 0; hh < ng; ++hh) {
          const int64_t m = g * ng + hh;
          scalar_t* out = output + ((r0 + g) * num_heads + h_kv * ng + hh) * head_size_v;
          const float s = s_prime[m] > 0.f ? 1.f / s_prime[m] : 0.f;
          copy_stub<scalar_t>(out, v_prime.data() + m * head_size_v, s, static_cast<int>(head_size_v));
        }
      }
    }
    at::native::cpublas::brgemm_release();
  });
}

}  // anonymous namespace

// query [rows, H, D]; kc/vc [U, H_kv, D] compact KV rows; slots [rows, topk] indices into [0, U) with the valid
// entries first (valid_lens[r] of them). Returns false (and leaves `output` untouched) when the dense chunk work
// over the groups' selected chunks is too large compared to the per-row sparse work.
bool qsa_sparse_attention_prefill_amx(
    at::Tensor& output,
    const at::Tensor& query,
    const at::Tensor& kc,
    const at::Tensor& vc,
    const at::Tensor& slots,
    const at::Tensor& valid_lens,
    double sm_scale) {
  const int64_t rows = query.size(0);
  const int64_t num_heads = query.size(1);
  const int64_t head_size = query.size(2);
  const int64_t U = kc.size(0);
  const int64_t num_heads_kv = kc.size(1);
  const int64_t head_size_v = vc.size(2);
  const int64_t topk = slots.size(1);
  if (rows == 0 || U == 0 || head_size % TILE_K != 0 || head_size_v % TILE_K != 0 ||
      kc.scalar_type() != query.scalar_type() || vc.scalar_type() != query.scalar_type() || !kc.is_contiguous() ||
      !vc.is_contiguous() || query.stride(2) != 1 || !output.is_contiguous()) {
    return false;
  }
  const int64_t ng = num_heads / num_heads_kv;
  const int64_t G = std::max<int64_t>(1, kQsaBlockM / ng);
  const int64_t NG = div_up(rows, G);
  const int64_t NC = div_up(U, static_cast<int64_t>(kQsaBlockN));

  // Cost model: chunks the AMX path computes per group vs the slots the per-row kernel visits.
  const char* force = std::getenv("SGLANG_CPU_QSA_PREFILL_AMX");
  const double ratio = force ? std::atof(force) : 4.0;
  if (ratio <= 0) {
    return false;
  }
  const int64_t* lens = valid_lens.data_ptr<int64_t>();
  std::vector<int64_t> group_chunks(NG);
  // A row that lists a slot twice weighs it twice in the per-row kernel but once in the bitmap; fall back then.
  std::atomic<bool> has_dup{false};
  AT_DISPATCH_INDEX_TYPES(slots.scalar_type(), "qsa_prefill_amx_cost", [&] {
    const index_t* sl = slots.data_ptr<index_t>();
    at::parallel_for(0, NG, 0, [&](int64_t begin, int64_t end) {
      std::vector<uint8_t> occ(NC);
      std::vector<uint64_t> seen(div_up(U, int64_t{64}), 0);
      for (int64_t gi = begin; gi < end; ++gi) {
        std::fill(occ.begin(), occ.end(), 0);
        const int64_t r1 = std::min(rows, (gi + 1) * G);
        for (int64_t r = gi * G; r < r1; ++r) {
          const index_t* rs = sl + r * topk;
          bool dup = false;
          for (int64_t j = 0; j < lens[r]; ++j) {
            const int64_t s = rs[j];
            const uint64_t bit = uint64_t{1} << (s & 63);
            dup |= (seen[s >> 6] & bit) != 0;
            seen[s >> 6] |= bit;
            occ[s / kQsaBlockN] = 1;
          }
          for (int64_t j = 0; j < lens[r]; ++j) {
            seen[rs[j] >> 6] = 0;
          }
          if (dup) {
            has_dup.store(true, std::memory_order_relaxed);
          }
        }
        group_chunks[gi] = std::count(occ.begin(), occ.end(), uint8_t{1});
      }
    });
  });
  if (has_dup.load()) {
    return false;
  }
  double dense = 0, sparse = 0;
  for (int64_t gi = 0; gi < NG; ++gi) {
    dense += static_cast<double>(group_chunks[gi]) * kQsaBlockN * std::min(G, rows - gi * G);
  }
  for (int64_t r = 0; r < rows; ++r) {
    sparse += lens[r];
  }
  if (dense > ratio * sparse) {
    return false;
  }

  // pack K as [H_kv][chunk][D/2][BLOCK_N][2] and V as [H_kv][chunk][BLOCK_N/2][Dv][2]; the tail chunk is zero padded
  auto kp = at::empty({num_heads_kv, NC, head_size * kQsaBlockN}, query.options());
  auto vp = at::empty({num_heads_kv, NC, kQsaBlockN * head_size_v}, query.options());
  AT_DISPATCH_REDUCED_FLOATING_TYPES(query.scalar_type(), "qsa_prefill_amx", [&] {
    const scalar_t* kd = kc.data_ptr<scalar_t>();
    const scalar_t* vd = vc.data_ptr<scalar_t>();
    scalar_t* kpp = kp.data_ptr<scalar_t>();
    scalar_t* vpp = vp.data_ptr<scalar_t>();
    at::parallel_for(0, num_heads_kv * NC, 0, [&](int64_t begin, int64_t end) {
      for (int64_t t = begin; t < end; ++t) {
        const int64_t h = t / NC;
        const int64_t c = t % NC;
        const int n_size = static_cast<int>(std::min<int64_t>(kQsaBlockN, U - c * kQsaBlockN));
        scalar_t* kdst = kpp + t * head_size * kQsaBlockN;
        scalar_t* vdst = vpp + t * kQsaBlockN * head_size_v;
        if (n_size < kQsaBlockN) {
          std::memset(kdst, 0, head_size * kQsaBlockN * sizeof(scalar_t));
          std::memset(vdst, 0, kQsaBlockN * head_size_v * sizeof(scalar_t));
        }
        pack_vnni<scalar_t>(
            kdst, kd + (c * kQsaBlockN * num_heads_kv + h) * head_size, n_size, static_cast<int>(head_size),
            static_cast<int>(num_heads_kv * head_size), kQsaBlockN);
        pack_vnni2<scalar_t, scalar_t, int32_t, false>(
            vdst, vd + (c * kQsaBlockN * num_heads_kv + h) * head_size_v, nullptr, nullptr, n_size,
            static_cast<int>(head_size_v), static_cast<int>(num_heads_kv * head_size_v),
            static_cast<int>(head_size_v));
      }
    });
    AT_DISPATCH_INDEX_TYPES(slots.scalar_type(), "qsa_prefill_amx_idx", [&] {
      qsa_prefill_amx_kernel<scalar_t, index_t>(
          output.data_ptr<scalar_t>(), query.data_ptr<scalar_t>(), kpp, vpp, slots.data_ptr<index_t>(), lens, rows,
          num_heads, num_heads_kv, head_size, head_size_v, topk, U, G, query.stride(0), query.stride(1),
          static_cast<float>(sm_scale));
    });
  });
  return true;
}
