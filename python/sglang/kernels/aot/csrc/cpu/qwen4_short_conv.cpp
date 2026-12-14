#include <ATen/record_function.h>

#include <vector>

#include "common.h"
#include "vec.h"

// Packed-varlen PLE short convolution for prefill, same contract as the CUDA
// fused_qwen4_varlen_conv: x is [T, C] token-major, state is [slots, C, S]
// with S = (K - 1) * dilation, and taps before a sequence start read the
// request's old state. Old state values are rounded to x's dtype first.
namespace {

template <typename scalar_t, typename state_t>
void varlen_conv_kernel(
    const scalar_t* __restrict__ x,
    const float* __restrict__ wt,  // [K, C]
    const state_t* __restrict__ state,
    const int64_t* __restrict__ state_indices,
    const int64_t* __restrict__ query_start_loc,
    const int64_t* __restrict__ req_indices,
    const int64_t* __restrict__ token_offsets,
    scalar_t* __restrict__ out,
    int64_t num_tokens,
    int64_t C,
    int64_t K,
    int64_t S,
    int64_t dilation,
    bool apply_silu) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kVecSize = bVec::size();
  const int64_t c_vec = C / kVecSize * kVecSize;

  at::parallel_for(0, num_tokens, 16, [&](int64_t begin, int64_t end) {
    std::vector<float> acc(C);
    for (int64_t t = begin; t < end; ++t) {
      const int64_t req = req_indices[t];
      const int64_t offset = token_offsets[t];
      const int64_t seq_start = query_start_loc[req];
      const state_t* old = state + state_indices[req] * C * S;
      std::fill(acc.begin(), acc.end(), 0.f);
      for (int64_t k = 0; k < K; ++k) {
        const int64_t src = offset - (K - 1 - k) * dilation;
        const float* w = wt + k * C;
        if (src >= 0) {
          const scalar_t* row = x + (seq_start + src) * C;
          int64_t c = 0;
          for (; c < c_vec; c += kVecSize) {
            auto [x0, x1] = at::vec::convert_to_float(bVec::loadu(row + c));
            fVec a0 = fVec::loadu(acc.data() + c);
            fVec a1 = fVec::loadu(acc.data() + c + fVec::size());
            a0 = at::vec::fmadd(x0, fVec::loadu(w + c), a0);
            a1 = at::vec::fmadd(x1, fVec::loadu(w + c + fVec::size()), a1);
            a0.store(acc.data() + c);
            a1.store(acc.data() + c + fVec::size());
          }
          for (; c < C; ++c) {
            acc[c] += static_cast<float>(row[c]) * w[c];
          }
        } else {
          const int64_t col = S + src;
          for (int64_t c = 0; c < C; ++c) {
            const float v = static_cast<float>(static_cast<scalar_t>(static_cast<float>(old[c * S + col])));
            acc[c] += v * w[c];
          }
        }
      }
      scalar_t* dst = out + t * C;
      int64_t c = 0;
      const fVec one(1.f);
      for (; c < c_vec; c += kVecSize) {
        fVec a0 = fVec::loadu(acc.data() + c);
        fVec a1 = fVec::loadu(acc.data() + c + fVec::size());
        if (apply_silu) {
          a0 = a0 / (one + a0.neg().exp());
          a1 = a1 / (one + a1.neg().exp());
        }
        convert_from_float_ext<scalar_t>(a0, a1).store(dst + c);
      }
      for (; c < C; ++c) {
        float a = acc[c];
        if (apply_silu) {
          a = a / (1.f + std::exp(-a));
        }
        dst[c] = static_cast<scalar_t>(a);
      }
    }
  });
}

template <typename scalar_t, typename state_t>
void varlen_state_writeback(
    const scalar_t* __restrict__ x,
    state_t* __restrict__ state,
    const int64_t* __restrict__ state_indices,
    const int64_t* __restrict__ query_start_loc,
    const int64_t* __restrict__ track_indices,
    const int64_t* __restrict__ track_offsets,
    int64_t requests,
    int64_t C,
    int64_t S) {
  at::parallel_for(0, requests, 1, [&](int64_t begin, int64_t end) {
    std::vector<state_t> old(C * S);
    for (int64_t r = begin; r < end; ++r) {
      const int64_t seq_start = query_start_loc[r];
      const int64_t length = query_start_loc[r + 1] - seq_start;
      const int64_t main_index = state_indices[r];
      if (length <= 0) {
        continue;
      }
      // A slot can shift by less than S, so snapshot it before writing in place.
      std::copy(state + main_index * C * S, state + (main_index + 1) * C * S, old.begin());
      auto write = [&](int64_t slot, int64_t upto) {
        state_t* dst = state + slot * C * S;
        for (int64_t c = 0; c < C; ++c) {
          for (int64_t col = 0; col < S; ++col) {
            const int64_t src = upto - S + col;
            const scalar_t v = src >= 0 ? x[(seq_start + src) * C + c]
                                        : static_cast<scalar_t>(static_cast<float>(old[c * S + S + src]));
            dst[c * S + col] = static_cast<state_t>(static_cast<float>(v));
          }
        }
      };
      if (main_index != 0) {
        write(main_index, length);
      }
      if (track_indices != nullptr && track_indices[r] != 0) {
        write(track_indices[r], track_offsets[r]);
      }
    }
  });
}

}  // anonymous namespace

at::Tensor qwen4_varlen_conv_cpu(
    const at::Tensor& x,
    const at::Tensor& weight,
    at::Tensor& state,
    const at::Tensor& state_indices,
    const at::Tensor& query_start_loc,
    const at::Tensor& req_indices,
    const at::Tensor& token_offsets,
    int64_t dilation,
    const std::optional<at::Tensor>& track_indices,
    const std::optional<at::Tensor>& track_offsets,
    bool apply_silu) {
  RECORD_FUNCTION("sgl-kernel::qwen4_varlen_conv_cpu", std::vector<c10::IValue>({x, weight, state}));
  CHECK_INPUT(x);
  CHECK_INPUT(state);
  CHECK_DIM(2, x);
  CHECK_DIM(3, state);
  CHECK_DIM(3, weight);
  const int64_t T = x.size(0);
  const int64_t C = x.size(1);
  const int64_t K = weight.size(2);
  const int64_t S = state.size(2);
  TORCH_CHECK(weight.size(0) == C && weight.size(1) == 1, "qwen4_varlen_conv_cpu: bad weight shape");
  TORCH_CHECK(state.size(1) == C && S == (K - 1) * dilation && S > 0, "qwen4_varlen_conv_cpu: bad state shape");
  for (const auto* t : {&state_indices, &query_start_loc, &req_indices, &token_offsets}) {
    TORCH_CHECK(t->scalar_type() == at::kLong && t->is_contiguous() && t->dim() == 1, "qwen4_varlen_conv_cpu: index");
  }
  const int64_t requests = state_indices.size(0);
  TORCH_CHECK(query_start_loc.size(0) == requests + 1, "qwen4_varlen_conv_cpu: query_start_loc");
  TORCH_CHECK(req_indices.size(0) == T && token_offsets.size(0) == T, "qwen4_varlen_conv_cpu: token metadata");
  const bool has_track = track_indices.has_value();
  TORCH_CHECK(has_track == track_offsets.has_value(), "qwen4_varlen_conv_cpu: track metadata");
  if (has_track) {
    for (const auto* t : {&track_indices.value(), &track_offsets.value()}) {
      TORCH_CHECK(t->scalar_type() == at::kLong && t->is_contiguous() && t->numel() == requests, "track metadata");
    }
  }

  const at::Tensor wt = weight.reshape({C, K}).to(at::kFloat).t().contiguous();
  at::Tensor out = at::empty_like(x);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(x.scalar_type(), "qwen4_varlen_conv_cpu", [&] {
    using x_t = scalar_t;
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, state.scalar_type(), "qwen4_varlen_conv_state", [&] {
      using s_t = scalar_t;
      varlen_conv_kernel<x_t, s_t>(
          x.data_ptr<x_t>(),
          wt.data_ptr<float>(),
          state.data_ptr<s_t>(),
          state_indices.data_ptr<int64_t>(),
          query_start_loc.data_ptr<int64_t>(),
          req_indices.data_ptr<int64_t>(),
          token_offsets.data_ptr<int64_t>(),
          out.data_ptr<x_t>(),
          T,
          C,
          K,
          S,
          dilation,
          apply_silu);
      varlen_state_writeback<x_t, s_t>(
          x.data_ptr<x_t>(),
          state.data_ptr<s_t>(),
          state_indices.data_ptr<int64_t>(),
          query_start_loc.data_ptr<int64_t>(),
          has_track ? track_indices->data_ptr<int64_t>() : nullptr,
          has_track ? track_offsets->data_ptr<int64_t>() : nullptr,
          requests,
          C,
          S);
    });
  });
  return out;
}
