#include "common.h"
#include "vec.h"

namespace {

template <typename scalar_t>
void grouped_gemma_rmsnorm_kernel_impl(
    scalar_t* __restrict__ output,
    const scalar_t* __restrict__ input,
    const float* __restrict__ weight,
    int64_t rows,
    int64_t hidden_size,
    int64_t group_size,
    float eps) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kVecSize = bVec::size();
  const int64_t groups = hidden_size / group_size;

  at::parallel_for(0, rows * groups, 0, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const int64_t col = (i % groups) * group_size;
      const scalar_t* __restrict__ x = input + (i / groups) * hidden_size + col;
      scalar_t* __restrict__ y = output + (i / groups) * hidden_size + col;
      const float* __restrict__ w = weight + col;

      fVec acc{0.f};
      float acc_tail = 0.f;
      int64_t d = 0;
      for (; d <= group_size - kVecSize; d += kVecSize) {
        auto [x0, x1] = load_float_vec2(x + d);
        acc = acc + x0 * x0 + x1 * x1;
      }
      for (; d < group_size; ++d) {
        const float v = static_cast<float>(x[d]);
        acc_tail += v * v;
      }
      const float inv_rms = 1.f / std::sqrt((acc_tail + vec_reduce_sum(acc)) / group_size + eps);

      const fVec scale{inv_rms};
      const fVec one{1.f};
      d = 0;
      for (; d <= group_size - kVecSize; d += kVecSize) {
        auto [x0, x1] = load_float_vec2(x + d);
        fVec w0 = fVec::loadu(w + d);
        fVec w1 = fVec::loadu(w + d + fVec::size());
        store_float_vec2(y + d, x0 * scale * (one + w0), x1 * scale * (one + w1));
      }
      for (; d < group_size; ++d) {
        y[d] = static_cast<scalar_t>(static_cast<float>(x[d]) * inv_rms * (1.f + w[d]));
      }
    }
  });
}

}  // anonymous namespace

/**
 * \brief RMSNorm applied independently to each group_size-wide slice of every row, scaled by
 *        (1 + weight) with a per-column weight (Gemma style).
 * \param input      [rows, hidden_size] bf16/fp16, hidden_size divisible by group_size.
 * \param weight     [hidden_size], any floating dtype (used in fp32).
 * \param group_size Width of each normalized slice.
 * \param eps        Variance epsilon.
 * \return [rows, hidden_size] in the input dtype.
 */
at::Tensor grouped_gemma_rmsnorm_cpu(at::Tensor& input, at::Tensor& weight, int64_t group_size, double eps) {
  CHECK_INPUT(input);
  CHECK_DIM(2, input);
  const int64_t rows = input.size(0);
  const int64_t hidden_size = input.size(1);
  TORCH_CHECK(group_size > 0 && hidden_size % group_size == 0, "grouped_gemma_rmsnorm: bad group_size");
  CHECK_EQ(weight.numel(), hidden_size);
  at::Tensor w = weight.to(at::kFloat).contiguous();

  at::Tensor output = at::empty_like(input);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(), "grouped_gemma_rmsnorm_kernel", [&] {
    grouped_gemma_rmsnorm_kernel_impl<scalar_t>(
        output.data_ptr<scalar_t>(),
        input.data_ptr<scalar_t>(),
        w.data_ptr<float>(),
        rows,
        hidden_size,
        group_size,
        static_cast<float>(eps));
  });
  return output;
}
