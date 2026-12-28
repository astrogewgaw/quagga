// Copyright 2026 The quagga Authors
//
// Simple reductions.
//
// Phase 0: `sum` exists mainly to exercise the per-target build and runtime
// dispatch end to end (tests run it under every available SIMD target).

#ifndef QUAGGA_STATISTICS_REDUCE_HPP_
#define QUAGGA_STATISTICS_REDUCE_HPP_

#include "quagga/base/config.hpp"
#include "quagga/base/simd.hpp"

namespace quagga {
namespace kernels {

// Sum of a float32 array, accumulated in double. Float SIMD partial sums are
// flushed into a double accumulator every `kBlock` elements to bound error.
struct SumF32 {
  template <typename Arch>
  double operator()(Arch, const float* QUAGGA_RESTRICT x, Index n) const;
};

template <typename Arch>
double SumF32::operator()(Arch, const float* QUAGGA_RESTRICT x, Index n) const {
  using Batch = xsimd::batch<float, Arch>;
  constexpr auto kWidth = static_cast<Index>(Batch::size);
  constexpr Index kBlock = 1024 * kWidth;

  double total = 0.0;
  Index i = 0;
  const Index nvec = n - n % kWidth;
  while (i < nvec) {
    const Index end = (nvec - i > kBlock) ? i + kBlock : nvec;
    Batch acc0(0.0f), acc1(0.0f);
    for (; i + 2 * kWidth <= end; i += 2 * kWidth) {
      acc0 += Batch::load_unaligned(x + i);
      acc1 += Batch::load_unaligned(x + i + kWidth);
    }
    for (; i < end; i += kWidth) acc0 += Batch::load_unaligned(x + i);
    total += static_cast<double>(xsimd::reduce_add(acc0 + acc1));
  }
  for (; i < n; ++i) total += static_cast<double>(x[i]);
  return total;
}

#define QUAGGA_REDUCE_KERNELS(EXTERN, A) \
  EXTERN template double SumF32::operator()<A>(A, const float*, Index) const;

#define QUAGGA_X_(A) QUAGGA_REDUCE_KERNELS(extern, A)
QUAGGA_FOR_EACH_ARCH(QUAGGA_X_)
#undef QUAGGA_X_

}  // namespace kernels

#ifndef QUAGGA_ARCH
// Sum of `n` float32 values (double accumulation), using the active SIMD
// target.
inline double Sum(const float* x, Index n) {
  return simd::Dispatch(kernels::SumF32{}, x, n);
}
#endif

}  // namespace quagga

#endif  // QUAGGA_STATISTICS_REDUCE_HPP_
