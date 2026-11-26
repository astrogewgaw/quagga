// Simple reductions.
//
// Phase 0: `sum` exists mainly to exercise the per-target build and runtime
// dispatch end to end (tests run it under every available SIMD target).
#pragma once

#include "quagga/core/config.hpp"
#include "quagga/core/simd.hpp"

namespace quagga {
  namespace kernels {

    // Sum of a float32 array, accumulated in double. Float SIMD partial sums are
    // flushed into a double accumulator every `kBlock` elements to bound error.
    struct sum_f32 {
      template <class Arch>
      double operator()(Arch, const float* QUAGGA_RESTRICT x, index_t n) const;
    };

    template <class Arch>
    double sum_f32::operator()(Arch, const float* QUAGGA_RESTRICT x, index_t n) const {
      using batch = xsimd::batch<float, Arch>;
      constexpr index_t W = static_cast<index_t>(batch::size);
      constexpr index_t kBlock = 1024 * W;

      double total = 0.0;
      index_t i = 0;
      const index_t nvec = n - n % W;
      while (i < nvec) {
        const index_t end = (nvec - i > kBlock) ? i + kBlock : nvec;
        batch acc0(0.0f), acc1(0.0f);
        for (; i + 2 * W <= end; i += 2 * W) {
          acc0 += batch::load_unaligned(x + i);
          acc1 += batch::load_unaligned(x + i + W);
        }
        for (; i < end; i += W) acc0 += batch::load_unaligned(x + i);
        total += static_cast<double>(xsimd::reduce_add(acc0 + acc1));
      }
      for (; i < n; ++i) total += static_cast<double>(x[i]);
      return total;
    }

#define QUAGGA_REDUCE_KERNELS(EXTERN, A) \
  EXTERN template double sum_f32::operator()<A>(A, const float*, index_t) const;

#define QUAGGA_X_(A) QUAGGA_REDUCE_KERNELS(extern, A)
    QUAGGA_FOR_EACH_ARCH(QUAGGA_X_)
#undef QUAGGA_X_

  }  // namespace kernels

#ifndef QUAGGA_ARCH
  // Sum of `n` float32 values (double accumulation), using the active SIMD target.
  inline double sum(const float* x, index_t n) { return simd::dispatch(kernels::sum_f32{}, x, n); }
#endif

}  // namespace quagga
