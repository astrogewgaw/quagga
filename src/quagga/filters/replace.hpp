// Copyright 2026 The quagga Authors
//
// Replacement of flagged samples, and conversion back to integer dtypes.
//
// Baseline-only (uses select.hpp).

#ifndef QUAGGA_FILTERS_REPLACE_HPP_
#define QUAGGA_FILTERS_REPLACE_HPP_

#ifdef QUAGGA_ARCH
#error "replace.hpp is baseline-only, not for per-arch kernels"
#endif

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "quagga/base/config.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/base/rng.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/base/view.hpp"
#include "quagga/statistics/moments.hpp"
#include "quagga/statistics/select.hpp"

namespace quagga {

// Round half to even and clip to T's range (numpy.around + clip, as jess
// `ToDtype`). NaN maps to `nan_value`. Identity cast for floating T.
template <typename T>
inline T ToDtypeValue(double v, T nan_value) noexcept {
  if constexpr (std::is_floating_point_v<T>) {
    (void)nan_value;
    return static_cast<T>(v);
  } else {
    if (std::isnan(v)) return nan_value;
    const double r = std::nearbyint(v);  // default rounding: half to even
    constexpr auto kLo = static_cast<double>(std::numeric_limits<T>::min());
    constexpr auto kHi = static_cast<double>(std::numeric_limits<T>::max());
    return static_cast<T>(r < kLo ? kLo : (r > kHi ? kHi : r));
  }
}

// float32 -> T (uint8/uint16/float32) with rounding and clipping.
template <typename T>
void ToDtype(const float* in, T* out, Index n, T nan_value, int nthreads = 0) {
  const int nt = ResolveThreads(nthreads);
  QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
  for (Index i = 0; i < n; ++i) {
    out[i] = ToDtypeValue<T>(static_cast<double>(in[i]), nan_value);
  }
}

enum class FillMethod : int {
  kConstant = 0,
  kMean = 1,
  kMedian = 2,
  kNoise = 3
};

FillMethod ParseFill(const std::string& s);

namespace internal {
// Replace non-finite per-channel statistics (fully flagged channels) with the
// median of the finite ones, or `fallback` if there are none.
void PatchChannelStats(std::vector<double>& v, double fallback);
}  // namespace internal

// Replace flagged samples (mask != 0, or NaN for float data) in place.
//   constant : `value`
//   mean     : per-channel (row) mean of the unflagged samples
//   median   : per-channel median of the unflagged samples
//   noise    : Gaussian with the per-channel mean and std of the unflagged
//              samples, from a counter-based RNG keyed on (seed, i * ncols +
//              j), so the result is independent of thread count.
// x is (nchans, nsamples).
// Channels with no unflagged samples use the median of the other channels'
// statistics (or `value` if every channel is flagged). Integer outputs are
// rounded half-to-even and clipped. Returns the number of samples replaced.
template <typename T>
std::int64_t FillMasked(View2D<T> x, const std::uint8_t* mask,
                        FillMethod method, double value, std::uint64_t seed,
                        int nthreads = 0) {
  const Index nr = x.rows, nc = x.cols;
  if (nr == 0 || nc == 0) return 0;
  const int nt = ResolveThreads(nthreads);
  View2D<const T> cx = x;

  std::vector<double> center(static_cast<std::size_t>(nr), value);
  std::vector<double> spread(static_cast<std::size_t>(nr), 0.0);
  if (method == FillMethod::kMean || method == FillMethod::kNoise) {
    std::vector<double> var(static_cast<std::size_t>(nr));
    MomentsOut o;
    o.mean = center.data();
    o.var = var.data();
    RowMoments(cx, mask, 0.0, o, nthreads);
    internal::PatchChannelStats(center, value);
    internal::PatchChannelStats(var, 0.0);
    for (Index i = 0; i < nr; ++i) spread[i] = std::sqrt(var[i]);
  } else if (method == FillMethod::kMedian) {
    Median(cx, mask, 1, center.data(), nthreads);
    internal::PatchChannelStats(center, value);
  }

  const T nan_fill = ToDtypeValue<T>(value, T{});
  std::int64_t replaced = 0;
  QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static)
                              reduction(+ : replaced))
  for (Index i = 0; i < nr; ++i) {
    T* row = x.row(i);
    const std::uint8_t* mrow = mask ? mask + i * x.stride : nullptr;
    for (Index j = 0; j < nc; ++j) {
      bool bad = mrow && mrow[j];
      if constexpr (std::is_floating_point_v<T>) {
        bad = bad || std::isnan(row[j]);
      }
      if (!bad) continue;
      double v = center[i];
      if (method == FillMethod::kNoise) {
        const auto counter =
            static_cast<std::uint64_t>(i) * static_cast<std::uint64_t>(nc) +
            static_cast<std::uint64_t>(j);
        v += spread[i] * rng::Normal(seed, counter);
      }
      row[j] = ToDtypeValue<T>(v, nan_fill);
      ++replaced;
    }
  }
  return replaced;
}

}  // namespace quagga

#endif  // QUAGGA_FILTERS_REPLACE_HPP_
