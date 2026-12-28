// Replacement of flagged samples, and conversion back to integer dtypes.
//
// Baseline-only (uses select.hpp).
#pragma once

#ifdef QUAGGA_ARCH
#  error "replace.hpp is baseline-only; do not include it in per-arch kernels"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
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
  // `to_dtype`). NaN maps to `nan_value`. Identity cast for floating T.
  template <class T> inline T to_dtype_value(double v, T nan_value) noexcept {
    if constexpr (std::is_floating_point_v<T>) {
      (void)nan_value;
      return static_cast<T>(v);
    } else {
      if (std::isnan(v)) return nan_value;
      const double r = std::nearbyint(v);  // default rounding: half to even
      constexpr double lo = static_cast<double>(std::numeric_limits<T>::min());
      constexpr double hi = static_cast<double>(std::numeric_limits<T>::max());
      return static_cast<T>(r < lo ? lo : (r > hi ? hi : r));
    }
  }

  // float32 -> T (uint8/uint16/float32) with rounding and clipping.
  template <class T>
  void to_dtype(const float* in, T* out, index_t n, T nan_value, int nthreads = 0) {
    const int nt = resolve_threads(nthreads);
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (index_t i = 0; i < n; ++i)
      out[i] = to_dtype_value<T>(static_cast<double>(in[i]), nan_value);
  }

  enum class FillMethod : int { constant = 0, mean = 1, median = 2, noise = 3 };

  inline FillMethod parse_fill(const std::string& s) {
    if (s == "constant") return FillMethod::constant;
    if (s == "mean") return FillMethod::mean;
    if (s == "median") return FillMethod::median;
    if (s == "noise") return FillMethod::noise;
    throw std::invalid_argument("unknown fill method '" + s
                                + "' (expected constant, mean, median or noise)");
  }

  namespace detail {
    // Replace non-finite per-channel statistics (fully flagged channels) with the
    // median of the finite ones, or `fallback` if there are none.
    inline void patch_channel_stats(std::vector<double>& v, double fallback) {
      std::vector<double> finite;
      finite.reserve(v.size());
      for (double a : v)
        if (std::isfinite(a)) finite.push_back(a);
      double rep = fallback;
      if (!finite.empty()) rep = median_inplace(finite.data(), static_cast<index_t>(finite.size()));
      for (double& a : v)
        if (!std::isfinite(a)) a = rep;
    }
  }  // namespace detail

  // Replace flagged samples (mask != 0, or NaN for float data) in place.
  //   constant : `value`
  //   mean     : per-channel (row) mean of the unflagged samples
  //   median   : per-channel median of the unflagged samples
  //   noise    : Gaussian with the per-channel mean and std of the unflagged
  //              samples, from a counter-based RNG keyed on (seed, i * ncols + j),
  //              so the result is independent of thread count.
  // x is (nchans, nsamples).
  // Channels with no unflagged samples use the median of the other channels'
  // statistics (or `value` if every channel is flagged). Integer outputs are
  // rounded half-to-even and clipped. Returns the number of samples replaced.
  template <class T> std::int64_t fill_masked(View2D<T> x, const std::uint8_t* mask,
                                              FillMethod method, double value, std::uint64_t seed,
                                              int nthreads = 0) {
    const index_t nr = x.rows, nc = x.cols;
    if (nr == 0 || nc == 0) return 0;
    const int nt = resolve_threads(nthreads);
    View2D<const T> cx = x;

    std::vector<double> center(static_cast<std::size_t>(nr), value);
    std::vector<double> spread(static_cast<std::size_t>(nr), 0.0);
    if (method == FillMethod::mean || method == FillMethod::noise) {
      std::vector<double> var(static_cast<std::size_t>(nr));
      MomentsOut o;
      o.mean = center.data();
      o.var = var.data();
      row_moments(cx, mask, 0.0, o, nthreads);
      detail::patch_channel_stats(center, value);
      detail::patch_channel_stats(var, 0.0);
      for (index_t i = 0; i < nr; ++i) spread[i] = std::sqrt(var[i]);
    } else if (method == FillMethod::median) {
      median(cx, mask, 1, center.data(), nthreads);
      detail::patch_channel_stats(center, value);
    }

    const T nan_fill = to_dtype_value<T>(value, T{});
    std::int64_t replaced = 0;
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static) reduction(+ : replaced))
    for (index_t i = 0; i < nr; ++i) {
      T* row = x.row(i);
      const std::uint8_t* mrow = mask ? mask + i * x.stride : nullptr;
      for (index_t j = 0; j < nc; ++j) {
        bool bad = mrow && mrow[j];
        if constexpr (std::is_floating_point_v<T>) bad = bad || std::isnan(row[j]);
        if (!bad) continue;
        double v = center[i];
        if (method == FillMethod::noise) {
          const auto counter = static_cast<std::uint64_t>(i) * static_cast<std::uint64_t>(nc)
                               + static_cast<std::uint64_t>(j);
          v += spread[i] * rng::normal(seed, counter);
        }
        row[j] = to_dtype_value<T>(v, nan_fill);
        ++replaced;
      }
    }
    return replaced;
  }

}  // namespace quagga
