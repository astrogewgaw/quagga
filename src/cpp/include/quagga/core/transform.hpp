// Element-wise transforms of dynamic spectra and lane-wise replacement.
//
//   affine        : out[i,j] = a[j] * x[i,j] + r[i] * b[j] + c[j], with masked
//                   samples kept or set to a constant; output in float32 or the
//                   input integer dtype (rounded half-to-even and clipped).
//                   One pass covers zero-DM, channel equalisation, baseline
//                   subtraction and output rescaling.
//   fill_rows     : replace whole time samples (rows) flagged in a 1-D mask.
//   fill_channels : replace whole channels flagged in a 1-D mask with noise.
//
// Baseline-only (uses replace.hpp / select.hpp).
#pragma once

#ifdef QUAGGA_ARCH
#  error "transform.hpp is baseline-only; do not include it in per-arch kernels"
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "quagga/core/config.hpp"
#include "quagga/core/parallel.hpp"
#include "quagga/core/replace.hpp"
#include "quagga/core/rng.hpp"
#include "quagga/core/runtime.hpp"
#include "quagga/core/view.hpp"
#include "quagga/stats/moments.hpp"
#include "quagga/stats/select.hpp"

namespace quagga {

  // Per-channel (a, b, c) and per-row (r) coefficients of `affine`. Null
  // pointers mean a = 1, b = 0, c = 0, r = 0.
  struct AffineCoeffs {
    const float* a = nullptr;
    const float* b = nullptr;
    const float* c = nullptr;
    const float* r = nullptr;
  };

  // out[i,j] = a[j] * x[i,j] + r[i] * b[j] + c[j]. Where mask[i,j] is set the
  // output is x[i,j] unchanged (keep_masked) or `fill`. x and out may alias
  // (in place) when they have the same type. NaN stays NaN in float output and
  // becomes `nan_value` in integer output.
  template <class T, class Out> void affine(View2D<const T> x, const std::uint8_t* mask,
                                            const AffineCoeffs& k, bool keep_masked, double fill,
                                            Out nan_value, View2D<Out> out, int nthreads = 0) {
    if (out.rows != x.rows || out.cols != x.cols)
      throw std::invalid_argument("affine: output shape mismatch");
    const index_t nr = x.rows, nc = x.cols;
    if (nr == 0 || nc == 0) return;
    const int nt = resolve_threads(nthreads);
    std::vector<float> a(static_cast<std::size_t>(nc), 1.0f), b(static_cast<std::size_t>(nc), 0.0f),
        c(static_cast<std::size_t>(nc), 0.0f);
    if (k.a) std::memcpy(a.data(), k.a, sizeof(float) * static_cast<std::size_t>(nc));
    if (k.b) std::memcpy(b.data(), k.b, sizeof(float) * static_cast<std::size_t>(nc));
    if (k.c) std::memcpy(c.data(), k.c, sizeof(float) * static_cast<std::size_t>(nc));
    const float* QUAGGA_RESTRICT pa = a.data();
    const float* QUAGGA_RESTRICT pb = b.data();
    const float* QUAGGA_RESTRICT pc = c.data();
    const Out fill_out = to_dtype_value<Out>(fill, nan_value);

    QUAGGA_OMP(parallel num_threads(nt))
    {
      std::vector<float> tmp(static_cast<std::size_t>(nc));
      QUAGGA_OMP_FOR(schedule(static))
      for (index_t i = 0; i < nr; ++i) {
        const T* xr = x.row(i);
        Out* orow = out.row(i);
        const float ri = k.r ? k.r[i] : 0.0f;
        float* QUAGGA_RESTRICT t = tmp.data();
        QUAGGA_SIMD()
        for (index_t j = 0; j < nc; ++j)
          t[j] = pa[j] * static_cast<float>(xr[j]) + (ri * pb[j] + pc[j]);
        const std::uint8_t* mrow = mask ? mask + i * x.stride : nullptr;
        if constexpr (std::is_same_v<Out, float>) {
          if (mrow) {
            for (index_t j = 0; j < nc; ++j)
              orow[j] = mrow[j] ? (keep_masked ? static_cast<float>(xr[j]) : fill_out) : t[j];
          } else {
            for (index_t j = 0; j < nc; ++j) orow[j] = t[j];
          }
        } else {
          for (index_t j = 0; j < nc; ++j) {
            if (mrow && mrow[j]) {
              orow[j] = keep_masked ? to_dtype_value<Out>(static_cast<double>(xr[j]), nan_value)
                                    : fill_out;
            } else {
              orow[j] = to_dtype_value<Out>(static_cast<double>(t[j]), nan_value);
            }
          }
        }
      }
    }
  }

  // out[i] = sum_j w[j] * x[i, j] (double accumulation; NaN propagates).
  // With w = good[j] / ngood this is the zero-DM series over unflagged channels.
  template <class T>
  void row_weighted_sum(View2D<const T> x, const double* w, double* out, int nthreads = 0) {
    const index_t nr = x.rows, nc = x.cols;
    const int nt = resolve_threads(nthreads);
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (index_t i = 0; i < nr; ++i) {
      const T* QUAGGA_RESTRICT row = x.row(i);
      double s = 0.0;
      QUAGGA_SIMD(reduction(+ : s))
      for (index_t j = 0; j < nc; ++j) s += w[j] * static_cast<double>(row[j]);
      out[i] = s;
    }
  }

  // Replace every sample of the rows flagged in `rows` (length x.rows).
  // Statistics for mean/median/noise are per channel over the unflagged rows,
  // excluding samples flagged in `mask` (2-D, may be null) and NaNs; channels
  // without such samples use the median of the other channels' statistics (or
  // `value`). Noise uses the counter RNG keyed on (seed, i * ncols + j).
  // Returns the number of rows replaced.
  template <class T> index_t fill_rows(View2D<T> x, const std::uint8_t* rows,
                                       const std::uint8_t* mask, FillMethod method, double value,
                                       std::uint64_t seed, int nthreads = 0) {
    const index_t nr = x.rows, nc = x.cols;
    index_t nflag = 0;
    for (index_t i = 0; i < nr; ++i) nflag += rows[i] ? 1 : 0;
    if (nflag == 0 || nc == 0) return nflag;
    const int nt = resolve_threads(nthreads);

    std::vector<double> center(static_cast<std::size_t>(nc), value);
    std::vector<double> spread(static_cast<std::size_t>(nc), 0.0);
    if (method != FillMethod::constant) {
      // Combined mask for the statistics: user flags plus flagged rows.
      std::vector<std::uint8_t> m(static_cast<std::size_t>(nr * nc));
      QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
      for (index_t i = 0; i < nr; ++i) {
        std::uint8_t* mr = m.data() + i * nc;
        if (rows[i]) {
          std::memset(mr, 1, static_cast<std::size_t>(nc));
        } else if (mask) {
          std::memcpy(mr, mask + i * x.stride, static_cast<std::size_t>(nc));
        } else {
          std::memset(mr, 0, static_cast<std::size_t>(nc));
        }
      }
      View2D<const T> cx{x.data, nr, nc, x.stride};
      if (method == FillMethod::median) {
        median(cx, m.data(), 0, center.data(), nthreads);
        detail::patch_channel_stats(center, value);
      } else {
        std::vector<double> var(static_cast<std::size_t>(nc));
        MomentsOut o;
        o.mean = center.data();
        o.var = var.data();
        column_moments(cx, m.data(), 0.0, o, nthreads);
        detail::patch_channel_stats(center, value);
        detail::patch_channel_stats(var, 0.0);
        if (method == FillMethod::noise)
          for (index_t j = 0; j < nc; ++j) spread[j] = std::sqrt(var[j]);
      }
    }

    const T nan_fill = to_dtype_value<T>(value, T{});
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (index_t i = 0; i < nr; ++i) {
      if (!rows[i]) continue;
      T* row = x.row(i);
      for (index_t j = 0; j < nc; ++j) {
        double v = center[j];
        if (method == FillMethod::noise) {
          const auto counter = static_cast<std::uint64_t>(i) * static_cast<std::uint64_t>(nc)
                               + static_cast<std::uint64_t>(j);
          v += spread[j] * rng::normal(seed, counter);
        }
        row[j] = to_dtype_value<T>(v, nan_fill);
      }
    }
    return nflag;
  }

  // Replace every sample of the channels flagged in `chans` (length x.cols)
  // with mean[j] + std[j] * N(0, 1) (counter RNG keyed on (seed, i * ncols + j);
  // std may be null for a constant fill). Returns the number of channels.
  template <class T> index_t fill_channels(View2D<T> x, const std::uint8_t* chans,
                                           const double* mean, const double* std,
                                           std::uint64_t seed, int nthreads = 0) {
    const index_t nr = x.rows, nc = x.cols;
    std::vector<index_t> bad;
    for (index_t j = 0; j < nc; ++j)
      if (chans[j]) bad.push_back(j);
    if (bad.empty() || nr == 0) return static_cast<index_t>(bad.size());
    const int nt = resolve_threads(nthreads);
    const index_t nb = static_cast<index_t>(bad.size());
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (index_t i = 0; i < nr; ++i) {
      T* row = x.row(i);
      for (index_t k = 0; k < nb; ++k) {
        const index_t j = bad[static_cast<std::size_t>(k)];
        double v = mean[j];
        if (std) {
          const auto counter = static_cast<std::uint64_t>(i) * static_cast<std::uint64_t>(nc)
                               + static_cast<std::uint64_t>(j);
          v += std[j] * rng::normal(seed, counter);
        }
        row[j] = to_dtype_value<T>(v, T{});
      }
    }
    return nb;
  }

}  // namespace quagga
