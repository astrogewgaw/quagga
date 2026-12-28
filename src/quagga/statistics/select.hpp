// Copyright 2026 The quagga Authors
//
// Order statistics along either axis: quantiles (incl. median), MAD.
//
// Baseline code only (uses std::nth_element): never include from a per-arch
// kernel TU. NaN-aware and mask-aware: invalid samples are ignored; lanes with
// no valid samples give NaN. Quantiles use linear interpolation between order
// statistics (numpy's default "linear" method), so even-length medians are the
// mean of the two middle values.

#ifndef QUAGGA_STATISTICS_SELECT_HPP_
#define QUAGGA_STATISTICS_SELECT_HPP_

#ifdef QUAGGA_ARCH
#error "select.hpp is baseline-only, not for per-arch kernels"
#endif

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "quagga/base/aligned.hpp"
#include "quagga/base/config.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/base/view.hpp"

namespace quagga {

// 1 / Phi^-1(3/4): scales the MAD to the standard deviation for Gaussian data.
inline constexpr double kMadToStd = 1.482602218505602;

namespace internal {

template <typename T>
inline bool IsValid(T v) noexcept {
  if constexpr (std::is_floating_point_v<T>) {
    return !std::isnan(v);
  } else {
    (void)v;
    return true;
  }
}

// Quantiles of buf[0..n) (scrambled in place). `qs` must be sorted ascending
// in [0, 1]; writes nq values to out (stride out_stride).
void QuantilesInplace(double* buf, Index n, const double* qs, Index nq,
                      double* out, Index out_stride);

double MedianInplace(double* buf, Index n);

// Gather valid values of row i into buf; returns count.
template <typename T>
inline Index GatherRow(View2D<const T> x, const std::uint8_t* mask, Index i,
                       double* buf) {
  const T* row = x.row(i);
  const std::uint8_t* mrow = mask ? mask + i * x.stride : nullptr;
  Index n = 0;
  for (Index j = 0; j < x.cols; ++j) {
    if (IsValid(row[j]) && !(mrow && mrow[j])) {
      buf[n++] = static_cast<double>(row[j]);
    }
  }
  return n;
}

void CheckQs(const double* qs, Index nq);

// Visit every lane along `axis` with its valid values gathered into a
// contiguous double buffer: fn(lane_index, buf, n). axis 0 = per column (over
// rows), axis 1 = per row (over columns). Columns are gathered in tiles of
// kTile columns to keep the strided reads cache-friendly.
template <typename T, typename Fn>
void ForEachLane(View2D<const T> x, const std::uint8_t* mask, int axis,
                 int nthreads, Fn&& fn) {
  const int nt = ResolveThreads(nthreads);
  if (axis == 1) {
    QUAGGA_OMP(parallel num_threads(nt))
    {
      AlignedBuffer<double> buf(static_cast<std::size_t>(x.cols));
      QUAGGA_OMP_FOR(schedule(static))
      for (Index i = 0; i < x.rows; ++i) {
        const Index n = GatherRow(x, mask, i, buf.data());
        fn(i, buf.data(), n);
      }
    }
  } else if (axis == 0) {
    constexpr Index kTile = 16;
    const Index nr = x.rows, nc = x.cols;
    const Index ntiles = (nc + kTile - 1) / kTile;
    QUAGGA_OMP(parallel num_threads(nt))
    {
      AlignedBuffer<double> buf(
          static_cast<std::size_t>(kTile * (nr > 0 ? nr : 1)));
      Index counts[kTile];
      QUAGGA_OMP_FOR(schedule(static))
      for (Index t = 0; t < ntiles; ++t) {
        const Index c0 = t * kTile, c1 = (c0 + kTile < nc) ? c0 + kTile : nc;
        const Index w = c1 - c0;
        for (Index jj = 0; jj < w; ++jj) counts[jj] = 0;
        for (Index i = 0; i < nr; ++i) {
          const T* row = x.row(i) + c0;
          const std::uint8_t* mrow = mask ? mask + i * x.stride + c0 : nullptr;
          for (Index jj = 0; jj < w; ++jj) {
            if (IsValid(row[jj]) && !(mrow && mrow[jj])) {
              buf[static_cast<std::size_t>(jj * nr + counts[jj]++)] =
                  static_cast<double>(row[jj]);
            }
          }
        }
        for (Index jj = 0; jj < w; ++jj) {
          fn(c0 + jj, buf.data() + jj * nr, counts[jj]);
        }
      }
    }
  } else {
    throw std::invalid_argument("axis must be 0 or 1");
  }
}

}  // namespace internal

// Quantiles along `axis`. out has shape (nq, nlanes), row-major.
template <typename T>
void Quantiles(View2D<const T> x, const std::uint8_t* mask, int axis,
               const double* qs, Index nq, double* out, int nthreads = 0) {
  internal::CheckQs(qs, nq);
  const Index nlanes = axis == 0 ? x.cols : x.rows;
  internal::ForEachLane(
      x, mask, axis, nthreads, [&](Index lane, double* buf, Index n) {
        internal::QuantilesInplace(buf, n, qs, nq, out + lane, nlanes);
      });
}

// Median along `axis`; out has nlanes values.
template <typename T>
void Median(View2D<const T> x, const std::uint8_t* mask, int axis, double* out,
            int nthreads = 0) {
  const double q = 0.5;
  Quantiles(x, mask, axis, &q, 1, out, nthreads);
}

// Median absolute deviation along `axis`: median(|x - median(x)|) * scale.
// Optionally also writes the medians (center may be null).
template <typename T>
void Mad(View2D<const T> x, const std::uint8_t* mask, int axis, double scale,
         double* out, double* center, int nthreads = 0) {
  internal::ForEachLane(x, mask, axis, nthreads,
                        [&](Index lane, double* buf, Index n) {
                          const double med = internal::MedianInplace(buf, n);
                          for (Index k = 0; k < n; ++k) {
                            buf[k] = std::fabs(buf[k] - med);
                          }
                          out[lane] = internal::MedianInplace(buf, n) * scale;
                          if (center) center[lane] = med;
                        });
}

}  // namespace quagga

#endif  // QUAGGA_STATISTICS_SELECT_HPP_
