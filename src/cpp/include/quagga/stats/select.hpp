// Order statistics along either axis: quantiles (incl. median), MAD.
//
// Baseline code only (uses std::nth_element): never include from a per-arch
// kernel TU. NaN-aware and mask-aware: invalid samples are ignored; lanes with
// no valid samples give NaN. Quantiles use linear interpolation between order
// statistics (numpy's default "linear" method), so even-length medians are the
// mean of the two middle values.
#pragma once

#ifdef QUAGGA_ARCH
#  error "select.hpp is baseline-only (STL selection); do not include it in per-arch kernels"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "quagga/core/aligned.hpp"
#include "quagga/core/config.hpp"
#include "quagga/core/parallel.hpp"
#include "quagga/core/runtime.hpp"
#include "quagga/core/view.hpp"

namespace quagga {

  // 1 / Phi^-1(3/4): scales the MAD to the standard deviation for Gaussian data.
  inline constexpr double kMadToStd = 1.482602218505602;

  namespace detail {

    template <class T> inline bool is_valid(T v) noexcept {
      if constexpr (std::is_floating_point_v<T>) {
        return !std::isnan(v);
      } else {
        (void)v;
        return true;
      }
    }

    // Quantiles of buf[0..n) (scrambled in place). `qs` must be sorted ascending
    // in [0, 1]; writes nq values to out (stride out_stride).
    inline void quantiles_inplace(double* buf, index_t n, const double* qs, index_t nq, double* out,
                                  index_t out_stride) {
      constexpr double nan = std::numeric_limits<double>::quiet_NaN();
      if (n == 0) {
        for (index_t k = 0; k < nq; ++k) out[k * out_stride] = nan;
        return;
      }
      // Partition progressively: after nth_element at r, [0, r) <= buf[r] <= (r, n).
      index_t done = 0;  // elements [0, done) are final-ordered relative to the rest
      for (index_t k = 0; k < nq; ++k) {
        const double pos = qs[k] * static_cast<double>(n - 1);
        const index_t lo = static_cast<index_t>(std::floor(pos));
        const index_t hi = lo + 1 < n ? lo + 1 : lo;
        const double frac = pos - static_cast<double>(lo);
        if (lo >= done) {
          std::nth_element(buf + done, buf + lo, buf + n);
          done = lo;
        }
        const double vlo = buf[lo];
        double vhi = vlo;
        if (hi != lo && frac > 0) {
          // Smallest element of the upper partition.
          vhi = *std::min_element(buf + lo + 1, buf + n);
        }
        out[k * out_stride] = vlo + frac * (vhi - vlo);
      }
    }

    inline double median_inplace(double* buf, index_t n) {
      const double q = 0.5;
      double out;
      quantiles_inplace(buf, n, &q, 1, &out, 1);
      return out;
    }

    // Gather valid values of row i into buf; returns count.
    template <class T>
    inline index_t gather_row(View2D<const T> x, const std::uint8_t* mask, index_t i, double* buf) {
      const T* row = x.row(i);
      const std::uint8_t* mrow = mask ? mask + i * x.stride : nullptr;
      index_t n = 0;
      for (index_t j = 0; j < x.cols; ++j) {
        if (is_valid(row[j]) && !(mrow && mrow[j])) buf[n++] = static_cast<double>(row[j]);
      }
      return n;
    }

    inline void check_qs(const double* qs, index_t nq) {
      for (index_t k = 0; k < nq; ++k) {
        if (!(qs[k] >= 0.0 && qs[k] <= 1.0))
          throw std::invalid_argument("quantiles must be in [0, 1]");
        if (k > 0 && qs[k] < qs[k - 1]) throw std::invalid_argument("quantiles must be sorted");
      }
    }

    // Visit every lane along `axis` with its valid values gathered into a
    // contiguous double buffer: fn(lane_index, buf, n). axis 0 = per channel (over
    // time), axis 1 = per sample (over channels). Columns are gathered in tiles of
    // kTile channels to keep the strided reads cache-friendly.
    template <class T, class Fn> void for_each_lane(View2D<const T> x, const std::uint8_t* mask,
                                                    int axis, int nthreads, Fn&& fn) {
      const int nt = resolve_threads(nthreads);
      if (axis == 1) {
        QUAGGA_OMP(parallel num_threads(nt)) {
          AlignedBuffer<double> buf(static_cast<std::size_t>(x.cols));
            QUAGGA_OMP(for schedule(static))
            for (index_t i = 0; i < x.rows; ++i) {
              const index_t n = gather_row(x, mask, i, buf.data());
              fn(i, buf.data(), n);
            }
        }
      } else if (axis == 0) {
        constexpr index_t kTile = 16;
        const index_t nr = x.rows, nc = x.cols;
        const index_t ntiles = (nc + kTile - 1) / kTile;
        QUAGGA_OMP(parallel num_threads(nt)) {
          AlignedBuffer<double> buf(static_cast<std::size_t>(kTile * (nr > 0 ? nr : 1)));
          index_t counts[kTile];
            QUAGGA_OMP(for schedule(static))
            for (index_t t = 0; t < ntiles; ++t) {
              const index_t c0 = t * kTile, c1 = (c0 + kTile < nc) ? c0 + kTile : nc;
              const index_t w = c1 - c0;
              for (index_t jj = 0; jj < w; ++jj) counts[jj] = 0;
              for (index_t i = 0; i < nr; ++i) {
                const T* row = x.row(i) + c0;
                const std::uint8_t* mrow = mask ? mask + i * x.stride + c0 : nullptr;
                for (index_t jj = 0; jj < w; ++jj) {
                  if (is_valid(row[jj]) && !(mrow && mrow[jj])) {
                    buf[static_cast<std::size_t>(jj * nr + counts[jj]++)]
                        = static_cast<double>(row[jj]);
                  }
                }
              }
              for (index_t jj = 0; jj < w; ++jj) fn(c0 + jj, buf.data() + jj * nr, counts[jj]);
            }
        }
      } else {
        throw std::invalid_argument("axis must be 0 or 1");
      }
    }

  }  // namespace detail

  // Quantiles along `axis`. out has shape (nq, nlanes), row-major.
  template <class T> void quantiles(View2D<const T> x, const std::uint8_t* mask, int axis,
                                    const double* qs, index_t nq, double* out, int nthreads = 0) {
    detail::check_qs(qs, nq);
    const index_t nlanes = axis == 0 ? x.cols : x.rows;
    detail::for_each_lane(x, mask, axis, nthreads, [&](index_t lane, double* buf, index_t n) {
      detail::quantiles_inplace(buf, n, qs, nq, out + lane, nlanes);
    });
  }

  // Median along `axis`; out has nlanes values.
  template <class T> void median(View2D<const T> x, const std::uint8_t* mask, int axis, double* out,
                                 int nthreads = 0) {
    const double q = 0.5;
    quantiles(x, mask, axis, &q, 1, out, nthreads);
  }

  // Median absolute deviation along `axis`: median(|x - median(x)|) * scale.
  // Optionally also writes the medians (center may be null).
  template <class T> void mad(View2D<const T> x, const std::uint8_t* mask, int axis, double scale,
                              double* out, double* center, int nthreads = 0) {
    detail::for_each_lane(x, mask, axis, nthreads, [&](index_t lane, double* buf, index_t n) {
      const double med = detail::median_inplace(buf, n);
      for (index_t k = 0; k < n; ++k) buf[k] = std::fabs(buf[k] - med);
      out[lane] = detail::median_inplace(buf, n) * scale;
      if (center) center[lane] = med;
    });
  }

}  // namespace quagga
