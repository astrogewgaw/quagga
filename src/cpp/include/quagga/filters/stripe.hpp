// Building blocks of the STRIPE pipeline (Wani et al. 2026; github.com/RaghavWani/STRIPE).
//
//   patch_detect     : time samples whose valid values are all equal (dropped
//                      packets, zero-variance spectra), widened by one sample
//                      on each side.
//   regress_columns  : per-channel least-squares fit x[:, j] ~ slope[j] * r +
//                      intercept[j] against a per-row series r (the baseline
//                      filter regresses every channel on the smoothed zero-DM
//                      time series).
//
// Baseline code (scalar loops the compiler vectorises); deterministic for any
// thread count: work is split on fixed row blocks and partial sums are
// combined in order.
#pragma once

#ifdef QUAGGA_ARCH
#  error "stripe.hpp is baseline-only; do not include it in per-arch kernels"
#endif

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "quagga/core/aligned.hpp"
#include "quagga/core/config.hpp"
#include "quagga/core/parallel.hpp"
#include "quagga/core/runtime.hpp"
#include "quagga/core/view.hpp"

namespace quagga {

  namespace detail {
    template <class T> QUAGGA_ALWAYS_INLINE bool finite_or_int(T v) noexcept {
      if constexpr (std::is_floating_point_v<T>) {
        return !std::isnan(v);
      } else {
        (void)v;
        return true;
      }
    }
  }  // namespace detail

  // rows[i] = 1 if every valid sample of row i (not NaN, not masked) has the
  // same value, or the row has no valid samples; then each flagged row also
  // flags its neighbours i - 1 and i + 1 (STRIPE patch filter). Returns the
  // number of flagged rows.
  template <class T> index_t patch_detect(View2D<const T> x, const std::uint8_t* mask,
                                          std::uint8_t* rows, int nthreads = 0) {
    const index_t nr = x.rows, nc = x.cols;
    if (nr == 0) return 0;
    const int nt = resolve_threads(nthreads);
    std::vector<std::uint8_t> flat(static_cast<std::size_t>(nr));
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (index_t i = 0; i < nr; ++i) {
      const T* row = x.row(i);
      const std::uint8_t* mrow = mask ? mask + i * x.stride : nullptr;
      bool any = false;
      T lo{}, hi{};
      if (!mrow && !std::is_floating_point_v<T>) {
        lo = hi = row[0];
        any = nc > 0;
        for (index_t j = 1; j < nc; ++j) {
          lo = row[j] < lo ? row[j] : lo;
          hi = row[j] > hi ? row[j] : hi;
        }
      } else {
        for (index_t j = 0; j < nc; ++j) {
          const T v = row[j];
          if (!detail::finite_or_int(v) || (mrow && mrow[j])) continue;
          if (!any) {
            lo = hi = v;
            any = true;
          } else {
            lo = v < lo ? v : lo;
            hi = v > hi ? v : hi;
          }
        }
      }
      flat[static_cast<std::size_t>(i)] = (!any || lo == hi) ? 1 : 0;
    }
    index_t n = 0;
    for (index_t i = 0; i < nr; ++i) {
      const bool f = flat[static_cast<std::size_t>(i)]
                     || (i > 0 && flat[static_cast<std::size_t>(i - 1)])
                     || (i + 1 < nr && flat[static_cast<std::size_t>(i + 1)]);
      rows[i] = f ? 1 : 0;
      n += f ? 1 : 0;
    }
    return n;
  }

  // Least-squares fit of each channel against the row series r, over valid
  // samples (not NaN, not masked, r[i] not NaN):
  //   x[i, j] ~ slope[j] * r[i] + intercept[j].
  // A channel with fewer than two valid samples or constant r gets slope =
  // intercept = 0 (no correction), as STRIPE does for a degenerate fit.
  template <class T> void regress_columns(View2D<const T> x, const std::uint8_t* mask,
                                          const double* r, double* slope, double* intercept,
                                          int nthreads = 0) {
    constexpr index_t kBlock = 1024;  // rows per partial sum (fixed => deterministic)
    constexpr index_t kTile = 256;    // channels per task
    constexpr int kAcc = 5;           // n, sum r, sum r^2, sum x, sum x r
    const index_t nr = x.rows, nc = x.cols;
    for (index_t j = 0; j < nc; ++j) slope[j] = intercept[j] = 0.0;
    if (nr == 0 || nc == 0) return;
    const int nt = resolve_threads(nthreads);

    // Centre r on its mean to limit cancellation in the normal equations.
    double rbar = 0.0;
    index_t rn = 0;
    for (index_t i = 0; i < nr; ++i)
      if (!std::isnan(r[i])) {
        rbar += r[i];
        ++rn;
      }
    rbar = rn > 0 ? rbar / static_cast<double>(rn) : 0.0;

    const index_t nblocks = (nr + kBlock - 1) / kBlock;
    const index_t ntiles = (nc + kTile - 1) / kTile;
    AlignedBuffer<double> partial(static_cast<std::size_t>(nblocks * kAcc * nc));
    partial.zero();

    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (index_t task = 0; task < nblocks * ntiles; ++task) {
      const index_t b = task / ntiles, t = task % ntiles;
      const index_t r0 = b * kBlock, r1 = (r0 + kBlock < nr) ? r0 + kBlock : nr;
      const index_t c0 = t * kTile, c1 = (c0 + kTile < nc) ? c0 + kTile : nc;
      const index_t w = c1 - c0;
      double* acc = partial.data() + b * kAcc * nc;
      double* QUAGGA_RESTRICT an = acc + 0 * nc + c0;
      double* QUAGGA_RESTRICT ar = acc + 1 * nc + c0;
      double* QUAGGA_RESTRICT arr = acc + 2 * nc + c0;
      double* QUAGGA_RESTRICT ax = acc + 3 * nc + c0;
      double* QUAGGA_RESTRICT axr = acc + 4 * nc + c0;
      for (index_t i = r0; i < r1; ++i) {
        if (std::isnan(r[i])) continue;
        const double ri = r[i] - rbar;
        const T* row = x.row(i) + c0;
        const std::uint8_t* mrow = mask ? mask + i * x.stride + c0 : nullptr;
        if (!mrow && !std::is_floating_point_v<T>) {
          QUAGGA_SIMD()
          for (index_t jj = 0; jj < w; ++jj) {
            const double v = static_cast<double>(row[jj]);
            ax[jj] += v;
            axr[jj] += v * ri;
          }
          // n, sum r, sum r^2 are the same for every channel of this row.
          for (index_t jj = 0; jj < w; ++jj) {
            an[jj] += 1.0;
            ar[jj] += ri;
            arr[jj] += ri * ri;
          }
        } else {
          for (index_t jj = 0; jj < w; ++jj) {
            const T v = row[jj];
            const double ok = (detail::finite_or_int(v) && !(mrow && mrow[jj])) ? 1.0 : 0.0;
            const double vv = ok != 0.0 ? static_cast<double>(v) : 0.0;
            an[jj] += ok;
            ar[jj] += ok * ri;
            arr[jj] += ok * ri * ri;
            ax[jj] += vv;
            axr[jj] += vv * ri;
          }
        }
      }
    }

    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (index_t j = 0; j < nc; ++j) {
      double s[kAcc] = {0, 0, 0, 0, 0};
      for (index_t b = 0; b < nblocks; ++b)
        for (int k = 0; k < kAcc; ++k)
          s[k] += partial[static_cast<std::size_t>((b * kAcc + k) * nc + j)];
      const double n = s[0], sr = s[1], srr = s[2], sx = s[3], sxr = s[4];
      const double denom = n * srr - sr * sr;
      if (n < 2 || !(denom > 0)) continue;
      const double m = (n * sxr - sx * sr) / denom;
      slope[j] = m;
      // Undo the centring: x ~ m (r - rbar) + c  =>  intercept = c - m rbar.
      intercept[j] = (sx - m * sr) / n - m * rbar;
    }
  }

}  // namespace quagga
