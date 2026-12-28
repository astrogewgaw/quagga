// Copyright 2026 The quagga Authors
//
// Building blocks for baseline removal and dropped-packet detection on
// (nchans, nsamples) dynamic spectra (algorithms after filtool / PulsarX,
// Y. Men, and STRIPE, Wani et al. 2026; written independently).
//
//   FlatColumns : time samples whose valid values are all equal across
//                  channels (dropped packets, blanked spectra), widened by one
//                  sample on each side.
//   RegressRows : per-channel least-squares fit x[i, :] ~ slope[i] * r +
//                  intercept[i] against a per-sample series r.
//
// Deterministic for any thread count (independent lanes; fixed column tiles).

#ifndef QUAGGA_FILTERS_BASELINE_HPP_
#define QUAGGA_FILTERS_BASELINE_HPP_

#ifdef QUAGGA_ARCH
#error "baseline.hpp is baseline-only, not for per-arch kernels"
#endif

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "quagga/base/aligned.hpp"
#include "quagga/base/config.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/base/view.hpp"

namespace quagga {

namespace internal {
template <typename T>
QUAGGA_ALWAYS_INLINE bool FiniteOrInt(T v) noexcept {
  if constexpr (std::is_floating_point_v<T>) {
    return !std::isnan(v);
  } else {
    (void)v;
    return true;
  }
}
}  // namespace internal

// cols[j] = 1 if every valid sample of column j (not NaN, not masked) has
// the same value, or the column has no valid samples; each such column also
// flags its neighbours j - 1 and j + 1. Returns the number of flagged columns.
template <typename T>
Index FlatColumns(View2D<const T> x, const std::uint8_t* mask,
                  std::uint8_t* cols, int nthreads = 0) {
  constexpr Index kTile = 1024;
  const Index nr = x.rows, nc = x.cols;
  if (nc == 0) return 0;
  const int nt = ResolveThreads(nthreads);
  std::vector<std::uint8_t> flat(static_cast<std::size_t>(nc));
  const Index ntiles = (nc + kTile - 1) / kTile;
  QUAGGA_OMP(parallel num_threads(nt))
  {
    std::vector<T> lo(kTile), hi(kTile);
    std::vector<std::uint8_t> any(kTile);
    QUAGGA_OMP_FOR(schedule(static))
    for (Index t = 0; t < ntiles; ++t) {
      const Index c0 = t * kTile, c1 = (c0 + kTile < nc) ? c0 + kTile : nc,
                  w = c1 - c0;
      for (Index jj = 0; jj < w; ++jj) any[jj] = 0;
      for (Index i = 0; i < nr; ++i) {
        const T* row = x.row(i) + c0;
        const std::uint8_t* mrow = mask ? mask + i * x.stride + c0 : nullptr;
        for (Index jj = 0; jj < w; ++jj) {
          const T v = row[jj];
          if (!internal::FiniteOrInt(v) || (mrow && mrow[jj])) continue;
          if (!any[jj]) {
            lo[jj] = hi[jj] = v;
            any[jj] = 1;
          } else {
            lo[jj] = v < lo[jj] ? v : lo[jj];
            hi[jj] = v > hi[jj] ? v : hi[jj];
          }
        }
      }
      for (Index jj = 0; jj < w; ++jj) {
        flat[static_cast<std::size_t>(c0 + jj)] =
            (!any[jj] || lo[jj] == hi[jj]) ? 1 : 0;
      }
    }
  }
  Index n = 0;
  for (Index j = 0; j < nc; ++j) {
    const bool f = flat[static_cast<std::size_t>(j)] ||
                   (j > 0 && flat[static_cast<std::size_t>(j - 1)]) ||
                   (j + 1 < nc && flat[static_cast<std::size_t>(j + 1)]);
    cols[j] = f ? 1 : 0;
    n += f ? 1 : 0;
  }
  return n;
}

// Least-squares fit of each row against the series r (length cols), over
// valid samples (not NaN, not masked, r[j] not NaN):
//   x[i, j] ~ slope[i] * r[j] + intercept[i].
// A row with fewer than two valid samples or constant r gets slope =
// intercept = 0 (no correction).
template <typename T>
void RegressRows(View2D<const T> x, const std::uint8_t* mask, const double* r,
                 double* slope, double* intercept, int nthreads = 0) {
  const Index nr = x.rows, nc = x.cols;
  for (Index i = 0; i < nr; ++i) slope[i] = intercept[i] = 0.0;
  if (nr == 0 || nc == 0) return;
  const int nt = ResolveThreads(nthreads);

  // Centre r on its mean to limit cancellation in the normal equations; NaN
  // entries of r get weight 0.
  double rbar = 0.0;
  Index rn = 0;
  for (Index j = 0; j < nc; ++j) {
    if (!std::isnan(r[j])) {
      rbar += r[j];
      ++rn;
    }
  }
  rbar = rn > 0 ? rbar / static_cast<double>(rn) : 0.0;
  std::vector<double> rc(static_cast<std::size_t>(nc)),
      rw(static_cast<std::size_t>(nc));
  for (Index j = 0; j < nc; ++j) {
    const bool ok = !std::isnan(r[j]);
    rc[static_cast<std::size_t>(j)] = ok ? r[j] - rbar : 0.0;
    rw[static_cast<std::size_t>(j)] = ok ? 1.0 : 0.0;
  }
  const double* QUAGGA_RESTRICT pr = rc.data();
  const double* QUAGGA_RESTRICT pw = rw.data();

  QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
  for (Index i = 0; i < nr; ++i) {
    const T* QUAGGA_RESTRICT row = x.row(i);
    const std::uint8_t* mrow = mask ? mask + i * x.stride : nullptr;
    double n = 0, sr = 0, srr = 0, sx = 0, sxr = 0;
    if (mrow) {
      QUAGGA_SIMD(reduction(+ : n, sr, srr, sx, sxr))
      for (Index j = 0; j < nc; ++j) {
        const T v = row[j];
        const double ok =
            (internal::FiniteOrInt(v) && mrow[j] == 0) ? pw[j] : 0.0;
        const double vv = ok != 0.0 ? static_cast<double>(v) : 0.0;
        n += ok;
        sr += ok * pr[j];
        srr += ok * pr[j] * pr[j];
        sx += vv;
        sxr += vv * pr[j];
      }
    } else {
      QUAGGA_SIMD(reduction(+ : n, sr, srr, sx, sxr))
      for (Index j = 0; j < nc; ++j) {
        const T v = row[j];
        const double ok = internal::FiniteOrInt(v) ? pw[j] : 0.0;
        const double vv = ok != 0.0 ? static_cast<double>(v) : 0.0;
        n += ok;
        sr += ok * pr[j];
        srr += ok * pr[j] * pr[j];
        sx += vv;
        sxr += vv * pr[j];
      }
    }
    const double denom = n * srr - sr * sr;
    if (n < 2 || !(denom > 0)) continue;
    const double m = (n * sxr - sx * sr) / denom;
    slope[i] = m;
    // Undo the centring: x ~ m (r - rbar) + c  =>  intercept = c - m rbar.
    intercept[i] = (sx - m * sr) / n - m * rbar;
  }
}

}  // namespace quagga

#endif  // QUAGGA_FILTERS_BASELINE_HPP_
