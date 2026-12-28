// Copyright 2026 The quagga Authors
//
// Robust per-subband statistics of each time sample of (nchans, nsamples)
// data, for the spectral MAD filter (after jess, J. Kania).
//
//   SubbandMad    : for every time sample and every channel subband
//                    [limits[s], limits[s+1]), the median and MAD of the valid
//                    samples.
//   FlagSubbands  : flag samples whose deviation from the subband centre
//                    exceeds the subband cut (|x - c| > cut, or x - c > cut).
//
// Baseline-only (STL selection).

#ifndef QUAGGA_FILTERS_MAD_HPP_
#define QUAGGA_FILTERS_MAD_HPP_

#ifdef QUAGGA_ARCH
#error "mad.hpp is baseline-only, not for per-arch kernels"
#endif

#include <cmath>
#include <cstdint>

#include "quagga/base/aligned.hpp"
#include "quagga/base/config.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/base/view.hpp"
#include "quagga/statistics/select.hpp"

namespace quagga {

namespace internal {
void CheckLimits(const Index* limits, Index nsub, Index ncols);
}  // namespace internal

// Subbands are row (channel) ranges [limits[s], limits[s+1]); statistics
// are per column (time sample). med/mad have shape (nsub, cols); MAD is
// multiplied by `scale`. Subbands without valid samples give NaN.
template <typename T>
void SubbandMad(View2D<const T> x, const std::uint8_t* mask,
                const Index* limits, Index nsub, double scale, double* mad_out,
                double* med_out, int nthreads = 0) {
  constexpr Index kTile = 64;  // columns per task
  internal::CheckLimits(limits, nsub, x.rows);
  const Index nc = x.cols;
  if (nc == 0) return;
  const int nt = ResolveThreads(nthreads);
  const Index ntiles = (nc + kTile - 1) / kTile;
  Index maxw = 1;
  for (Index s = 0; s < nsub; ++s) {
    maxw = limits[s + 1] - limits[s] > maxw ? limits[s + 1] - limits[s] : maxw;
  }
  QUAGGA_OMP(parallel num_threads(nt))
  {
    AlignedBuffer<double> buf(static_cast<std::size_t>(kTile * maxw));
    Index counts[kTile];
    QUAGGA_OMP_FOR(schedule(static))
    for (Index task = 0; task < nsub * ntiles; ++task) {
      const Index s = task / ntiles, t = task % ntiles;
      const Index c0 = t * kTile, c1 = (c0 + kTile < nc) ? c0 + kTile : nc,
                  w = c1 - c0;
      for (Index jj = 0; jj < w; ++jj) counts[jj] = 0;
      for (Index i = limits[s]; i < limits[s + 1]; ++i) {
        const T* row = x.row(i) + c0;
        const std::uint8_t* mrow = mask ? mask + i * x.stride + c0 : nullptr;
        for (Index jj = 0; jj < w; ++jj) {
          if (internal::IsValid(row[jj]) && !(mrow && mrow[jj])) {
            buf[static_cast<std::size_t>(jj * maxw + counts[jj]++)] =
                static_cast<double>(row[jj]);
          }
        }
      }
      for (Index jj = 0; jj < w; ++jj) {
        double* b = buf.data() + jj * maxw;
        const Index n = counts[jj];
        const double med = internal::MedianInplace(b, n);
        for (Index k = 0; k < n; ++k) b[k] = std::fabs(b[k] - med);
        mad_out[s * nc + c0 + jj] = internal::MedianInplace(b, n) * scale;
        if (med_out) med_out[s * nc + c0 + jj] = med;
      }
    }
  }
}

// out[i, j] = (|x - center[s, j]| > cut[s, j]) for rows i in subband s
// (x - center > cut if !two_sided). NaN samples, NaN centres/cuts and
// samples flagged in `mask` are never flagged. Returns the number flagged.
template <typename T>
std::int64_t FlagSubbands(View2D<const T> x, const std::uint8_t* mask,
                          const Index* limits, Index nsub, const double* center,
                          const double* cut, bool two_sided, std::uint8_t* out,
                          int nthreads = 0) {
  internal::CheckLimits(limits, nsub, x.rows);
  const int nt = ResolveThreads(nthreads);
  const Index nc = x.cols;
  std::int64_t added = 0;
  QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static) reduction(+ : added))
  for (Index i = 0; i < x.rows; ++i) {
    Index s = 0;
    while (limits[s + 1] <= i) ++s;
    const T* row = x.row(i);
    const std::uint8_t* mrow = mask ? mask + i * x.stride : nullptr;
    const double* cr = center + s * nc;
    const double* kr = cut + s * nc;
    std::uint8_t* orow = out + i * nc;
    for (Index j = 0; j < nc; ++j) {
      const double d = static_cast<double>(row[j]) - cr[j];
      const bool hit =
          ((two_sided ? std::fabs(d) : d) > kr[j]) && !(mrow && mrow[j]);
      orow[j] = hit ? 1 : 0;
      added += hit ? 1 : 0;
    }
  }
  return added;
}

}  // namespace quagga

#endif  // QUAGGA_FILTERS_MAD_HPP_
