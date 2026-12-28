// Robust per-subband statistics of each time sample of (nchans, nsamples)
// data, for the spectral MAD filter (after jess, J. Kania).
//
//   subband_mad    : for every time sample and every channel subband
//                    [limits[s], limits[s+1]), the median and MAD of the valid
//                    samples.
//   flag_subbands  : flag samples whose deviation from the subband centre
//                    exceeds the subband cut (|x - c| > cut, or x - c > cut).
//
// Baseline-only (STL selection).
#pragma once

#ifdef QUAGGA_ARCH
#  error "mad.hpp is baseline-only; do not include it in per-arch kernels"
#endif

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "quagga/base/aligned.hpp"
#include "quagga/base/config.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/base/view.hpp"
#include "quagga/statistics/select.hpp"

namespace quagga {

  namespace detail {
    inline void check_limits(const index_t* limits, index_t nsub, index_t ncols) {
      if (nsub < 1) throw std::invalid_argument("need at least one subband");
      if (limits[0] != 0 || limits[nsub] != ncols)
        throw std::invalid_argument("subband limits must start at 0 and end at nchans");
      for (index_t s = 0; s < nsub; ++s)
        if (limits[s + 1] <= limits[s])
          throw std::invalid_argument("subband limits must be strictly increasing");
    }
  }  // namespace detail

  // Subbands are row (channel) ranges [limits[s], limits[s+1]); statistics
  // are per column (time sample). med/mad have shape (nsub, cols); MAD is
  // multiplied by `scale`. Subbands without valid samples give NaN.
  template <class T> void subband_mad(View2D<const T> x, const std::uint8_t* mask,
                                      const index_t* limits, index_t nsub, double scale,
                                      double* mad_out, double* med_out, int nthreads = 0) {
    constexpr index_t kTile = 64;  // columns per task
    detail::check_limits(limits, nsub, x.rows);
    const index_t nc = x.cols;
    if (nc == 0) return;
    const int nt = resolve_threads(nthreads);
    const index_t ntiles = (nc + kTile - 1) / kTile;
    index_t maxw = 1;
    for (index_t s = 0; s < nsub; ++s)
      maxw = limits[s + 1] - limits[s] > maxw ? limits[s + 1] - limits[s] : maxw;
    QUAGGA_OMP(parallel num_threads(nt))
    {
      AlignedBuffer<double> buf(static_cast<std::size_t>(kTile * maxw));
      index_t counts[kTile];
      QUAGGA_OMP_FOR(schedule(static))
      for (index_t task = 0; task < nsub * ntiles; ++task) {
        const index_t s = task / ntiles, t = task % ntiles;
        const index_t c0 = t * kTile, c1 = (c0 + kTile < nc) ? c0 + kTile : nc, w = c1 - c0;
        for (index_t jj = 0; jj < w; ++jj) counts[jj] = 0;
        for (index_t i = limits[s]; i < limits[s + 1]; ++i) {
          const T* row = x.row(i) + c0;
          const std::uint8_t* mrow = mask ? mask + i * x.stride + c0 : nullptr;
          for (index_t jj = 0; jj < w; ++jj)
            if (detail::is_valid(row[jj]) && !(mrow && mrow[jj]))
              buf[static_cast<std::size_t>(jj * maxw + counts[jj]++)]
                  = static_cast<double>(row[jj]);
        }
        for (index_t jj = 0; jj < w; ++jj) {
          double* b = buf.data() + jj * maxw;
          const index_t n = counts[jj];
          const double med = detail::median_inplace(b, n);
          for (index_t k = 0; k < n; ++k) b[k] = std::fabs(b[k] - med);
          mad_out[s * nc + c0 + jj] = detail::median_inplace(b, n) * scale;
          if (med_out) med_out[s * nc + c0 + jj] = med;
        }
      }
    }
  }

  // out[i, j] = (|x - center[s, j]| > cut[s, j]) for rows i in subband s
  // (x - center > cut if !two_sided). NaN samples, NaN centres/cuts and
  // samples flagged in `mask` are never flagged. Returns the number flagged.
  template <class T>
  std::int64_t flag_subbands(View2D<const T> x, const std::uint8_t* mask, const index_t* limits,
                             index_t nsub, const double* center, const double* cut, bool two_sided,
                             std::uint8_t* out, int nthreads = 0) {
    detail::check_limits(limits, nsub, x.rows);
    const int nt = resolve_threads(nthreads);
    const index_t nc = x.cols;
    std::int64_t added = 0;
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static) reduction(+ : added))
    for (index_t i = 0; i < x.rows; ++i) {
      index_t s = 0;
      while (limits[s + 1] <= i) ++s;
      const T* row = x.row(i);
      const std::uint8_t* mrow = mask ? mask + i * x.stride : nullptr;
      const double* cr = center + s * nc;
      const double* kr = cut + s * nc;
      std::uint8_t* orow = out + i * nc;
      for (index_t j = 0; j < nc; ++j) {
        const double d = static_cast<double>(row[j]) - cr[j];
        const bool hit = ((two_sided ? std::fabs(d) : d) > kr[j]) && !(mrow && mrow[j]);
        orow[j] = hit ? 1 : 0;
        added += hit ? 1 : 0;
      }
    }
    return added;
  }

}  // namespace quagga
