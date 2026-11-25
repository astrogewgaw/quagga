// Robust per-subband statistics of each time sample, for the jess MAD filters
// (mad_spectra_flat; https://github.com/josephwkania/jess).
//
//   subband_mad    : for every row and every channel subband [limits[s],
//                    limits[s+1]), the median and MAD of the valid samples.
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

#include "quagga/core/aligned.hpp"
#include "quagga/core/config.hpp"
#include "quagga/core/parallel.hpp"
#include "quagga/core/runtime.hpp"
#include "quagga/core/view.hpp"
#include "quagga/stats/select.hpp"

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

  // med/mad have shape (rows, nsub). MAD is multiplied by `scale`. Subbands
  // without valid samples give NaN.
  template <class T> void subband_mad(View2D<const T> x, const std::uint8_t* mask,
                                      const index_t* limits, index_t nsub, double scale,
                                      double* mad_out, double* med_out, int nthreads = 0) {
    detail::check_limits(limits, nsub, x.cols);
    const int nt = resolve_threads(nthreads);
    QUAGGA_OMP(parallel num_threads(nt))
    {
      AlignedBuffer<double> buf(static_cast<std::size_t>(x.cols > 0 ? x.cols : 1));
      QUAGGA_OMP_FOR(schedule(static))
      for (index_t i = 0; i < x.rows; ++i) {
        const T* row = x.row(i);
        const std::uint8_t* mrow = mask ? mask + i * x.stride : nullptr;
        for (index_t s = 0; s < nsub; ++s) {
          index_t n = 0;
          for (index_t j = limits[s]; j < limits[s + 1]; ++j) {
            if (detail::is_valid(row[j]) && !(mrow && mrow[j]))
              buf[static_cast<std::size_t>(n++)] = static_cast<double>(row[j]);
          }
          const double med = detail::median_inplace(buf.data(), n);
          for (index_t k = 0; k < n; ++k)
            buf[static_cast<std::size_t>(k)] = std::fabs(buf[static_cast<std::size_t>(k)] - med);
          mad_out[i * nsub + s] = detail::median_inplace(buf.data(), n) * scale;
          if (med_out) med_out[i * nsub + s] = med;
        }
      }
    }
  }

  // out[i, j] |= (|x - center[i, s]| > cut[i, s]) for j in subband s
  // (x - center > cut if !two_sided). NaN samples, NaN centres/cuts and
  // samples already flagged in `mask` are never newly flagged; `out` may be
  // `mask` itself. Returns the number of newly flagged samples.
  template <class T>
  std::int64_t flag_subbands(View2D<const T> x, const std::uint8_t* mask, const index_t* limits,
                             index_t nsub, const double* center, const double* cut, bool two_sided,
                             std::uint8_t* out, int nthreads = 0) {
    detail::check_limits(limits, nsub, x.cols);
    const int nt = resolve_threads(nthreads);
    std::int64_t added = 0;
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static) reduction(+ : added))
    for (index_t i = 0; i < x.rows; ++i) {
      const T* row = x.row(i);
      const std::uint8_t* mrow = mask ? mask + i * x.stride : nullptr;
      std::uint8_t* orow = out + i * x.cols;
      for (index_t s = 0; s < nsub; ++s) {
        const double c = center[i * nsub + s];
        const double k = cut[i * nsub + s];
        for (index_t j = limits[s]; j < limits[s + 1]; ++j) {
          const std::uint8_t prev = mrow ? mrow[j] : 0;
          const double d = static_cast<double>(row[j]) - c;
          const bool hit = (two_sided ? std::fabs(d) : d) > k;  // false for NaN
          const std::uint8_t now = (prev || hit) ? 1 : 0;
          added += (now && !prev) ? 1 : 0;
          orow[j] = now;
        }
      }
    }
    return added;
  }

}  // namespace quagga
