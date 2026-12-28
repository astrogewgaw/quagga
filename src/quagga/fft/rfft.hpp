// Batched real FFTs of dynamic spectra with pocketfft (BSD-3-Clause,
// https://github.com/mreineck/pocketfft, C++ header-only branch).
//
// pocketfft is built single-threaded (POCKETFFT_NO_MULTITHREADING); quagga
// splits the work itself: along time, over tiles of channels (pocketfft copies
// a few strided lanes at a time into contiguous buffers); along frequency,
// over chunks of rows. Every lane is transformed independently, so results
// do not depend on the thread count.
//
// Normalisation follows numpy: the forward transform is unscaled and the
// inverse divides by n.
#pragma once

#ifdef QUAGGA_ARCH
#  error "rfft.hpp is baseline-only; do not include it in per-arch kernels"
#endif

#include <complex>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "pocketfft_hdronly.h"
#include "quagga/base/config.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/base/view.hpp"

namespace quagga {

  namespace detail {
    constexpr index_t kFftTile = 64;  // channels per task along time
    constexpr index_t kFftRows = 16;  // rows per task along frequency
  }  // namespace detail

  // Number of complex outputs along the transformed axis for n real inputs.
  inline constexpr index_t rfft_len(index_t n) { return n / 2 + 1; }

  // out: (n/2+1, cols) for axis 0, (rows, n/2+1) for axis 1, row-major.
  template <class R, class T>
  void rfft(View2D<const T> x, int axis, std::complex<R>* out, int nthreads = 0) {
    static_assert(std::is_floating_point_v<R>, "R must be float or double");
    const index_t nr = x.rows, nc = x.cols;
    if (nr == 0 || nc == 0) return;
    const int nt = resolve_threads(nthreads);
    using pocketfft::shape_t;
    using pocketfft::stride_t;
    const auto cs = static_cast<std::ptrdiff_t>(sizeof(std::complex<R>));
    const auto rs = static_cast<std::ptrdiff_t>(sizeof(R));
    const auto ts = static_cast<std::ptrdiff_t>(sizeof(T));
    constexpr bool same = std::is_same_v<T, R>;

    if (axis == 0) {
      const index_t m = rfft_len(nr);
      const index_t ntiles = (nc + detail::kFftTile - 1) / detail::kFftTile;
      QUAGGA_OMP(parallel num_threads(nt))
      {
        std::vector<R> buf(same ? 0 : static_cast<std::size_t>(nr * detail::kFftTile));
        QUAGGA_OMP_FOR(schedule(static))
        for (index_t t = 0; t < ntiles; ++t) {
          const index_t c0 = t * detail::kFftTile;
          const index_t tw = (c0 + detail::kFftTile < nc ? c0 + detail::kFftTile : nc) - c0;
          const shape_t shape{static_cast<std::size_t>(nr), static_cast<std::size_t>(tw)};
          const stride_t sout{static_cast<std::ptrdiff_t>(nc) * cs, cs};
          std::complex<R>* o = out + c0;
          if constexpr (same) {
            const stride_t sin{static_cast<std::ptrdiff_t>(x.stride) * ts, ts};
            pocketfft::r2c<R>(shape, sin, sout, 0, true, x.row(0) + c0, o, R(1), 1);
          } else {
            for (index_t i = 0; i < nr; ++i) {
              const T* src = x.row(i) + c0;
              R* dst = buf.data() + i * tw;
              for (index_t j = 0; j < tw; ++j) dst[j] = static_cast<R>(src[j]);
            }
            const stride_t sin{static_cast<std::ptrdiff_t>(tw) * rs, rs};
            pocketfft::r2c<R>(shape, sin, sout, 0, true, buf.data(), o, R(1), 1);
          }
        }
      }
      (void)m;
    } else {
      const index_t m = rfft_len(nc);
      const index_t nchunks = (nr + detail::kFftRows - 1) / detail::kFftRows;
      QUAGGA_OMP(parallel num_threads(nt))
      {
        std::vector<R> buf(same ? 0 : static_cast<std::size_t>(detail::kFftRows * nc));
        QUAGGA_OMP_FOR(schedule(static))
        for (index_t k = 0; k < nchunks; ++k) {
          const index_t r0 = k * detail::kFftRows;
          const index_t rn = (r0 + detail::kFftRows < nr ? r0 + detail::kFftRows : nr) - r0;
          const shape_t shape{static_cast<std::size_t>(rn), static_cast<std::size_t>(nc)};
          const stride_t sout{static_cast<std::ptrdiff_t>(m) * cs, cs};
          std::complex<R>* o = out + r0 * m;
          if constexpr (same) {
            const stride_t sin{static_cast<std::ptrdiff_t>(x.stride) * ts, ts};
            pocketfft::r2c<R>(shape, sin, sout, 1, true, x.row(r0), o, R(1), 1);
          } else {
            for (index_t i = 0; i < rn; ++i) {
              const T* src = x.row(r0 + i);
              R* dst = buf.data() + i * nc;
              for (index_t j = 0; j < nc; ++j) dst[j] = static_cast<R>(src[j]);
            }
            const stride_t sin{static_cast<std::ptrdiff_t>(nc) * rs, rs};
            pocketfft::r2c<R>(shape, sin, sout, 1, true, buf.data(), o, R(1), 1);
          }
        }
      }
    }
  }

  // Inverse of rfft. `in` has shape (in_rows, in_cols) row-major and must hold
  // at least n/2+1 entries along `axis` (extra ones are ignored). out: (n,
  // in_cols) for axis 0, (in_rows, n) for axis 1.
  template <class R> void irfft(const std::complex<R>* in, index_t in_rows, index_t in_cols,
                                int axis, index_t n, R* out, int nthreads = 0) {
    static_assert(std::is_floating_point_v<R>, "R must be float or double");
    if (n < 1) throw std::invalid_argument("n must be >= 1");
    const index_t need = rfft_len(n);
    if ((axis == 0 ? in_rows : in_cols) < need)
      throw std::invalid_argument("too few Fourier coefficients for the output length");
    const int nt = resolve_threads(nthreads);
    using pocketfft::shape_t;
    using pocketfft::stride_t;
    const auto cs = static_cast<std::ptrdiff_t>(sizeof(std::complex<R>));
    const auto rs = static_cast<std::ptrdiff_t>(sizeof(R));
    const R fct = R(1) / static_cast<R>(n);
    if (axis == 0) {
      const index_t nc = in_cols;
      if (nc == 0) return;
      const index_t ntiles = (nc + detail::kFftTile - 1) / detail::kFftTile;
      QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
      for (index_t t = 0; t < ntiles; ++t) {
        const index_t c0 = t * detail::kFftTile;
        const index_t tw = (c0 + detail::kFftTile < nc ? c0 + detail::kFftTile : nc) - c0;
        const shape_t shape{static_cast<std::size_t>(n), static_cast<std::size_t>(tw)};
        const stride_t sin{static_cast<std::ptrdiff_t>(nc) * cs, cs};
        const stride_t sout{static_cast<std::ptrdiff_t>(nc) * rs, rs};
        pocketfft::c2r<R>(shape, sin, sout, 0, false, in + c0, out + c0, fct, 1);
      }
    } else {
      const index_t nr = in_rows;
      if (nr == 0) return;
      const index_t nchunks = (nr + detail::kFftRows - 1) / detail::kFftRows;
      QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
      for (index_t k = 0; k < nchunks; ++k) {
        const index_t r0 = k * detail::kFftRows;
        const index_t rn = (r0 + detail::kFftRows < nr ? r0 + detail::kFftRows : nr) - r0;
        const shape_t shape{static_cast<std::size_t>(rn), static_cast<std::size_t>(n)};
        const stride_t sin{static_cast<std::ptrdiff_t>(in_cols) * cs, cs};
        const stride_t sout{static_cast<std::ptrdiff_t>(n) * rs, rs};
        pocketfft::c2r<R>(shape, sin, sout, 1, false, in + r0 * in_cols, out + r0 * n, fct, 1);
      }
    }
  }

}  // namespace quagga
