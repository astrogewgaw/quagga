// Copyright 2026 The quagga Authors
//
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

#ifndef QUAGGA_FFT_RFFT_HPP_
#define QUAGGA_FFT_RFFT_HPP_

#ifdef QUAGGA_ARCH
#error "rfft.hpp is baseline-only, not for per-arch kernels"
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

namespace internal {
constexpr Index kFftTile = 64;  // channels per task along time
constexpr Index kFftRows = 16;  // rows per task along frequency
}  // namespace internal

// Number of complex outputs along the transformed axis for n real inputs.
inline constexpr Index RfftLen(Index n) { return n / 2 + 1; }

// out: (n/2+1, cols) for axis 0, (rows, n/2+1) for axis 1, row-major.
template <typename R, typename T>
void Rfft(View2D<const T> x, int axis, std::complex<R>* out, int nthreads = 0) {
  static_assert(std::is_floating_point_v<R>, "R must be float or double");
  const Index nr = x.rows, nc = x.cols;
  if (nr == 0 || nc == 0) return;
  const int nt = ResolveThreads(nthreads);
  using pocketfft::shape_t;
  using pocketfft::stride_t;
  const auto cs = static_cast<std::ptrdiff_t>(sizeof(std::complex<R>));
  const auto rs = static_cast<std::ptrdiff_t>(sizeof(R));
  const auto ts = static_cast<std::ptrdiff_t>(sizeof(T));
  constexpr bool kSame = std::is_same_v<T, R>;

  if (axis == 0) {
    const Index m = RfftLen(nr);
    const Index ntiles = (nc + internal::kFftTile - 1) / internal::kFftTile;
    QUAGGA_OMP(parallel num_threads(nt))
    {
      std::vector<R> buf(
          kSame ? 0 : static_cast<std::size_t>(nr * internal::kFftTile));
      QUAGGA_OMP_FOR(schedule(static))
      for (Index t = 0; t < ntiles; ++t) {
        const Index c0 = t * internal::kFftTile;
        const Index tw =
            (c0 + internal::kFftTile < nc ? c0 + internal::kFftTile : nc) - c0;
        const shape_t shape{static_cast<std::size_t>(nr),
                            static_cast<std::size_t>(tw)};
        const stride_t sout{static_cast<std::ptrdiff_t>(nc) * cs, cs};
        std::complex<R>* o = out + c0;
        if constexpr (kSame) {
          const stride_t sin{static_cast<std::ptrdiff_t>(x.stride) * ts, ts};
          pocketfft::r2c<R>(shape, sin, sout, 0, true, x.row(0) + c0, o, R(1),
                            1);
        } else {
          for (Index i = 0; i < nr; ++i) {
            const T* src = x.row(i) + c0;
            R* dst = buf.data() + i * tw;
            for (Index j = 0; j < tw; ++j) dst[j] = static_cast<R>(src[j]);
          }
          const stride_t sin{static_cast<std::ptrdiff_t>(tw) * rs, rs};
          pocketfft::r2c<R>(shape, sin, sout, 0, true, buf.data(), o, R(1), 1);
        }
      }
    }
    (void)m;
  } else {
    const Index m = RfftLen(nc);
    const Index nchunks = (nr + internal::kFftRows - 1) / internal::kFftRows;
    QUAGGA_OMP(parallel num_threads(nt))
    {
      std::vector<R> buf(
          kSame ? 0 : static_cast<std::size_t>(internal::kFftRows * nc));
      QUAGGA_OMP_FOR(schedule(static))
      for (Index k = 0; k < nchunks; ++k) {
        const Index r0 = k * internal::kFftRows;
        const Index rn =
            (r0 + internal::kFftRows < nr ? r0 + internal::kFftRows : nr) - r0;
        const shape_t shape{static_cast<std::size_t>(rn),
                            static_cast<std::size_t>(nc)};
        const stride_t sout{static_cast<std::ptrdiff_t>(m) * cs, cs};
        std::complex<R>* o = out + r0 * m;
        if constexpr (kSame) {
          const stride_t sin{static_cast<std::ptrdiff_t>(x.stride) * ts, ts};
          pocketfft::r2c<R>(shape, sin, sout, 1, true, x.row(r0), o, R(1), 1);
        } else {
          for (Index i = 0; i < rn; ++i) {
            const T* src = x.row(r0 + i);
            R* dst = buf.data() + i * nc;
            for (Index j = 0; j < nc; ++j) dst[j] = static_cast<R>(src[j]);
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
template <typename R>
void Irfft(const std::complex<R>* in, Index in_rows, Index in_cols, int axis,
           Index n, R* out, int nthreads = 0) {
  static_assert(std::is_floating_point_v<R>, "R must be float or double");
  if (n < 1) throw std::invalid_argument("n must be >= 1");
  const Index need = RfftLen(n);
  if ((axis == 0 ? in_rows : in_cols) < need) {
    throw std::invalid_argument(
        "too few Fourier coefficients for the output length");
  }
  const int nt = ResolveThreads(nthreads);
  using pocketfft::shape_t;
  using pocketfft::stride_t;
  const auto cs = static_cast<std::ptrdiff_t>(sizeof(std::complex<R>));
  const auto rs = static_cast<std::ptrdiff_t>(sizeof(R));
  const R fct = R(1) / static_cast<R>(n);
  if (axis == 0) {
    const Index nc = in_cols;
    if (nc == 0) return;
    const Index ntiles = (nc + internal::kFftTile - 1) / internal::kFftTile;
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (Index t = 0; t < ntiles; ++t) {
      const Index c0 = t * internal::kFftTile;
      const Index tw =
          (c0 + internal::kFftTile < nc ? c0 + internal::kFftTile : nc) - c0;
      const shape_t shape{static_cast<std::size_t>(n),
                          static_cast<std::size_t>(tw)};
      const stride_t sin{static_cast<std::ptrdiff_t>(nc) * cs, cs};
      const stride_t sout{static_cast<std::ptrdiff_t>(nc) * rs, rs};
      pocketfft::c2r<R>(shape, sin, sout, 0, false, in + c0, out + c0, fct, 1);
    }
  } else {
    const Index nr = in_rows;
    if (nr == 0) return;
    const Index nchunks = (nr + internal::kFftRows - 1) / internal::kFftRows;
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (Index k = 0; k < nchunks; ++k) {
      const Index r0 = k * internal::kFftRows;
      const Index rn =
          (r0 + internal::kFftRows < nr ? r0 + internal::kFftRows : nr) - r0;
      const shape_t shape{static_cast<std::size_t>(rn),
                          static_cast<std::size_t>(n)};
      const stride_t sin{static_cast<std::ptrdiff_t>(in_cols) * cs, cs};
      const stride_t sout{static_cast<std::ptrdiff_t>(n) * rs, rs};
      pocketfft::c2r<R>(shape, sin, sout, 1, false, in + r0 * in_cols,
                        out + r0 * n, fct, 1);
    }
  }
}

}  // namespace quagga

#endif  // QUAGGA_FFT_RFFT_HPP_
