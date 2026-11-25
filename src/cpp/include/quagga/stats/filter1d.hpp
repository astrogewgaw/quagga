// Linear 1-D filters along either axis: correlation with arbitrary weights
// (Savitzky–Golay, Gaussian, boxcar, ...) and NaN/mask-aware running means.
//
// Window placement (as scipy.ndimage with origin 0): output i uses inputs
// i - h ... i - h + nw - 1 with h = nw / 2. Out-of-range inputs follow Edge.
// Outputs are float32; correlation accumulates in float, running means in
// double (sliding sums).
#pragma once

#include <cstdint>
#include <limits>
#include <type_traits>

#include "quagga/core/config.hpp"
#include "quagga/core/edges.hpp"
#include "quagga/core/simd.hpp"

namespace quagga {
  namespace kernels {

    // out[i, j] = sum_k w[k] * x[i - h + k, j] for rows [r0, r1), channels [c0, c1).
    template <class T> struct correlate_time {
      template <class Arch> void operator()(Arch, const T* x, index_t stride, index_t nrows,
                                            index_t r0, index_t r1, index_t c0, index_t c1,
                                            const float* w, index_t nw, Edge edge, float cval,
                                            float* out, index_t out_stride) const;
    };

    // out[i, j] = sum_k w[k] * x[i, j - h + k] for rows [r0, r1). `pad` is scratch
    // of length ncols + nw - 1.
    template <class T> struct correlate_freq {
      template <class Arch> void operator()(Arch, const T* x, index_t stride, index_t ncols,
                                            index_t r0, index_t r1, const float* w, index_t nw,
                                            Edge edge, float cval, float* out, index_t out_stride,
                                            float* pad) const;
    };

    // Running mean over valid samples (not NaN, not masked) along time, rows
    // [r0, r1) are outputs, channels [c0, c1). `sum`/`cnt` scratch of length c1-c0.
    // Empty windows give NaN.
    template <class T> struct running_mean_time {
      template <class Arch>
      void operator()(Arch, const T* x, const std::uint8_t* mask, index_t stride, index_t nrows,
                      index_t r0, index_t r1, index_t c0, index_t c1, index_t nw, Edge edge,
                      float cval, float* out, index_t out_stride, double* sum, double* cnt) const;
    };

    // Running mean along channels for rows [r0, r1).
    template <class T> struct running_mean_freq {
      template <class Arch> void operator()(Arch, const T* x, const std::uint8_t* mask,
                                            index_t stride, index_t ncols, index_t r0, index_t r1,
                                            index_t nw, Edge edge, float cval, float* out,
                                            index_t out_stride) const;
    };

    template <class T> QUAGGA_ALWAYS_INLINE bool f1d_valid(T v) noexcept {
      if constexpr (std::is_floating_point_v<T>) {
        return v == v;
      } else {
        (void)v;
        return true;
      }
    }

    template <class T> template <class Arch>
    void correlate_time<T>::operator()(Arch, const T* x, index_t stride, index_t nrows, index_t r0,
                                       index_t r1, index_t c0, index_t c1, const float* w,
                                       index_t nw, Edge edge, float cval, float* out,
                                       index_t out_stride) const {
      const index_t h = nw / 2, cw = c1 - c0;
      for (index_t i = r0; i < r1; ++i) {
        float* QUAGGA_RESTRICT o = out + i * out_stride + c0;
        for (index_t j = 0; j < cw; ++j) o[j] = 0.0f;
        for (index_t k = 0; k < nw; ++k) {
          const float wk = w[k];
          const index_t src = edge_index(i - h + k, nrows, edge);
          if (src < 0) {
            const float add = wk * cval;
            for (index_t j = 0; j < cw; ++j) o[j] += add;
          } else {
            const T* QUAGGA_RESTRICT row = x + src * stride + c0;
            QUAGGA_SIMD()
            for (index_t j = 0; j < cw; ++j) o[j] += wk * static_cast<float>(row[j]);
          }
        }
      }
    }

    template <class T> template <class Arch>
    void correlate_freq<T>::operator()(Arch, const T* x, index_t stride, index_t ncols, index_t r0,
                                       index_t r1, const float* w, index_t nw, Edge edge,
                                       float cval, float* out, index_t out_stride,
                                       float* pad) const {
      const index_t h = nw / 2, np = ncols + nw - 1;
      for (index_t i = r0; i < r1; ++i) {
        const T* QUAGGA_RESTRICT row = x + i * stride;
        for (index_t p = 0; p < np; ++p) {
          const index_t src = edge_index(p - h, ncols, edge);
          pad[p] = src < 0 ? cval : static_cast<float>(row[src]);
        }
        float* QUAGGA_RESTRICT o = out + i * out_stride;
        for (index_t j = 0; j < ncols; ++j) o[j] = 0.0f;
        for (index_t k = 0; k < nw; ++k) {
          const float wk = w[k];
          const float* QUAGGA_RESTRICT pk = pad + k;
          QUAGGA_SIMD()
          for (index_t j = 0; j < ncols; ++j) o[j] += wk * pk[j];
        }
      }
    }

    template <class T> template <class Arch>
    void running_mean_time<T>::operator()(Arch, const T* x, const std::uint8_t* mask,
                                          index_t stride, index_t nrows, index_t r0, index_t r1,
                                          index_t c0, index_t c1, index_t nw, Edge edge, float cval,
                                          float* out, index_t out_stride, double* sum,
                                          double* cnt) const {
      const index_t h = nw / 2, cw = c1 - c0;
      double* QUAGGA_RESTRICT s = sum;
      double* QUAGGA_RESTRICT c = cnt;
      // sign = +1 adds row `src` to the window, -1 removes it.
      auto update = [&](index_t vi, double sign) {
        const index_t src = edge_index(vi, nrows, edge);
        if (src < 0) {
          for (index_t j = 0; j < cw; ++j) {
            s[j] += sign * static_cast<double>(cval);
            c[j] += sign;
          }
          return;
        }
        const T* QUAGGA_RESTRICT row = x + src * stride + c0;
        const std::uint8_t* QUAGGA_RESTRICT m = mask ? mask + src * stride + c0 : nullptr;
        if (m) {
          QUAGGA_SIMD()
          for (index_t j = 0; j < cw; ++j) {
            const bool ok = f1d_valid(row[j]) & (m[j] == 0);
            s[j] += ok ? sign * static_cast<double>(row[j]) : 0.0;
            c[j] += ok ? sign : 0.0;
          }
        } else {
          QUAGGA_SIMD()
          for (index_t j = 0; j < cw; ++j) {
            const bool ok = f1d_valid(row[j]);
            s[j] += ok ? sign * static_cast<double>(row[j]) : 0.0;
            c[j] += ok ? sign : 0.0;
          }
        }
      };
      for (index_t j = 0; j < cw; ++j) s[j] = c[j] = 0.0;
      for (index_t k = 0; k < nw; ++k) update(r0 - h + k, 1.0);
      constexpr float nan = std::numeric_limits<float>::quiet_NaN();
      for (index_t i = r0; i < r1; ++i) {
        float* QUAGGA_RESTRICT o = out + i * out_stride + c0;
        QUAGGA_SIMD()
        for (index_t j = 0; j < cw; ++j) {
          o[j] = c[j] > 0.5 ? static_cast<float>(s[j] / c[j]) : nan;
        }
        if (i + 1 < r1) {
          update(i - h, -1.0);
          update(i - h + nw, 1.0);
        }
      }
    }

    template <class T> template <class Arch>
    void running_mean_freq<T>::operator()(Arch, const T* x, const std::uint8_t* mask,
                                          index_t stride, index_t ncols, index_t r0, index_t r1,
                                          index_t nw, Edge edge, float cval, float* out,
                                          index_t out_stride) const {
      const index_t h = nw / 2;
      constexpr float nan = std::numeric_limits<float>::quiet_NaN();
      for (index_t i = r0; i < r1; ++i) {
        const T* row = x + i * stride;
        const std::uint8_t* m = mask ? mask + i * stride : nullptr;
        double s = 0, c = 0;
        auto update = [&](index_t vj, double sign) {
          const index_t src = edge_index(vj, ncols, edge);
          if (src < 0) {
            s += sign * static_cast<double>(cval);
            c += sign;
          } else if (f1d_valid(row[src]) && !(m && m[src])) {
            s += sign * static_cast<double>(row[src]);
            c += sign;
          }
        };
        for (index_t k = 0; k < nw; ++k) update(-h + k, 1.0);
        float* o = out + i * out_stride;
        for (index_t j = 0; j < ncols; ++j) {
          o[j] = c > 0.5 ? static_cast<float>(s / c) : nan;
          update(j - h, -1.0);
          update(j - h + nw, 1.0);
        }
      }
    }

#define QUAGGA_FILTER1D_KERNELS_T(EXTERN, A, T)                                                   \
  EXTERN template void correlate_time<T>::operator()<A>(                                          \
      A, const T*, index_t, index_t, index_t, index_t, index_t, index_t, const float*, index_t,   \
      Edge, float, float*, index_t) const;                                                        \
  EXTERN template void correlate_freq<T>::operator()<A>(A, const T*, index_t, index_t, index_t,   \
                                                        index_t, const float*, index_t, Edge,     \
                                                        float, float*, index_t, float*) const;    \
  EXTERN template void running_mean_time<T>::operator()<A>(                                       \
      A, const T*, const std::uint8_t*, index_t, index_t, index_t, index_t, index_t, index_t,     \
      index_t, Edge, float, float*, index_t, double*, double*) const;                             \
  EXTERN template void running_mean_freq<T>::operator()<A>(                                       \
      A, const T*, const std::uint8_t*, index_t, index_t, index_t, index_t, index_t, Edge, float, \
      float*, index_t) const;

#define QUAGGA_FILTER1D_KERNELS(EXTERN, A)            \
  QUAGGA_FILTER1D_KERNELS_T(EXTERN, A, std::uint8_t)  \
  QUAGGA_FILTER1D_KERNELS_T(EXTERN, A, std::uint16_t) \
  QUAGGA_FILTER1D_KERNELS_T(EXTERN, A, float)

#define QUAGGA_X_(A) QUAGGA_FILTER1D_KERNELS(extern, A)
    QUAGGA_FOR_EACH_ARCH(QUAGGA_X_)
#undef QUAGGA_X_

  }  // namespace kernels
}  // namespace quagga

#ifndef QUAGGA_ARCH
#  include <algorithm>
#  include <stdexcept>

#  include "quagga/core/aligned.hpp"
#  include "quagga/core/parallel.hpp"
#  include "quagga/core/runtime.hpp"
#  include "quagga/core/view.hpp"

namespace quagga {

  namespace detail {
    constexpr index_t kF1dTile = 512;  // channels per task (time axis)
    constexpr index_t kF1dRows = 256;  // rows per task (time axis)
    constexpr index_t kF1dRowChunk = 16;
  }  // namespace detail

  // Correlate along `axis` with weights w[0..nw). out: float32, (rows, cols),
  // row stride out_stride.
  template <class T> void correlate1d(View2D<const T> x, int axis, const float* w, index_t nw,
                                      Edge edge, float cval, float* out, index_t out_stride,
                                      int nthreads = 0) {
    if (nw < 1) throw std::invalid_argument("weights must not be empty");
    if (x.rows == 0 || x.cols == 0) return;
    const int nt = resolve_threads(nthreads);
    if (axis == 0) {
      const index_t nrt = (x.rows + detail::kF1dRows - 1) / detail::kF1dRows;
      const index_t nct = (x.cols + detail::kF1dTile - 1) / detail::kF1dTile;
        QUAGGA_OMP(parallel for num_threads(nt) schedule(static))
        for (index_t task = 0; task < nrt * nct; ++task) {
          const index_t r0 = (task / nct) * detail::kF1dRows;
          const index_t c0 = (task % nct) * detail::kF1dTile;
          const index_t r1 = std::min(r0 + detail::kF1dRows, x.rows);
          const index_t c1 = std::min(c0 + detail::kF1dTile, x.cols);
          simd::dispatch(kernels::correlate_time<T>{}, x.data, x.stride, x.rows, r0, r1, c0, c1, w,
                         nw, edge, cval, out, out_stride);
        }
    } else if (axis == 1) {
      const index_t nch = (x.rows + detail::kF1dRowChunk - 1) / detail::kF1dRowChunk;
      QUAGGA_OMP(parallel num_threads(nt)) {
        AlignedBuffer<float> pad(static_cast<std::size_t>(x.cols + nw - 1));
            QUAGGA_OMP(for schedule(static))
            for (index_t c = 0; c < nch; ++c) {
              const index_t r0 = c * detail::kF1dRowChunk;
              const index_t r1 = std::min(r0 + detail::kF1dRowChunk, x.rows);
              simd::dispatch(kernels::correlate_freq<T>{}, x.data, x.stride, x.cols, r0, r1, w, nw,
                             edge, cval, out, out_stride, pad.data());
            }
      }
    } else {
      throw std::invalid_argument("axis must be 0 or 1");
    }
  }

  // NaN/mask-aware running mean along `axis` with window nw.
  template <class T> void running_mean(View2D<const T> x, const std::uint8_t* mask, int axis,
                                       index_t nw, Edge edge, float cval, float* out,
                                       index_t out_stride, int nthreads = 0) {
    if (nw < 1) throw std::invalid_argument("window must be >= 1");
    if (x.rows == 0 || x.cols == 0) return;
    const int nt = resolve_threads(nthreads);
    if (axis == 0) {
      const index_t nrt = (x.rows + detail::kF1dRows - 1) / detail::kF1dRows;
      const index_t nct = (x.cols + detail::kF1dTile - 1) / detail::kF1dTile;
      QUAGGA_OMP(parallel num_threads(nt)) {
        AlignedBuffer<double> sum(detail::kF1dTile), cnt(detail::kF1dTile);
            QUAGGA_OMP(for schedule(static))
            for (index_t task = 0; task < nrt * nct; ++task) {
              const index_t r0 = (task / nct) * detail::kF1dRows;
              const index_t c0 = (task % nct) * detail::kF1dTile;
              const index_t r1 = std::min(r0 + detail::kF1dRows, x.rows);
              const index_t c1 = std::min(c0 + detail::kF1dTile, x.cols);
              simd::dispatch(kernels::running_mean_time<T>{}, x.data, mask, x.stride, x.rows, r0,
                             r1, c0, c1, nw, edge, cval, out, out_stride, sum.data(), cnt.data());
            }
      }
    } else if (axis == 1) {
      const index_t nch = (x.rows + detail::kF1dRowChunk - 1) / detail::kF1dRowChunk;
        QUAGGA_OMP(parallel for num_threads(nt) schedule(static))
        for (index_t c = 0; c < nch; ++c) {
          const index_t r0 = c * detail::kF1dRowChunk;
          const index_t r1 = std::min(r0 + detail::kF1dRowChunk, x.rows);
          simd::dispatch(kernels::running_mean_freq<T>{}, x.data, mask, x.stride, x.cols, r0, r1,
                         nw, edge, cval, out, out_stride);
        }
    } else {
      throw std::invalid_argument("axis must be 0 or 1");
    }
  }

}  // namespace quagga
#endif  // QUAGGA_ARCH
