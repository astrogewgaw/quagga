// Copyright 2026 The quagga Authors
//
// Linear 1-D filters along either axis: correlation with arbitrary weights
// (Savitzky–Golay, Gaussian, boxcar, ...), normalised (masked) correlation,
// and NaN/mask-aware running means.
//
// Window placement (as scipy.ndimage with origin 0): output i uses inputs
// i - h ... i - h + nw - 1 with h = nw / 2. Out-of-range inputs follow Edge.
// Outputs are float32; correlation accumulates in float, running means in
// double (sliding sums).

#ifndef QUAGGA_STATISTICS_FILTER1D_HPP_
#define QUAGGA_STATISTICS_FILTER1D_HPP_

#include <cstdint>
#include <limits>
#include <type_traits>

#include "quagga/base/config.hpp"
#include "quagga/base/edges.hpp"
#include "quagga/base/simd.hpp"

namespace quagga::kernels {

// out[i, j] = sum_k w[k] * x[i - h + k, j] for rows [r0, r1), columns [c0, c1).
template <typename T>
struct CorrelateCols {
  template <typename Arch>
  void operator()(Arch, const T* x, Index stride, Index nrows, Index r0,
                  Index r1, Index c0, Index c1, const float* w, Index nw,
                  Edge edge, float cval, float* out, Index out_stride) const;
};

// out[i, j] = sum_k w[k] * x[i, j - h + k] for rows [r0, r1). `pad` is scratch
// of length ncols + nw - 1.
template <typename T>
struct CorrelateRows {
  template <typename Arch>
  void operator()(Arch, const T* x, Index stride, Index ncols, Index r0,
                  Index r1, const float* w, Index nw, Edge edge, float cval,
                  float* out, Index out_stride, float* pad) const;
};

// Running mean over valid samples (not NaN, not masked) down columns, rows
// [r0, r1) are outputs, columns [c0, c1). `sum`/`cnt` scratch of length c1-c0.
// Empty windows give NaN.
template <typename T>
struct RunningMeanCols {
  template <typename Arch>
  void operator()(Arch, const T* x, const std::uint8_t* mask, Index stride,
                  Index nrows, Index r0, Index r1, Index c0, Index c1, Index nw,
                  Edge edge, float cval, float* out, Index out_stride,
                  double* sum, double* cnt) const;
};

// Running mean along each row for rows [r0, r1).
template <typename T>
struct RunningMeanRows {
  template <typename Arch>
  void operator()(Arch, const T* x, const std::uint8_t* mask, Index stride,
                  Index ncols, Index r0, Index r1, Index nw, Edge edge,
                  float cval, float* out, Index out_stride) const;
};

// Normalised (masked) correlation down columns, as in SEEK / jess
// gaussian_filter: out = sum_k w[k] v x / sum_k w[k] v over valid inputs v
// (not NaN, not masked, inside the array). Outputs whose own input is
// invalid, or whose weight sum is 0, are NaN. Rows [r0, r1), channels
// [c0, c1); `den` is scratch of length c1 - c0.
template <typename T>
struct MaskedCorrelateCols {
  template <typename Arch>
  void operator()(Arch, const T* x, const std::uint8_t* mask, Index stride,
                  Index nrows, Index r0, Index r1, Index c0, Index c1,
                  const float* w, Index nw, float* out, Index out_stride,
                  float* den) const;
};

// Normalised (masked) correlation along each row for rows [r0, r1).
// `pv`, `pw` are scratch of length ncols + nw - 1, `den` of length ncols.
template <typename T>
struct MaskedCorrelateRows {
  template <typename Arch>
  void operator()(Arch, const T* x, const std::uint8_t* mask, Index stride,
                  Index ncols, Index r0, Index r1, const float* w, Index nw,
                  float* out, Index out_stride, float* pv, float* pw,
                  float* den) const;
};

template <typename T>
QUAGGA_ALWAYS_INLINE bool F1dValid(T v) noexcept {
  if constexpr (std::is_floating_point_v<T>) {
    return v == v;
  } else {
    (void)v;
    return true;
  }
}

template <typename T>
template <typename Arch>
void CorrelateCols<T>::operator()(Arch, const T* x, Index stride, Index nrows,
                                  Index r0, Index r1, Index c0, Index c1,
                                  const float* w, Index nw, Edge edge,
                                  float cval, float* out,
                                  Index out_stride) const {
  const Index h = nw / 2, cw = c1 - c0;
  for (Index i = r0; i < r1; ++i) {
    float* QUAGGA_RESTRICT o = out + i * out_stride + c0;
    for (Index j = 0; j < cw; ++j) o[j] = 0.0f;
    for (Index k = 0; k < nw; ++k) {
      const float wk = w[k];
      const Index src = EdgeIndex(i - h + k, nrows, edge);
      if (src < 0) {
        const float add = wk * cval;
        for (Index j = 0; j < cw; ++j) o[j] += add;
      } else {
        const T* QUAGGA_RESTRICT row = x + src * stride + c0;
        QUAGGA_SIMD()
        for (Index j = 0; j < cw; ++j) o[j] += wk * static_cast<float>(row[j]);
      }
    }
  }
}

template <typename T>
template <typename Arch>
void CorrelateRows<T>::operator()(Arch, const T* x, Index stride, Index ncols,
                                  Index r0, Index r1, const float* w, Index nw,
                                  Edge edge, float cval, float* out,
                                  Index out_stride, float* pad) const {
  const Index h = nw / 2, np = ncols + nw - 1;
  for (Index i = r0; i < r1; ++i) {
    const T* QUAGGA_RESTRICT row = x + i * stride;
    for (Index p = 0; p < np; ++p) {
      const Index src = EdgeIndex(p - h, ncols, edge);
      pad[p] = src < 0 ? cval : static_cast<float>(row[src]);
    }
    float* QUAGGA_RESTRICT o = out + i * out_stride;
    for (Index j = 0; j < ncols; ++j) o[j] = 0.0f;
    for (Index k = 0; k < nw; ++k) {
      const float wk = w[k];
      const float* QUAGGA_RESTRICT pk = pad + k;
      QUAGGA_SIMD()
      for (Index j = 0; j < ncols; ++j) o[j] += wk * pk[j];
    }
  }
}

template <typename T>
template <typename Arch>
void RunningMeanCols<T>::operator()(Arch, const T* x, const std::uint8_t* mask,
                                    Index stride, Index nrows, Index r0,
                                    Index r1, Index c0, Index c1, Index nw,
                                    Edge edge, float cval, float* out,
                                    Index out_stride, double* sum,
                                    double* cnt) const {
  const Index h = nw / 2, cw = c1 - c0;
  double* QUAGGA_RESTRICT s = sum;
  double* QUAGGA_RESTRICT c = cnt;
  // sign = +1 adds row `src` to the window, -1 removes it.
  auto update = [&](Index vi, double sign) {
    const Index src = EdgeIndex(vi, nrows, edge);
    if (src < 0) {
      for (Index j = 0; j < cw; ++j) {
        s[j] += sign * static_cast<double>(cval);
        c[j] += sign;
      }
      return;
    }
    const T* QUAGGA_RESTRICT row = x + src * stride + c0;
    const std::uint8_t* QUAGGA_RESTRICT m =
        mask ? mask + src * stride + c0 : nullptr;
    if (m) {
      QUAGGA_SIMD()
      for (Index j = 0; j < cw; ++j) {
        const bool ok = F1dValid(row[j]) & (m[j] == 0);
        s[j] += ok ? sign * static_cast<double>(row[j]) : 0.0;
        c[j] += ok ? sign : 0.0;
      }
    } else {
      QUAGGA_SIMD()
      for (Index j = 0; j < cw; ++j) {
        const bool ok = F1dValid(row[j]);
        s[j] += ok ? sign * static_cast<double>(row[j]) : 0.0;
        c[j] += ok ? sign : 0.0;
      }
    }
  };
  for (Index j = 0; j < cw; ++j) s[j] = c[j] = 0.0;
  for (Index k = 0; k < nw; ++k) update(r0 - h + k, 1.0);
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
  for (Index i = r0; i < r1; ++i) {
    float* QUAGGA_RESTRICT o = out + i * out_stride + c0;
    QUAGGA_SIMD()
    for (Index j = 0; j < cw; ++j) {
      o[j] = c[j] > 0.5 ? static_cast<float>(s[j] / c[j]) : kNan;
    }
    if (i + 1 < r1) {
      update(i - h, -1.0);
      update(i - h + nw, 1.0);
    }
  }
}

template <typename T>
template <typename Arch>
void RunningMeanRows<T>::operator()(Arch, const T* x, const std::uint8_t* mask,
                                    Index stride, Index ncols, Index r0,
                                    Index r1, Index nw, Edge edge, float cval,
                                    float* out, Index out_stride) const {
  const Index h = nw / 2;
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
  for (Index i = r0; i < r1; ++i) {
    const T* row = x + i * stride;
    const std::uint8_t* m = mask ? mask + i * stride : nullptr;
    double s = 0, c = 0;
    auto update = [&](Index vj, double sign) {
      const Index src = EdgeIndex(vj, ncols, edge);
      if (src < 0) {
        s += sign * static_cast<double>(cval);
        c += sign;
      } else if (F1dValid(row[src]) && !(m && m[src])) {
        s += sign * static_cast<double>(row[src]);
        c += sign;
      }
    };
    for (Index k = 0; k < nw; ++k) update(-h + k, 1.0);
    float* o = out + i * out_stride;
    for (Index j = 0; j < ncols; ++j) {
      o[j] = c > 0.5 ? static_cast<float>(s / c) : kNan;
      update(j - h, -1.0);
      update(j - h + nw, 1.0);
    }
  }
}

template <typename T>
template <typename Arch>
void MaskedCorrelateCols<T>::operator()(Arch, const T* x,
                                        const std::uint8_t* mask, Index stride,
                                        Index nrows, Index r0, Index r1,
                                        Index c0, Index c1, const float* w,
                                        Index nw, float* out, Index out_stride,
                                        float* den) const {
  const Index h = nw / 2, cw = c1 - c0;
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
  float* QUAGGA_RESTRICT d = den;
  for (Index i = r0; i < r1; ++i) {
    float* QUAGGA_RESTRICT o = out + i * out_stride + c0;
    for (Index j = 0; j < cw; ++j) o[j] = d[j] = 0.0f;
    for (Index k = 0; k < nw; ++k) {
      const Index src = i - h + k;
      if (src < 0 || src >= nrows) continue;
      const float wk = w[k];
      const T* QUAGGA_RESTRICT row = x + src * stride + c0;
      const std::uint8_t* QUAGGA_RESTRICT m =
          mask ? mask + src * stride + c0 : nullptr;
      if (m) {
        QUAGGA_SIMD()
        for (Index j = 0; j < cw; ++j) {
          const bool ok = F1dValid(row[j]) & (m[j] == 0);
          o[j] += ok ? wk * static_cast<float>(row[j]) : 0.0f;
          d[j] += ok ? wk : 0.0f;
        }
      } else {
        QUAGGA_SIMD()
        for (Index j = 0; j < cw; ++j) {
          const bool ok = F1dValid(row[j]);
          o[j] += ok ? wk * static_cast<float>(row[j]) : 0.0f;
          d[j] += ok ? wk : 0.0f;
        }
      }
    }
    const T* QUAGGA_RESTRICT crow = x + i * stride + c0;
    const std::uint8_t* QUAGGA_RESTRICT cm =
        mask ? mask + i * stride + c0 : nullptr;
    for (Index j = 0; j < cw; ++j) {
      const bool ok = F1dValid(crow[j]) && !(cm && cm[j]) && d[j] > 0.0f;
      o[j] = ok ? o[j] / d[j] : kNan;
    }
  }
}

template <typename T>
template <typename Arch>
void MaskedCorrelateRows<T>::operator()(Arch, const T* x,
                                        const std::uint8_t* mask, Index stride,
                                        Index ncols, Index r0, Index r1,
                                        const float* w, Index nw, float* out,
                                        Index out_stride, float* pv, float* pw,
                                        float* den) const {
  const Index h = nw / 2, np = ncols + nw - 1;
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
  for (Index i = r0; i < r1; ++i) {
    const T* QUAGGA_RESTRICT row = x + i * stride;
    const std::uint8_t* QUAGGA_RESTRICT m = mask ? mask + i * stride : nullptr;
    for (Index p = 0; p < np; ++p) {
      const Index src = p - h;
      const bool ok =
          src >= 0 && src < ncols && F1dValid(row[src]) && !(m && m[src]);
      pv[p] = ok ? static_cast<float>(row[src]) : 0.0f;
      pw[p] = ok ? 1.0f : 0.0f;
    }
    float* QUAGGA_RESTRICT o = out + i * out_stride;
    float* QUAGGA_RESTRICT d = den;
    for (Index j = 0; j < ncols; ++j) o[j] = d[j] = 0.0f;
    for (Index k = 0; k < nw; ++k) {
      const float wk = w[k];
      const float* QUAGGA_RESTRICT vk = pv + k;
      const float* QUAGGA_RESTRICT ok = pw + k;
      QUAGGA_SIMD()
      for (Index j = 0; j < ncols; ++j) {
        o[j] += wk * vk[j];
        d[j] += wk * ok[j];
      }
    }
    for (Index j = 0; j < ncols; ++j) {
      o[j] = (pw[j + h] > 0.0f && d[j] > 0.0f) ? o[j] / d[j] : kNan;
    }
  }
}

#define QUAGGA_FILTER1D_KERNELS_T(EXTERN, A, T)                            \
  EXTERN template void CorrelateCols<T>::operator()<A>(                    \
      A, const T*, Index, Index, Index, Index, Index, Index, const float*, \
      Index, Edge, float, float*, Index) const;                            \
  EXTERN template void CorrelateRows<T>::operator()<A>(                    \
      A, const T*, Index, Index, Index, Index, const float*, Index, Edge,  \
      float, float*, Index, float*) const;                                 \
  EXTERN template void RunningMeanCols<T>::operator()<A>(                  \
      A, const T*, const std::uint8_t*, Index, Index, Index, Index, Index, \
      Index, Index, Edge, float, float*, Index, double*, double*) const;   \
  EXTERN template void RunningMeanRows<T>::operator()<A>(                  \
      A, const T*, const std::uint8_t*, Index, Index, Index, Index, Index, \
      Edge, float, float*, Index) const;                                   \
  EXTERN template void MaskedCorrelateCols<T>::operator()<A>(              \
      A, const T*, const std::uint8_t*, Index, Index, Index, Index, Index, \
      Index, const float*, Index, float*, Index, float*) const;            \
  EXTERN template void MaskedCorrelateRows<T>::operator()<A>(              \
      A, const T*, const std::uint8_t*, Index, Index, Index, Index,        \
      const float*, Index, float*, Index, float*, float*, float*) const;

#define QUAGGA_FILTER1D_KERNELS(EXTERN, A)            \
  QUAGGA_FILTER1D_KERNELS_T(EXTERN, A, std::uint8_t)  \
  QUAGGA_FILTER1D_KERNELS_T(EXTERN, A, std::uint16_t) \
  QUAGGA_FILTER1D_KERNELS_T(EXTERN, A, float)

#define QUAGGA_X_(A) QUAGGA_FILTER1D_KERNELS(extern, A)
QUAGGA_FOR_EACH_ARCH(QUAGGA_X_)
#undef QUAGGA_X_

}  // namespace quagga::kernels

#ifndef QUAGGA_ARCH
#include <algorithm>
#include <stdexcept>

#include "quagga/base/aligned.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/base/view.hpp"

namespace quagga {

namespace internal {
constexpr Index kF1dTile = 512;  // columns per task (axis 0)
constexpr Index kF1dRows = 256;  // rows per task (axis 0)
constexpr Index kF1dRowChunk = 16;
}  // namespace internal

// Correlate along `axis` with weights w[0..nw). out: float32, (rows, cols),
// row stride out_stride.
template <typename T>
void Correlate1d(View2D<const T> x, int axis, const float* w, Index nw,
                 Edge edge, float cval, float* out, Index out_stride,
                 int nthreads = 0) {
  if (nw < 1) throw std::invalid_argument("weights must not be empty");
  if (x.rows == 0 || x.cols == 0) return;
  const int nt = ResolveThreads(nthreads);
  if (axis == 0) {
    const Index nrt = (x.rows + internal::kF1dRows - 1) / internal::kF1dRows;
    const Index nct = (x.cols + internal::kF1dTile - 1) / internal::kF1dTile;
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (Index task = 0; task < nrt * nct; ++task) {
      const Index r0 = (task / nct) * internal::kF1dRows;
      const Index c0 = (task % nct) * internal::kF1dTile;
      const Index r1 = std::min(r0 + internal::kF1dRows, x.rows);
      const Index c1 = std::min(c0 + internal::kF1dTile, x.cols);
      simd::Dispatch(kernels::CorrelateCols<T>{}, x.data, x.stride, x.rows, r0,
                     r1, c0, c1, w, nw, edge, cval, out, out_stride);
    }
  } else if (axis == 1) {
    const Index nch =
        (x.rows + internal::kF1dRowChunk - 1) / internal::kF1dRowChunk;
    QUAGGA_OMP(parallel num_threads(nt))
    {
      AlignedBuffer<float> pad(static_cast<std::size_t>(x.cols + nw - 1));
      QUAGGA_OMP_FOR(schedule(static))
      for (Index c = 0; c < nch; ++c) {
        const Index r0 = c * internal::kF1dRowChunk;
        const Index r1 = std::min(r0 + internal::kF1dRowChunk, x.rows);
        simd::Dispatch(kernels::CorrelateRows<T>{}, x.data, x.stride, x.cols,
                       r0, r1, w, nw, edge, cval, out, out_stride, pad.data());
      }
    }
  } else {
    throw std::invalid_argument("axis must be 0 or 1");
  }
}

// NaN/mask-aware running mean along `axis` with window nw.
template <typename T>
void RunningMean(View2D<const T> x, const std::uint8_t* mask, int axis,
                 Index nw, Edge edge, float cval, float* out, Index out_stride,
                 int nthreads = 0) {
  if (nw < 1) throw std::invalid_argument("window must be >= 1");
  if (x.rows == 0 || x.cols == 0) return;
  const int nt = ResolveThreads(nthreads);
  if (axis == 0) {
    const Index nrt = (x.rows + internal::kF1dRows - 1) / internal::kF1dRows;
    const Index nct = (x.cols + internal::kF1dTile - 1) / internal::kF1dTile;
    QUAGGA_OMP(parallel num_threads(nt))
    {
      AlignedBuffer<double> sum(internal::kF1dTile), cnt(internal::kF1dTile);
      QUAGGA_OMP_FOR(schedule(static))
      for (Index task = 0; task < nrt * nct; ++task) {
        const Index r0 = (task / nct) * internal::kF1dRows;
        const Index c0 = (task % nct) * internal::kF1dTile;
        const Index r1 = std::min(r0 + internal::kF1dRows, x.rows);
        const Index c1 = std::min(c0 + internal::kF1dTile, x.cols);
        simd::Dispatch(kernels::RunningMeanCols<T>{}, x.data, mask, x.stride,
                       x.rows, r0, r1, c0, c1, nw, edge, cval, out, out_stride,
                       sum.data(), cnt.data());
      }
    }
  } else if (axis == 1) {
    const Index nch =
        (x.rows + internal::kF1dRowChunk - 1) / internal::kF1dRowChunk;
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (Index c = 0; c < nch; ++c) {
      const Index r0 = c * internal::kF1dRowChunk;
      const Index r1 = std::min(r0 + internal::kF1dRowChunk, x.rows);
      simd::Dispatch(kernels::RunningMeanRows<T>{}, x.data, mask, x.stride,
                     x.cols, r0, r1, nw, edge, cval, out, out_stride);
    }
  } else {
    throw std::invalid_argument("axis must be 0 or 1");
  }
}

// Normalised (masked) correlation along `axis`; see MaskedCorrelateCols.
template <typename T>
void MaskedCorrelate1d(View2D<const T> x, const std::uint8_t* mask, int axis,
                       const float* w, Index nw, float* out, Index out_stride,
                       int nthreads = 0) {
  if (nw < 1) throw std::invalid_argument("weights must not be empty");
  if (x.rows == 0 || x.cols == 0) return;
  const int nt = ResolveThreads(nthreads);
  if (axis == 0) {
    const Index nrt = (x.rows + internal::kF1dRows - 1) / internal::kF1dRows;
    const Index nct = (x.cols + internal::kF1dTile - 1) / internal::kF1dTile;
    QUAGGA_OMP(parallel num_threads(nt))
    {
      AlignedBuffer<float> den(internal::kF1dTile);
      QUAGGA_OMP_FOR(schedule(static))
      for (Index task = 0; task < nrt * nct; ++task) {
        const Index r0 = (task / nct) * internal::kF1dRows;
        const Index c0 = (task % nct) * internal::kF1dTile;
        const Index r1 = std::min(r0 + internal::kF1dRows, x.rows);
        const Index c1 = std::min(c0 + internal::kF1dTile, x.cols);
        simd::Dispatch(kernels::MaskedCorrelateCols<T>{}, x.data, mask,
                       x.stride, x.rows, r0, r1, c0, c1, w, nw, out, out_stride,
                       den.data());
      }
    }
  } else if (axis == 1) {
    const Index nch =
        (x.rows + internal::kF1dRowChunk - 1) / internal::kF1dRowChunk;
    QUAGGA_OMP(parallel num_threads(nt))
    {
      const auto np = static_cast<std::size_t>(x.cols + nw - 1);
      AlignedBuffer<float> pv(np), pw(np),
          den(static_cast<std::size_t>(x.cols));
      QUAGGA_OMP_FOR(schedule(static))
      for (Index c = 0; c < nch; ++c) {
        const Index r0 = c * internal::kF1dRowChunk;
        const Index r1 = std::min(r0 + internal::kF1dRowChunk, x.rows);
        simd::Dispatch(kernels::MaskedCorrelateRows<T>{}, x.data, mask,
                       x.stride, x.cols, r0, r1, w, nw, out, out_stride,
                       pv.data(), pw.data(), den.data());
      }
    }
  } else {
    throw std::invalid_argument("axis must be 0 or 1");
  }
}

}  // namespace quagga
#endif  // QUAGGA_ARCH

#endif  // QUAGGA_STATISTICS_FILTER1D_HPP_
