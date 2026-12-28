// Copyright 2026 The quagga Authors
//
// Element-wise transforms of (nchans, nsamples) dynamic spectra.
//
//   Affine         : out[i,j] = a[i] * x[i,j] + b[i] * r[j] + c[i], with
//                    per-channel a, b, c and per-sample r. Masked samples are
//                    kept or set to a constant; output is float32 or the input
//                    integer dtype (rounded half-to-even and clipped). One
//                    pass covers zero-DM, channel equalisation, baseline
//                    subtraction and output rescaling.
//   WeightedColSum : out[j] = sum_i w[i] * x[i,j] (e.g. the zero-DM series).
//
// Baseline-only (uses replace.hpp).

#ifndef QUAGGA_FILTERS_TRANSFORM_HPP_
#define QUAGGA_FILTERS_TRANSFORM_HPP_

#ifdef QUAGGA_ARCH
#error "transform.hpp is baseline-only, not for per-arch kernels"
#endif

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "quagga/base/aligned.hpp"
#include "quagga/base/config.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/base/view.hpp"
#include "quagga/filters/replace.hpp"

namespace quagga {

// Per-row (a, b, c) and per-column (r) coefficients of `affine`. Null
// pointers mean a = 1, b = 0, c = 0, r = 0.
struct AffineCoeffs {
  const float* a = nullptr;
  const float* b = nullptr;
  const float* c = nullptr;
  const float* r = nullptr;
};

// out[i,j] = a[i] * x[i,j] + b[i] * r[j] + c[i]. Where mask[i,j] is set the
// output is x[i,j] unchanged (keep_masked) or `fill`. x and out may alias
// (in place) when they have the same type. NaN stays NaN in float output and
// becomes `nan_value` in integer output.
template <typename T, typename Out>
void Affine(View2D<const T> x, const std::uint8_t* mask, const AffineCoeffs& k,
            bool keep_masked, double fill, Out nan_value, View2D<Out> out,
            int nthreads = 0) {
  if (out.rows != x.rows || out.cols != x.cols) {
    throw std::invalid_argument("affine: output shape mismatch");
  }
  const Index nr = x.rows, nc = x.cols;
  if (nr == 0 || nc == 0) return;
  const int nt = ResolveThreads(nthreads);
  std::vector<float> r(static_cast<std::size_t>(nc), 0.0f);
  if (k.r) {
    std::memcpy(r.data(), k.r, sizeof(float) * static_cast<std::size_t>(nc));
  }
  const float* QUAGGA_RESTRICT pr = r.data();
  const Out fill_out = ToDtypeValue<Out>(fill, nan_value);

  QUAGGA_OMP(parallel num_threads(nt))
  {
    std::vector<float> tmp(static_cast<std::size_t>(nc));
    QUAGGA_OMP_FOR(schedule(static))
    for (Index i = 0; i < nr; ++i) {
      const T* xr = x.row(i);
      Out* orow = out.row(i);
      const float ai = k.a ? k.a[i] : 1.0f;
      const float bi = k.b ? k.b[i] : 0.0f;
      const float ci = k.c ? k.c[i] : 0.0f;
      float* QUAGGA_RESTRICT t = tmp.data();
      QUAGGA_SIMD()
      for (Index j = 0; j < nc; ++j) {
        t[j] = ai * static_cast<float>(xr[j]) + (bi * pr[j] + ci);
      }
      const std::uint8_t* mrow = mask ? mask + i * x.stride : nullptr;
      if constexpr (std::is_same_v<Out, float>) {
        if (mrow) {
          for (Index j = 0; j < nc; ++j) {
            orow[j] = mrow[j]
                          ? (keep_masked ? static_cast<float>(xr[j]) : fill_out)
                          : t[j];
          }
        } else {
          for (Index j = 0; j < nc; ++j) orow[j] = t[j];
        }
      } else {
        for (Index j = 0; j < nc; ++j) {
          if (mrow && mrow[j]) {
            orow[j] = keep_masked ? ToDtypeValue<Out>(
                                        static_cast<double>(xr[j]), nan_value)
                                  : fill_out;
          } else {
            orow[j] = ToDtypeValue<Out>(static_cast<double>(t[j]), nan_value);
          }
        }
      }
    }
  }
}

// out[j] = sum_i w[i] * x[i, j] (double accumulation in row order, so the
// result does not depend on the thread count; NaN propagates). Rows with
// w[i] == 0 are skipped. With w = good[i] / ngood this is the zero-DM series
// over unflagged channels.
template <typename T>
void WeightedColSum(View2D<const T> x, const double* w, double* out,
                    int nthreads = 0) {
  constexpr Index kTile = 1024;  // columns per task
  const Index nr = x.rows, nc = x.cols;
  if (nc == 0) return;
  const int nt = ResolveThreads(nthreads);
  const Index ntiles = (nc + kTile - 1) / kTile;
  QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
  for (Index t = 0; t < ntiles; ++t) {
    const Index c0 = t * kTile, c1 = (c0 + kTile < nc) ? c0 + kTile : nc;
    double* QUAGGA_RESTRICT o = out + c0;
    for (Index j = 0; j < c1 - c0; ++j) o[j] = 0.0;
    for (Index i = 0; i < nr; ++i) {
      const double wi = w[i];
      if (wi == 0.0) continue;
      const T* QUAGGA_RESTRICT row = x.row(i) + c0;
      QUAGGA_SIMD()
      for (Index j = 0; j < c1 - c0; ++j) {
        o[j] += wi * static_cast<double>(row[j]);
      }
    }
  }
}

}  // namespace quagga

#endif  // QUAGGA_FILTERS_TRANSFORM_HPP_
