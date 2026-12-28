// Element-wise transforms of (nchans, nsamples) dynamic spectra.
//
//   affine           : out[i,j] = a[i] * x[i,j] + b[i] * r[j] + c[i] (per-channel
//                      a, b, c; per-sample r), with masked samples kept or set to
//                      a constant; output in float32 or the input integer dtype
//                      (rounded half-to-even and clipped). One pass covers
//                      zero-DM, channel equalisation, baseline subtraction and
//                      output rescaling.
//   weighted_col_sum : out[j] = sum_i w[i] * x[i,j] (e.g. the zero-DM series).
//
// Baseline-only (uses replace.hpp).
#pragma once

#ifdef QUAGGA_ARCH
#  error "transform.hpp is baseline-only; do not include it in per-arch kernels"
#endif

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "quagga/base/aligned.hpp"
#include "quagga/base/config.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/filters/replace.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/base/view.hpp"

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
  template <class T, class Out> void affine(View2D<const T> x, const std::uint8_t* mask,
                                            const AffineCoeffs& k, bool keep_masked, double fill,
                                            Out nan_value, View2D<Out> out, int nthreads = 0) {
    if (out.rows != x.rows || out.cols != x.cols)
      throw std::invalid_argument("affine: output shape mismatch");
    const index_t nr = x.rows, nc = x.cols;
    if (nr == 0 || nc == 0) return;
    const int nt = resolve_threads(nthreads);
    std::vector<float> r(static_cast<std::size_t>(nc), 0.0f);
    if (k.r) std::memcpy(r.data(), k.r, sizeof(float) * static_cast<std::size_t>(nc));
    const float* QUAGGA_RESTRICT pr = r.data();
    const Out fill_out = to_dtype_value<Out>(fill, nan_value);

    QUAGGA_OMP(parallel num_threads(nt))
    {
      std::vector<float> tmp(static_cast<std::size_t>(nc));
      QUAGGA_OMP_FOR(schedule(static))
      for (index_t i = 0; i < nr; ++i) {
        const T* xr = x.row(i);
        Out* orow = out.row(i);
        const float ai = k.a ? k.a[i] : 1.0f;
        const float bi = k.b ? k.b[i] : 0.0f;
        const float ci = k.c ? k.c[i] : 0.0f;
        float* QUAGGA_RESTRICT t = tmp.data();
        QUAGGA_SIMD()
        for (index_t j = 0; j < nc; ++j) t[j] = ai * static_cast<float>(xr[j]) + (bi * pr[j] + ci);
        const std::uint8_t* mrow = mask ? mask + i * x.stride : nullptr;
        if constexpr (std::is_same_v<Out, float>) {
          if (mrow) {
            for (index_t j = 0; j < nc; ++j)
              orow[j] = mrow[j] ? (keep_masked ? static_cast<float>(xr[j]) : fill_out) : t[j];
          } else {
            for (index_t j = 0; j < nc; ++j) orow[j] = t[j];
          }
        } else {
          for (index_t j = 0; j < nc; ++j) {
            if (mrow && mrow[j]) {
              orow[j] = keep_masked ? to_dtype_value<Out>(static_cast<double>(xr[j]), nan_value)
                                    : fill_out;
            } else {
              orow[j] = to_dtype_value<Out>(static_cast<double>(t[j]), nan_value);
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
  template <class T>
  void weighted_col_sum(View2D<const T> x, const double* w, double* out, int nthreads = 0) {
    constexpr index_t kTile = 1024;  // columns per task
    const index_t nr = x.rows, nc = x.cols;
    if (nc == 0) return;
    const int nt = resolve_threads(nthreads);
    const index_t ntiles = (nc + kTile - 1) / kTile;
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (index_t t = 0; t < ntiles; ++t) {
      const index_t c0 = t * kTile, c1 = (c0 + kTile < nc) ? c0 + kTile : nc;
      double* QUAGGA_RESTRICT o = out + c0;
      for (index_t j = 0; j < c1 - c0; ++j) o[j] = 0.0;
      for (index_t i = 0; i < nr; ++i) {
        const double wi = w[i];
        if (wi == 0.0) continue;
        const T* QUAGGA_RESTRICT row = x.row(i) + c0;
        QUAGGA_SIMD()
        for (index_t j = 0; j < c1 - c0; ++j) o[j] += wi * static_cast<double>(row[j]);
      }
    }
  }

}  // namespace quagga
