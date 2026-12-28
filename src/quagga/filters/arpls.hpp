// Asymmetrically reweighted penalized least squares (arPLS) baseline fitting
// (Baek, Park, Ahn & Choo 2015, Analyst 140, 250), as used for RFI by Zeng
// et al. 2021 (MNRAS 500, 2969) and jess (`arpls_fitter`).
//
// Each iteration solves (W + lam D'D) z = W y, where D is the second
// difference operator, so the system is symmetric pentadiagonal. It is
// solved with a banded Cholesky factorisation in O(n) (jess factors the dense
// matrix). Weights are then updated from the negative residuals d = y - z:
//   w = 1 / (1 + exp(2 (d - (2 s - m)) / s)),  m, s = mean, std of d[d < 0]
// until ||w_old - w_new|| / ||w_old|| < ratio or `itermax` iterations.
// Masked points keep weight 0. Lanes are independent and run in parallel.
#pragma once

#ifdef QUAGGA_ARCH
#  error "arpls.hpp is baseline-only; do not include it in per-arch kernels"
#endif

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "quagga/base/config.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/base/runtime.hpp"

namespace quagga {

  struct ArplsOptions {
    double lam = 1e4;
    double ratio = 0.05;
    int itermax = 10;
  };

  namespace detail {

    // Solve (diag(w) + lam D'D) z = w .* y for one lane of length n.
    // Scratch: 3 * n doubles in `l` (bands of the Cholesky factor).
    // Returns false if the matrix is not positive definite.
    inline bool arpls_solve(const double* y, const double* w, index_t n, double lam, double* z,
                            double* l) {
      double* l0 = l;          // L[i, i]
      double* l1 = l + n;      // L[i, i-1]
      double* l2 = l + 2 * n;  // L[i, i-2]
      // Bands of lam * D'D (D: (n-2) x n second differences).
      auto a0 = [&](index_t i) {
        if (n < 3) return 0.0;
        if (i == 0 || i == n - 1) return lam;
        if (i == 1 || i == n - 2) return n == 3 ? 4 * lam : 5 * lam;
        return 6 * lam;
      };
      auto a1 = [&](index_t i) {  // A[i, i-1], i >= 1
        if (n < 3) return 0.0;
        if (i == 1 || i == n - 1) return -2 * lam;
        return -4 * lam;
      };
      const double a2 = n < 3 ? 0.0 : lam;  // A[i, i-2], i >= 2
      for (index_t i = 0; i < n; ++i) {
        const double c2 = i >= 2 ? a2 / l0[i - 2] : 0.0;
        const double c1 = i >= 1 ? (a1(i) - (i >= 2 ? c2 * l1[i - 1] : 0.0)) / l0[i - 1] : 0.0;
        const double d = w[i] + a0(i) - c1 * c1 - c2 * c2;
        if (!(d > 0)) return false;
        l2[i] = c2;
        l1[i] = c1;
        l0[i] = std::sqrt(d);
      }
      // L u = w y (u stored in z), then L' z = u.
      for (index_t i = 0; i < n; ++i) {
        double s = w[i] * y[i];
        if (i >= 1) s -= l1[i] * z[i - 1];
        if (i >= 2) s -= l2[i] * z[i - 2];
        z[i] = s / l0[i];
      }
      for (index_t i = n - 1; i >= 0; --i) {
        double s = z[i];
        if (i + 1 < n) s -= l1[i + 1] * z[i + 1];
        if (i + 2 < n) s -= l2[i + 2] * z[i + 2];
        z[i] = s / l0[i];
      }
      return true;
    }

    // One lane. Returns the number of iterations run (0 if the system was
    // singular, in which case z is NaN).
    inline int arpls_lane(const double* y, const std::uint8_t* mask, index_t n,
                          const ArplsOptions& o, double* z, double* scratch) {
      double* w = scratch;
      double* wn = scratch + n;
      double* l = scratch + 2 * n;
      for (index_t i = 0; i < n; ++i) w[i] = (mask && mask[i]) || std::isnan(y[i]) ? 0.0 : 1.0;
      // NaN inputs have weight 0; feed 0 so they do not poison the solve.
      std::vector<double> yy;
      const double* yv = y;
      for (index_t i = 0; i < n; ++i)
        if (std::isnan(y[i])) {
          yy.assign(y, y + n);
          for (auto& v : yy)
            if (std::isnan(v)) v = 0.0;
          yv = yy.data();
          break;
        }
      int it = 0;
      for (; it < o.itermax; ++it) {
        if (!arpls_solve(yv, w, n, o.lam, z, l)) {
          for (index_t i = 0; i < n; ++i) z[i] = std::numeric_limits<double>::quiet_NaN();
          return 0;
        }
        // Mean and std (ddof 0) of the negative residuals of weighted points
        // (jess uses all points; masked ones are excluded here).
        double cnt = 0, s1 = 0;
        for (index_t i = 0; i < n; ++i) {
          const double d = yv[i] - z[i];
          if (d < 0 && !((mask && mask[i]) || std::isnan(y[i]))) {
            cnt += 1;
            s1 += d;
          }
        }
        if (cnt < 1) return it + 1;
        const double m = s1 / cnt;
        double s2 = 0;
        for (index_t i = 0; i < n; ++i) {
          const double d = yv[i] - z[i];
          if (d < 0 && !((mask && mask[i]) || std::isnan(y[i]))) s2 += (d - m) * (d - m);
        }
        const double sd = std::sqrt(s2 / cnt);
        if (!(sd > 0)) return it + 1;
        double num = 0, den = 0;
        for (index_t i = 0; i < n; ++i) {
          const bool fixed = (mask && mask[i]) || std::isnan(y[i]);
          const double d = yv[i] - z[i];
          wn[i] = fixed ? 0.0 : 1.0 / (1.0 + std::exp(2.0 * (d - (2.0 * sd - m)) / sd));
          num += (w[i] - wn[i]) * (w[i] - wn[i]);
          den += w[i] * w[i];
        }
        if (std::sqrt(num) / std::sqrt(den) < o.ratio) return it + 1;
        for (index_t i = 0; i < n; ++i) w[i] = wn[i];
      }
      return it;
    }

  }  // namespace detail

  // Fit every row of y (nlanes x n, row-major) into z. mask may be null.
  // iters (nullable) receives the iterations run per lane.
  inline void arpls(const double* y, const std::uint8_t* mask, index_t nlanes, index_t n,
                    const ArplsOptions& o, double* z, std::int32_t* iters, int nthreads = 0) {
    if (!(o.lam > 0)) throw std::invalid_argument("lam must be > 0");
    if (o.itermax < 1) throw std::invalid_argument("itermax must be >= 1");
    if (n == 0 || nlanes == 0) return;
    const int nt = resolve_threads(nthreads);
    QUAGGA_OMP(parallel num_threads(nt))
    {
      std::vector<double> scratch(static_cast<std::size_t>(5 * n));
      QUAGGA_OMP_FOR(schedule(dynamic, 1))
      for (index_t k = 0; k < nlanes; ++k) {
        const int it = detail::arpls_lane(y + k * n, mask ? mask + k * n : nullptr, n, o, z + k * n,
                                          scratch.data());
        if (iters) iters[k] = it;
      }
    }
  }

}  // namespace quagga
