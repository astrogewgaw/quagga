// Copyright 2026 The quagga Authors
//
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

#ifndef QUAGGA_FILTERS_ARPLS_HPP_
#define QUAGGA_FILTERS_ARPLS_HPP_

#ifdef QUAGGA_ARCH
#error "arpls.hpp is baseline-only, not for per-arch kernels"
#endif

#include <cstdint>

#include "quagga/base/config.hpp"

namespace quagga {

struct ArplsOptions {
  double lam = 1e4;
  double ratio = 0.05;
  int itermax = 10;
};

// Fit every row of y (nlanes x n, row-major) into z. mask may be null.
// iters (nullable) receives the iterations run per lane.
void Arpls(const double* y, const std::uint8_t* mask, Index nlanes, Index n,
           const ArplsOptions& o, double* z, std::int32_t* iters,
           int nthreads = 0);

}  // namespace quagga

#endif  // QUAGGA_FILTERS_ARPLS_HPP_
