// Copyright 2026 The quagga Authors
//
// Savitzky–Golay smoothing coefficients (Savitzky & Golay 1964).

#ifndef QUAGGA_STATISTICS_SAVGOL_HPP_
#define QUAGGA_STATISTICS_SAVGOL_HPP_

#include <vector>

#include "quagga/base/config.hpp"

namespace quagga {

// Correlation weights c[0..window) such that sum_k c[k] x[i - h + k] is the
// value at offset 0 (deriv = 0) or the deriv-th derivative (times deriv! /
// delta^deriv) of the least-squares polynomial of degree `polyorder` fitted
// to the window, evaluated at window offset h = pos (default window / 2).
// Equivalent to scipy.signal.savgol_coeffs(window, polyorder, deriv, delta,
// pos=h, use="dot") (for even windows scipy's default pos is the half-sample
// centre).
std::vector<double> SavgolCoeffs(Index window, int polyorder, int deriv = 0,
                                 double delta = 1.0, Index pos = -1);

}  // namespace quagga

#endif  // QUAGGA_STATISTICS_SAVGOL_HPP_
