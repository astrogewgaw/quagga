// Savitzky–Golay smoothing coefficients (Savitzky & Golay 1964).
#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

#include "quagga/core/config.hpp"

namespace quagga {

  // Correlation weights c[0..window) such that sum_k c[k] x[i - h + k] is the
  // value at offset 0 (deriv = 0) or the deriv-th derivative (times deriv! /
  // delta^deriv) of the least-squares polynomial of degree `polyorder` fitted
  // to the window, evaluated at window offset h = pos (default window / 2).
  // Equivalent to scipy.signal.savgol_coeffs(window, polyorder, deriv, delta,
  // pos=h, use="dot") (for even windows scipy's default pos is the half-sample
  // centre).
  inline std::vector<double> savgol_coeffs(index_t window, int polyorder, int deriv = 0,
                                           double delta = 1.0, index_t pos = -1) {
    if (window < 1) throw std::invalid_argument("window must be >= 1");
    if (polyorder < 0 || polyorder >= window)
      throw std::invalid_argument("polyorder must be in [0, window)");
    if (deriv < 0) throw std::invalid_argument("deriv must be >= 0");
    if (pos < 0) pos = window / 2;
    if (pos >= window) throw std::invalid_argument("pos must be in [0, window)");
    std::vector<double> c(static_cast<std::size_t>(window), 0.0);
    if (deriv > polyorder) return c;

    const int p = polyorder + 1;
    const double h = static_cast<double>(pos);
    // Gram matrix G = A^T A with A[k][q] = (k - h)^q (offsets centred).
    std::vector<double> G(static_cast<std::size_t>(p * p), 0.0);
    for (index_t k = 0; k < window; ++k) {
      const double t = static_cast<double>(k) - h;
      std::vector<double> pw(static_cast<std::size_t>(2 * p), 1.0);
      for (int q = 1; q < 2 * p; ++q) pw[q] = pw[q - 1] * t;
      for (int a = 0; a < p; ++a)
        for (int b = 0; b < p; ++b) G[a * p + b] += pw[a + b];
    }
    // Solve G y = e_deriv (Gauss–Jordan with partial pivoting); then
    // c[k] = sum_q y[q] (k - h)^q.
    std::vector<double> y(static_cast<std::size_t>(p), 0.0);
    y[deriv] = 1.0;
    for (int col = 0; col < p; ++col) {
      int piv = col;
      for (int r = col + 1; r < p; ++r)
        if (std::fabs(G[r * p + col]) > std::fabs(G[piv * p + col])) piv = r;
      if (G[piv * p + col] == 0.0) throw std::runtime_error("singular Savitzky-Golay system");
      if (piv != col) {
        for (int b = 0; b < p; ++b) std::swap(G[col * p + b], G[piv * p + b]);
        std::swap(y[col], y[piv]);
      }
      const double d = G[col * p + col];
      for (int b = 0; b < p; ++b) G[col * p + b] /= d;
      y[col] /= d;
      for (int r = 0; r < p; ++r) {
        if (r == col) continue;
        const double f = G[r * p + col];
        if (f == 0.0) continue;
        for (int b = 0; b < p; ++b) G[r * p + b] -= f * G[col * p + b];
        y[r] -= f * y[col];
      }
    }
    double fact = 1.0;
    for (int q = 2; q <= deriv; ++q) fact *= q;
    const double scale = fact / std::pow(delta, deriv);
    for (index_t k = 0; k < window; ++k) {
      const double t = static_cast<double>(k) - h;
      double tq = 1.0, s = 0.0;
      for (int q = 0; q < p; ++q) {
        s += y[q] * tq;
        tq *= t;
      }
      c[static_cast<std::size_t>(k)] = s * scale;
    }
    return c;
  }

}  // namespace quagga
