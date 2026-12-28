// Copyright 2026 The quagga Authors

#include "quagga/statistics/savgol.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "quagga/base/config.hpp"

namespace quagga {

std::vector<double> SavgolCoeffs(Index window, int polyorder, int deriv,
                                 double delta, Index pos) {
  if (window < 1) throw std::invalid_argument("window must be >= 1");
  if (polyorder < 0 || polyorder >= window) {
    throw std::invalid_argument("polyorder must be in [0, window)");
  }
  if (deriv < 0) throw std::invalid_argument("deriv must be >= 0");
  if (pos < 0) pos = window / 2;
  if (pos >= window) throw std::invalid_argument("pos must be in [0, window)");
  std::vector<double> c(static_cast<std::size_t>(window), 0.0);
  if (deriv > polyorder) return c;

  const int p = polyorder + 1;
  const auto h = static_cast<double>(pos);
  // Gram matrix G = A^T A with A[k][q] = (k - h)^q (offsets centred).
  std::vector<double> gram(static_cast<std::size_t>(p * p), 0.0);
  for (Index k = 0; k < window; ++k) {
    const double t = static_cast<double>(k) - h;
    std::vector<double> pw(static_cast<std::size_t>(2 * p), 1.0);
    for (int q = 1; q < 2 * p; ++q) pw[q] = pw[q - 1] * t;
    for (int a = 0; a < p; ++a) {
      for (int b = 0; b < p; ++b) gram[a * p + b] += pw[a + b];
    }
  }
  // Solve gram y = e_deriv (Gauss–Jordan with partial pivoting); then
  // c[k] = sum_q y[q] (k - h)^q.
  std::vector<double> y(static_cast<std::size_t>(p), 0.0);
  y[deriv] = 1.0;
  for (int col = 0; col < p; ++col) {
    int piv = col;
    for (int r = col + 1; r < p; ++r) {
      if (std::fabs(gram[r * p + col]) > std::fabs(gram[piv * p + col])) {
        piv = r;
      }
    }
    if (gram[piv * p + col] == 0.0) {
      throw std::runtime_error("singular Savitzky-Golay system");
    }
    if (piv != col) {
      for (int b = 0; b < p; ++b) {
        std::swap(gram[col * p + b], gram[piv * p + b]);
      }
      std::swap(y[col], y[piv]);
    }
    const double d = gram[col * p + col];
    for (int b = 0; b < p; ++b) gram[col * p + b] /= d;
    y[col] /= d;
    for (int r = 0; r < p; ++r) {
      if (r == col) continue;
      const double f = gram[r * p + col];
      if (f == 0.0) continue;
      for (int b = 0; b < p; ++b) gram[r * p + b] -= f * gram[col * p + b];
      y[r] -= f * y[col];
    }
  }
  double fact = 1.0;
  for (int q = 2; q <= deriv; ++q) fact *= q;
  const double scale = fact / std::pow(delta, deriv);
  for (Index k = 0; k < window; ++k) {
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
