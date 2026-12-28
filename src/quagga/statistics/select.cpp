// Copyright 2026 The quagga Authors

#include "quagga/statistics/select.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "quagga/base/config.hpp"

namespace quagga::internal {

void QuantilesInplace(double* buf, Index n, const double* qs, Index nq,
                      double* out, Index out_stride) {
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  if (n == 0) {
    for (Index k = 0; k < nq; ++k) out[k * out_stride] = kNan;
    return;
  }
  // Partition progressively: after nth_element at r, [0, r) <= buf[r] <= (r,
  // n).
  Index done = 0;  // elements [0, done) are final-ordered relative to the rest
  for (Index k = 0; k < nq; ++k) {
    const double pos = qs[k] * static_cast<double>(n - 1);
    const auto lo = static_cast<Index>(std::floor(pos));
    const Index hi = lo + 1 < n ? lo + 1 : lo;
    const double frac = pos - static_cast<double>(lo);
    if (lo >= done) {
      std::nth_element(buf + done, buf + lo, buf + n);
      done = lo;
    }
    const double vlo = buf[lo];
    double vhi = vlo;
    if (hi != lo && frac > 0) {
      // Smallest element of the upper partition.
      vhi = *std::min_element(buf + lo + 1, buf + n);
    }
    out[k * out_stride] = vlo + frac * (vhi - vlo);
  }
}

double MedianInplace(double* buf, Index n) {
  const double q = 0.5;
  double out;
  QuantilesInplace(buf, n, &q, 1, &out, 1);
  return out;
}

void CheckQs(const double* qs, Index nq) {
  for (Index k = 0; k < nq; ++k) {
    if (!(qs[k] >= 0.0 && qs[k] <= 1.0)) {
      throw std::invalid_argument("quantiles must be in [0, 1]");
    }
    if (k > 0 && qs[k] < qs[k - 1]) {
      throw std::invalid_argument("quantiles must be sorted");
    }
  }
}

}  // namespace quagga::internal
