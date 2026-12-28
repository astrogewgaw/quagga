// IQRM: Inter-Quartile Range Mitigation (Morello et al. 2022, MNRAS 510, 1393).
//
// Flags outliers in a 1-D per-channel statistic (std, kurtosis, ...) by
// voting over lagged differences. Reference implementations: iqrm
// (V. Morello, MIT, https://github.com/v-morello/iqrm) and iqrm_apollo
// (K. Rajwade, MIT, https://gitlab.com/kmrajwade/iqrm_apollo); this follows
// the former's definitions.
//
//   for lag in +-1, +-2, +-3, +-4, +-6, +-9, ... (<= radius; next = max(1.5 lag, lag+1)):
//     d[i] = x[i] - x[clamp(i - lag)]
//     i receives a vote from j = clamp(i - lag) if d[i] - median(d) > t * IQR(d) / 1.349
//   i is flagged if some j that voted against i cast fewer votes (distinct
//   recipients) than i received (distinct voters).
//
// NaN statistics (known-bad channels) never vote or receive votes and are
// flagged. Baseline-only (STL sorting).
#pragma once

#ifdef QUAGGA_ARCH
#  error "iqrm.hpp is baseline-only; do not include it in per-arch kernels"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "quagga/base/config.hpp"
#include "quagga/statistics/select.hpp"

namespace quagga {

  // Lags +-1, +-2, +-3, +-4, +-6, +-9, ... up to `radius` (iqrm.genlags).
  inline std::vector<index_t> iqrm_lags(index_t radius) {
    std::vector<index_t> lags;
    for (index_t lag = 1; lag <= radius;) {
      lags.push_back(lag);
      lags.push_back(-lag);
      const auto next = static_cast<index_t>(1.5 * static_cast<double>(lag));
      lag = next > lag + 1 ? next : lag + 1;
    }
    return lags;
  }

  // mask[i] = 1 for outliers of x[0..n). Returns the number flagged.
  inline index_t iqrm_mask(const double* x, index_t n, index_t radius, double threshold,
                           std::uint8_t* mask) {
    if (radius < 1) throw std::invalid_argument("radius must be > 0");
    if (!(threshold > 0)) throw std::invalid_argument("threshold must be > 0");
    for (index_t i = 0; i < n; ++i) mask[i] = 0;
    if (n == 0) return 0;

    std::vector<std::pair<index_t, index_t>> edges;  // (voter j, recipient i)
    std::vector<double> d(static_cast<std::size_t>(n)), buf;
    buf.reserve(static_cast<std::size_t>(n));
    const double qs[3] = {0.25, 0.5, 0.75};
    for (const index_t lag : iqrm_lags(radius)) {
      buf.clear();
      for (index_t i = 0; i < n; ++i) {
        index_t j = i - lag;
        j = j < 0 ? 0 : (j >= n ? n - 1 : j);
        d[static_cast<std::size_t>(i)] = x[i] - x[j];
        if (!std::isnan(d[static_cast<std::size_t>(i)]))
          buf.push_back(d[static_cast<std::size_t>(i)]);
      }
      if (buf.empty()) continue;
      double q[3];
      detail::quantiles_inplace(buf.data(), static_cast<index_t>(buf.size()), qs, 3, q, 1);
      const double cut = threshold * (q[2] - q[0]) / 1.349;
      for (index_t i = 0; i < n; ++i) {
        if (d[static_cast<std::size_t>(i)] - q[1] > cut) {  // false for NaN
          index_t j = i - lag;
          j = j < 0 ? 0 : (j >= n ? n - 1 : j);
          edges.emplace_back(j, i);
        }
      }
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    std::vector<index_t> cast(static_cast<std::size_t>(n), 0),
        received(static_cast<std::size_t>(n), 0);
    for (const auto& e : edges) {
      ++cast[static_cast<std::size_t>(e.first)];
      ++received[static_cast<std::size_t>(e.second)];
    }
    index_t nflag = 0;
    for (const auto& e : edges) {
      const auto j = static_cast<std::size_t>(e.first), i = static_cast<std::size_t>(e.second);
      if (!mask[i] && cast[j] < received[i]) {
        mask[i] = 1;
        ++nflag;
      }
    }
    for (index_t i = 0; i < n; ++i) {
      if (std::isnan(x[i]) && !mask[i]) {
        mask[i] = 1;
        ++nflag;
      }
    }
    return nflag;
  }

}  // namespace quagga
