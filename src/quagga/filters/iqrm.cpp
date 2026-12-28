// Copyright 2026 The quagga Authors

#include "quagga/filters/iqrm.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "quagga/base/config.hpp"
#include "quagga/statistics/select.hpp"

namespace quagga {

std::vector<Index> IqrmLags(Index radius) {
  std::vector<Index> lags;
  for (Index lag = 1; lag <= radius;) {
    lags.push_back(lag);
    lags.push_back(-lag);
    const auto next = static_cast<Index>(1.5 * static_cast<double>(lag));
    lag = next > lag + 1 ? next : lag + 1;
  }
  return lags;
}

Index IqrmMask(const double* x, Index n, Index radius, double threshold,
               std::uint8_t* mask) {
  if (radius < 1) throw std::invalid_argument("radius must be > 0");
  if (!(threshold > 0)) throw std::invalid_argument("threshold must be > 0");
  for (Index i = 0; i < n; ++i) mask[i] = 0;
  if (n == 0) return 0;

  std::vector<std::pair<Index, Index>> edges;  // (voter j, recipient i)
  std::vector<double> d(static_cast<std::size_t>(n)), buf;
  buf.reserve(static_cast<std::size_t>(n));
  const double qs[3] = {0.25, 0.5, 0.75};
  for (const Index lag : IqrmLags(radius)) {
    buf.clear();
    for (Index i = 0; i < n; ++i) {
      Index j = i - lag;
      j = j < 0 ? 0 : (j >= n ? n - 1 : j);
      d[static_cast<std::size_t>(i)] = x[i] - x[j];
      if (!std::isnan(d[static_cast<std::size_t>(i)])) {
        buf.push_back(d[static_cast<std::size_t>(i)]);
      }
    }
    if (buf.empty()) continue;
    double q[3];
    internal::QuantilesInplace(buf.data(), static_cast<Index>(buf.size()), qs,
                               3, q, 1);
    const double cut = threshold * (q[2] - q[0]) / 1.349;
    for (Index i = 0; i < n; ++i) {
      if (d[static_cast<std::size_t>(i)] - q[1] > cut) {  // false for NaN
        Index j = i - lag;
        j = j < 0 ? 0 : (j >= n ? n - 1 : j);
        edges.emplace_back(j, i);
      }
    }
  }
  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

  std::vector<Index> cast(static_cast<std::size_t>(n), 0),
      received(static_cast<std::size_t>(n), 0);
  for (const auto& e : edges) {
    ++cast[static_cast<std::size_t>(e.first)];
    ++received[static_cast<std::size_t>(e.second)];
  }
  Index nflag = 0;
  for (const auto& e : edges) {
    const auto j = static_cast<std::size_t>(e.first),
               i = static_cast<std::size_t>(e.second);
    if (!mask[i] && cast[j] < received[i]) {
      mask[i] = 1;
      ++nflag;
    }
  }
  for (Index i = 0; i < n; ++i) {
    if (std::isnan(x[i]) && !mask[i]) {
      mask[i] = 1;
      ++nflag;
    }
  }
  return nflag;
}

}  // namespace quagga
