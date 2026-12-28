// Copyright 2026 The quagga Authors

#include "quagga/filters/replace.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "quagga/base/config.hpp"
#include "quagga/statistics/select.hpp"

namespace quagga {
namespace internal {

void PatchChannelStats(std::vector<double>& v, double fallback) {
  std::vector<double> finite;
  finite.reserve(v.size());
  for (double a : v) {
    if (std::isfinite(a)) finite.push_back(a);
  }
  double rep = fallback;
  if (!finite.empty()) {
    rep = MedianInplace(finite.data(), static_cast<Index>(finite.size()));
  }
  for (double& a : v) {
    if (!std::isfinite(a)) a = rep;
  }
}

}  // namespace internal

FillMethod ParseFill(const std::string& s) {
  if (s == "constant") return FillMethod::kConstant;
  if (s == "mean") return FillMethod::kMean;
  if (s == "median") return FillMethod::kMedian;
  if (s == "noise") return FillMethod::kNoise;
  throw std::invalid_argument("unknown fill method '" + s +
                              "' (expected constant, mean, median or noise)");
}

}  // namespace quagga
