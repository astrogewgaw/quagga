// Copyright 2026 The quagga Authors

#include "quagga/filters/mad.hpp"

#include <stdexcept>

#include "quagga/base/config.hpp"

namespace quagga::internal {

void CheckLimits(const Index* limits, Index nsub, Index ncols) {
  if (nsub < 1) throw std::invalid_argument("need at least one subband");
  if (limits[0] != 0 || limits[nsub] != ncols) {
    throw std::invalid_argument(
        "subband limits must start at 0 and end at nchans");
  }
  for (Index s = 0; s < nsub; ++s) {
    if (limits[s + 1] <= limits[s]) {
      throw std::invalid_argument("subband limits must be strictly increasing");
    }
  }
}

}  // namespace quagga::internal
