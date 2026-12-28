// Copyright 2026 The quagga Authors
//
// The scale-invariant rank (SIR) operator (Offringa, van de Gronde & Roerdink
// 2012, A&A 539, A95).

#ifndef QUAGGA_FILTERS_SIR_HPP_
#define QUAGGA_FILTERS_SIR_HPP_

#include <cstdint>

#include "quagga/base/view.hpp"

namespace quagga {

// Scale-invariant rank operator along `axis` (0 = down columns, 1 = along
// rows). The output flags every sample covered by an interval whose flagged
// fraction is at least 1 - eta (eta = 0 leaves the mask unchanged, eta = 1
// flags everything once any sample is flagged). O(n) per lane.
void Sir(View2D<const std::uint8_t> m, double eta, int axis, std::uint8_t* out,
         int nthreads = 0);

}  // namespace quagga

#endif  // QUAGGA_FILTERS_SIR_HPP_
