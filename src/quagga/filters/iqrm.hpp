// Copyright 2026 The quagga Authors
//
// IQRM: Inter-Quartile Range Mitigation (Morello et al. 2022, MNRAS 510, 1393).
//
// Flags outliers in a 1-D per-channel statistic (std, kurtosis, ...) by
// voting over lagged differences. Reference implementations: iqrm
// (V. Morello, MIT, https://github.com/v-morello/iqrm) and iqrm_apollo
// (K. Rajwade, MIT, https://gitlab.com/kmrajwade/iqrm_apollo); this follows
// the former's definitions.
//
//   for lag in +-1, +-2, +-3, +-4, +-6, +-9, ... up to radius:
//     d[i] = x[i] - x[j], with j = clamp(i - lag)
//     i receives a vote from j if d[i] - median(d) > t * IQR(d) / 1.349
//   i is flagged if some j that voted against i cast fewer votes (distinct
//   recipients) than i received (distinct voters).
//
// NaN statistics (known-bad channels) never vote or receive votes and are
// flagged. Baseline-only (STL sorting).

#ifndef QUAGGA_FILTERS_IQRM_HPP_
#define QUAGGA_FILTERS_IQRM_HPP_

#ifdef QUAGGA_ARCH
#error "iqrm.hpp is baseline-only, not for per-arch kernels"
#endif

#include <cstdint>
#include <vector>

#include "quagga/base/config.hpp"

namespace quagga {

// Lags +-1, +-2, +-3, +-4, +-6, +-9, ... up to `radius` (iqrm.genlags).
std::vector<Index> IqrmLags(Index radius);

// mask[i] = 1 for outliers of x[0..n). Returns the number flagged.
Index IqrmMask(const double* x, Index n, Index radius, double threshold,
               std::uint8_t* mask);

}  // namespace quagga

#endif  // QUAGGA_FILTERS_IQRM_HPP_
