// Copyright 2026 The quagga Authors

#include "quagga/filters/sir.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "quagga/base/config.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/base/view.hpp"

namespace quagga {
namespace {

// SIR along one lane of n flags (stride ms). W[k] = sum_{t<k} (f_t + eta - 1);
// sample i is flagged when max_{k>i} W[k] - min_{j<=i} W[j] >= 0, i.e. some
// interval containing i has a flagged fraction >= 1 - eta. `buf` holds n+1.
void SirLane(const std::uint8_t* in, Index ms, std::uint8_t* out, Index n,
             double eta, double* buf) {
  // Exact form W[k] = F_k + (eta - 1) k avoids accumulating rounding.
  Index f = 0;
  buf[0] = 0;
  for (Index k = 0; k < n; ++k) {
    f += in[k * ms] != 0;
    buf[k + 1] =
        static_cast<double>(f) + (eta - 1.0) * static_cast<double>(k + 1);
  }
  // Suffix maxima in place: buf[k] <- max(buf[k..n]) for k >= 1.
  for (Index k = n - 1; k >= 1; --k) {
    buf[k] = buf[k] > buf[k + 1] ? buf[k] : buf[k + 1];
  }
  constexpr double kTol = 1e-9;
  double pmin = 0;  // min over W[0..i]; W[0] = 0
  f = 0;
  for (Index i = 0; i < n; ++i) {
    if (i > 0) {
      const double wi =
          static_cast<double>(f) + (eta - 1.0) * static_cast<double>(i);
      pmin = wi < pmin ? wi : pmin;
    }
    f += in[i * ms] != 0;
    out[i * ms] = static_cast<std::uint8_t>(buf[i + 1] - pmin >= -kTol);
  }
}

}  // namespace

void Sir(View2D<const std::uint8_t> m, double eta, int axis, std::uint8_t* out,
         int nthreads) {
  if (!(eta >= 0 && eta <= 1)) {
    throw std::invalid_argument("eta must be in [0, 1]");
  }
  const Index nr = m.rows, nc = m.cols;
  if (nr == 0 || nc == 0) return;
  const int nt = ResolveThreads(nthreads);
  if (eta == 0) {
    for (Index i = 0; i < nr; ++i) {
      for (Index j = 0; j < nc; ++j) out[i * nc + j] = m(i, j) != 0;
    }
    return;
  }
  if (axis == 1) {
    QUAGGA_OMP(parallel num_threads(nt))
    {
      std::vector<double> buf(static_cast<std::size_t>(nc + 1));
      QUAGGA_OMP_FOR(schedule(static))
      for (Index i = 0; i < nr; ++i) {
        SirLane(m.row(i), 1, out + i * nc, nc, eta, buf.data());
      }
    }
  } else {
    // Gather a tile of columns into contiguous lanes, then run each lane.
    constexpr Index kTile = 64;
    const Index ntiles = (nc + kTile - 1) / kTile;
    QUAGGA_OMP(parallel num_threads(nt))
    {
      std::vector<double> buf(static_cast<std::size_t>(nr + 1));
      std::vector<std::uint8_t> lin(static_cast<std::size_t>(nr * kTile)),
          lout(static_cast<std::size_t>(nr * kTile));
      QUAGGA_OMP_FOR(schedule(static))
      for (Index t = 0; t < ntiles; ++t) {
        const Index c0 = t * kTile,
                    tw = (c0 + kTile < nc ? c0 + kTile : nc) - c0;
        for (Index i = 0; i < nr; ++i) {
          for (Index j = 0; j < tw; ++j) {
            lin[static_cast<std::size_t>(j * nr + i)] = m(i, c0 + j);
          }
        }
        for (Index j = 0; j < tw; ++j) {
          SirLane(lin.data() + j * nr, 1, lout.data() + j * nr, nr, eta,
                  buf.data());
        }
        for (Index i = 0; i < nr; ++i) {
          for (Index j = 0; j < tw; ++j) {
            out[i * nc + c0 + j] = lout[static_cast<std::size_t>(j * nr + i)];
          }
        }
      }
    }
  }
}

}  // namespace quagga
