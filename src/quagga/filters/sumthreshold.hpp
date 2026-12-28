// Copyright 2026 The quagga Authors
//
// SumThreshold (Offringa et al. 2010, MNRAS 405, 155).
//
// One SumThreshold pass slides a window of `window` samples along an axis.
// The window sums the samples that are not flagged in the input mask (NaNs
// count as flagged); if the sum exceeds `chi` times the number of samples
// summed, every sample in the window is flagged in the output. Flags found
// during a pass do not feed back into the same pass. This is the form used by
// SEEK / jess (`_sumthreshold`), which compares `sum > chi * count`; with
// `absolute` the comparison is `|sum| > chi * count` (AOFlagger style).
//
// Window sums are accumulated in double, adding the incoming sample before
// removing the outgoing one. Along a row (axis 1: time, for (nchans,
// nsamples) data) each row is one running sum. Along columns (axis 0:
// frequency) the rows are split into fixed blocks (max(512, 8 * window) rows)
// that each start a fresh sum, so the pass parallelises over row blocks and
// column tiles and stays independent of the thread count.

#ifndef QUAGGA_FILTERS_SUMTHRESHOLD_HPP_
#define QUAGGA_FILTERS_SUMTHRESHOLD_HPP_

#ifdef QUAGGA_ARCH
#error "sumthreshold.hpp is baseline-only, not for per-arch kernels"
#endif

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "quagga/base/aligned.hpp"
#include "quagga/base/config.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/base/view.hpp"

namespace quagga {

struct SumThresholdOptions {
  Index window = 1;
  double chi = 0;
  bool absolute = false;
};

namespace internal {

// A window without valid samples never fires: its running sum may hold
// a rounding residue instead of 0.
inline bool StExceeds(double sum, double cnt, double chi, bool absolute) {
  return cnt > 0 && (absolute ? std::fabs(sum) : sum) > chi * cnt;
}

// Number of windows tested along a lane of length n.
inline Index StNwin(Index n, const SumThresholdOptions& o) {
  const Index nw = n - o.window + 1;
  return nw > 0 ? nw : 0;
}

// One lane: x[k * xs], in[k * ms], out[k * ms] for k < n.
template <typename T>
void StLane(const T* x, Index xs, const std::uint8_t* in, std::uint8_t* out,
            Index ms, Index n, const SumThresholdOptions& o) {
  const Index w = o.window, nw = StNwin(n, o);
  double sum = 0, cnt = 0;
  auto valid = [&](Index k) {
    return in[k * ms] == 0 && !std::isnan(static_cast<double>(x[k * xs]));
  };
  for (Index k = 0; k < w && k < n; ++k) {
    if (valid(k)) {
      sum += static_cast<double>(x[k * xs]);
      cnt += 1;
    }
  }
  Index run = 0;
  for (Index p = 0; p < n; ++p) {
    if (p < nw && StExceeds(sum, cnt, o.chi, o.absolute)) run = w;
    out[p * ms] = static_cast<std::uint8_t>(in[p * ms] != 0 || run > 0);
    if (run > 0) --run;
    if (p + w < n && p < nw) {
      if (valid(p + w)) {
        sum += static_cast<double>(x[(p + w) * xs]);
        cnt += 1;
      }
      if (valid(p)) {
        sum -= static_cast<double>(x[p * xs]);
        cnt -= 1;
      }
    }
  }
}

// Along columns for output rows [b0, b1) and columns [c0, c0 + tw). The
// window sums start fresh at row s0 = max(0, b0 - w + 1), so the rows of
// a block depend only on the block, not on how blocks are scheduled.
// Branch-free so the column loop vectorises; `r` counts the rows still
// to flag after a hit.
template <bool absolute, typename T>
void StTimeBlock(View2D<const T> x, const std::uint8_t* in, std::uint8_t* out,
                 Index b0, Index b1, Index c0, Index tw, Index w, Index nw,
                 double chi, double* QUAGGA_RESTRICT s,
                 double* QUAGGA_RESTRICT c, double* QUAGGA_RESTRICT r) {
  const Index nr = x.rows, nc = x.cols;
  const Index s0 = b0 - w + 1 > 0 ? b0 - w + 1 : 0;
  const auto wd = static_cast<double>(w);
  for (Index j = 0; j < tw; ++j) s[j] = c[j] = r[j] = 0;
  for (Index k = s0; k < s0 + w && k < nr; ++k) {
    const T* QUAGGA_RESTRICT xr = x.row(k) + c0;
    const std::uint8_t* QUAGGA_RESTRICT mr = in + k * nc + c0;
    for (Index j = 0; j < tw; ++j) {
      const auto v = static_cast<double>(xr[j]);
      const bool ok = (mr[j] == 0) & (v == v);
      s[j] += ok ? v : 0.0;
      c[j] += ok ? 1.0 : 0.0;
    }
  }
  // Row p: test the window [p, p + w), emit row p, then slide (add row
  // p + w before removing row p). Adding 0.0 for an invalid sample
  // leaves the sum unchanged (up to the sign of zero).
  for (Index p = s0; p < b1; ++p) {
    const std::uint8_t* QUAGGA_RESTRICT mr = in + p * nc + c0;
    std::uint8_t* QUAGGA_RESTRICT orow = p >= b0 ? out + p * nc + c0 : nullptr;
    const double lim = p < nw ? chi : std::numeric_limits<double>::infinity();
    if (orow) {
      for (Index j = 0; j < tw; ++j) {
        const double sj = absolute ? std::fabs(s[j]) : s[j];
        const bool hit = (c[j] > 0) & (sj > lim * c[j]);
        const double rj = hit ? wd : r[j];
        orow[j] = static_cast<std::uint8_t>((mr[j] != 0) | (rj > 0));
        r[j] = rj > 0 ? rj - 1 : 0.0;
      }
    } else {
      for (Index j = 0; j < tw; ++j) {
        const double sj = absolute ? std::fabs(s[j]) : s[j];
        const bool hit = (c[j] > 0) & (sj > lim * c[j]);
        const double rj = hit ? wd : r[j];
        r[j] = rj > 0 ? rj - 1 : 0.0;
      }
    }
    if (p < nw && p + w < nr && p + 1 < b1) {
      const T* QUAGGA_RESTRICT xo = x.row(p) + c0;
      const T* QUAGGA_RESTRICT xn = x.row(p + w) + c0;
      const std::uint8_t* QUAGGA_RESTRICT mn = in + (p + w) * nc + c0;
      for (Index j = 0; j < tw; ++j) {
        const auto vn = static_cast<double>(xn[j]),
                   vo = static_cast<double>(xo[j]);
        const bool okn = (mn[j] == 0) & (vn == vn),
                   oko = (mr[j] == 0) & (vo == vo);
        s[j] = (s[j] + (okn ? vn : 0.0)) - (oko ? vo : 0.0);
        c[j] += (okn ? 1.0 : 0.0) - (oko ? 1.0 : 0.0);
      }
    }
  }
}

}  // namespace internal

// One SumThreshold pass along `axis` (0 = down columns, 1 = along rows). `out`
// gets in | (flags found by this pass); it must not alias `in`. Returns the
// number of newly flagged samples.
template <typename T>
std::int64_t SumthresholdPass(View2D<const T> x, const std::uint8_t* in,
                              std::uint8_t* out, int axis,
                              const SumThresholdOptions& o, int nthreads = 0) {
  if (o.window < 1 || o.window > std::numeric_limits<std::int32_t>::max()) {
    throw std::invalid_argument("window must be in [1, 2^31)");
  }
  const Index nr = x.rows, nc = x.cols;
  const int nt = ResolveThreads(nthreads);
  if (nr == 0 || nc == 0) return 0;

  if (axis == 1) {
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (Index i = 0; i < nr; ++i) {
      internal::StLane(x.row(i), 1, in + i * nc, out + i * nc, 1, nc, o);
    }
  } else {
    // Down columns: fixed blocks of output rows x tiles of columns. Each
    // block re-sums its first window, so results do not depend on the
    // thread count (but differ from one running sum over the whole lane
    // by rounding).
    constexpr Index kTile = 2048;
    const Index w = o.window, nw = internal::StNwin(nr, o);
    const Index rows = w * 8 > 512 ? w * 8 : 512;
    const Index nrb = (nr + rows - 1) / rows, ntiles = (nc + kTile - 1) / kTile;
    const Index ntask = nrb * ntiles;
    QUAGGA_OMP(parallel num_threads(nt))
    {
      AlignedBuffer<double> sum(kTile), cnt(kTile), run(kTile);
      QUAGGA_OMP_FOR(schedule(static))
      for (Index task = 0; task < ntask; ++task) {
        const Index rb = task / ntiles, t = task % ntiles;
        const Index b0 = rb * rows, b1 = b0 + rows < nr ? b0 + rows : nr;
        const Index c0 = t * kTile,
                    tw = (c0 + kTile < nc ? c0 + kTile : nc) - c0;
        if (o.absolute) {
          internal::StTimeBlock<true>(x, in, out, b0, b1, c0, tw, w, nw, o.chi,
                                      sum.data(), cnt.data(), run.data());
        } else {
          internal::StTimeBlock<false>(x, in, out, b0, b1, c0, tw, w, nw, o.chi,
                                       sum.data(), cnt.data(), run.data());
        }
      }
    }
  }

  std::int64_t added = 0;
  const Index n = nr * nc;
  QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static) reduction(+ : added))
  for (Index k = 0; k < n; ++k) added += (out[k] != 0) && (in[k] == 0);
  return added;
}

}  // namespace quagga

#endif  // QUAGGA_FILTERS_SUMTHRESHOLD_HPP_
