// SumThreshold (Offringa et al. 2010, MNRAS 405, 155) and the scale-invariant
// rank (SIR) operator (Offringa, van de Gronde & Roerdink 2012, A&A 539, A95).
//
// One SumThreshold pass slides a window of `window` samples along an axis.
// The window sums the samples that are not flagged in the input mask (NaNs
// count as flagged); if the sum exceeds `chi` times the number of samples
// summed, every sample in the window is flagged in the output. Flags found
// during a pass do not feed back into the same pass. This is the form used by
// SEEK / jess (`_sumthreshold`), which compares `sum > chi * count`; with
// `absolute` the comparison is `|sum| > chi * count` (AOFlagger style).
//
// SEEK and jess never test the last window of a lane (its check happens just
// before the loop ends); `skip_last` reproduces that.
//
// Window sums are accumulated in double, adding the incoming sample before
// removing the outgoing one, as jess. Along frequency each row is one running
// sum (bit-identical to jess for double input). Along time the rows are split
// into fixed blocks (max(512, 8 * window) rows) that each start a fresh sum,
// so the pass parallelises and stays independent of the thread count; it
// matches jess exactly when nsamples fits in one block and otherwise differs
// only by rounding of the running sums.
#pragma once

#ifdef QUAGGA_ARCH
#  error "sumthreshold.hpp is baseline-only; do not include it in per-arch kernels"
#endif

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "quagga/core/aligned.hpp"
#include "quagga/core/config.hpp"
#include "quagga/core/parallel.hpp"
#include "quagga/core/runtime.hpp"
#include "quagga/core/view.hpp"

namespace quagga {

  struct SumThresholdOptions {
    index_t window = 1;
    double chi = 0;
    bool absolute = false;
    bool skip_last = false;
  };

  namespace detail {

    // A window without valid samples never fires: its running sum may hold
    // a rounding residue instead of 0.
    inline bool st_exceeds(double sum, double cnt, double chi, bool absolute) {
      return cnt > 0 && (absolute ? std::fabs(sum) : sum) > chi * cnt;
    }

    // Number of windows tested along a lane of length n.
    inline index_t st_nwin(index_t n, const SumThresholdOptions& o) {
      index_t nw = n - o.window + 1;
      if (o.skip_last) --nw;
      return nw > 0 ? nw : 0;
    }

    // One lane: x[k * xs], in[k * ms], out[k * ms] for k < n.
    template <class T> void st_lane(const T* x, index_t xs, const std::uint8_t* in,
                                    std::uint8_t* out, index_t ms, index_t n,
                                    const SumThresholdOptions& o) {
      const index_t w = o.window, nw = st_nwin(n, o);
      double sum = 0, cnt = 0;
      auto valid = [&](index_t k) {
        return in[k * ms] == 0 && !std::isnan(static_cast<double>(x[k * xs]));
      };
      for (index_t k = 0; k < w && k < n; ++k) {
        if (valid(k)) {
          sum += static_cast<double>(x[k * xs]);
          cnt += 1;
        }
      }
      index_t run = 0;
      for (index_t p = 0; p < n; ++p) {
        if (p < nw && st_exceeds(sum, cnt, o.chi, o.absolute)) run = w;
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

    // Along time for output rows [b0, b1) and channels [c0, c0 + tw). The
    // window sums start fresh at row s0 = max(0, b0 - w + 1), so the rows of
    // a block depend only on the block, not on how blocks are scheduled.
    // Branch-free so the channel loop vectorises; `r` counts the rows still
    // to flag after a hit.
    template <bool Absolute, class T>
    void st_time_block(View2D<const T> x, const std::uint8_t* in, std::uint8_t* out, index_t b0,
                       index_t b1, index_t c0, index_t tw, index_t w, index_t nw, double chi,
                       double* QUAGGA_RESTRICT s, double* QUAGGA_RESTRICT c,
                       double* QUAGGA_RESTRICT r) {
      const index_t nr = x.rows, nc = x.cols;
      const index_t s0 = b0 - w + 1 > 0 ? b0 - w + 1 : 0;
      const auto wd = static_cast<double>(w);
      for (index_t j = 0; j < tw; ++j) s[j] = c[j] = r[j] = 0;
      for (index_t k = s0; k < s0 + w && k < nr; ++k) {
        const T* QUAGGA_RESTRICT xr = x.row(k) + c0;
        const std::uint8_t* QUAGGA_RESTRICT mr = in + k * nc + c0;
        for (index_t j = 0; j < tw; ++j) {
          const double v = static_cast<double>(xr[j]);
          const bool ok = (mr[j] == 0) & (v == v);
          s[j] += ok ? v : 0.0;
          c[j] += ok ? 1.0 : 0.0;
        }
      }
      // Row p: test the window [p, p + w), emit row p, then slide (add row
      // p + w before removing row p). Adding 0.0 for an invalid sample
      // leaves the sum unchanged (up to the sign of zero).
      for (index_t p = s0; p < b1; ++p) {
        const std::uint8_t* QUAGGA_RESTRICT mr = in + p * nc + c0;
        std::uint8_t* QUAGGA_RESTRICT orow = p >= b0 ? out + p * nc + c0 : nullptr;
        const double lim = p < nw ? chi : std::numeric_limits<double>::infinity();
        if (orow) {
          for (index_t j = 0; j < tw; ++j) {
            const double sj = Absolute ? std::fabs(s[j]) : s[j];
            const bool hit = (c[j] > 0) & (sj > lim * c[j]);
            const double rj = hit ? wd : r[j];
            orow[j] = static_cast<std::uint8_t>((mr[j] != 0) | (rj > 0));
            r[j] = rj > 0 ? rj - 1 : 0.0;
          }
        } else {
          for (index_t j = 0; j < tw; ++j) {
            const double sj = Absolute ? std::fabs(s[j]) : s[j];
            const bool hit = (c[j] > 0) & (sj > lim * c[j]);
            const double rj = hit ? wd : r[j];
            r[j] = rj > 0 ? rj - 1 : 0.0;
          }
        }
        if (p < nw && p + w < nr && p + 1 < b1) {
          const T* QUAGGA_RESTRICT xo = x.row(p) + c0;
          const T* QUAGGA_RESTRICT xn = x.row(p + w) + c0;
          const std::uint8_t* QUAGGA_RESTRICT mn = in + (p + w) * nc + c0;
          for (index_t j = 0; j < tw; ++j) {
            const double vn = static_cast<double>(xn[j]), vo = static_cast<double>(xo[j]);
            const bool okn = (mn[j] == 0) & (vn == vn), oko = (mr[j] == 0) & (vo == vo);
            s[j] = (s[j] + (okn ? vn : 0.0)) - (oko ? vo : 0.0);
            c[j] += (okn ? 1.0 : 0.0) - (oko ? 1.0 : 0.0);
          }
        }
      }
    }

  }  // namespace detail

  // One SumThreshold pass along `axis` (0 = time, 1 = frequency). `out` gets
  // in | (flags found by this pass); it must not alias `in`. Returns the
  // number of newly flagged samples.
  template <class T>
  std::int64_t sumthreshold_pass(View2D<const T> x, const std::uint8_t* in, std::uint8_t* out,
                                 int axis, const SumThresholdOptions& o, int nthreads = 0) {
    if (o.window < 1 || o.window > std::numeric_limits<std::int32_t>::max())
      throw std::invalid_argument("window must be in [1, 2^31)");
    const index_t nr = x.rows, nc = x.cols;
    const int nt = resolve_threads(nthreads);
    if (nr == 0 || nc == 0) return 0;

    if (axis == 1) {
      QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
      for (index_t i = 0; i < nr; ++i)
        detail::st_lane(x.row(i), 1, in + i * nc, out + i * nc, 1, nc, o);
    } else {
      // Along time: fixed blocks of output rows x tiles of channels. Each
      // block re-sums its first window, so results do not depend on the
      // thread count (but differ from one running sum over the whole lane
      // by rounding).
      constexpr index_t kTile = 2048;
      const index_t w = o.window, nw = detail::st_nwin(nr, o);
      const index_t rows = w * 8 > 512 ? w * 8 : 512;
      const index_t nrb = (nr + rows - 1) / rows, ntiles = (nc + kTile - 1) / kTile;
      const index_t ntask = nrb * ntiles;
      QUAGGA_OMP(parallel num_threads(nt))
      {
        AlignedBuffer<double> sum(kTile), cnt(kTile), run(kTile);
        QUAGGA_OMP_FOR(schedule(static))
        for (index_t task = 0; task < ntask; ++task) {
          const index_t rb = task / ntiles, t = task % ntiles;
          const index_t b0 = rb * rows, b1 = b0 + rows < nr ? b0 + rows : nr;
          const index_t c0 = t * kTile, tw = (c0 + kTile < nc ? c0 + kTile : nc) - c0;
          if (o.absolute)
            detail::st_time_block<true>(x, in, out, b0, b1, c0, tw, w, nw, o.chi, sum.data(),
                                        cnt.data(), run.data());
          else
            detail::st_time_block<false>(x, in, out, b0, b1, c0, tw, w, nw, o.chi, sum.data(),
                                         cnt.data(), run.data());
        }
      }
    }

    std::int64_t added = 0;
    const index_t n = nr * nc;
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static) reduction(+ : added))
    for (index_t k = 0; k < n; ++k) added += (out[k] != 0) && (in[k] == 0);
    return added;
  }

  namespace detail {

    // SIR along one lane of n flags (stride ms). W[k] = sum_{t<k} (f_t + eta - 1);
    // sample i is flagged when max_{k>i} W[k] - min_{j<=i} W[j] >= 0, i.e. some
    // interval containing i has a flagged fraction >= 1 - eta. `buf` holds n+1.
    inline void sir_lane(const std::uint8_t* in, index_t ms, std::uint8_t* out, index_t n,
                         double eta, double* buf) {
      // Exact form W[k] = F_k + (eta - 1) k avoids accumulating rounding.
      index_t f = 0;
      buf[0] = 0;
      for (index_t k = 0; k < n; ++k) {
        f += in[k * ms] != 0;
        buf[k + 1] = static_cast<double>(f) + (eta - 1.0) * static_cast<double>(k + 1);
      }
      // Suffix maxima in place: buf[k] <- max(buf[k..n]) for k >= 1.
      for (index_t k = n - 1; k >= 1; --k) buf[k] = buf[k] > buf[k + 1] ? buf[k] : buf[k + 1];
      constexpr double kTol = 1e-9;
      double pmin = 0;  // min over W[0..i]; W[0] = 0
      f = 0;
      for (index_t i = 0; i < n; ++i) {
        if (i > 0) {
          const double wi = static_cast<double>(f) + (eta - 1.0) * static_cast<double>(i);
          pmin = wi < pmin ? wi : pmin;
        }
        f += in[i * ms] != 0;
        out[i * ms] = static_cast<std::uint8_t>(buf[i + 1] - pmin >= -kTol);
      }
    }

  }  // namespace detail

  // Scale-invariant rank operator along `axis` (0 = time, 1 = frequency). The
  // output flags every sample covered by an interval whose flagged fraction is
  // at least 1 - eta (eta = 0 leaves the mask unchanged, eta = 1 flags
  // everything once any sample is flagged). O(n) per lane.
  inline void sir(View2D<const std::uint8_t> m, double eta, int axis, std::uint8_t* out,
                  int nthreads = 0) {
    if (!(eta >= 0 && eta <= 1)) throw std::invalid_argument("eta must be in [0, 1]");
    const index_t nr = m.rows, nc = m.cols;
    if (nr == 0 || nc == 0) return;
    const int nt = resolve_threads(nthreads);
    if (eta == 0) {
      for (index_t i = 0; i < nr; ++i)
        for (index_t j = 0; j < nc; ++j) out[i * nc + j] = m(i, j) != 0;
      return;
    }
    if (axis == 1) {
      QUAGGA_OMP(parallel num_threads(nt))
      {
        std::vector<double> buf(static_cast<std::size_t>(nc + 1));
        QUAGGA_OMP_FOR(schedule(static))
        for (index_t i = 0; i < nr; ++i)
          detail::sir_lane(m.row(i), 1, out + i * nc, nc, eta, buf.data());
      }
    } else {
      // Gather a tile of channels into contiguous lanes, then run each lane.
      constexpr index_t kTile = 64;
      const index_t ntiles = (nc + kTile - 1) / kTile;
      QUAGGA_OMP(parallel num_threads(nt))
      {
        std::vector<double> buf(static_cast<std::size_t>(nr + 1));
        std::vector<std::uint8_t> lin(static_cast<std::size_t>(nr * kTile)),
            lout(static_cast<std::size_t>(nr * kTile));
        QUAGGA_OMP_FOR(schedule(static))
        for (index_t t = 0; t < ntiles; ++t) {
          const index_t c0 = t * kTile, tw = (c0 + kTile < nc ? c0 + kTile : nc) - c0;
          for (index_t i = 0; i < nr; ++i)
            for (index_t j = 0; j < tw; ++j)
              lin[static_cast<std::size_t>(j * nr + i)] = m(i, c0 + j);
          for (index_t j = 0; j < tw; ++j)
            detail::sir_lane(lin.data() + j * nr, 1, lout.data() + j * nr, nr, eta, buf.data());
          for (index_t i = 0; i < nr; ++i)
            for (index_t j = 0; j < tw; ++j)
              out[i * nc + c0 + j] = lout[static_cast<std::size_t>(j * nr + i)];
        }
      }
    }
  }

}  // namespace quagga
