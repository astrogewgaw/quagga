// Copyright 2026 The quagga Authors
//
// Running (sliding) median along either axis, NaN/mask aware.
//
// Baseline-only (STL). Window placement and edge modes as in filter1d.hpp:
// output i uses inputs i - h ... i - h + nw - 1 (h = nw / 2). Invalid samples
// (NaN or masked) are left out of the window; an empty window gives NaN.
// Even counts give the mean of the two middle values.
//
// Algorithms:
//  * uint8 / uint16: histogram over the values themselves (Huang 1979) with
//    an incrementally tracked median; uint16 adds 256-bin buckets so the
//    pointer skips empty ranges. O(1) amortised per step for any window.
//  * float (and integer data with a non-integer constant), windows >=
//    kRankMinWindow: rank transform. Each lane is radix-sorted once (O(n)),
//    the window becomes a set of distinct ranks held in a bitset, and the
//    median pointer moves by word-level bit scans (64 ranks per operation).
//  * float, small windows: sorted window with binary-search insert/erase.
// Down columns (axis 0) each task owns a tile of columns and reads the input
// row by row, so memory access is contiguous. Along rows (axis 1: time, for
// (nchans, nsamples) data) each lane is contiguous already.

#ifndef QUAGGA_STATISTICS_RUNNING_MEDIAN_HPP_
#define QUAGGA_STATISTICS_RUNNING_MEDIAN_HPP_

#ifdef QUAGGA_ARCH
#error "running_median.hpp is baseline-only, not for per-arch kernels"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "quagga/base/config.hpp"
#include "quagga/base/edges.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/base/view.hpp"

namespace quagga {
namespace internal {

// Windows at least this long use the rank transform for float data.
inline constexpr Index kRankMinWindow = 5;

// Histogram over bins [0, nbins) with an incrementally tracked lower median.
class BucketHist {
 public:
  void Reset(Index nbins) {
    nbins_ = nbins;
    const Index nbuckets = (nbins + 255) / 256 + 1;
    if (static_cast<Index>(fine_.size()) < nbins + 256) {
      fine_.resize(nbins + 256);
    }
    if (static_cast<Index>(coarse_.size()) < nbuckets) coarse_.resize(nbuckets);
    std::fill(fine_.begin(), fine_.begin() + nbins, 0);
    std::fill(coarse_.begin(), coarse_.begin() + nbuckets, 0);
    n_ = 0;
    m_ = 0;
    below_ = 0;
  }
  QUAGGA_ALWAYS_INLINE void Insert(Index b) {
    ++fine_[b];
    ++coarse_[b >> 8];
    ++n_;
    if (b < m_) ++below_;
  }
  QUAGGA_ALWAYS_INLINE void Erase(Index b) {
    --fine_[b];
    --coarse_[b >> 8];
    --n_;
    if (b < m_) --below_;
  }
  // Bins holding the two middle elements (equal for odd counts). Returns
  // false if empty.
  bool MedianBins(Index& lo, Index& hi) {
    if (n_ == 0) return false;
    const std::int64_t k = (n_ - 1) / 2;  // lower-median rank
    const std::int32_t* f = fine_.data();
    const std::int32_t* c = coarse_.data();
    while (below_ > k) {
      while ((m_ & 255) == 0 && m_ > 0 && c[(m_ >> 8) - 1] == 0) m_ -= 256;
      --m_;
      below_ -= f[m_];
    }
    while (below_ + f[m_] <= k) {
      below_ += f[m_];
      ++m_;
      while ((m_ & 255) == 0 && m_ < nbins_ && c[m_ >> 8] == 0) m_ += 256;
    }
    lo = hi = m_;
    if (!(n_ & 1) && below_ + f[m_] <= k + 1) hi = NextNonzero(m_ + 1);
    return true;
  }

 private:
  Index NextNonzero(Index u) const {
    for (;;) {
      if ((u & 255) == 0 && coarse_[u >> 8] == 0) {
        u += 256;
        continue;
      }
      if (fine_[u] != 0) return u;
      ++u;
    }
  }

  std::vector<std::int32_t> fine_, coarse_;
  Index nbins_ = 0;
  std::int64_t n_ = 0;
  Index m_ = 0;
  std::int64_t below_ = 0;  // count of elements in bins < m_
};

class SortedWindow {
 public:
  void Reserve(std::size_t n) { v_.reserve(n); }
  void Clear() { v_.clear(); }
  void Insert(float x) {
    v_.insert(std::upper_bound(v_.begin(), v_.end(), x), x);
  }
  void Erase(float x) {
    auto it = std::lower_bound(v_.begin(), v_.end(), x);
    if (it != v_.end() && *it == x) v_.erase(it);
  }
  float Median() const {
    const std::size_t n = v_.size();
    if (n == 0) return std::numeric_limits<float>::quiet_NaN();
    if (n & 1) return v_[n / 2];
    return static_cast<float>(0.5 *
                              (static_cast<double>(v_[n / 2 - 1]) + v_[n / 2]));
  }

 private:
  std::vector<float> v_;
};

// Histogram over the integer values themselves (uint8/uint16 data).
template <int bits>
class HistWindow {
 public:
  HistWindow() { h_.Reset(Index{1} << bits); }
  void Clear() { h_.Reset(Index{1} << bits); }
  QUAGGA_ALWAYS_INLINE void Insert(int x) { h_.Insert(x); }
  QUAGGA_ALWAYS_INLINE void Erase(int x) { h_.Erase(x); }
  float Median() {
    Index lo, hi;
    if (!h_.MedianBins(lo, hi)) return std::numeric_limits<float>::quiet_NaN();
    return 0.5f * static_cast<float>(lo + hi);
  }

 private:
  BucketHist h_;
};

// Multiset of ranks in [0, n): per-rank counts plus a bitset of non-empty
// ranks. (Ranks repeat when edge handling reuses a sample, or for the edge
// constant.) Tracks the lower median with a pointer moved by word-level
// bit scans, skipping 64 empty ranks per operation.
class RankSet {
 public:
  void Reset(Index n) {
    nwords_ = (n + 64) / 64;
    bits_.assign(static_cast<std::size_t>(nwords_), 0);
    cnt_.assign(static_cast<std::size_t>(n + 1), 0);
    count_ = 0;
    m_ = 0;
    below_ = 0;
  }
  QUAGGA_ALWAYS_INLINE void Insert(Index r) {
    if (cnt_[r]++ == 0) bits_[r >> 6] |= std::uint64_t{1} << (r & 63);
    ++count_;
    if (r < m_) ++below_;
  }
  QUAGGA_ALWAYS_INLINE void Erase(Index r) {
    if (--cnt_[r] == 0) bits_[r >> 6] &= ~(std::uint64_t{1} << (r & 63));
    --count_;
    if (r < m_) --below_;
  }
  std::int64_t count() const { return count_; }
  // Ranks of the two middle elements (equal for odd counts); count() > 0.
  void Median(Index& lo, Index& hi) {
    const std::int64_t k = (count_ - 1) / 2;
    while (below_ > k) {
      m_ = PrevSet(m_ - 1);
      below_ -= Weight(m_);
    }
    while (!IsSet(m_) || below_ + Weight(m_) <= k) {
      if (IsSet(m_)) below_ += Weight(m_);
      m_ = NextSet(m_ + 1);
    }
    lo = hi = m_;
    if (!(count_ & 1) && below_ + Weight(m_) <= k + 1) hi = NextSet(m_ + 1);
  }

 private:
  QUAGGA_ALWAYS_INLINE bool IsSet(Index r) const {
    return (bits_[r >> 6] >> (r & 63)) & 1u;
  }
  QUAGGA_ALWAYS_INLINE std::int64_t Weight(Index r) const { return cnt_[r]; }
  // Smallest set rank >= r (caller guarantees one exists).
  Index NextSet(Index r) const {
    Index w = r >> 6;
    std::uint64_t word = bits_[w] & (~std::uint64_t{0} << (r & 63));
    while (word == 0) word = bits_[++w];
    return (w << 6) + CountTrailingZeros(word);
  }
  // Largest set rank <= r (caller guarantees one exists).
  Index PrevSet(Index r) const {
    Index w = r >> 6;
    const int b = static_cast<int>(r & 63);
    std::uint64_t word =
        bits_[w] &
        (b == 63 ? ~std::uint64_t{0} : ((std::uint64_t{1} << (b + 1)) - 1));
    while (word == 0) word = bits_[--w];
    return (w << 6) + 63 - CountLeadingZeros(word);
  }
  static QUAGGA_ALWAYS_INLINE int CountTrailingZeros(std::uint64_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long i;  // NOLINT(runtime/int)
    _BitScanForward64(&i, v);
    return static_cast<int>(i);
#else
    return __builtin_ctzll(v);
#endif
  }
  static QUAGGA_ALWAYS_INLINE int CountLeadingZeros(std::uint64_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long i;  // NOLINT(runtime/int)
    _BitScanReverse64(&i, v);
    return 63 - static_cast<int>(i);
#else
    return __builtin_clzll(v);
#endif
  }

  std::vector<std::uint64_t> bits_;
  std::vector<std::int32_t> cnt_;
  Index nwords_ = 0;
  std::int64_t count_ = 0;
  Index m_ = 0;
  std::int64_t below_ = 0;  // number of elements with rank < m_
};

// Slide a float window along a gathered lane: vals[i] (NaN = invalid).
void SlideSorted(SortedWindow& win, const float* vals, Index n, Index nw,
                 Edge edge, float cval, float* out);

// Rank-transform sliding median over a gathered lane (NaN = invalid).
struct RankScratch {
  std::vector<std::uint32_t> key, idx, tkey, tidx;  // radix sort buffers
  std::vector<float> sorted;                        // value at each rank
  std::vector<std::int32_t> rank;  // rank of lane index (n = cval), -1 invalid
  RankSet set;
};

// Map a (non-NaN) float to a uint32 with the same ordering.
QUAGGA_ALWAYS_INLINE std::uint32_t OrderableBits(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, sizeof u);
  if (f == 0.0f) u = 0;  // -0 == +0
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

void SlideRanks(RankScratch& s, const float* vals, Index n, Index nw, Edge edge,
                float cval, float* out);

// Float lanes: sorted window (small windows) or rank transform.
struct FloatLaneWorker {
  bool ranks;
  Index nw;
  Edge edge;
  float cval;
  SortedWindow sw;
  RankScratch rs;

  FloatLaneWorker(Index w, Edge e, float c)
      : ranks(w >= kRankMinWindow), nw(w), edge(e), cval(c) {
    if (!ranks) sw.Reserve(static_cast<std::size_t>(w + 1));
  }
  void run(const float* vals, Index n, float* out) {
    if (ranks) {
      SlideRanks(rs, vals, n, nw, edge, cval, out);
    } else {
      SlideSorted(sw, vals, n, nw, edge, cval, out);
    }
  }
};

template <typename T>
QUAGGA_ALWAYS_INLINE float LaneValue(const T* row, const std::uint8_t* m,
                                     Index j) {
  if (m && m[j]) return std::numeric_limits<float>::quiet_NaN();
  return static_cast<float>(row[j]);  // NaN stays NaN
}

// Integer histogram path, axis 1: one window sliding along each row.
template <typename Window, typename T>
void HistRows(View2D<const T> x, const std::uint8_t* mask, Index nw, Edge edge,
              int cval, float* out, Index out_stride, int nt) {
  const Index n = x.cols, h = nw / 2;
  QUAGGA_OMP(parallel num_threads(nt))
  {
    Window win;
    QUAGGA_OMP_FOR(schedule(static))
    for (Index i = 0; i < x.rows; ++i) {
      const T* row = x.row(i);
      const std::uint8_t* m = mask ? mask + i * x.stride : nullptr;
      auto get = [&](Index vi, int& v) {
        const Index src = EdgeIndex(vi, n, edge);
        if (src < 0) {
          v = cval;
          return true;
        }
        v = row[src];
        return !(m && m[src]);
      };
      win.Clear();
      int v;
      for (Index k = 0; k < nw; ++k) {
        if (get(-h + k, v)) win.Insert(v);
      }
      float* o = out + i * out_stride;
      for (Index j = 0; j < n; ++j) {
        o[j] = win.Median();
        if (get(j - h, v)) win.Erase(v);
        if (get(j - h + nw, v)) win.Insert(v);
      }
    }
  }
}

// Integer histogram path, axis 0: a tile of columns, one window each,
// fed row by row.
template <typename Window, typename T>
void HistCols(View2D<const T> x, const std::uint8_t* mask, Index nw, Edge edge,
              int cval, float* out, Index out_stride, int nt, Index tile) {
  const Index nr = x.rows, nc = x.cols, h = nw / 2;
  const Index ntiles = (nc + tile - 1) / tile;
  QUAGGA_OMP(parallel num_threads(nt))
  {
    std::vector<Window> wins(static_cast<std::size_t>(tile));
    QUAGGA_OMP_FOR(schedule(static))
    for (Index t = 0; t < ntiles; ++t) {
      const Index c0 = t * tile, w = std::min(tile, nc - c0);
      auto visit = [&](Index vi, bool add) {
        const Index src = EdgeIndex(vi, nr, edge);
        if (src < 0) {
          for (Index jj = 0; jj < w; ++jj) {
            add ? wins[jj].Insert(cval) : wins[jj].Erase(cval);
          }
          return;
        }
        const T* row = x.row(src) + c0;
        const std::uint8_t* m = mask ? mask + src * x.stride + c0 : nullptr;
        for (Index jj = 0; jj < w; ++jj) {
          if (m && m[jj]) continue;
          add ? wins[jj].Insert(row[jj]) : wins[jj].Erase(row[jj]);
        }
      };
      for (Index jj = 0; jj < w; ++jj) wins[jj].Clear();
      for (Index k = 0; k < nw; ++k) visit(-h + k, true);
      for (Index i = 0; i < nr; ++i) {
        float* o = out + i * out_stride + c0;
        for (Index jj = 0; jj < w; ++jj) o[jj] = wins[jj].Median();
        visit(i - h, false);
        visit(i - h + nw, true);
      }
    }
  }
}

}  // namespace internal

// Running median along `axis` with window nw (>= 1). out: float32 with row
// stride out_stride.
template <typename T>
void RunningMedian(View2D<const T> x, const std::uint8_t* mask, int axis,
                   Index nw, Edge edge, float cval, float* out,
                   Index out_stride, int nthreads = 0) {
  if (nw < 1) throw std::invalid_argument("window must be >= 1");
  if (axis != 0 && axis != 1) {
    throw std::invalid_argument("axis must be 0 or 1");
  }
  if (x.rows == 0 || x.cols == 0) return;
  const int nt = ResolveThreads(nthreads);

  // Histogram paths need the constant (if used) to be a representable integer.
  auto int_cval_ok = [&](float hi) {
    return edge != Edge::kConstant ||
           (cval >= 0.0f && cval <= hi && std::floor(cval) == cval);
  };
  const int icval = edge == Edge::kConstant && std::isfinite(cval)
                        ? static_cast<int>(cval)
                        : 0;
  if constexpr (std::is_same_v<T, std::uint8_t>) {
    if (int_cval_ok(255.0f)) {
      if (axis == 1) {
        internal::HistRows<internal::HistWindow<8>>(x, mask, nw, edge, icval,
                                                    out, out_stride, nt);
      } else {
        internal::HistCols<internal::HistWindow<8>>(x, mask, nw, edge, icval,
                                                    out, out_stride, nt, 64);
      }
      return;
    }
  } else if constexpr (std::is_same_v<T, std::uint16_t>) {
    if (int_cval_ok(65535.0f)) {
      // 256 KiB per window: small tiles keep a thread's windows in L2.
      if (axis == 1) {
        internal::HistRows<internal::HistWindow<16>>(x, mask, nw, edge, icval,
                                                     out, out_stride, nt);
      } else {
        internal::HistCols<internal::HistWindow<16>>(x, mask, nw, edge, icval,
                                                     out, out_stride, nt, 4);
      }
      return;
    }
  }

  // Float path (also integer data with a non-integer constant).
  if (axis == 1) {
    QUAGGA_OMP(parallel num_threads(nt))
    {
      internal::FloatLaneWorker wk(nw, edge, cval);
      std::vector<float> lane(static_cast<std::size_t>(x.cols));
      QUAGGA_OMP_FOR(schedule(static))
      for (Index i = 0; i < x.rows; ++i) {
        const T* row = x.row(i);
        const std::uint8_t* m = mask ? mask + i * x.stride : nullptr;
        for (Index j = 0; j < x.cols; ++j) {
          lane[j] = internal::LaneValue(row, m, j);
        }
        wk.run(lane.data(), x.cols, out + i * out_stride);
      }
    }
    return;
  }

  // axis 0: gather a tile of columns row by row (contiguous reads), run
  // each lane, scatter the results back row by row.
  const Index nr = x.rows, nc = x.cols;
  constexpr Index kTile = 16;
  const Index ntiles = (nc + kTile - 1) / kTile;
  QUAGGA_OMP(parallel num_threads(nt))
  {
    internal::FloatLaneWorker wk(nw, edge, cval);
    std::vector<float> in(static_cast<std::size_t>(kTile * nr));
    std::vector<float> res(static_cast<std::size_t>(kTile * nr));
    QUAGGA_OMP_FOR(schedule(static))
    for (Index t = 0; t < ntiles; ++t) {
      const Index c0 = t * kTile, w = std::min(kTile, nc - c0);
      for (Index i = 0; i < nr; ++i) {
        const T* row = x.row(i) + c0;
        const std::uint8_t* m = mask ? mask + i * x.stride + c0 : nullptr;
        for (Index jj = 0; jj < w; ++jj) {
          in[jj * nr + i] = internal::LaneValue(row, m, jj);
        }
      }
      for (Index jj = 0; jj < w; ++jj) {
        wk.run(in.data() + jj * nr, nr, res.data() + jj * nr);
      }
      for (Index i = 0; i < nr; ++i) {
        float* o = out + i * out_stride + c0;
        for (Index jj = 0; jj < w; ++jj) o[jj] = res[jj * nr + i];
      }
    }
  }
}

}  // namespace quagga

#endif  // QUAGGA_STATISTICS_RUNNING_MEDIAN_HPP_
