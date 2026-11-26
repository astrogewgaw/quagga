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
#pragma once

#ifdef QUAGGA_ARCH
#  error "running_median.hpp is baseline-only (STL); do not include it in per-arch kernels"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(_MSC_VER) && !defined(__clang__)
#  include <intrin.h>
#endif
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "quagga/core/config.hpp"
#include "quagga/core/edges.hpp"
#include "quagga/core/parallel.hpp"
#include "quagga/core/runtime.hpp"
#include "quagga/core/view.hpp"

namespace quagga {
  namespace detail {

    // Windows at least this long use the rank transform for float data.
    inline constexpr index_t kRankMinWindow = 5;

    // Histogram over bins [0, nbins) with an incrementally tracked lower median.
    class BucketHist {
    public:
      void reset(index_t nbins) {
        nbins_ = nbins;
        const index_t nbuckets = (nbins + 255) / 256 + 1;
        if (static_cast<index_t>(fine_.size()) < nbins + 256) fine_.resize(nbins + 256);
        if (static_cast<index_t>(coarse_.size()) < nbuckets) coarse_.resize(nbuckets);
        std::fill(fine_.begin(), fine_.begin() + nbins, 0);
        std::fill(coarse_.begin(), coarse_.begin() + nbuckets, 0);
        n_ = 0;
        m_ = 0;
        below_ = 0;
      }
      QUAGGA_ALWAYS_INLINE void insert(index_t b) {
        ++fine_[b];
        ++coarse_[b >> 8];
        ++n_;
        if (b < m_) ++below_;
      }
      QUAGGA_ALWAYS_INLINE void erase(index_t b) {
        --fine_[b];
        --coarse_[b >> 8];
        --n_;
        if (b < m_) --below_;
      }
      // Bins holding the two middle elements (equal for odd counts). Returns
      // false if empty.
      bool median_bins(index_t& lo, index_t& hi) {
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
        if (!(n_ & 1) && below_ + f[m_] <= k + 1) hi = next_nonzero(m_ + 1);
        return true;
      }

    private:
      index_t next_nonzero(index_t u) const {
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
      index_t nbins_ = 0;
      std::int64_t n_ = 0;
      index_t m_ = 0;
      std::int64_t below_ = 0;  // count of elements in bins < m_
    };

    class SortedWindow {
    public:
      void reserve(std::size_t n) { v_.reserve(n); }
      void clear() { v_.clear(); }
      void insert(float x) { v_.insert(std::upper_bound(v_.begin(), v_.end(), x), x); }
      void erase(float x) {
        auto it = std::lower_bound(v_.begin(), v_.end(), x);
        if (it != v_.end() && *it == x) v_.erase(it);
      }
      float median() const {
        const std::size_t n = v_.size();
        if (n == 0) return std::numeric_limits<float>::quiet_NaN();
        if (n & 1) return v_[n / 2];
        return static_cast<float>(0.5 * (static_cast<double>(v_[n / 2 - 1]) + v_[n / 2]));
      }

    private:
      std::vector<float> v_;
    };

    // Histogram over the integer values themselves (uint8/uint16 data).
    template <int Bits> class HistWindow {
    public:
      HistWindow() { h_.reset(index_t{1} << Bits); }
      void clear() { h_.reset(index_t{1} << Bits); }
      QUAGGA_ALWAYS_INLINE void insert(int x) { h_.insert(x); }
      QUAGGA_ALWAYS_INLINE void erase(int x) { h_.erase(x); }
      float median() {
        index_t lo, hi;
        if (!h_.median_bins(lo, hi)) return std::numeric_limits<float>::quiet_NaN();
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
      void reset(index_t n) {
        nwords_ = (n + 64) / 64;
        bits_.assign(static_cast<std::size_t>(nwords_), 0);
        cnt_.assign(static_cast<std::size_t>(n + 1), 0);
        count_ = 0;
        m_ = 0;
        below_ = 0;
      }
      QUAGGA_ALWAYS_INLINE void insert(index_t r) {
        if (cnt_[r]++ == 0) bits_[r >> 6] |= std::uint64_t{1} << (r & 63);
        ++count_;
        if (r < m_) ++below_;
      }
      QUAGGA_ALWAYS_INLINE void erase(index_t r) {
        if (--cnt_[r] == 0) bits_[r >> 6] &= ~(std::uint64_t{1} << (r & 63));
        --count_;
        if (r < m_) --below_;
      }
      std::int64_t count() const { return count_; }
      // Ranks of the two middle elements (equal for odd counts); count() > 0.
      void median(index_t& lo, index_t& hi) {
        const std::int64_t k = (count_ - 1) / 2;
        while (below_ > k) {
          m_ = prev_set(m_ - 1);
          below_ -= weight(m_);
        }
        while (!is_set(m_) || below_ + weight(m_) <= k) {
          if (is_set(m_)) below_ += weight(m_);
          m_ = next_set(m_ + 1);
        }
        lo = hi = m_;
        if (!(count_ & 1) && below_ + weight(m_) <= k + 1) hi = next_set(m_ + 1);
      }

    private:
      QUAGGA_ALWAYS_INLINE bool is_set(index_t r) const { return (bits_[r >> 6] >> (r & 63)) & 1u; }
      QUAGGA_ALWAYS_INLINE std::int64_t weight(index_t r) const { return cnt_[r]; }
      // Smallest set rank >= r (caller guarantees one exists).
      index_t next_set(index_t r) const {
        index_t w = r >> 6;
        std::uint64_t word = bits_[w] & (~std::uint64_t{0} << (r & 63));
        while (word == 0) word = bits_[++w];
        return (w << 6) + ctz64(word);
      }
      // Largest set rank <= r (caller guarantees one exists).
      index_t prev_set(index_t r) const {
        index_t w = r >> 6;
        const int b = static_cast<int>(r & 63);
        std::uint64_t word
            = bits_[w] & (b == 63 ? ~std::uint64_t{0} : ((std::uint64_t{1} << (b + 1)) - 1));
        while (word == 0) word = bits_[--w];
        return (w << 6) + 63 - clz64(word);
      }
      static QUAGGA_ALWAYS_INLINE int ctz64(std::uint64_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
        unsigned long i;
        _BitScanForward64(&i, v);
        return static_cast<int>(i);
#else
        return __builtin_ctzll(v);
#endif
      }
      static QUAGGA_ALWAYS_INLINE int clz64(std::uint64_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
        unsigned long i;
        _BitScanReverse64(&i, v);
        return 63 - static_cast<int>(i);
#else
        return __builtin_clzll(v);
#endif
      }

      std::vector<std::uint64_t> bits_;
      std::vector<std::int32_t> cnt_;
      index_t nwords_ = 0;
      std::int64_t count_ = 0;
      index_t m_ = 0;
      std::int64_t below_ = 0;  // number of elements with rank < m_
    };

    // Slide a float window along a gathered lane: vals[i] (NaN = invalid).
    inline void slide_sorted(SortedWindow& win, const float* vals, index_t n, index_t nw, Edge edge,
                             float cval, float* out) {
      const index_t h = nw / 2;
      auto get = [&](index_t vi, float& v) {
        const index_t src = edge_index(vi, n, edge);
        v = src < 0 ? cval : vals[src];
        return !std::isnan(v);
      };
      win.clear();
      float v;
      for (index_t k = 0; k < nw; ++k)
        if (get(-h + k, v)) win.insert(v);
      for (index_t i = 0; i < n; ++i) {
        out[i] = win.median();
        if (get(i - h, v)) win.erase(v);
        if (get(i - h + nw, v)) win.insert(v);
      }
    }

    // Rank-transform sliding median over a gathered lane (NaN = invalid).
    struct RankScratch {
      std::vector<std::uint32_t> key, idx, tkey, tidx;  // radix sort buffers
      std::vector<float> sorted;                        // value at each rank
      std::vector<std::int32_t> rank;                   // rank of lane index (n = cval), -1 invalid
      RankSet set;
    };

    // Map a (non-NaN) float to a uint32 with the same ordering.
    QUAGGA_ALWAYS_INLINE std::uint32_t orderable_bits(float f) {
      std::uint32_t u;
      std::memcpy(&u, &f, sizeof u);
      if (f == 0.0f) u = 0;  // -0 == +0
      return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    }

    inline void slide_ranks(RankScratch& s, const float* vals, index_t n, index_t nw, Edge edge,
                            float cval, float* out) {
      const bool use_c = edge == Edge::constant && !std::isnan(cval);
      const auto cap = static_cast<std::size_t>(n + 1);
      s.key.resize(cap);
      s.idx.resize(cap);
      s.tkey.resize(cap);
      s.tidx.resize(cap);
      s.rank.assign(cap, -1);
      index_t m = 0;
      for (index_t i = 0; i < n; ++i) {
        if (!std::isnan(vals[i])) {
          s.key[m] = orderable_bits(vals[i]);
          s.idx[m++] = static_cast<std::uint32_t>(i);
        }
      }
      if (use_c) {
        s.key[m] = orderable_bits(cval);
        s.idx[m++] = static_cast<std::uint32_t>(n);
      }
      // Stable sort: ties keep lane order, so ranks are deterministic.
      std::uint32_t* k = s.key.data();
      std::uint32_t* v = s.idx.data();
      std::uint32_t* tk = s.tkey.data();
      std::uint32_t* tv = s.tidx.data();
      if (m > 0) {
        std::uint32_t hist[4][256] = {};
        for (index_t i = 0; i < m; ++i) {
          ++hist[0][k[i] & 255];
          ++hist[1][(k[i] >> 8) & 255];
          ++hist[2][(k[i] >> 16) & 255];
          ++hist[3][k[i] >> 24];
        }
        for (int pass = 0; pass < 4; ++pass) {
          std::uint32_t* h = hist[pass];
          const int shift = 8 * pass;
          if (h[(k[0] >> shift) & 255] == static_cast<std::uint32_t>(m)) continue;
          std::uint32_t sum = 0;
          for (int b = 0; b < 256; ++b) {
            const std::uint32_t c = h[b];
            h[b] = sum;
            sum += c;
          }
          for (index_t i = 0; i < m; ++i) {
            const std::uint32_t d = h[(k[i] >> shift) & 255]++;
            tk[d] = k[i];
            tv[d] = v[i];
          }
          std::swap(k, tk);
          std::swap(v, tv);
        }
      }
      s.sorted.resize(static_cast<std::size_t>(m));
      for (index_t p = 0; p < m; ++p) {
        const auto src = static_cast<index_t>(v[p]);
        s.sorted[p] = src == n ? cval : vals[src];
        s.rank[src] = static_cast<std::int32_t>(p);
      }
      s.set.reset(m);

      const index_t h = nw / 2;
      const std::int32_t* rank = s.rank.data();
      auto r_of = [&](index_t vi) -> std::int32_t {
        const index_t src = edge_index(vi, n, edge);
        return src < 0 ? rank[n] : rank[src];
      };
      for (index_t j = 0; j < nw; ++j) {
        const std::int32_t r = r_of(-h + j);
        if (r >= 0) s.set.insert(r);
      }
      const float* sv = s.sorted.data();
      for (index_t i = 0; i < n; ++i) {
        if (s.set.count() == 0) {
          out[i] = std::numeric_limits<float>::quiet_NaN();
        } else {
          index_t lo, hi;
          s.set.median(lo, hi);
          out[i] = static_cast<float>(0.5 * (static_cast<double>(sv[lo]) + sv[hi]));
        }
        const std::int32_t ro = r_of(i - h), ri = r_of(i - h + nw);
        if (ro >= 0) s.set.erase(ro);
        if (ri >= 0) s.set.insert(ri);
      }
    }

    // Float lanes: sorted window (small windows) or rank transform.
    struct FloatLaneWorker {
      bool ranks;
      index_t nw;
      Edge edge;
      float cval;
      SortedWindow sw;
      RankScratch rs;

      FloatLaneWorker(index_t w, Edge e, float c)
          : ranks(w >= kRankMinWindow), nw(w), edge(e), cval(c) {
        if (!ranks) sw.reserve(static_cast<std::size_t>(w + 1));
      }
      void run(const float* vals, index_t n, float* out) {
        if (ranks) {
          slide_ranks(rs, vals, n, nw, edge, cval, out);
        } else {
          slide_sorted(sw, vals, n, nw, edge, cval, out);
        }
      }
    };

    template <class T>
    QUAGGA_ALWAYS_INLINE float lane_value(const T* row, const std::uint8_t* m, index_t j) {
      if (m && m[j]) return std::numeric_limits<float>::quiet_NaN();
      return static_cast<float>(row[j]);  // NaN stays NaN
    }

    // Integer histogram path, axis 1: one window sliding along each row.
    template <class Window, class T> void hist_rows(View2D<const T> x, const std::uint8_t* mask,
                                                    index_t nw, Edge edge, int cval, float* out,
                                                    index_t out_stride, int nt) {
      const index_t n = x.cols, h = nw / 2;
      QUAGGA_OMP(parallel num_threads(nt))
      {
        Window win;
        QUAGGA_OMP_FOR(schedule(static))
        for (index_t i = 0; i < x.rows; ++i) {
          const T* row = x.row(i);
          const std::uint8_t* m = mask ? mask + i * x.stride : nullptr;
          auto get = [&](index_t vi, int& v) {
            const index_t src = edge_index(vi, n, edge);
            if (src < 0) {
              v = cval;
              return true;
            }
            v = row[src];
            return !(m && m[src]);
          };
          win.clear();
          int v;
          for (index_t k = 0; k < nw; ++k)
            if (get(-h + k, v)) win.insert(v);
          float* o = out + i * out_stride;
          for (index_t j = 0; j < n; ++j) {
            o[j] = win.median();
            if (get(j - h, v)) win.erase(v);
            if (get(j - h + nw, v)) win.insert(v);
          }
        }
      }
    }

    // Integer histogram path, axis 0: a tile of columns, one window each,
    // fed row by row.
    template <class Window, class T> void hist_cols(View2D<const T> x, const std::uint8_t* mask,
                                                    index_t nw, Edge edge, int cval, float* out,
                                                    index_t out_stride, int nt, index_t tile) {
      const index_t nr = x.rows, nc = x.cols, h = nw / 2;
      const index_t ntiles = (nc + tile - 1) / tile;
      QUAGGA_OMP(parallel num_threads(nt))
      {
        std::vector<Window> wins(static_cast<std::size_t>(tile));
        QUAGGA_OMP_FOR(schedule(static))
        for (index_t t = 0; t < ntiles; ++t) {
          const index_t c0 = t * tile, w = std::min(tile, nc - c0);
          auto visit = [&](index_t vi, bool add) {
            const index_t src = edge_index(vi, nr, edge);
            if (src < 0) {
              for (index_t jj = 0; jj < w; ++jj) add ? wins[jj].insert(cval) : wins[jj].erase(cval);
              return;
            }
            const T* row = x.row(src) + c0;
            const std::uint8_t* m = mask ? mask + src * x.stride + c0 : nullptr;
            for (index_t jj = 0; jj < w; ++jj) {
              if (m && m[jj]) continue;
              add ? wins[jj].insert(row[jj]) : wins[jj].erase(row[jj]);
            }
          };
          for (index_t jj = 0; jj < w; ++jj) wins[jj].clear();
          for (index_t k = 0; k < nw; ++k) visit(-h + k, true);
          for (index_t i = 0; i < nr; ++i) {
            float* o = out + i * out_stride + c0;
            for (index_t jj = 0; jj < w; ++jj) o[jj] = wins[jj].median();
            visit(i - h, false);
            visit(i - h + nw, true);
          }
        }
      }
    }

  }  // namespace detail

  // Running median along `axis` with window nw (>= 1). out: float32 with row
  // stride out_stride.
  template <class T> void running_median(View2D<const T> x, const std::uint8_t* mask, int axis,
                                         index_t nw, Edge edge, float cval, float* out,
                                         index_t out_stride, int nthreads = 0) {
    if (nw < 1) throw std::invalid_argument("window must be >= 1");
    if (axis != 0 && axis != 1) throw std::invalid_argument("axis must be 0 or 1");
    if (x.rows == 0 || x.cols == 0) return;
    const int nt = resolve_threads(nthreads);

    // Histogram paths need the constant (if used) to be a representable integer.
    auto int_cval_ok = [&](float hi) {
      return edge != Edge::constant || (cval >= 0.0f && cval <= hi && std::floor(cval) == cval);
    };
    const int icval = edge == Edge::constant && std::isfinite(cval) ? static_cast<int>(cval) : 0;
    if constexpr (std::is_same_v<T, std::uint8_t>) {
      if (int_cval_ok(255.0f)) {
        if (axis == 1) {
          detail::hist_rows<detail::HistWindow<8>>(x, mask, nw, edge, icval, out, out_stride, nt);
        } else {
          detail::hist_cols<detail::HistWindow<8>>(x, mask, nw, edge, icval, out, out_stride, nt,
                                                   64);
        }
        return;
      }
    } else if constexpr (std::is_same_v<T, std::uint16_t>) {
      if (int_cval_ok(65535.0f)) {
        // 256 KiB per window: small tiles keep a thread's windows in L2.
        if (axis == 1) {
          detail::hist_rows<detail::HistWindow<16>>(x, mask, nw, edge, icval, out, out_stride, nt);
        } else {
          detail::hist_cols<detail::HistWindow<16>>(x, mask, nw, edge, icval, out, out_stride, nt,
                                                    4);
        }
        return;
      }
    }

    // Float path (also integer data with a non-integer constant).
    if (axis == 1) {
      QUAGGA_OMP(parallel num_threads(nt))
      {
        detail::FloatLaneWorker wk(nw, edge, cval);
        std::vector<float> lane(static_cast<std::size_t>(x.cols));
        QUAGGA_OMP_FOR(schedule(static))
        for (index_t i = 0; i < x.rows; ++i) {
          const T* row = x.row(i);
          const std::uint8_t* m = mask ? mask + i * x.stride : nullptr;
          for (index_t j = 0; j < x.cols; ++j) lane[j] = detail::lane_value(row, m, j);
          wk.run(lane.data(), x.cols, out + i * out_stride);
        }
      }
      return;
    }

    // axis 0: gather a tile of columns row by row (contiguous reads), run
    // each lane, scatter the results back row by row.
    const index_t nr = x.rows, nc = x.cols;
    constexpr index_t kTile = 16;
    const index_t ntiles = (nc + kTile - 1) / kTile;
    QUAGGA_OMP(parallel num_threads(nt))
    {
      detail::FloatLaneWorker wk(nw, edge, cval);
      std::vector<float> in(static_cast<std::size_t>(kTile * nr));
      std::vector<float> res(static_cast<std::size_t>(kTile * nr));
      QUAGGA_OMP_FOR(schedule(static))
      for (index_t t = 0; t < ntiles; ++t) {
        const index_t c0 = t * kTile, w = std::min(kTile, nc - c0);
        for (index_t i = 0; i < nr; ++i) {
          const T* row = x.row(i) + c0;
          const std::uint8_t* m = mask ? mask + i * x.stride + c0 : nullptr;
          for (index_t jj = 0; jj < w; ++jj) in[jj * nr + i] = detail::lane_value(row, m, jj);
        }
        for (index_t jj = 0; jj < w; ++jj) wk.run(in.data() + jj * nr, nr, res.data() + jj * nr);
        for (index_t i = 0; i < nr; ++i) {
          float* o = out + i * out_stride + c0;
          for (index_t jj = 0; jj < w; ++jj) o[jj] = res[jj * nr + i];
        }
      }
    }
  }

}  // namespace quagga
