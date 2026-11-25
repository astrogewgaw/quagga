// Running (sliding) median along either axis, NaN/mask aware.
//
// Baseline-only (STL). Window placement and edge modes as in filter1d.hpp:
// output i uses inputs i - h ... i - h + nw - 1 (h = nw / 2). Invalid samples
// (NaN or masked) are left out of the window; an empty window gives NaN.
// Even counts give the mean of the two middle values.
//
// Algorithms:
//  * uint8 data: 256-bin histogram with an incrementally tracked median
//    (Huang 1979), O(1) amortised per step.
//  * otherwise: sorted window with binary-search insert/erase, O(w) memmove
//    per step but very cache-friendly for typical windows (<= a few thousand).
// Along time, each thread processes a tile of channels with one window per
// channel, reading the input row by row (contiguous).
#pragma once

#ifdef QUAGGA_ARCH
#  error "running_median.hpp is baseline-only (STL); do not include it in per-arch kernels"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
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

    class HistWindow8 {
    public:
      void clear() {
        std::fill(std::begin(h_), std::end(h_), 0);
        n_ = 0;
        m_ = 0;
        below_ = 0;
      }
      void insert(int v) {
        ++h_[v];
        ++n_;
        if (v < m_) ++below_;
      }
      void erase(int v) {
        --h_[v];
        --n_;
        if (v < m_) --below_;
      }
      float median() {
        if (n_ == 0) return std::numeric_limits<float>::quiet_NaN();
        const std::int64_t k = (n_ - 1) / 2;  // lower-median rank
        while (below_ > k) {
          --m_;
          below_ -= h_[m_];
        }
        while (below_ + h_[m_] <= k) {
          below_ += h_[m_];
          ++m_;
        }
        if (n_ & 1) return static_cast<float>(m_);
        // Upper-median rank k + 1.
        if (below_ + h_[m_] > k + 1) return static_cast<float>(m_);
        int u = m_ + 1;
        while (h_[u] == 0) ++u;
        return 0.5f * static_cast<float>(m_ + u);
      }

    private:
      std::int64_t h_[256] = {};
      std::int64_t n_ = 0;
      int m_ = 0;
      std::int64_t below_ = 0;  // count of values < m_
    };

    // Value source for virtual index vi along a lane: returns false if invalid.
    template <class T> struct LaneReader {
      const T* x;
      const std::uint8_t* mask;
      index_t n;     // lane length
      index_t step;  // element step along the lane
      Edge edge;
      float cval;

      bool get(index_t vi, float& out) const {
        const index_t src = edge_index(vi, n, edge);
        if (src < 0) {
          out = cval;
          return !std::isnan(cval);
        }
        const index_t off = src * step;
        if (mask && mask[off]) return false;
        const T v = x[off];
        if constexpr (std::is_floating_point_v<T>) {
          if (std::isnan(v)) return false;
        }
        out = static_cast<float>(v);
        return true;
      }
    };

    template <class Window, class T> void slide_lane(Window& win, const LaneReader<T>& rd,
                                                     index_t nw, float* out, index_t out_step,
                                                     bool as_int) {
      const index_t h = nw / 2;
      win.clear();
      auto add = [&](index_t vi) {
        float v;
        if (rd.get(vi, v)) {
          if constexpr (std::is_same_v<Window, HistWindow8>) {
            (void)as_int;
            win.insert(static_cast<int>(v));
          } else {
            win.insert(v);
          }
        }
      };
      auto remove = [&](index_t vi) {
        float v;
        if (rd.get(vi, v)) {
          if constexpr (std::is_same_v<Window, HistWindow8>) {
            win.erase(static_cast<int>(v));
          } else {
            win.erase(v);
          }
        }
      };
      for (index_t k = 0; k < nw; ++k) add(-h + k);
      for (index_t i = 0; i < rd.n; ++i) {
        out[i * out_step] = win.median();
        remove(i - h);
        add(i - h + nw);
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

    // Histogram path for 8-bit data (cval must be a representable integer).
    bool use_hist = std::is_same_v<T, std::uint8_t>;
    if (use_hist && edge == Edge::constant) {
      use_hist = cval >= 0.0f && cval <= 255.0f && std::floor(cval) == cval;
    }

    const index_t nlanes = axis == 0 ? x.cols : x.rows;
    const index_t lane_len = axis == 0 ? x.rows : x.cols;
    const index_t step = axis == 0 ? x.stride : 1;

    // One lane per iteration. Along time (axis 0) lanes are channels; the
    // strided reads are shared across neighbouring channels in cache, so a
    // static schedule over consecutive channels keeps reads mostly contiguous.
    QUAGGA_OMP(parallel num_threads(nt)) {
      detail::SortedWindow sw;
      detail::HistWindow8 hw;
      if (!use_hist) sw.reserve(static_cast<std::size_t>(nw + 1));
        QUAGGA_OMP(for schedule(static))
        for (index_t lane = 0; lane < nlanes; ++lane) {
          const index_t base = axis == 0 ? lane : lane * x.stride;
          detail::LaneReader<T> rd{
              x.data + base, mask ? mask + base : nullptr, lane_len, step, edge, cval};
          float* o = axis == 0 ? out + lane : out + lane * out_stride;
          const index_t ostep = axis == 0 ? out_stride : 1;
          if (use_hist) {
            detail::slide_lane(hw, rd, nw, o, ostep, true);
          } else {
            detail::slide_lane(sw, rd, nw, o, ostep, false);
          }
        }
    }
  }

}  // namespace quagga
