// Copyright 2026 The quagga Authors

#include "quagga/statistics/running_median.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#include "quagga/base/config.hpp"
#include "quagga/base/edges.hpp"

namespace quagga::internal {

void SlideSorted(SortedWindow& win, const float* vals, Index n, Index nw,
                 Edge edge, float cval, float* out) {
  const Index h = nw / 2;
  auto get = [&](Index vi, float& v) {
    const Index src = EdgeIndex(vi, n, edge);
    v = src < 0 ? cval : vals[src];
    return !std::isnan(v);
  };
  win.Clear();
  float v;
  for (Index k = 0; k < nw; ++k) {
    if (get(-h + k, v)) win.Insert(v);
  }
  for (Index i = 0; i < n; ++i) {
    out[i] = win.Median();
    if (get(i - h, v)) win.Erase(v);
    if (get(i - h + nw, v)) win.Insert(v);
  }
}

void SlideRanks(RankScratch& s, const float* vals, Index n, Index nw, Edge edge,
                float cval, float* out) {
  const bool use_c = edge == Edge::kConstant && !std::isnan(cval);
  const auto cap = static_cast<std::size_t>(n + 1);
  s.key.resize(cap);
  s.idx.resize(cap);
  s.tkey.resize(cap);
  s.tidx.resize(cap);
  s.rank.assign(cap, -1);
  Index m = 0;
  for (Index i = 0; i < n; ++i) {
    if (!std::isnan(vals[i])) {
      s.key[m] = OrderableBits(vals[i]);
      s.idx[m++] = static_cast<std::uint32_t>(i);
    }
  }
  if (use_c) {
    s.key[m] = OrderableBits(cval);
    s.idx[m++] = static_cast<std::uint32_t>(n);
  }
  // Stable sort: ties keep lane order, so ranks are deterministic.
  std::uint32_t* k = s.key.data();
  std::uint32_t* v = s.idx.data();
  std::uint32_t* tk = s.tkey.data();
  std::uint32_t* tv = s.tidx.data();
  if (m > 0) {
    std::uint32_t hist[4][256] = {};
    for (Index i = 0; i < m; ++i) {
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
      for (Index i = 0; i < m; ++i) {
        const std::uint32_t d = h[(k[i] >> shift) & 255]++;
        tk[d] = k[i];
        tv[d] = v[i];
      }
      std::swap(k, tk);
      std::swap(v, tv);
    }
  }
  s.sorted.resize(static_cast<std::size_t>(m));
  for (Index p = 0; p < m; ++p) {
    const auto src = static_cast<Index>(v[p]);
    s.sorted[p] = src == n ? cval : vals[src];
    s.rank[src] = static_cast<std::int32_t>(p);
  }
  s.set.Reset(m);

  const Index h = nw / 2;
  const std::int32_t* rank = s.rank.data();
  auto r_of = [&](Index vi) -> std::int32_t {
    const Index src = EdgeIndex(vi, n, edge);
    return src < 0 ? rank[n] : rank[src];
  };
  for (Index j = 0; j < nw; ++j) {
    const std::int32_t r = r_of(-h + j);
    if (r >= 0) s.set.Insert(r);
  }
  const float* sv = s.sorted.data();
  for (Index i = 0; i < n; ++i) {
    if (s.set.count() == 0) {
      out[i] = std::numeric_limits<float>::quiet_NaN();
    } else {
      Index lo, hi;
      s.set.Median(lo, hi);
      out[i] = static_cast<float>(0.5 * (static_cast<double>(sv[lo]) + sv[hi]));
    }
    const std::int32_t ro = r_of(i - h), ri = r_of(i - h + nw);
    if (ro >= 0) s.set.Erase(ro);
    if (ri >= 0) s.set.Insert(ri);
  }
}

}  // namespace quagga::internal
