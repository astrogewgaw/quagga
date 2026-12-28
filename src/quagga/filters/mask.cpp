// Copyright 2026 The quagga Authors

#include "quagga/filters/mask.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "quagga/base/aligned.hpp"
#include "quagga/base/config.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/base/view.hpp"

namespace quagga {

void Dilate(View2D<const std::uint8_t> m, Index size_r, Index size_c,
            std::uint8_t* out, int nthreads) {
  if (size_r < 1 || size_c < 1) {
    throw std::invalid_argument("structure sizes must be >= 1");
  }
  const Index nr = m.rows, nc = m.cols;
  if (nr == 0 || nc == 0) return;
  const int nt = ResolveThreads(nthreads);
  const Index lo_t = size_r - 1 - size_r / 2, hi_t = size_r / 2;
  const Index lo_f = size_c - 1 - size_c / 2, hi_f = size_c / 2;

  // Pass 1 (rows): tmp[i, j] = any(m[i-lo_t .. i+hi_t, j]). Count per column
  // over a sliding window; vectorises across columns.
  AlignedBuffer<std::uint8_t> tmp(static_cast<std::size_t>(nr * nc));
  constexpr Index kTile = 1024;
  const Index ntiles = (nc + kTile - 1) / kTile;
  QUAGGA_OMP(parallel num_threads(nt))
  {
    AlignedBuffer<std::int32_t> cnt(kTile);
    QUAGGA_OMP_FOR(schedule(static))
    for (Index t = 0; t < ntiles; ++t) {
      const Index c0 = t * kTile, c1 = (c0 + kTile < nc) ? c0 + kTile : nc,
                  w = c1 - c0;
      std::int32_t* QUAGGA_RESTRICT c = cnt.data();
      for (Index j = 0; j < w; ++j) c[j] = 0;
      // Window for output 0 covers [-lo_t, hi_t].
      for (Index k = 0; k <= hi_t && k < nr; ++k) {
        const std::uint8_t* QUAGGA_RESTRICT r = m.row(k) + c0;
        for (Index j = 0; j < w; ++j) c[j] += r[j] != 0;
      }
      for (Index i = 0; i < nr; ++i) {
        std::uint8_t* QUAGGA_RESTRICT o = tmp.data() + i * nc + c0;
        for (Index j = 0; j < w; ++j) o[j] = c[j] > 0;
        const Index add = i + 1 + hi_t, drop = i - lo_t;
        if (add < nr) {
          const std::uint8_t* QUAGGA_RESTRICT r = m.row(add) + c0;
          for (Index j = 0; j < w; ++j) c[j] += r[j] != 0;
        }
        if (drop >= 0) {
          const std::uint8_t* QUAGGA_RESTRICT r = m.row(drop) + c0;
          for (Index j = 0; j < w; ++j) c[j] -= r[j] != 0;
        }
      }
    }
  }

  // Pass 2 (columns): out[i, j] = any(tmp[i, j-lo_f .. j+hi_f]).
  QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
  for (Index i = 0; i < nr; ++i) {
    const std::uint8_t* r = tmp.data() + i * nc;
    std::uint8_t* o = out + i * nc;
    std::int32_t c = 0;
    for (Index k = 0; k <= hi_f && k < nc; ++k) c += r[k];
    for (Index j = 0; j < nc; ++j) {
      o[j] = c > 0;
      const Index add = j + 1 + hi_f, drop = j - lo_f;
      if (add < nc) c += r[add];
      if (drop >= 0) c -= r[drop];
    }
  }
}

}  // namespace quagga
