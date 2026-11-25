// Mask utilities. Masks are uint8 (bool) arrays, nonzero = flagged.
#pragma once

#include <cstdint>
#include <stdexcept>

#include "quagga/core/aligned.hpp"
#include "quagga/core/config.hpp"
#include "quagga/core/parallel.hpp"
#include "quagga/core/runtime.hpp"
#include "quagga/core/view.hpp"

namespace quagga {

// Binary dilation with a (size_t x size_f) rectangle of ones, i.e.
// scipy.ndimage.binary_dilation(mask, np.ones((size_t, size_f))). Separable:
// a sliding count along time, then along frequency. Pixels outside the array
// count as unflagged. For a structure of length s along an axis, output i is
// set if any input in [i - (s - 1 - s/2), i + s/2] is set (scipy's convention,
// which mirrors the structure; identical for odd s).
inline void dilate(View2D<const std::uint8_t> m, index_t size_t_, index_t size_f,
                   std::uint8_t* out, int nthreads = 0) {
    if (size_t_ < 1 || size_f < 1) throw std::invalid_argument("structure sizes must be >= 1");
    const index_t nr = m.rows, nc = m.cols;
    if (nr == 0 || nc == 0) return;
    const int nt = resolve_threads(nthreads);
    const index_t lo_t = size_t_ - 1 - size_t_ / 2, hi_t = size_t_ / 2;
    const index_t lo_f = size_f - 1 - size_f / 2, hi_f = size_f / 2;

    // Pass 1 (time): tmp[i, j] = any(m[i-lo_t .. i+hi_t, j]). Count per column
    // over a sliding window; vectorises across channels.
    AlignedBuffer<std::uint8_t> tmp(static_cast<std::size_t>(nr * nc));
    constexpr index_t kTile = 1024;
    const index_t ntiles = (nc + kTile - 1) / kTile;
    QUAGGA_OMP(parallel num_threads(nt))
    {
        AlignedBuffer<std::int32_t> cnt(kTile);
        QUAGGA_OMP(for schedule(static))
        for (index_t t = 0; t < ntiles; ++t) {
            const index_t c0 = t * kTile, c1 = (c0 + kTile < nc) ? c0 + kTile : nc, w = c1 - c0;
            std::int32_t* QUAGGA_RESTRICT c = cnt.data();
            for (index_t j = 0; j < w; ++j) c[j] = 0;
            // Window for output 0 covers [-lo_t, hi_t].
            for (index_t k = 0; k <= hi_t && k < nr; ++k) {
                const std::uint8_t* QUAGGA_RESTRICT r = m.row(k) + c0;
                for (index_t j = 0; j < w; ++j) c[j] += r[j] != 0;
            }
            for (index_t i = 0; i < nr; ++i) {
                std::uint8_t* QUAGGA_RESTRICT o = tmp.data() + i * nc + c0;
                for (index_t j = 0; j < w; ++j) o[j] = c[j] > 0;
                const index_t add = i + 1 + hi_t, drop = i - lo_t;
                if (add < nr) {
                    const std::uint8_t* QUAGGA_RESTRICT r = m.row(add) + c0;
                    for (index_t j = 0; j < w; ++j) c[j] += r[j] != 0;
                }
                if (drop >= 0) {
                    const std::uint8_t* QUAGGA_RESTRICT r = m.row(drop) + c0;
                    for (index_t j = 0; j < w; ++j) c[j] -= r[j] != 0;
                }
            }
        }
    }

    // Pass 2 (frequency): out[i, j] = any(tmp[i, j-lo_f .. j+hi_f]).
    QUAGGA_OMP(parallel for num_threads(nt) schedule(static))
    for (index_t i = 0; i < nr; ++i) {
        const std::uint8_t* r = tmp.data() + i * nc;
        std::uint8_t* o = out + i * nc;
        std::int32_t c = 0;
        for (index_t k = 0; k <= hi_f && k < nc; ++k) c += r[k];
        for (index_t j = 0; j < nc; ++j) {
            o[j] = c > 0;
            const index_t add = j + 1 + hi_f, drop = j - lo_f;
            if (add < nc) c += r[add];
            if (drop >= 0) c -= r[drop];
        }
    }
}

} // namespace quagga
