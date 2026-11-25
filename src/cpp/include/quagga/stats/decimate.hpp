// Block reduction (decimation) along either axis: mean or sum of `factor`
// consecutive samples (jess `accumulate` / `mean`).
#pragma once

#include <cstdint>
#include <stdexcept>

#include "quagga/core/aligned.hpp"
#include "quagga/core/config.hpp"
#include "quagga/core/parallel.hpp"
#include "quagga/core/runtime.hpp"
#include "quagga/core/view.hpp"

namespace quagga {

// Output length along the reduced axis.
inline index_t decimated_length(index_t n, index_t factor, bool partial) {
    return partial ? (n + factor - 1) / factor : n / factor;
}

// Reduce `factor` consecutive samples along `axis` by mean (or sum). With
// `partial`, a trailing incomplete block is reduced over the samples it has;
// otherwise it is dropped. Sums accumulate in double; output is float32.
// NaNs propagate (as numpy).
template <class T>
void decimate(View2D<const T> x, int axis, index_t factor, bool mean, bool partial, float* out,
              int nthreads = 0) {
    if (factor < 1) throw std::invalid_argument("factor must be >= 1");
    const int nt = resolve_threads(nthreads);
    if (axis == 0) {
        const index_t no = decimated_length(x.rows, factor, partial);
        const index_t nc = x.cols;
        QUAGGA_OMP(parallel num_threads(nt))
        {
            AlignedBuffer<double> acc(static_cast<std::size_t>(nc > 0 ? nc : 1));
            QUAGGA_OMP(for schedule(static))
            for (index_t o = 0; o < no; ++o) {
                const index_t r0 = o * factor;
                const index_t r1 = (r0 + factor < x.rows) ? r0 + factor : x.rows;
                double* QUAGGA_RESTRICT a = acc.data();
                for (index_t j = 0; j < nc; ++j) a[j] = 0.0;
                for (index_t i = r0; i < r1; ++i) {
                    const T* QUAGGA_RESTRICT row = x.row(i);
                    for (index_t j = 0; j < nc; ++j) a[j] += static_cast<double>(row[j]);
                }
                const double s = mean ? 1.0 / static_cast<double>(r1 - r0) : 1.0;
                float* QUAGGA_RESTRICT orow = out + o * nc;
                for (index_t j = 0; j < nc; ++j) orow[j] = static_cast<float>(a[j] * s);
            }
        }
    } else if (axis == 1) {
        const index_t no = decimated_length(x.cols, factor, partial);
        QUAGGA_OMP(parallel for num_threads(nt) schedule(static))
        for (index_t i = 0; i < x.rows; ++i) {
            const T* row = x.row(i);
            float* orow = out + i * no;
            for (index_t o = 0; o < no; ++o) {
                const index_t c0 = o * factor;
                const index_t c1 = (c0 + factor < x.cols) ? c0 + factor : x.cols;
                double a = 0.0;
                for (index_t j = c0; j < c1; ++j) a += static_cast<double>(row[j]);
                orow[o] = static_cast<float>(mean ? a / static_cast<double>(c1 - c0) : a);
            }
        }
    } else {
        throw std::invalid_argument("axis must be 0 or 1");
    }
}

} // namespace quagga
