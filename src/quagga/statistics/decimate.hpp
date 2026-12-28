// Copyright 2026 The quagga Authors
//
// Block reduction (decimation) along either axis: mean or sum of `factor`
// consecutive samples (jess `accumulate` / `mean`).

#ifndef QUAGGA_STATISTICS_DECIMATE_HPP_
#define QUAGGA_STATISTICS_DECIMATE_HPP_

#include <cstdint>
#include <stdexcept>

#include "quagga/base/aligned.hpp"
#include "quagga/base/config.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/base/view.hpp"

namespace quagga {

// Output length along the reduced axis.
inline Index DecimatedLength(Index n, Index factor, bool partial) {
  return partial ? (n + factor - 1) / factor : n / factor;
}

// Reduce `factor` consecutive samples along `axis` by mean (or sum). With
// `partial`, a trailing incomplete block is reduced over the samples it has;
// otherwise it is dropped. Sums accumulate in double; output is float32.
// NaNs propagate (as numpy).
template <typename T>
void Decimate(View2D<const T> x, int axis, Index factor, bool mean,
              bool partial, float* out, int nthreads = 0) {
  if (factor < 1) throw std::invalid_argument("factor must be >= 1");
  const int nt = ResolveThreads(nthreads);
  if (axis == 0) {
    const Index no = DecimatedLength(x.rows, factor, partial);
    const Index nc = x.cols;
    QUAGGA_OMP(parallel num_threads(nt))
    {
      AlignedBuffer<double> acc(static_cast<std::size_t>(nc > 0 ? nc : 1));
      QUAGGA_OMP_FOR(schedule(static))
      for (Index o = 0; o < no; ++o) {
        const Index r0 = o * factor;
        const Index r1 = (r0 + factor < x.rows) ? r0 + factor : x.rows;
        double* QUAGGA_RESTRICT a = acc.data();
        for (Index j = 0; j < nc; ++j) a[j] = 0.0;
        for (Index i = r0; i < r1; ++i) {
          const T* QUAGGA_RESTRICT row = x.row(i);
          for (Index j = 0; j < nc; ++j) a[j] += static_cast<double>(row[j]);
        }
        const double s = mean ? 1.0 / static_cast<double>(r1 - r0) : 1.0;
        float* QUAGGA_RESTRICT orow = out + o * nc;
        for (Index j = 0; j < nc; ++j) orow[j] = static_cast<float>(a[j] * s);
      }
    }
  } else if (axis == 1) {
    const Index no = DecimatedLength(x.cols, factor, partial);
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (Index i = 0; i < x.rows; ++i) {
      const T* row = x.row(i);
      float* orow = out + i * no;
      for (Index o = 0; o < no; ++o) {
        const Index c0 = o * factor;
        const Index c1 = (c0 + factor < x.cols) ? c0 + factor : x.cols;
        double a = 0.0;
        for (Index j = c0; j < c1; ++j) a += static_cast<double>(row[j]);
        orow[o] =
            static_cast<float>(mean ? a / static_cast<double>(c1 - c0) : a);
      }
    }
  } else {
    throw std::invalid_argument("axis must be 0 or 1");
  }
}

}  // namespace quagga

#endif  // QUAGGA_STATISTICS_DECIMATE_HPP_
