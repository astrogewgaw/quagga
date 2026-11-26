// Non-owning 2-D views over row-major dynamic spectra.
#pragma once

#include "quagga/core/config.hpp"

namespace quagga {

  // A (rows x cols) row-major view. For dynamic spectra rows = nchans
  // (frequency) and cols = nsamples (time), so each channel's time series is
  // contiguous; `stride` is the distance between rows in elements (== cols
  // for C-contiguous data).
  template <class T> struct View2D {
    T* data = nullptr;
    index_t rows = 0;
    index_t cols = 0;
    index_t stride = 0;

    constexpr View2D() = default;
    constexpr View2D(T* d, index_t r, index_t c) : data(d), rows(r), cols(c), stride(c) {}
    constexpr View2D(T* d, index_t r, index_t c, index_t s)
        : data(d), rows(r), cols(c), stride(s) {}

    constexpr T* row(index_t i) const { return data + i * stride; }
    constexpr T& operator()(index_t i, index_t j) const { return data[i * stride + j]; }
    constexpr index_t size() const { return rows * cols; }
    constexpr bool contiguous() const { return stride == cols; }

    // Implicit conversion to a read-only view.
    constexpr operator View2D<const T>() const { return {data, rows, cols, stride}; }
  };

}  // namespace quagga
