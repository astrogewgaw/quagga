// Copyright 2026 The quagga Authors
//
// Non-owning 2-D views over row-major dynamic spectra.

#ifndef QUAGGA_BASE_VIEW_HPP_
#define QUAGGA_BASE_VIEW_HPP_

#include "quagga/base/config.hpp"

namespace quagga {

// A (rows x cols) row-major view. For dynamic spectra rows = nchans
// (frequency) and cols = nsamples (time), so each channel's time series is
// contiguous; `stride` is the distance between rows in elements (== cols
// for C-contiguous data).
template <typename T>
struct View2D {
  T* data = nullptr;
  Index rows = 0;
  Index cols = 0;
  Index stride = 0;

  constexpr View2D() = default;
  constexpr View2D(T* d, Index r, Index c)
      : data(d), rows(r), cols(c), stride(c) {}
  constexpr View2D(T* d, Index r, Index c, Index s)
      : data(d), rows(r), cols(c), stride(s) {}

  constexpr T* row(Index i) const { return data + i * stride; }
  constexpr T& operator()(Index i, Index j) const {
    return data[i * stride + j];
  }
  constexpr Index size() const { return rows * cols; }
  constexpr bool contiguous() const { return stride == cols; }

  // Implicit conversion to a read-only view.
  // NOLINTNEXTLINE(google-explicit-constructor)
  constexpr operator View2D<const T>() const {
    return {data, rows, cols, stride};
  }
};

}  // namespace quagga

#endif  // QUAGGA_BASE_VIEW_HPP_
