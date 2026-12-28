// Copyright 2026 The quagga Authors
//
// Shared helpers for the nanobind bindings.

#ifndef QUAGGA_BINDINGS_CONVERT_HPP_
#define QUAGGA_BINDINGS_CONVERT_HPP_

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "quagga/base/config.hpp"
#include "quagga/base/view.hpp"

namespace quagga::bindings {

namespace nb = nanobind;

template <typename T>
using CArray1D = nb::ndarray<T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <typename T>
using CArray2D = nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// Optional (None-able) boolean mask argument.
using MaskArg =
    nb::ndarray<const bool, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

template <typename T, std::size_t rank>
using NumpyArray = nb::ndarray<nb::numpy, T, nb::ndim<rank>>;

// Allocate a new numpy-owned array (memory freed by a capsule).
template <typename T, std::size_t rank>
NumpyArray<T, rank> NewArray(const std::array<std::size_t, rank>& shape) {
  std::size_t n = 1;
  for (auto s : shape) n *= s;
  T* data = new T[n > 0 ? n : 1];
  nb::capsule owner(data,
                    [](void* p) noexcept { delete[] static_cast<T*>(p); });
  return NumpyArray<T, rank>(data, rank, shape.data(), owner);
}

template <typename T>
View2D<const T> View(const CArray2D<const T>& a) {
  return {a.data(), static_cast<Index>(a.shape(0)),
          static_cast<Index>(a.shape(1))};
}

template <typename T>
View2D<T> ViewMut(CArray2D<T>& a) {
  return {a.data(), static_cast<Index>(a.shape(0)),
          static_cast<Index>(a.shape(1))};
}

// View of an array allocated with NewArray.
template <typename T>
View2D<T> ViewMut(NumpyArray<T, 2>& a) {
  return {a.data(), static_cast<Index>(a.shape(0)),
          static_cast<Index>(a.shape(1))};
}

// Mask pointer (nullptr for None) after checking the shape matches.
inline const std::uint8_t* MaskPtr(const MaskArg& mask, std::size_t rows,
                                   std::size_t cols) {
  if (!mask.is_valid()) return nullptr;
  if (mask.shape(0) != rows || mask.shape(1) != cols) {
    throw std::invalid_argument(
        "mask shape (" + std::to_string(mask.shape(0)) + ", " +
        std::to_string(mask.shape(1)) + ") does not match data (" +
        std::to_string(rows) + ", " + std::to_string(cols) + ")");
  }
  static_assert(sizeof(bool) == 1, "bool must be one byte");
  return reinterpret_cast<const std::uint8_t*>(mask.data());
}

inline int CheckAxis(int axis) {
  if (axis != 0 && axis != 1) {
    throw std::invalid_argument("axis must be 0 or 1");
  }
  return axis;
}

}  // namespace quagga::bindings

#endif  // QUAGGA_BINDINGS_CONVERT_HPP_
