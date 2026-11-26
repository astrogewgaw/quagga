// Shared helpers for the nanobind bindings.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "quagga/core/config.hpp"
#include "quagga/core/view.hpp"

namespace quagga::bindings {

  namespace nb = nanobind;

  template <class T> using CArray1D = nb::ndarray<T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
  template <class T> using CArray2D = nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

  // Optional (None-able) boolean mask argument.
  using MaskArg = nb::ndarray<const bool, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

  template <class T, std::size_t N> using NumpyArray = nb::ndarray<nb::numpy, T, nb::ndim<N>>;

  // Allocate a new numpy-owned array (memory freed by a capsule).
  template <class T, std::size_t N>
  NumpyArray<T, N> new_array(const std::array<std::size_t, N>& shape) {
    std::size_t n = 1;
    for (auto s : shape) n *= s;
    T* data = new T[n > 0 ? n : 1];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return NumpyArray<T, N>(data, N, shape.data(), owner);
  }

  template <class T> View2D<const T> view(const CArray2D<const T>& a) {
    return {a.data(), static_cast<index_t>(a.shape(0)), static_cast<index_t>(a.shape(1))};
  }

  template <class T> View2D<T> view_mut(CArray2D<T>& a) {
    return {a.data(), static_cast<index_t>(a.shape(0)), static_cast<index_t>(a.shape(1))};
  }

  // View of an array allocated with new_array.
  template <class T> View2D<T> view_mut(NumpyArray<T, 2>& a) {
    return {a.data(), static_cast<index_t>(a.shape(0)), static_cast<index_t>(a.shape(1))};
  }

  // Mask pointer (nullptr for None) after checking the shape matches.
  inline const std::uint8_t* mask_ptr(const MaskArg& mask, std::size_t rows, std::size_t cols) {
    if (!mask.is_valid()) return nullptr;
    if (mask.shape(0) != rows || mask.shape(1) != cols) {
      throw std::invalid_argument("mask shape (" + std::to_string(mask.shape(0)) + ", "
                                  + std::to_string(mask.shape(1)) + ") does not match data ("
                                  + std::to_string(rows) + ", " + std::to_string(cols) + ")");
    }
    static_assert(sizeof(bool) == 1, "bool must be one byte");
    return reinterpret_cast<const std::uint8_t*>(mask.data());
  }

  inline int check_axis(int axis) {
    if (axis != 0 && axis != 1) throw std::invalid_argument("axis must be 0 or 1");
    return axis;
  }

  // One function per binding file; called from module.cpp.
  void bind_runtime(nb::module_& m);
  void bind_stats(nb::module_& m);
  void bind_filters1d(nb::module_& m);
  void bind_masks(nb::module_& m);
  void bind_filters(nb::module_& m);
  void bind_sumthreshold(nb::module_& m);
  void bind_fft(nb::module_& m);
  void bind_fitters(nb::module_& m);

}  // namespace quagga::bindings
