// Copyright 2026 The quagga Authors
//
// Bindings: mask dilation, replacement of flagged samples, dtype conversion.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <cstdint>
#include <string>

#include "quagga/bindings/bindings.hpp"
#include "quagga/bindings/convert.hpp"
#include "quagga/filters/mask.hpp"
#include "quagga/filters/replace.hpp"

namespace quagga::bindings {

namespace {

template <typename T>
void BindFillFor(nb::module_& m) {
  m.def(
      "fill_masked",
      [](CArray2D<T> x, const MaskArg& mask, const std::string& method,
         double value, std::uint64_t seed, int nthreads) {
        if (x.is_valid() && x.data() == nullptr && x.size() > 0) {
          throw std::invalid_argument("data must be writable");
        }
        const std::uint8_t* mp = MaskPtr(mask, x.shape(0), x.shape(1));
        const FillMethod fm = ParseFill(method);
        nb::gil_scoped_release release;
        return FillMasked(ViewMut(x), mp, fm, value, seed, nthreads);
      },
      nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
      nb::arg("method"), nb::arg("value"), nb::arg("seed"), nb::arg("nthreads"),
      "Replace flagged (and NaN) samples in place; returns the number "
      "replaced.");
}

template <typename T>
void BindToDtypeFor(nb::module_& m, const char* name) {
  m.def(
      name,
      [](const CArray2D<const float>& x, T nan_value, int nthreads) {
        auto out = NewArray<T, 2>({x.shape(0), x.shape(1)});
        {
          nb::gil_scoped_release release;
          ToDtype<T>(x.data(), out.data(), static_cast<Index>(x.size()),
                     nan_value, nthreads);
        }
        return out;
      },
      nb::arg("x").noconvert(), nb::arg("nan_value"), nb::arg("nthreads"),
      "float32 -> integer with round-half-even and clipping.");
}

}  // namespace

void BindMasks(nb::module_& m) {
  m.def(
      "dilate",
      [](const CArray2D<const bool>& mask, Index size_r, Index size_c,
         int nthreads) {
        auto out = NewArray<bool, 2>({mask.shape(0), mask.shape(1)});
        View2D<const std::uint8_t> v{
            reinterpret_cast<const std::uint8_t*>(mask.data()),
            static_cast<Index>(mask.shape(0)),
            static_cast<Index>(mask.shape(1))};
        {
          nb::gil_scoped_release release;
          Dilate(v, size_r, size_c, reinterpret_cast<std::uint8_t*>(out.data()),
                 nthreads);
        }
        return out;
      },
      nb::arg("mask").noconvert(), nb::arg("size_rows"), nb::arg("size_cols"),
      nb::arg("nthreads"),
      "Binary dilation with a (size_rows, size_cols) box.");

  BindFillFor<std::uint8_t>(m);
  BindFillFor<std::uint16_t>(m);
  BindFillFor<float>(m);

  BindToDtypeFor<std::uint8_t>(m, "to_uint8");
  BindToDtypeFor<std::uint16_t>(m, "to_uint16");
}

}  // namespace quagga::bindings
