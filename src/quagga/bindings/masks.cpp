// Bindings: mask dilation, replacement of flagged samples, dtype conversion.
#include <nanobind/stl/string.h>

#include <cstdint>
#include <string>

#include "quagga/bindings/convert.hpp"
#include "quagga/filters/mask.hpp"
#include "quagga/filters/replace.hpp"

namespace quagga::bindings {

  namespace {

    template <class T> void bind_fill_t(nb::module_& m) {
      m.def(
          "fill_masked",
          [](CArray2D<T> x, MaskArg mask, const std::string& method, double value,
             std::uint64_t seed, int nthreads) {
            if (x.is_valid() && x.data() == nullptr && x.size() > 0)
              throw std::invalid_argument("data must be writable");
            const std::uint8_t* mp = mask_ptr(mask, x.shape(0), x.shape(1));
            const FillMethod fm = parse_fill(method);
            nb::gil_scoped_release release;
            return fill_masked(view_mut(x), mp, fm, value, seed, nthreads);
          },
          nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(), nb::arg("method"),
          nb::arg("value"), nb::arg("seed"), nb::arg("nthreads"),
          "Replace flagged (and NaN) samples in place; returns the number replaced.");
    }

    template <class T> void bind_to_dtype_t(nb::module_& m, const char* name) {
      m.def(
          name,
          [](CArray2D<const float> x, T nan_value, int nthreads) {
            auto out = new_array<T, 2>({x.shape(0), x.shape(1)});
            {
              nb::gil_scoped_release release;
              to_dtype<T>(x.data(), out.data(), static_cast<index_t>(x.size()), nan_value,
                          nthreads);
            }
            return out;
          },
          nb::arg("x").noconvert(), nb::arg("nan_value"), nb::arg("nthreads"),
          "float32 -> integer with round-half-even and clipping.");
    }

  }  // namespace

  void bind_masks(nb::module_& m) {
    m.def(
        "dilate",
        [](CArray2D<const bool> mask, index_t size_r, index_t size_c, int nthreads) {
          auto out = new_array<bool, 2>({mask.shape(0), mask.shape(1)});
          View2D<const std::uint8_t> v{reinterpret_cast<const std::uint8_t*>(mask.data()),
                                       static_cast<index_t>(mask.shape(0)),
                                       static_cast<index_t>(mask.shape(1))};
          {
            nb::gil_scoped_release release;
            dilate(v, size_r, size_c, reinterpret_cast<std::uint8_t*>(out.data()), nthreads);
          }
          return out;
        },
        nb::arg("mask").noconvert(), nb::arg("size_rows"), nb::arg("size_cols"),
        nb::arg("nthreads"), "Binary dilation with a (size_rows, size_cols) box.");

    bind_fill_t<std::uint8_t>(m);
    bind_fill_t<std::uint16_t>(m);
    bind_fill_t<float>(m);

    bind_to_dtype_t<std::uint8_t>(m, "to_uint8");
    bind_to_dtype_t<std::uint16_t>(m, "to_uint16");
  }

}  // namespace quagga::bindings
