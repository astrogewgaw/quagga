// Copyright 2026 The quagga Authors
//
// Bindings: bandpass fitters (arPLS).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <cstdint>

#include "quagga/bindings/bindings.hpp"
#include "quagga/bindings/convert.hpp"
#include "quagga/filters/arpls.hpp"

namespace quagga::bindings {

void BindFitters(nb::module_& m) {
  m.def(
      "arpls",
      [](const CArray2D<const double>& y, const MaskArg& mask, double lam,
         double ratio, int itermax, int nthreads) {
        const std::size_t nl = y.shape(0), n = y.shape(1);
        const std::uint8_t* mp = MaskPtr(mask, nl, n);
        auto z = NewArray<double, 2>({nl, n});
        auto it = NewArray<std::int32_t, 1>({nl});
        {
          nb::gil_scoped_release release;
          ArplsOptions o{lam, ratio, itermax};
          Arpls(y.data(), mp, static_cast<Index>(nl), static_cast<Index>(n), o,
                z.data(), it.data(), nthreads);
        }
        return nb::make_tuple(z, it);
      },
      nb::arg("y").noconvert(), nb::arg("mask").none().noconvert(),
      nb::arg("lam"), nb::arg("ratio"), nb::arg("itermax"), nb::arg("nthreads"),
      "arPLS baseline of every row: (fit, iterations per row).");
}

}  // namespace quagga::bindings
