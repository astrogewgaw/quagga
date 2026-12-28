// Bindings: bandpass fitters (arPLS).
#include <nanobind/stl/tuple.h>

#include <cstdint>

#include "quagga/bindings/convert.hpp"
#include "quagga/filters/arpls.hpp"

namespace quagga::bindings {

  void bind_fitters(nb::module_& m) {
    m.def(
        "arpls",
        [](CArray2D<const double> y, MaskArg mask, double lam, double ratio, int itermax,
           int nthreads) {
          const std::size_t nl = y.shape(0), n = y.shape(1);
          const std::uint8_t* mp = mask_ptr(mask, nl, n);
          auto z = new_array<double, 2>({nl, n});
          auto it = new_array<std::int32_t, 1>({nl});
          {
            nb::gil_scoped_release release;
            ArplsOptions o{lam, ratio, itermax};
            arpls(y.data(), mp, static_cast<index_t>(nl), static_cast<index_t>(n), o, z.data(),
                  it.data(), nthreads);
          }
          return nb::make_tuple(z, it);
        },
        nb::arg("y").noconvert(), nb::arg("mask").none().noconvert(), nb::arg("lam"),
        nb::arg("ratio"), nb::arg("itermax"), nb::arg("nthreads"),
        "arPLS baseline of every row: (fit, iterations per row).");
  }

}  // namespace quagga::bindings
