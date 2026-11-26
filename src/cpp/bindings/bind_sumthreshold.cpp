// Bindings: SumThreshold passes and the scale-invariant rank (SIR) operator.
#include <cstdint>

#include "common.hpp"
#include "quagga/filters/sumthreshold.hpp"

namespace quagga::bindings {

  namespace {

    View2D<const std::uint8_t> mask_view(const CArray2D<const bool>& m) {
      return {reinterpret_cast<const std::uint8_t*>(m.data()), static_cast<index_t>(m.shape(0)),
              static_cast<index_t>(m.shape(1))};
    }

    template <class T> void bind_sumthreshold_t(nb::module_& m) {
      m.def(
          "sumthreshold_pass",
          [](CArray2D<const T> x, CArray2D<const bool> mask, int axis, index_t window, double chi,
             bool absolute, bool skip_last, int nthreads) {
            const std::size_t nr = x.shape(0), nc = x.shape(1);
            if (mask.shape(0) != nr || mask.shape(1) != nc)
              throw std::invalid_argument("mask shape does not match data");
            auto out = new_array<bool, 2>({nr, nc});
            std::int64_t added = 0;
            {
              nb::gil_scoped_release release;
              SumThresholdOptions o{window, chi, absolute, skip_last};
              added = sumthreshold_pass(view(x), mask_view(mask).data,
                                        reinterpret_cast<std::uint8_t*>(out.data()),
                                        check_axis(axis), o, nthreads);
            }
            return nb::make_tuple(out, added);
          },
          nb::arg("x").noconvert(), nb::arg("mask").noconvert(), nb::arg("axis"), nb::arg("window"),
          nb::arg("chi"), nb::arg("absolute"), nb::arg("skip_last"), nb::arg("nthreads"),
          "One SumThreshold pass: (mask | windows whose unflagged sum > chi * count, number "
          "newly flagged).");
    }

  }  // namespace

  void bind_sumthreshold(nb::module_& m) {
    bind_sumthreshold_t<float>(m);
    bind_sumthreshold_t<double>(m);

    m.def(
        "sir",
        [](CArray2D<const bool> mask, double eta, int axis, int nthreads) {
          auto out = new_array<bool, 2>({mask.shape(0), mask.shape(1)});
          {
            nb::gil_scoped_release release;
            sir(mask_view(mask), eta, check_axis(axis), reinterpret_cast<std::uint8_t*>(out.data()),
                nthreads);
          }
          return out;
        },
        nb::arg("mask").noconvert(), nb::arg("eta"), nb::arg("axis"), nb::arg("nthreads"),
        "Scale-invariant rank operator along one axis.");
  }

}  // namespace quagga::bindings
