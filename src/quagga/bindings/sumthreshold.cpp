// Copyright 2026 The quagga Authors
//
// Bindings: SumThreshold passes and the scale-invariant rank (SIR) operator.

#include "quagga/filters/sumthreshold.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>

#include "quagga/bindings/bindings.hpp"
#include "quagga/bindings/convert.hpp"
#include "quagga/filters/sir.hpp"

namespace quagga::bindings {

namespace {

View2D<const std::uint8_t> MaskView(const CArray2D<const bool>& m) {
  return {reinterpret_cast<const std::uint8_t*>(m.data()),
          static_cast<Index>(m.shape(0)), static_cast<Index>(m.shape(1))};
}

template <typename T>
void BindSumthresholdFor(nb::module_& m) {
  m.def(
      "sumthreshold_pass",
      [](const CArray2D<const T>& x, const CArray2D<const bool>& mask, int axis,
         Index window, double chi, bool absolute, int nthreads) {
        const std::size_t nr = x.shape(0), nc = x.shape(1);
        if (mask.shape(0) != nr || mask.shape(1) != nc) {
          throw std::invalid_argument("mask shape does not match data");
        }
        auto out = NewArray<bool, 2>({nr, nc});
        std::int64_t added = 0;
        {
          nb::gil_scoped_release release;
          SumThresholdOptions o{window, chi, absolute};
          added = SumthresholdPass(View(x), MaskView(mask).data,
                                   reinterpret_cast<std::uint8_t*>(out.data()),
                                   CheckAxis(axis), o, nthreads);
        }
        return nb::make_tuple(out, added);
      },
      nb::arg("x").noconvert(), nb::arg("mask").noconvert(), nb::arg("axis"),
      nb::arg("window"), nb::arg("chi"), nb::arg("absolute"),
      nb::arg("nthreads"),
      "One SumThreshold pass: (mask | windows whose unflagged sum > chi * "
      "count, number "
      "newly flagged).");
}

}  // namespace

void BindSumthreshold(nb::module_& m) {
  BindSumthresholdFor<float>(m);
  BindSumthresholdFor<double>(m);

  m.def(
      "sir",
      [](const CArray2D<const bool>& mask, double eta, int axis, int nthreads) {
        auto out = NewArray<bool, 2>({mask.shape(0), mask.shape(1)});
        {
          nb::gil_scoped_release release;
          Sir(MaskView(mask), eta, CheckAxis(axis),
              reinterpret_cast<std::uint8_t*>(out.data()), nthreads);
        }
        return out;
      },
      nb::arg("mask").noconvert(), nb::arg("eta"), nb::arg("axis"),
      nb::arg("nthreads"), "Scale-invariant rank operator along one axis.");
}

}  // namespace quagga::bindings
