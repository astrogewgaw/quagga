// Copyright 2026 The quagga Authors
//
// Bindings: correlate1d, MaskedCorrelate1d, running mean, running median.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <cstdint>
#include <string>

#include "quagga/base/edges.hpp"
#include "quagga/bindings/bindings.hpp"
#include "quagga/bindings/convert.hpp"
#include "quagga/statistics/filter1d.hpp"
#include "quagga/statistics/running_median.hpp"

namespace quagga::bindings {

namespace {

template <typename T>
void BindFilters1dFor(nb::module_& m) {
  m.def(
      "correlate1d",
      [](const CArray2D<const T>& x, int axis, const CArray1D<const float>& w,
         const std::string& mode, float cval, int nthreads) {
        CheckAxis(axis);
        const Edge edge = ParseEdge(mode);
        auto out = NewArray<float, 2>({x.shape(0), x.shape(1)});
        {
          nb::gil_scoped_release release;
          Correlate1d(View(x), axis, w.data(), static_cast<Index>(w.shape(0)),
                      edge, cval, out.data(), static_cast<Index>(x.shape(1)),
                      nthreads);
        }
        return out;
      },
      nb::arg("x").noconvert(), nb::arg("axis"), nb::arg("weights").noconvert(),
      nb::arg("mode"), nb::arg("cval"), nb::arg("nthreads"),
      "Correlate with 1-D weights along axis (float32 output).");

  m.def(
      "running_mean",
      [](const CArray2D<const T>& x, const MaskArg& mask, int axis,
         Index window, const std::string& mode, float cval, int nthreads) {
        const std::uint8_t* mp = MaskPtr(mask, x.shape(0), x.shape(1));
        CheckAxis(axis);
        const Edge edge = ParseEdge(mode);
        auto out = NewArray<float, 2>({x.shape(0), x.shape(1)});
        {
          nb::gil_scoped_release release;
          RunningMean(View(x), mp, axis, window, edge, cval, out.data(),
                      static_cast<Index>(x.shape(1)), nthreads);
        }
        return out;
      },
      nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
      nb::arg("axis"), nb::arg("window"), nb::arg("mode"), nb::arg("cval"),
      nb::arg("nthreads"),
      "NaN/mask-aware running mean along axis (float32 output).");

  m.def(
      "running_median",
      [](const CArray2D<const T>& x, const MaskArg& mask, int axis,
         Index window, const std::string& mode, float cval, int nthreads) {
        const std::uint8_t* mp = MaskPtr(mask, x.shape(0), x.shape(1));
        CheckAxis(axis);
        const Edge edge = ParseEdge(mode);
        auto out = NewArray<float, 2>({x.shape(0), x.shape(1)});
        {
          nb::gil_scoped_release release;
          RunningMedian(View(x), mp, axis, window, edge, cval, out.data(),
                        static_cast<Index>(x.shape(1)), nthreads);
        }
        return out;
      },
      nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
      nb::arg("axis"), nb::arg("window"), nb::arg("mode"), nb::arg("cval"),
      nb::arg("nthreads"),
      "NaN/mask-aware running median along axis (float32 output).");

  m.def(
      "masked_correlate1d",
      [](const CArray2D<const T>& x, const MaskArg& mask, int axis,
         const CArray1D<const float>& w, int nthreads) {
        const std::uint8_t* mp = MaskPtr(mask, x.shape(0), x.shape(1));
        CheckAxis(axis);
        auto out = NewArray<float, 2>({x.shape(0), x.shape(1)});
        {
          nb::gil_scoped_release release;
          MaskedCorrelate1d(View(x), mp, axis, w.data(),
                            static_cast<Index>(w.shape(0)), out.data(),
                            static_cast<Index>(x.shape(1)), nthreads);
        }
        return out;
      },
      nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
      nb::arg("axis"), nb::arg("weights").noconvert(), nb::arg("nthreads"),
      "Normalised correlation over valid samples (NaN where the centre is "
      "invalid).");
}

}  // namespace

void BindFilters1d(nb::module_& m) {
  BindFilters1dFor<std::uint8_t>(m);
  BindFilters1dFor<std::uint16_t>(m);
  BindFilters1dFor<float>(m);
}

}  // namespace quagga::bindings
