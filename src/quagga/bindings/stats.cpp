// Copyright 2026 The quagga Authors
//
// Bindings: moments, order statistics, decimation, Savitzky–Golay coefficients.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <cstdint>
#include <vector>

#include "quagga/bindings/bindings.hpp"
#include "quagga/bindings/convert.hpp"
#include "quagga/statistics/decimate.hpp"
#include "quagga/statistics/moments.hpp"
#include "quagga/statistics/savgol.hpp"
#include "quagga/statistics/select.hpp"

namespace quagga::bindings {

namespace {

template <typename T>
void BindStatsFor(nb::module_& m) {
  m.def(
      "moments",
      [](const CArray2D<const T>& x, const MaskArg& mask, int axis, double ddof,
         int nthreads) {
        const std::uint8_t* mp = MaskPtr(mask, x.shape(0), x.shape(1));
        CheckAxis(axis);
        const std::size_t n = axis == 0 ? x.shape(1) : x.shape(0);
        auto count = NewArray<double, 1>({n}), mean = NewArray<double, 1>({n}),
             var = NewArray<double, 1>({n}), skew = NewArray<double, 1>({n}),
             kurt = NewArray<double, 1>({n}), lag1 = NewArray<double, 1>({n});
        MomentsOut o{count.data(), mean.data(), var.data(),
                     skew.data(),  kurt.data(), lag1.data()};
        {
          nb::gil_scoped_release release;
          if (axis == 0) {
            ColumnMoments(View(x), mp, ddof, o, nthreads);
          } else {
            RowMoments(View(x), mp, ddof, o, nthreads);
          }
        }
        return nb::make_tuple(count, mean, var, skew, kurt, lag1);
      },
      nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
      nb::arg("axis"), nb::arg("ddof"), nb::arg("nthreads"),
      "(count, mean, var, skew, kurt, lag1) along axis.");

  m.def(
      "quantiles",
      [](const CArray2D<const T>& x, const MaskArg& mask, int axis,
         const CArray1D<const double>& qs, int nthreads) {
        const std::uint8_t* mp = MaskPtr(mask, x.shape(0), x.shape(1));
        CheckAxis(axis);
        const std::size_t n = axis == 0 ? x.shape(1) : x.shape(0);
        auto out = NewArray<double, 2>({qs.shape(0), n});
        {
          nb::gil_scoped_release release;
          Quantiles(View(x), mp, axis, qs.data(),
                    static_cast<Index>(qs.shape(0)), out.data(), nthreads);
        }
        return out;
      },
      nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
      nb::arg("axis"), nb::arg("qs").noconvert(), nb::arg("nthreads"),
      "Quantiles (sorted qs in [0, 1]) along axis; shape (len(qs), nlanes).");

  m.def(
      "mad",
      [](const CArray2D<const T>& x, const MaskArg& mask, int axis,
         double scale, int nthreads) {
        const std::uint8_t* mp = MaskPtr(mask, x.shape(0), x.shape(1));
        CheckAxis(axis);
        const std::size_t n = axis == 0 ? x.shape(1) : x.shape(0);
        auto out = NewArray<double, 1>({n});
        auto center = NewArray<double, 1>({n});
        {
          nb::gil_scoped_release release;
          Mad(View(x), mp, axis, scale, out.data(), center.data(), nthreads);
        }
        return nb::make_tuple(out, center);
      },
      nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
      nb::arg("axis"), nb::arg("scale"), nb::arg("nthreads"),
      "(mad * scale, median) along axis.");

  m.def(
      "decimate",
      [](const CArray2D<const T>& x, int axis, Index factor, bool mean,
         bool partial, int nthreads) {
        CheckAxis(axis);
        if (factor < 1) throw std::invalid_argument("factor must be >= 1");
        std::size_t rows = x.shape(0), cols = x.shape(1);
        if (axis == 0) {
          rows = static_cast<std::size_t>(
              DecimatedLength(static_cast<Index>(rows), factor, partial));
        } else {
          cols = static_cast<std::size_t>(
              DecimatedLength(static_cast<Index>(cols), factor, partial));
        }
        auto out = NewArray<float, 2>({rows, cols});
        {
          nb::gil_scoped_release release;
          Decimate(View(x), axis, factor, mean, partial, out.data(), nthreads);
        }
        return out;
      },
      nb::arg("x").noconvert(), nb::arg("axis"), nb::arg("factor"),
      nb::arg("mean"), nb::arg("partial"), nb::arg("nthreads"),
      "Block mean/sum of `factor` samples along axis.");
}

}  // namespace

void BindStats(nb::module_& m) {
  BindStatsFor<std::uint8_t>(m);
  BindStatsFor<std::uint16_t>(m);
  BindStatsFor<float>(m);

  m.def(
      "savgol_coeffs",
      [](Index window, int polyorder, int deriv, double delta, Index pos) {
        const std::vector<double> c =
            SavgolCoeffs(window, polyorder, deriv, delta, pos);
        auto out = NewArray<double, 1>({c.size()});
        for (std::size_t i = 0; i < c.size(); ++i) out.data()[i] = c[i];
        return out;
      },
      nb::arg("window"), nb::arg("polyorder"), nb::arg("deriv") = 0,
      nb::arg("delta") = 1.0, nb::arg("pos") = -1,
      "Savitzky-Golay correlation weights (scipy savgol_coeffs, use='dot').");
}

}  // namespace quagga::bindings
