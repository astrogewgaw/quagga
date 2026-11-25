// Bindings: moments, order statistics, decimation, Savitzky–Golay coefficients.
#include <nanobind/stl/tuple.h>

#include <cstdint>
#include <vector>

#include "common.hpp"
#include "quagga/stats/decimate.hpp"
#include "quagga/stats/moments.hpp"
#include "quagga/stats/savgol.hpp"
#include "quagga/stats/select.hpp"

namespace quagga::bindings {

  namespace {

    template <class T> void bind_stats_t(nb::module_& m) {
      m.def(
          "moments",
          [](CArray2D<const T> x, MaskArg mask, int axis, double ddof, int nthreads) {
            const std::uint8_t* mp = mask_ptr(mask, x.shape(0), x.shape(1));
            check_axis(axis);
            const std::size_t n = axis == 0 ? x.shape(1) : x.shape(0);
            auto count = new_array<double, 1>({n}), mean = new_array<double, 1>({n}),
                 var = new_array<double, 1>({n}), skew = new_array<double, 1>({n}),
                 kurt = new_array<double, 1>({n}), lag1 = new_array<double, 1>({n});
            MomentsOut o{count.data(), mean.data(), var.data(),
                         skew.data(),  kurt.data(), axis == 0 ? lag1.data() : nullptr};
            {
              nb::gil_scoped_release release;
              if (axis == 0) {
                column_moments(view(x), mp, ddof, o, nthreads);
              } else {
                row_moments(view(x), mp, ddof, o, nthreads);
              }
            }
            return nb::make_tuple(count, mean, var, skew, kurt,
                                  axis == 0 ? nb::object(nb::cast(lag1)) : nb::none());
          },
          nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(), nb::arg("axis"),
          nb::arg("ddof"), nb::arg("nthreads"),
          "(count, mean, var, skew, kurt, lag1|None) along axis.");

      m.def(
          "quantiles",
          [](CArray2D<const T> x, MaskArg mask, int axis, CArray1D<const double> qs, int nthreads) {
            const std::uint8_t* mp = mask_ptr(mask, x.shape(0), x.shape(1));
            check_axis(axis);
            const std::size_t n = axis == 0 ? x.shape(1) : x.shape(0);
            auto out = new_array<double, 2>({qs.shape(0), n});
            {
              nb::gil_scoped_release release;
              quantiles(view(x), mp, axis, qs.data(), static_cast<index_t>(qs.shape(0)), out.data(),
                        nthreads);
            }
            return out;
          },
          nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(), nb::arg("axis"),
          nb::arg("qs").noconvert(), nb::arg("nthreads"),
          "Quantiles (sorted qs in [0, 1]) along axis; shape (len(qs), nlanes).");

      m.def(
          "mad",
          [](CArray2D<const T> x, MaskArg mask, int axis, double scale, int nthreads) {
            const std::uint8_t* mp = mask_ptr(mask, x.shape(0), x.shape(1));
            check_axis(axis);
            const std::size_t n = axis == 0 ? x.shape(1) : x.shape(0);
            auto out = new_array<double, 1>({n});
            auto center = new_array<double, 1>({n});
            {
              nb::gil_scoped_release release;
              mad(view(x), mp, axis, scale, out.data(), center.data(), nthreads);
            }
            return nb::make_tuple(out, center);
          },
          nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(), nb::arg("axis"),
          nb::arg("scale"), nb::arg("nthreads"), "(mad * scale, median) along axis.");

      m.def(
          "decimate",
          [](CArray2D<const T> x, int axis, index_t factor, bool mean, bool partial, int nthreads) {
            check_axis(axis);
            if (factor < 1) throw std::invalid_argument("factor must be >= 1");
            std::size_t rows = x.shape(0), cols = x.shape(1);
            if (axis == 0) {
              rows = static_cast<std::size_t>(
                  decimated_length(static_cast<index_t>(rows), factor, partial));
            } else {
              cols = static_cast<std::size_t>(
                  decimated_length(static_cast<index_t>(cols), factor, partial));
            }
            auto out = new_array<float, 2>({rows, cols});
            {
              nb::gil_scoped_release release;
              decimate(view(x), axis, factor, mean, partial, out.data(), nthreads);
            }
            return out;
          },
          nb::arg("x").noconvert(), nb::arg("axis"), nb::arg("factor"), nb::arg("mean"),
          nb::arg("partial"), nb::arg("nthreads"),
          "Block mean/sum of `factor` samples along axis.");
    }

  }  // namespace

  void bind_stats(nb::module_& m) {
    bind_stats_t<std::uint8_t>(m);
    bind_stats_t<std::uint16_t>(m);
    bind_stats_t<float>(m);

    m.def(
        "savgol_coeffs",
        [](index_t window, int polyorder, int deriv, double delta, index_t pos) {
          const std::vector<double> c = savgol_coeffs(window, polyorder, deriv, delta, pos);
          auto out = new_array<double, 1>({c.size()});
          for (std::size_t i = 0; i < c.size(); ++i) out.data()[i] = c[i];
          return out;
        },
        nb::arg("window"), nb::arg("polyorder"), nb::arg("deriv") = 0, nb::arg("delta") = 1.0,
        nb::arg("pos") = -1,
        "Savitzky-Golay correlation weights (scipy savgol_coeffs, use='dot').");
  }

}  // namespace quagga::bindings
