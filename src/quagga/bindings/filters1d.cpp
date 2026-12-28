// Bindings: correlate1d, masked_correlate1d, running mean, running median.
#include <nanobind/stl/string.h>

#include <cstdint>
#include <string>

#include "quagga/bindings/convert.hpp"
#include "quagga/base/edges.hpp"
#include "quagga/statistics/filter1d.hpp"
#include "quagga/statistics/running_median.hpp"

namespace quagga::bindings {

  namespace {

    template <class T> void bind_filters1d_t(nb::module_& m) {
      m.def(
          "correlate1d",
          [](CArray2D<const T> x, int axis, CArray1D<const float> w, const std::string& mode,
             float cval, int nthreads) {
            check_axis(axis);
            const Edge edge = parse_edge(mode);
            auto out = new_array<float, 2>({x.shape(0), x.shape(1)});
            {
              nb::gil_scoped_release release;
              correlate1d(view(x), axis, w.data(), static_cast<index_t>(w.shape(0)), edge, cval,
                          out.data(), static_cast<index_t>(x.shape(1)), nthreads);
            }
            return out;
          },
          nb::arg("x").noconvert(), nb::arg("axis"), nb::arg("weights").noconvert(),
          nb::arg("mode"), nb::arg("cval"), nb::arg("nthreads"),
          "Correlate with 1-D weights along axis (float32 output).");

      m.def(
          "running_mean",
          [](CArray2D<const T> x, MaskArg mask, int axis, index_t window, const std::string& mode,
             float cval, int nthreads) {
            const std::uint8_t* mp = mask_ptr(mask, x.shape(0), x.shape(1));
            check_axis(axis);
            const Edge edge = parse_edge(mode);
            auto out = new_array<float, 2>({x.shape(0), x.shape(1)});
            {
              nb::gil_scoped_release release;
              running_mean(view(x), mp, axis, window, edge, cval, out.data(),
                           static_cast<index_t>(x.shape(1)), nthreads);
            }
            return out;
          },
          nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(), nb::arg("axis"),
          nb::arg("window"), nb::arg("mode"), nb::arg("cval"), nb::arg("nthreads"),
          "NaN/mask-aware running mean along axis (float32 output).");

      m.def(
          "running_median",
          [](CArray2D<const T> x, MaskArg mask, int axis, index_t window, const std::string& mode,
             float cval, int nthreads) {
            const std::uint8_t* mp = mask_ptr(mask, x.shape(0), x.shape(1));
            check_axis(axis);
            const Edge edge = parse_edge(mode);
            auto out = new_array<float, 2>({x.shape(0), x.shape(1)});
            {
              nb::gil_scoped_release release;
              running_median(view(x), mp, axis, window, edge, cval, out.data(),
                             static_cast<index_t>(x.shape(1)), nthreads);
            }
            return out;
          },
          nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(), nb::arg("axis"),
          nb::arg("window"), nb::arg("mode"), nb::arg("cval"), nb::arg("nthreads"),
          "NaN/mask-aware running median along axis (float32 output).");

      m.def(
          "masked_correlate1d",
          [](CArray2D<const T> x, MaskArg mask, int axis, CArray1D<const float> w, int nthreads) {
            const std::uint8_t* mp = mask_ptr(mask, x.shape(0), x.shape(1));
            check_axis(axis);
            auto out = new_array<float, 2>({x.shape(0), x.shape(1)});
            {
              nb::gil_scoped_release release;
              masked_correlate1d(view(x), mp, axis, w.data(), static_cast<index_t>(w.shape(0)),
                                 out.data(), static_cast<index_t>(x.shape(1)), nthreads);
            }
            return out;
          },
          nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(), nb::arg("axis"),
          nb::arg("weights").noconvert(), nb::arg("nthreads"),
          "Normalised correlation over valid samples (NaN where the centre is invalid).");
    }

  }  // namespace

  void bind_filters1d(nb::module_& m) {
    bind_filters1d_t<std::uint8_t>(m);
    bind_filters1d_t<std::uint16_t>(m);
    bind_filters1d_t<float>(m);
  }

}  // namespace quagga::bindings
