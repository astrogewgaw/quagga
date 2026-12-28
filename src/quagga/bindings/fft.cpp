// Copyright 2026 The quagga Authors
//
// Bindings: batched real FFTs along time or frequency (pocketfft).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/complex.h>

#include <complex>
#include <cstdint>

#include "quagga/bindings/bindings.hpp"
#include "quagga/bindings/convert.hpp"
#include "quagga/fft/rfft.hpp"

namespace quagga::bindings {

namespace {

template <typename T, typename R>
void BindRfftFor(nb::module_& m, const char* name) {
  m.def(
      name,
      [](const CArray2D<const T>& x, int axis, int nthreads) {
        CheckAxis(axis);
        const std::size_t nr = x.shape(0), nc = x.shape(1);
        const std::size_t rows =
            axis == 0
                ? static_cast<std::size_t>(RfftLen(static_cast<Index>(nr)))
                : nr;
        const std::size_t cols =
            axis == 1
                ? static_cast<std::size_t>(RfftLen(static_cast<Index>(nc)))
                : nc;
        auto out = NewArray<std::complex<R>, 2>({rows, cols});
        {
          nb::gil_scoped_release release;
          Rfft<R, T>(View(x), axis, out.data(), nthreads);
        }
        return out;
      },
      nb::arg("x").noconvert(), nb::arg("axis"), nb::arg("nthreads"),
      "Real FFT of every lane along axis (numpy.fft.rfft).");
}

template <typename R>
void BindIrfftFor(nb::module_& m) {
  m.def(
      "irfft",
      [](const CArray2D<const std::complex<R>>& f, Index n, int axis,
         int nthreads) {
        CheckAxis(axis);
        const std::size_t nr = f.shape(0), nc = f.shape(1);
        const std::size_t rows = axis == 0 ? static_cast<std::size_t>(n) : nr;
        const std::size_t cols = axis == 1 ? static_cast<std::size_t>(n) : nc;
        if (n < 1) throw std::invalid_argument("n must be >= 1");
        auto out = NewArray<R, 2>({rows, cols});
        {
          nb::gil_scoped_release release;
          Irfft<R>(f.data(), static_cast<Index>(nr), static_cast<Index>(nc),
                   axis, n, out.data(), nthreads);
        }
        return out;
      },
      nb::arg("f").noconvert(), nb::arg("n"), nb::arg("axis"),
      nb::arg("nthreads"),
      "Inverse real FFT along axis with n outputs (numpy.fft.irfft).");
}

template <typename T>
void BindRfftBoth(nb::module_& m) {
  BindRfftFor<T, float>(m, "rfft32");
  BindRfftFor<T, double>(m, "rfft64");
}

}  // namespace

void BindFft(nb::module_& m) {
  BindRfftBoth<std::uint8_t>(m);
  BindRfftBoth<std::uint16_t>(m);
  BindRfftBoth<float>(m);
  BindRfftBoth<double>(m);
  BindIrfftFor<float>(m);
  BindIrfftFor<double>(m);
}

}  // namespace quagga::bindings
