// Bindings: batched real FFTs along time or frequency (pocketfft).
#include <nanobind/stl/complex.h>

#include <complex>
#include <cstdint>

#include "quagga/bindings/convert.hpp"
#include "quagga/fft/rfft.hpp"

namespace quagga::bindings {

  namespace {

    template <class T, class R> void bind_rfft_t(nb::module_& m, const char* name) {
      m.def(
          name,
          [](CArray2D<const T> x, int axis, int nthreads) {
            check_axis(axis);
            const std::size_t nr = x.shape(0), nc = x.shape(1);
            const std::size_t rows
                = axis == 0 ? static_cast<std::size_t>(rfft_len(static_cast<index_t>(nr))) : nr;
            const std::size_t cols
                = axis == 1 ? static_cast<std::size_t>(rfft_len(static_cast<index_t>(nc))) : nc;
            auto out = new_array<std::complex<R>, 2>({rows, cols});
            {
              nb::gil_scoped_release release;
              rfft<R, T>(view(x), axis, out.data(), nthreads);
            }
            return out;
          },
          nb::arg("x").noconvert(), nb::arg("axis"), nb::arg("nthreads"),
          "Real FFT of every lane along axis (numpy.fft.rfft).");
    }

    template <class R> void bind_irfft_t(nb::module_& m) {
      m.def(
          "irfft",
          [](CArray2D<const std::complex<R>> f, index_t n, int axis, int nthreads) {
            check_axis(axis);
            const std::size_t nr = f.shape(0), nc = f.shape(1);
            const std::size_t rows = axis == 0 ? static_cast<std::size_t>(n) : nr;
            const std::size_t cols = axis == 1 ? static_cast<std::size_t>(n) : nc;
            if (n < 1) throw std::invalid_argument("n must be >= 1");
            auto out = new_array<R, 2>({rows, cols});
            {
              nb::gil_scoped_release release;
              irfft<R>(f.data(), static_cast<index_t>(nr), static_cast<index_t>(nc), axis, n,
                       out.data(), nthreads);
            }
            return out;
          },
          nb::arg("f").noconvert(), nb::arg("n"), nb::arg("axis"), nb::arg("nthreads"),
          "Inverse real FFT along axis with n outputs (numpy.fft.irfft).");
    }

    template <class T> void bind_rfft_both(nb::module_& m) {
      bind_rfft_t<T, float>(m, "rfft32");
      bind_rfft_t<T, double>(m, "rfft64");
    }

  }  // namespace

  void bind_fft(nb::module_& m) {
    bind_rfft_both<std::uint8_t>(m);
    bind_rfft_both<std::uint16_t>(m);
    bind_rfft_both<float>(m);
    bind_rfft_both<double>(m);
    bind_irfft_t<float>(m);
    bind_irfft_t<double>(m);
  }

}  // namespace quagga::bindings
