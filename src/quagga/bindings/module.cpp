#include "quagga/bindings/convert.hpp"

NB_MODULE(_core, m) {
  m.doc() = "quagga C++ core (nanobind extension). Use the `quagga` package API.";
  quagga::bindings::bind_runtime(m);
  quagga::bindings::bind_stats(m);
  quagga::bindings::bind_filters1d(m);
  quagga::bindings::bind_masks(m);
  quagga::bindings::bind_filters(m);
  quagga::bindings::bind_sumthreshold(m);
  quagga::bindings::bind_fft(m);
  quagga::bindings::bind_fitters(m);
}
