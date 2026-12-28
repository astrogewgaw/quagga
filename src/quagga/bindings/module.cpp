// Copyright 2026 The quagga Authors
//
// The quagga._core extension module, wrapped by the Python modules in
// src/quagga.

#include <nanobind/nanobind.h>

#include "quagga/bindings/bindings.hpp"

NB_MODULE(_core, m) {
  m.doc() =
      "quagga C++ core (nanobind extension). Use the `quagga` package API.";
  quagga::bindings::BindRuntime(m);
  quagga::bindings::BindStats(m);
  quagga::bindings::BindFilters1d(m);
  quagga::bindings::BindMasks(m);
  quagga::bindings::BindFilters(m);
  quagga::bindings::BindSumthreshold(m);
  quagga::bindings::BindFft(m);
  quagga::bindings::BindFitters(m);
}
