// Copyright 2026 The quagga Authors
//
// Registration functions, one per source file in this directory, called from
// module.cpp.

#ifndef QUAGGA_BINDINGS_BINDINGS_HPP_
#define QUAGGA_BINDINGS_BINDINGS_HPP_

#include <nanobind/nanobind.h>

namespace quagga::bindings {

void BindFft(nanobind::module_& m);
void BindFilters(nanobind::module_& m);
void BindFilters1d(nanobind::module_& m);
void BindFitters(nanobind::module_& m);
void BindMasks(nanobind::module_& m);
void BindRuntime(nanobind::module_& m);
void BindStats(nanobind::module_& m);
void BindSumthreshold(nanobind::module_& m);

}  // namespace quagga::bindings

#endif  // QUAGGA_BINDINGS_BINDINGS_HPP_
