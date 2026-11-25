// Shared helpers for the nanobind bindings.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace quagga::bindings {

namespace nb = nanobind;

template <class T>
using CArray1D = nb::ndarray<T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <class T>
using CArray2D = nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// One function per binding file; called from module.cpp.
void bind_runtime(nb::module_& m);

} // namespace quagga::bindings
