// Copyright 2026 The quagga Authors
//
// Instantiates the filter1d kernels for QUAGGA_ARCH. Compiled once per SIMD
// target by quagga_add_simd_kernels(); never compile this file directly.
#ifndef QUAGGA_ARCH
#error "filter1d.inst.cpp must be compiled via quagga_add_simd_kernels()"
#endif

#include "quagga/statistics/filter1d.hpp"

namespace quagga::kernels {
QUAGGA_FILTER1D_KERNELS(, QUAGGA_ARCH)
}  // namespace quagga::kernels
