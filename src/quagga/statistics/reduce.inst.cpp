// Copyright 2026 The quagga Authors
//
// Instantiates the reduce kernels for QUAGGA_ARCH. Compiled once per SIMD
// target by quagga_add_simd_kernels(); never compile this file directly.
#ifndef QUAGGA_ARCH
#error "reduce.inst.cpp must be compiled via quagga_add_simd_kernels()"
#endif

#include "quagga/statistics/reduce.hpp"

namespace quagga::kernels {
QUAGGA_REDUCE_KERNELS(, QUAGGA_ARCH)
}  // namespace quagga::kernels
