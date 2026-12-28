// Copyright 2026 The quagga Authors
//
// Instantiates the moments kernels for QUAGGA_ARCH. Compiled once per SIMD
// target by quagga_add_simd_kernels(); never compile this file directly.
#ifndef QUAGGA_ARCH
#error "moments.inst.cpp must be compiled via quagga_add_simd_kernels()"
#endif

#include "quagga/statistics/moments.hpp"

namespace quagga::kernels {
QUAGGA_MOMENTS_KERNELS(, QUAGGA_ARCH)
}  // namespace quagga::kernels
