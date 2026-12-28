// Copyright 2026 The quagga Authors
//
// Basic portability macros and types shared by all quagga headers.

#ifndef QUAGGA_BASE_CONFIG_HPP_
#define QUAGGA_BASE_CONFIG_HPP_

#include <cstddef>
#include <type_traits>

#if defined(_MSC_VER) && !defined(__clang__)
#define QUAGGA_RESTRICT __restrict
#define QUAGGA_ALWAYS_INLINE __forceinline
#else
#define QUAGGA_RESTRICT __restrict__
#define QUAGGA_ALWAYS_INLINE inline __attribute__((always_inline))
#endif

#define QUAGGA_STRINGIFY_(x) #x
#define QUAGGA_STRINGIFY(x) QUAGGA_STRINGIFY_(x)

// `#pragma omp simd ...` vectorisation hint (works with -fopenmp or
// -fopenmp-simd; ignored by MSVC, whose OpenMP has no simd construct).
#if defined(_MSC_VER) && !defined(__clang__)
#define QUAGGA_SIMD(...)
#else
#define QUAGGA_SIMD(...) _Pragma(QUAGGA_STRINGIFY(omp simd __VA_ARGS__))
#endif

namespace quagga {

// Signed index type: OpenMP (and MSVC's OpenMP in particular) wants signed
// loop variables, and signed arithmetic vectorises at least as well.
using Index = std::ptrdiff_t;

// False for NaN (NaN marks bad samples). Safe in per-arch kernels.
template <typename T>
QUAGGA_ALWAYS_INLINE bool IsValid(T v) noexcept {
  if constexpr (std::is_floating_point_v<T>) {
    return v == v;  // no -ffast-math
  } else {
    (void)v;
    return true;
  }
}

// False for NaN and infinities, which a sliding sum could never drop again.
template <typename T>
QUAGGA_ALWAYS_INLINE bool IsFinite(T v) noexcept {
  return IsValid(static_cast<T>(v - v));
}

}  // namespace quagga

#endif  // QUAGGA_BASE_CONFIG_HPP_
