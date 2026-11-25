// Basic portability macros and types shared by all quagga headers.
#pragma once

#include <cstddef>

#if defined(_MSC_VER) && !defined(__clang__)
#define QUAGGA_RESTRICT __restrict
#define QUAGGA_ALWAYS_INLINE __forceinline
#else
#define QUAGGA_RESTRICT __restrict__
#define QUAGGA_ALWAYS_INLINE inline __attribute__((always_inline))
#endif

#define QUAGGA_STRINGIFY_(x) #x
#define QUAGGA_STRINGIFY(x) QUAGGA_STRINGIFY_(x)

namespace quagga {

// Signed index type: OpenMP (and MSVC's OpenMP in particular) wants signed
// loop variables, and signed arithmetic vectorises at least as well.
using index_t = std::ptrdiff_t;

} // namespace quagga
