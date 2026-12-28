// Copyright 2026 The quagga Authors
//
// OpenMP helpers that compile away when OpenMP is disabled.

#ifndef QUAGGA_BASE_PARALLEL_HPP_
#define QUAGGA_BASE_PARALLEL_HPP_

#include "quagga/base/config.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

// QUAGGA_OMP(parallel num_threads(nt)) -> #pragma omp parallel num_threads(nt)
#if defined(_OPENMP)
#if defined(_MSC_VER) && !defined(__clang__)
#define QUAGGA_OMP(...) __pragma(omp __VA_ARGS__)
#else
#define QUAGGA_OMP(...) _Pragma(QUAGGA_STRINGIFY(omp __VA_ARGS__))
#endif
#else
#define QUAGGA_OMP(...)
#endif

// Loop constructs get their own macros: clang-format mis-parses a `for`
// keyword inside macro arguments and leaves the following lines unformatted.
//   QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
//   QUAGGA_OMP_FOR(schedule(static))  // inside a QUAGGA_OMP(parallel) region
#define QUAGGA_OMP_FOR(...) QUAGGA_OMP(for __VA_ARGS__)
#define QUAGGA_OMP_PARALLEL_FOR(...) QUAGGA_OMP(parallel for __VA_ARGS__)

namespace quagga {

inline int ThreadId() noexcept {
#if defined(_OPENMP)
  return omp_get_thread_num();
#else
  return 0;
#endif
}

}  // namespace quagga

#endif  // QUAGGA_BASE_PARALLEL_HPP_
