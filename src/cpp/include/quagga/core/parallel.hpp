// OpenMP helpers that compile away when OpenMP is disabled.
#pragma once

#include "quagga/core/config.hpp"

#if defined(_OPENMP)
#  include <omp.h>
#endif

// QUAGGA_OMP(parallel for num_threads(nt) schedule(static)) -> #pragma omp ...
#if defined(_OPENMP)
#  if defined(_MSC_VER) && !defined(__clang__)
#    define QUAGGA_OMP(...) __pragma(omp __VA_ARGS__)
#  else
#    define QUAGGA_OMP(...) _Pragma(QUAGGA_STRINGIFY(omp __VA_ARGS__))
#  endif
#else
#  define QUAGGA_OMP(...)
#endif

namespace quagga {

  inline int thread_id() noexcept {
#if defined(_OPENMP)
    return omp_get_thread_num();
#else
    return 0;
#endif
  }

}  // namespace quagga
