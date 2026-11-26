// Runtime queries and settings (SIMD target selection, threading).
//
// Implemented in src/cpp/runtime/runtime.cpp, which is compiled with baseline
// flags. Kernel code compiled for a specific SIMD target must not call these.
#pragma once

#include <string>
#include <vector>

namespace quagga {

  // ---- SIMD ---------------------------------------------------------------
  namespace simd {

    // Targets compiled into this build, best first (e.g. avx512, avx2, sse4_2, sse2).
    std::vector<std::string> compiled_targets();
    // Compiled targets that the running CPU supports, best first.
    std::vector<std::string> available_targets();
    // Target currently used by dispatch.
    std::string active_target();
    // Force a target by name, or "auto" for the best available one.
    // Throws std::invalid_argument if unknown or unsupported by this CPU.
    void set_target(const std::string& name);
    // Index (into compiled_targets()) of the active target.
    int active_index() noexcept;

  }  // namespace simd

  // ---- Threading ----------------------------------------------------------
  bool openmp_enabled() noexcept;
  // OpenMP version macro value (e.g. 201511), or 0 without OpenMP.
  int openmp_version() noexcept;
  // Default number of threads (omp_get_max_threads(), or 1 without OpenMP).
  int max_threads() noexcept;
  // Resolve a user `nthreads` argument: <= 0 means "default".
  int resolve_threads(int nthreads) noexcept;

  // ---- Build --------------------------------------------------------------
  std::string version();
  std::string compiler();

}  // namespace quagga
