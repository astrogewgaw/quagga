// Copyright 2026 The quagga Authors
//
// Runtime queries and settings (SIMD target selection, threading).
//
// Implemented in runtime.cpp, which is compiled with baseline
// flags. Kernel code compiled for a specific SIMD target must not call these.

#ifndef QUAGGA_BASE_RUNTIME_HPP_
#define QUAGGA_BASE_RUNTIME_HPP_

#include <string>
#include <vector>

namespace quagga {

// ---- SIMD ---------------------------------------------------------------
namespace simd {

// Targets compiled into this build, best first (e.g. avx512, avx2, sse4_2,
// sse2).
std::vector<std::string> CompiledTargets();
// Compiled targets that the running CPU supports, best first.
std::vector<std::string> AvailableTargets();
// Target currently used by dispatch.
std::string ActiveTarget();
// Force a target by name, or "auto" for the best available one.
// Throws std::invalid_argument if unknown or unsupported by this CPU.
void SetTarget(const std::string& name);
// Index (into CompiledTargets()) of the active target.
int ActiveIndex() noexcept;

}  // namespace simd

// ---- Threading ----------------------------------------------------------
bool OpenmpEnabled() noexcept;
// OpenMP version macro value (e.g. 201511), or 0 without OpenMP.
int OpenmpVersion() noexcept;
// Default number of threads (omp_get_max_threads(), or 1 without OpenMP).
int MaxThreads() noexcept;
// Resolve a user `nthreads` argument: <= 0 means "default".
int ResolveThreads(int nthreads) noexcept;

// ---- Build --------------------------------------------------------------
const char* Version();
std::string Compiler();

}  // namespace quagga

#endif  // QUAGGA_BASE_RUNTIME_HPP_
