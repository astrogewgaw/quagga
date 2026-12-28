// Copyright 2026 The quagga Authors
//
// Runtime support: SIMD target selection and threading queries.
// Compiled with baseline flags only.
#include "quagga/base/runtime.hpp"

#include <array>
#include <atomic>
#include <stdexcept>
#include <string>
#include <vector>

#include "quagga/base/simd.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

#ifndef QUAGGA_VERSION
#define QUAGGA_VERSION "unknown"
#endif

namespace quagga {
namespace simd {
namespace {

constexpr std::array<const char*, kNumTargets> kNames{QUAGGA_ARCH_NAMES};

template <typename... Archs>
std::array<bool, sizeof...(Archs)> CpuSupport(xsimd::arch_list<Archs...>) {
  // Note: Arch::supported() reflects the flags of *this* TU (baseline), so
  // only the cpuid-based runtime check is meaningful here.
  const auto avail = xsimd::available_architectures();
  return {avail.has(Archs{})...};
}

const std::array<bool, kNumTargets>& Supported() {
  static const auto kSupported = CpuSupport(ArchList{});
  return kSupported;
}

int BestIndex() {
  const auto& s = Supported();
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (s[i]) return static_cast<int>(i);
  }
  // The last target is the platform baseline; use it regardless.
  return static_cast<int>(s.size()) - 1;
}

std::atomic<int>& Active() {
  static std::atomic<int> idx{BestIndex()};
  return idx;
}

}  // namespace

std::vector<std::string> CompiledTargets() {
  return {kNames.begin(), kNames.end()};
}

std::vector<std::string> AvailableTargets() {
  std::vector<std::string> out;
  const auto& s = Supported();
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (s[i]) out.emplace_back(kNames[i]);
  }
  return out;
}

std::string ActiveTarget() { return kNames[ActiveIndex()]; }

int ActiveIndex() noexcept { return Active().load(std::memory_order_relaxed); }

void SetTarget(const std::string& name) {
  if (name == "auto" || name.empty()) {
    Active().store(BestIndex(), std::memory_order_relaxed);
    return;
  }
  for (std::size_t i = 0; i < kNames.size(); ++i) {
    if (name == kNames[i]) {
      if (!Supported()[i]) {
        throw std::invalid_argument("SIMD target '" + name +
                                    "' is not supported by this CPU");
      }
      Active().store(static_cast<int>(i), std::memory_order_relaxed);
      return;
    }
  }
  std::string msg = "unknown SIMD target '" + name + "'; compiled targets:";
  for (const char* n : kNames) msg += std::string(" ") + n;
  throw std::invalid_argument(msg);
}

}  // namespace simd

bool OpenmpEnabled() noexcept {
#if defined(_OPENMP)
  return true;
#else
  return false;
#endif
}

int OpenmpVersion() noexcept {
#if defined(_OPENMP)
  return _OPENMP;
#else
  return 0;
#endif
}

int MaxThreads() noexcept {
#if defined(_OPENMP)
  return omp_get_max_threads();
#else
  return 1;
#endif
}

int ResolveThreads(int nthreads) noexcept {
#if defined(_OPENMP)
  return nthreads > 0 ? nthreads : omp_get_max_threads();
#else
  (void)nthreads;
  return 1;
#endif
}

const char* Version() { return QUAGGA_VERSION; }

std::string Compiler() {
#if defined(__clang__)
  return std::string("clang ") + __clang_version__;
#elif defined(__GNUC__)
  return std::string("gcc ") + __VERSION__;
#elif defined(_MSC_VER)
  return "msvc " QUAGGA_STRINGIFY(_MSC_FULL_VER);
#else
  return "unknown";
#endif
}

}  // namespace quagga
