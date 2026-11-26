// Runtime support: SIMD target selection and threading queries.
// Compiled with baseline flags only.
#include "quagga/core/runtime.hpp"

#include <array>
#include <atomic>
#include <stdexcept>

#include "quagga/core/simd.hpp"

#if defined(_OPENMP)
#  include <omp.h>
#endif

#ifndef QUAGGA_VERSION
#  define QUAGGA_VERSION "unknown"
#endif

namespace quagga {
  namespace simd {
    namespace {

      constexpr std::array<const char*, n_targets> kNames{QUAGGA_ARCH_NAMES};

      template <class... Archs>
      std::array<bool, sizeof...(Archs)> cpu_support(xsimd::arch_list<Archs...>) {
        // Note: Arch::supported() reflects the flags of *this* TU (baseline), so
        // only the cpuid-based runtime check is meaningful here.
        const auto avail = xsimd::available_architectures();
        return {avail.has(Archs{})...};
      }

      const std::array<bool, n_targets>& supported() {
        static const auto s = cpu_support(arch_list{});
        return s;
      }

      int best_index() {
        const auto& s = supported();
        for (std::size_t i = 0; i < s.size(); ++i) {
          if (s[i]) return static_cast<int>(i);
        }
        // The last target is the platform baseline; use it regardless.
        return static_cast<int>(s.size()) - 1;
      }

      std::atomic<int>& active() {
        static std::atomic<int> idx{best_index()};
        return idx;
      }

    }  // namespace

    std::vector<std::string> compiled_targets() { return {kNames.begin(), kNames.end()}; }

    std::vector<std::string> available_targets() {
      std::vector<std::string> out;
      const auto& s = supported();
      for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i]) out.emplace_back(kNames[i]);
      }
      return out;
    }

    std::string active_target() { return kNames[active_index()]; }

    int active_index() noexcept { return active().load(std::memory_order_relaxed); }

    void set_target(const std::string& name) {
      if (name == "auto" || name.empty()) {
        active().store(best_index(), std::memory_order_relaxed);
        return;
      }
      for (std::size_t i = 0; i < kNames.size(); ++i) {
        if (name == kNames[i]) {
          if (!supported()[i]) {
            throw std::invalid_argument("SIMD target '" + name + "' is not supported by this CPU");
          }
          active().store(static_cast<int>(i), std::memory_order_relaxed);
          return;
        }
      }
      std::string msg = "unknown SIMD target '" + name + "'; compiled targets:";
      for (const char* n : kNames) msg += std::string(" ") + n;
      throw std::invalid_argument(msg);
    }

  }  // namespace simd

  bool openmp_enabled() noexcept {
#if defined(_OPENMP)
    return true;
#else
    return false;
#endif
  }

  int openmp_version() noexcept {
#if defined(_OPENMP)
    return _OPENMP;
#else
    return 0;
#endif
  }

  int max_threads() noexcept {
#if defined(_OPENMP)
    return omp_get_max_threads();
#else
    return 1;
#endif
  }

  int resolve_threads(int nthreads) noexcept {
#if defined(_OPENMP)
    return nthreads > 0 ? nthreads : omp_get_max_threads();
#else
    (void)nthreads;
    return 1;
#endif
  }

  std::string version() { return QUAGGA_VERSION; }

  std::string compiler() {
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
