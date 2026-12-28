// Copyright 2026 The quagga Authors
//
// SIMD abstraction (xsimd) and runtime dispatch.
//
// How kernels are written
// -----------------------
// A kernel is a functor whose call operator is templated on the xsimd
// architecture tag and defined *out of class* (in-class definitions are
// implicitly inline and defeat `extern template`):
//
//     struct MyKernel {
//         template <typename Arch>
//         void operator()(Arch, const float* x, Index n) const;
//     };
//     template <typename Arch>
//     void MyKernel::operator()(Arch, const float* x, Index n) const { ... }
//
// The header then declares, via a family macro, one `extern template` per
// compiled target (QUAGGA_FOR_EACH_ARCH), and the family's
// `src/quagga/<area>/<family>.inst.cpp` instantiates it for QUAGGA_ARCH. CMake
// compiles that file once per target with the target's flags.
//
// Rules for code compiled per target (see CLAUDE.md, "SIMD"):
//  * Everything called from a per-arch kernel must be a template on Arch or
//    QUAGGA_ALWAYS_INLINE / xsimd (always-inline). Non-template inline helpers
//    and STL algorithm instantiations (std::sort, std::nth_element, ...) get
//    emitted in several TUs with different -m flags and the linker keeps an
//    arbitrary copy -> illegal-instruction crashes on older CPUs.
//  * Public (dispatching) wrappers go inside `#ifndef QUAGGA_ARCH` so that
//    they are never compiled with target-specific flags.

#ifndef QUAGGA_BASE_SIMD_HPP_
#define QUAGGA_BASE_SIMD_HPP_

#include <cstddef>
#include <type_traits>
#include <utility>
#include <xsimd/xsimd.hpp>

#include "quagga/base/config.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/simd_targets.hpp"  // generated: QUAGGA_FOR_EACH_ARCH, QUAGGA_ARCH_LIST

namespace quagga::simd {

using ArchList = xsimd::arch_list<QUAGGA_ARCH_LIST>;

template <typename L>
struct ArchCount;
template <typename... A>
struct ArchCount<xsimd::arch_list<A...>>
    : std::integral_constant<std::size_t, sizeof...(A)> {};

// Number of compiled SIMD targets.
inline constexpr std::size_t kNumTargets = ArchCount<ArchList>::value;

namespace internal {

template <typename F, typename Arch, typename... Rest, typename... Args>
decltype(auto) CallAt(int idx, xsimd::arch_list<Arch, Rest...>, F&& f,
                      Args&&... args) {
  if constexpr (sizeof...(Rest) == 0) {
    (void)idx;
    return std::forward<F>(f)(Arch{}, std::forward<Args>(args)...);
  } else {
    if (idx == 0) {
      return std::forward<F>(f)(Arch{}, std::forward<Args>(args)...);
    }
    return CallAt(idx - 1, xsimd::arch_list<Rest...>{}, std::forward<F>(f),
                  std::forward<Args>(args)...);
  }
}

}  // namespace internal

// Call `f(Arch{}, args...)` for the active SIMD target.
template <typename F, typename... Args>
decltype(auto) Dispatch(F&& f, Args&&... args) {
  return internal::CallAt(ActiveIndex(), ArchList{}, std::forward<F>(f),
                          std::forward<Args>(args)...);
}

}  // namespace quagga::simd

#endif  // QUAGGA_BASE_SIMD_HPP_
