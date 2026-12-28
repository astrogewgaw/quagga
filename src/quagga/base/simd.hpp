// SIMD abstraction (xsimd) and runtime dispatch.
//
// How kernels are written
// -----------------------
// A kernel is a functor whose call operator is templated on the xsimd
// architecture tag and defined *out of class* (in-class definitions are
// implicitly inline and defeat `extern template`):
//
//     struct my_kernel {
//         template <class Arch>
//         void operator()(Arch, const float* x, index_t n) const;
//     };
//     template <class Arch>
//     void my_kernel::operator()(Arch, const float* x, index_t n) const { ... }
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
#pragma once

#include <cstddef>
#include <type_traits>
#include <utility>
#include <xsimd/xsimd.hpp>

#include "quagga/base/config.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/simd_targets.hpp"  // generated: QUAGGA_FOR_EACH_ARCH, QUAGGA_ARCH_LIST

namespace quagga::simd {

  using arch_list = xsimd::arch_list<QUAGGA_ARCH_LIST>;

  template <class L> struct arch_count;
  template <class... A> struct arch_count<xsimd::arch_list<A...>>
      : std::integral_constant<std::size_t, sizeof...(A)> {};

  // Number of compiled SIMD targets.
  inline constexpr std::size_t n_targets = arch_count<arch_list>::value;

  namespace detail {

    template <class F, class Arch, class... Rest, class... Args>
    decltype(auto) call_at(int idx, xsimd::arch_list<Arch, Rest...>, F&& f, Args&&... args) {
      if constexpr (sizeof...(Rest) == 0) {
        (void)idx;
        return std::forward<F>(f)(Arch{}, std::forward<Args>(args)...);
      } else {
        if (idx == 0) {
          return std::forward<F>(f)(Arch{}, std::forward<Args>(args)...);
        }
        return call_at(idx - 1, xsimd::arch_list<Rest...>{}, std::forward<F>(f),
                       std::forward<Args>(args)...);
      }
    }

  }  // namespace detail

  // Call `f(Arch{}, args...)` for the active SIMD target.
  template <class F, class... Args> decltype(auto) dispatch(F&& f, Args&&... args) {
    return detail::call_at(active_index(), arch_list{}, std::forward<F>(f),
                           std::forward<Args>(args)...);
  }

}  // namespace quagga::simd
