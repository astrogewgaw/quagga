// Copyright 2026 The quagga Authors
//
// Bindings for runtime/build queries.

#include "quagga/base/runtime.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "quagga/bindings/bindings.hpp"

namespace quagga::bindings {

void BindRuntime(nanobind::module_& m) {
  m.def("version", &quagga::Version, "Version string baked in at build time.");
  m.def("compiler", &quagga::Compiler, "Compiler used to build the extension.");

  m.def("openmp_enabled", &quagga::OpenmpEnabled,
        "Whether the extension was built with OpenMP.");
  m.def("openmp_version", &quagga::OpenmpVersion,
        "Value of the _OPENMP macro at build time (0 without OpenMP).");
  m.def("max_threads", &quagga::MaxThreads,
        "Default number of threads used when `nthreads` is not given.");

  m.def("simd_compiled_targets", &quagga::simd::CompiledTargets,
        "SIMD targets compiled into this build, best first.");
  m.def("simd_available_targets", &quagga::simd::AvailableTargets,
        "Compiled SIMD targets supported by the running CPU, best first.");
  m.def("simd_active_target", &quagga::simd::ActiveTarget,
        "SIMD target currently used by all kernels.");
  m.def("simd_set_target", &quagga::simd::SetTarget, nanobind::arg("name"),
        "Force a SIMD target by name, or 'auto' for the best available.");
}

}  // namespace quagga::bindings
