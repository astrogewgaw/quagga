// Bindings for runtime/build queries and internal test kernels.
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "quagga/bindings/convert.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/statistics/reduce.hpp"

namespace quagga::bindings {

  void bind_runtime(nb::module_& m) {
    m.def("version", &quagga::version, "Version string baked in at build time.");
    m.def("compiler", &quagga::compiler, "Compiler used to build the extension.");

    m.def("openmp_enabled", &quagga::openmp_enabled,
          "Whether the extension was built with OpenMP.");
    m.def("openmp_version", &quagga::openmp_version,
          "Value of the _OPENMP macro at build time (0 without OpenMP).");
    m.def("max_threads", &quagga::max_threads,
          "Default number of threads used when `nthreads` is not given.");

    m.def("simd_compiled_targets", &quagga::simd::compiled_targets,
          "SIMD targets compiled into this build, best first.");
    m.def("simd_available_targets", &quagga::simd::available_targets,
          "Compiled SIMD targets supported by the running CPU, best first.");
    m.def("simd_active_target", &quagga::simd::active_target,
          "SIMD target currently used by all kernels.");
    m.def("simd_set_target", &quagga::simd::set_target, nb::arg("name"),
          "Force a SIMD target by name, or 'auto' for the best available.");

    // Internal: exercises the dispatch path; used by the test-suite.
    m.def(
        "_simd_sum",
        [](CArray1D<const float> x) {
          const float* p = x.data();
          const auto n = static_cast<index_t>(x.shape(0));
          nb::gil_scoped_release release;
          return quagga::sum(p, n);
        },
        nb::arg("x").noconvert(), "Sum of a float32 array (double accumulation).");
  }

}  // namespace quagga::bindings
