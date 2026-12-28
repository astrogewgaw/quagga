cmake_minimum_required(VERSION 3.24...4.4)
project(quagga LANGUAGES CXX)

if(NOT SKBUILD)
  message(
    WARNING
      "\
  This CMake file is meant to be executed using 'scikit-build-core'.
  Running it directly will almost certainly not produce the desired
  result. If you are a user trying to install this package, use the
  command below, which will install all necessary build dependencies,
  compile the package in an isolated environment, and then install it.
  =====================================================================
   $ pip install .
  =====================================================================
  If you are a software developer, and this is your own package, then
  it is usually much more efficient to install the build dependencies
  in your environment once and use the following command that avoids
  a costly creation of a new virtual environment at every compilation:
  =====================================================================
   $ pip install nanobind scikit-build-core[pyproject]
   $ pip install --no-build-isolation -ve .
  =====================================================================
  You may optionally add -Ceditable.rebuild=true to auto-rebuild when
  the package is imported. Otherwise, you need to rerun the above
  after editing C++ files.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # for clangd

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# --------------------------------------------------------------------------
# Options
# --------------------------------------------------------------------------
option(QUAGGA_OPENMP "Build with OpenMP threading (if available)" ON)
option(QUAGGA_NATIVE "Tune for the build machine (-march=native). Never for wheels." OFF)
option(QUAGGA_SIMD_DISPATCH "Compile one kernel variant per SIMD target and pick at runtime" ON)

# --------------------------------------------------------------------------
# Dependencies
# --------------------------------------------------------------------------
find_package(
  Python 3.10 REQUIRED
  COMPONENTS Interpreter Development.Module
  OPTIONAL_COMPONENTS Development.SABIModule)
find_package(nanobind CONFIG REQUIRED)

include(QuaggaDependencies) # xsimd, pocketfft (header-only, fetched)
include(QuaggaSimd)         # per-arch kernel translation units

# --------------------------------------------------------------------------
# Common compile flags
# --------------------------------------------------------------------------
add_library(quagga_flags INTERFACE)
if(MSVC)
  target_compile_options(quagga_flags INTERFACE /W3 /permissive- /Zc:__cplusplus /fp:precise)
else()
  # No -ffast-math: NaN is used as a mask value and std::isnan must work.
  target_compile_options(quagga_flags INTERFACE
    -Wall -Wextra -fno-math-errno -fno-trapping-math)
  if(QUAGGA_NATIVE)
    target_compile_options(quagga_flags INTERFACE -march=native)
  endif()
endif()

set(QUAGGA_HAVE_OPENMP OFF)
if(QUAGGA_OPENMP)
  if(MSVC)
    # MSVC's default OpenMP is 2.0 (no simd, no unsigned loops); use LLVM's.
    set(OpenMP_RUNTIME_MSVC "llvm")
  endif()
  find_package(OpenMP COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(quagga_flags INTERFACE OpenMP::OpenMP_CXX)
    set(QUAGGA_HAVE_OPENMP ON)
  else()
    message(WARNING "quagga: OpenMP not found, building single-threaded.")
  endif()
endif()
if(NOT QUAGGA_HAVE_OPENMP AND NOT MSVC)
  # Keep `#pragma omp simd` (vectorised reductions) without the runtime.
  target_compile_options(quagga_flags INTERFACE -fopenmp-simd)
endif()

# --------------------------------------------------------------------------
# Kernel library: runtime support + one TU per SIMD arch
# --------------------------------------------------------------------------
add_library(quagga_kernels STATIC
  src/quagga/base/edges.cpp
  src/quagga/base/runtime.cpp
  src/quagga/filters/arpls.cpp
  src/quagga/filters/iqrm.cpp
  src/quagga/filters/mad.cpp
  src/quagga/filters/mask.cpp
  src/quagga/filters/replace.cpp
  src/quagga/filters/sir.cpp
  src/quagga/statistics/running_median.cpp
  src/quagga/statistics/savgol.cpp
  src/quagga/statistics/select.cpp
)
target_include_directories(quagga_kernels PUBLIC src)
target_link_libraries(quagga_kernels PUBLIC quagga_flags quagga::xsimd quagga::pocketfft)
target_compile_definitions(quagga_kernels PUBLIC
  QUAGGA_VERSION="${SKBUILD_PROJECT_VERSION_FULL}")

quagga_add_simd_kernels(quagga_kernels
  src/quagga/statistics/reduce.inst.cpp
  src/quagga/statistics/moments.inst.cpp
  src/quagga/statistics/filter1d.inst.cpp
)

# --------------------------------------------------------------------------
# Python extension
# --------------------------------------------------------------------------
nanobind_add_module(
  _core
  STABLE_ABI LTO NOMINSIZE
  src/quagga/bindings/module.cpp
  src/quagga/bindings/runtime.cpp
  src/quagga/bindings/stats.cpp
  src/quagga/bindings/filters1d.cpp
  src/quagga/bindings/masks.cpp
  src/quagga/bindings/filters.cpp
  src/quagga/bindings/sumthreshold.cpp
  src/quagga/bindings/fft.cpp
  src/quagga/bindings/fitters.cpp
)
target_link_libraries(_core PRIVATE quagga_kernels)
install(TARGETS _core LIBRARY DESTINATION quagga)

# Third-party licences ship inside the wheel.
install(FILES "${xsimd_SOURCE_DIR}/LICENSE"
        DESTINATION quagga/_licenses RENAME xsimd.LICENSE)
install(FILES "${pocketfft_SOURCE_DIR}/LICENSE.md"
        DESTINATION quagga/_licenses RENAME pocketfft.LICENSE.md)

message(STATUS "quagga: OpenMP=${QUAGGA_HAVE_OPENMP} "
               "SIMD targets=${QUAGGA_SIMD_TARGETS}")
