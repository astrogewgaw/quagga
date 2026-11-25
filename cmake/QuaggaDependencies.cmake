# Header-only third-party dependencies, fetched at configure time and
# compiled into the extension. Users never install these.
#
# Licensing rule: everything bundled must be MIT/BSD/Apache compatible.
#
# Offline / distro builds can point at local copies, e.g.
#   -Ccmake.define.FETCHCONTENT_SOURCE_DIR_XSIMD=/path/to/xsimd
#   -Ccmake.define.FETCHCONTENT_SOURCE_DIR_POCKETFFT=/path/to/pocketfft

include(FetchContent)

# xsimd (BSD-3-Clause)
FetchContent_Declare(
  xsimd
  URL https://github.com/xtensor-stack/xsimd/archive/refs/tags/14.3.0.tar.gz
  URL_HASH SHA256=b3d50e7a73fbf4642ceef30131c93414901d69eee41c2a5302db650b03e2c792
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  # Only download: point SOURCE_SUBDIR at a directory without a
  # CMakeLists.txt so the project's own build is not added.
  SOURCE_SUBDIR _quagga_headers_only)

# pocketfft, C++ header-only branch (BSD-3-Clause)
FetchContent_Declare(
  pocketfft
  URL https://github.com/mreineck/pocketfft/archive/4d865cba24359b05b37da4e75aee24498c3b78e7.tar.gz
  URL_HASH SHA256=db236e44b1020dd0b415e5040ce10d8be604fefb7ce83ec0b32bc0f78975aa2f
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SOURCE_SUBDIR _quagga_headers_only)

FetchContent_MakeAvailable(xsimd pocketfft)

add_library(quagga_xsimd INTERFACE)
target_include_directories(quagga_xsimd SYSTEM INTERFACE "${xsimd_SOURCE_DIR}/include")
add_library(quagga::xsimd ALIAS quagga_xsimd)

add_library(quagga_pocketfft INTERFACE)
target_include_directories(quagga_pocketfft SYSTEM INTERFACE "${pocketfft_SOURCE_DIR}")
# quagga parallelises over channels itself; keep pocketfft single-threaded.
target_compile_definitions(quagga_pocketfft INTERFACE POCKETFFT_NO_MULTITHREADING)
add_library(quagga::pocketfft ALIAS quagga_pocketfft)
