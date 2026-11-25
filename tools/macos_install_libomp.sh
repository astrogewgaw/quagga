#!/usr/bin/env bash
# Install an LLVM OpenMP runtime suitable for building portable macOS wheels.
#
# Homebrew's libomp targets the runner's macOS version, so delocate rejects
# wheels with an older MACOSX_DEPLOYMENT_TARGET. conda-forge's llvm-openmp is
# built for macOS 11.0 (arm64) / 10.13 (x86_64). Licence: Apache-2.0 with LLVM
# exception (fine to bundle in MIT wheels).
#
# Usage: tools/macos_install_libomp.sh [prefix]   (default: /tmp/quagga-libomp)
# Then build with OpenMP_ROOT=<prefix>.
set -euo pipefail

PREFIX="${1:-/tmp/quagga-libomp}"
case "$(uname -m)" in
  arm64) PLAT=osx-arm64 ;;
  x86_64) PLAT=osx-64 ;;
  *) echo "unsupported arch $(uname -m)" >&2; exit 1 ;;
esac

WORK="$(mktemp -d)"
curl -fsSL "https://micro.mamba.pm/api/micromamba/${PLAT}/latest" | tar -xj -C "$WORK" bin/micromamba
"$WORK/bin/micromamba" create --yes --root-prefix "$WORK/root" --prefix "$PREFIX" \
  --channel conda-forge "llvm-openmp>=18"
rm -rf "$WORK"

# conda-forge's libomp has install name @rpath/libomp.dylib; our extension has
# no rpath, so delocate could not locate it. Give it an absolute install name
# (delocate then copies it into the wheel and rewrites it to @loader_path).
LIB="$PREFIX/lib/libomp.dylib"
install_name_tool -id "$LIB" "$LIB"
codesign --force --sign - "$LIB"   # re-sign after modification (required on arm64)

otool -D "$LIB"
ls "$PREFIX/include/omp.h"
