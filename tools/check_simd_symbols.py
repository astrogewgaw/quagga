#!/usr/bin/env python3
"""Guard against ODR violations between per-arch SIMD translation units.

Every object compiled for a specific SIMD target (``<family>_<target>.cpp.o``)
may only export *weak* (inline/template) symbols that are specific to that
target, i.e. whose demangled name mentions the xsimd arch type. Any other weak
symbol is also emitted by other TUs compiled with different ``-m`` flags, and
the linker may keep the AVX-512 copy for code that runs on an SSE2-only CPU.

Usage: check_simd_symbols.py <build-dir>   (Linux/macOS, needs ``nm``)
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

# Generated-TU suffix -> substring expected in the demangled symbol.
ARCH_TOKENS = {
    "avx512": "xsimd::avx512bw",
    "avx2": "xsimd::fma3<xsimd::avx2>",
    "sse4_2": "xsimd::sse4_2",
    "sse2": "xsimd::sse2",
    "neon64": "xsimd::neon64",
}
OBJ_RE = re.compile(r"_(" + "|".join(ARCH_TOKENS) + r")\.cpp\.o(bj)?$")


def weak_symbols(obj: pathlib.Path) -> list[str]:
    """Returns the demangled weak symbols of an object file."""
    out = subprocess.run(
        ["nm", "-C", str(obj)], check=True, capture_output=True, text=True
    ).stdout
    syms = []
    for line in out.splitlines():
        parts = line.split(maxsplit=2)
        if len(parts) == 3 and parts[1] in {"W", "V"}:
            syms.append(parts[2])
    return syms


def main() -> int:
    """Checks every per-target object; returns the exit status."""
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    build = pathlib.Path(sys.argv[1])
    objs = [p for p in build.rglob("*.o") if OBJ_RE.search(p.name)]
    if not objs:
        print(f"no per-arch objects found under {build}")
        return 1
    bad = 0
    for obj in sorted(objs):
        match = OBJ_RE.search(obj.name)
        assert match is not None
        arch = match.group(1)
        token = ARCH_TOKENS[arch]
        for sym in weak_symbols(obj):
            if token not in sym:
                print(
                    f"{obj.name}: shared weak symbol not tied to {token}: {sym}"
                )
                bad += 1
    print(f"checked {len(objs)} objects, {bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
