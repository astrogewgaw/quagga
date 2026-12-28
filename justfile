pkg  := "quagga"

alias t := test
alias d := docs
alias c := clean
alias i := install
alias l := lint
alias u := uninstall


# List available commands.
default:
  @just --choose


# Clean up.
@clean:
    echo "Cleaning..."
    rm -rf tmp
    rm -rf dist
    rm -rf .eggs
    rm -rf .coverage
    rm -rf .mypy_cache
    rm -rf docs/_build
    rm -rf .pytest_cache
    fd -I -e pyc -x rm -rf
    fd -I __pycache__ -x rm -rf

# Run tests.
@test: && clean
  pytest -vv tests

# Install.
@install: && clean
    echo "Installing..."
    pip install --no-build-isolation -Ceditable.rebuild=true -ve .

# Uninstall.
@uninstall: && clean
    echo "Uninstalling {{pkg}}..."
    pip uninstall {{pkg}}
    rm -rf build/
    rm -rf src/{{pkg}}.egg-info
    rm -rf src/{{pkg}}/_version.py

# Check Google style: clang-format, cpplint, clang-tidy, ruff. clang-tidy uses
# compile_commands.json from `just install`; the .inst.cpp files have no entry
# of their own there, but the bindings include the same headers.
lint:
  find src/quagga \( -name '*.cpp' -o -name '*.hpp' \) -print0 | xargs -0 clang-format --dry-run -Werror
  find src/quagga \( -name '*.cpp' -o -name '*.hpp' \) -print0 | xargs -0 cpplint --quiet
  find src/quagga -name '*.cpp' ! -name '*.inst.cpp' -print0 | xargs -0 -n 1 -P 4 clang-tidy -p build/*/ --quiet --extra-arg=-fno-openmp
  ruff check .
  ruff format --check .

# Format C++ and Python sources in place.
@fmt:
  find src/quagga \( -name '*.cpp' -o -name '*.hpp' \) -print0 | xargs -0 clang-format -i
  ruff format .

# Build docs.
@docs:
    echo "Building docs for {{pkg}}..."
    python -m sphinx -b html docs docs/_build/html

# Run benchmarks.
@bench:
    pytest benchmarks --benchmark-only --benchmark-columns=min,median,mean,ops

# Regenerate type stubs for the C++ extension.
@stubs:
    python -m nanobind.stubgen -P -m quagga._core -o src/quagga/_core.pyi
    echo "Wrote src/quagga/_core.pyi"

# Check per-arch SIMD objects for ODR-unsafe weak symbols.
@check-simd:
    python tools/check_simd_symbols.py build
