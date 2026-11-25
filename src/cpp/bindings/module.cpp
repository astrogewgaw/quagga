#include "common.hpp"

NB_MODULE(_core, m) {
    m.doc() = "quagga C++ core (nanobind extension). Use the `quagga` package API.";
    quagga::bindings::bind_runtime(m);
}
