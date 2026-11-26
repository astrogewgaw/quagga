// Boundary handling for sliding-window filters.
#pragma once

#include <stdexcept>
#include <string>

#include "quagga/core/config.hpp"

namespace quagga {

  // Edge modes, named as in scipy.ndimage (numpy.pad equivalent in brackets):
  //   reflect  : d c b a | a b c d | d c b a   (np.pad "symmetric")
  //   mirror   : d c b   | a b c d | c b a     (np.pad "reflect")
  //   nearest  : a a a a | a b c d | d d d d   (np.pad "edge")
  //   constant : k k k k | a b c d | k k k k   (np.pad "constant")
  //   wrap     : a b c d | a b c d | a b c d   (np.pad "wrap")
  enum class Edge : int { reflect = 0, mirror = 1, nearest = 2, constant = 3, wrap = 4 };

  inline Edge parse_edge(const std::string& s) {
    if (s == "reflect") return Edge::reflect;
    if (s == "mirror") return Edge::mirror;
    if (s == "nearest") return Edge::nearest;
    if (s == "constant") return Edge::constant;
    if (s == "wrap") return Edge::wrap;
    throw std::invalid_argument("unknown edge mode '" + s
                                + "' (expected reflect, mirror, nearest, constant or wrap)");
  }

  // Map a (possibly out-of-range) index into [0, n). Returns -1 for Edge::constant
  // out of range, meaning "use the constant value". Requires n >= 1.
  QUAGGA_ALWAYS_INLINE index_t edge_index(index_t i, index_t n, Edge e) noexcept {
    if (i >= 0 && i < n) return i;
    switch (e) {
      case Edge::constant:
        return -1;
      case Edge::nearest:
        return i < 0 ? 0 : n - 1;
      case Edge::wrap: {
        index_t r = i % n;
        return r < 0 ? r + n : r;
      }
      case Edge::reflect: {
        const index_t p = 2 * n;
        index_t r = i % p;
        if (r < 0) r += p;
        return r < n ? r : p - 1 - r;
      }
      case Edge::mirror: {
        if (n == 1) return 0;
        const index_t p = 2 * n - 2;
        index_t r = i % p;
        if (r < 0) r += p;
        return r < n ? r : p - r;
      }
    }
    return 0;
  }

}  // namespace quagga
