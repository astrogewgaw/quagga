// Copyright 2026 The quagga Authors
//
// Boundary handling for sliding-window filters.

#ifndef QUAGGA_BASE_EDGES_HPP_
#define QUAGGA_BASE_EDGES_HPP_

#include <string>

#include "quagga/base/config.hpp"

namespace quagga {

// Edge modes, named as in scipy.ndimage (numpy.pad equivalent in brackets):
//   reflect  : d c b a | a b c d | d c b a   (np.pad "symmetric")
//   mirror   : d c b   | a b c d | c b a     (np.pad "reflect")
//   nearest  : a a a a | a b c d | d d d d   (np.pad "edge")
//   constant : k k k k | a b c d | k k k k   (np.pad "constant")
//   wrap     : a b c d | a b c d | a b c d   (np.pad "wrap")
enum class Edge : int {
  kReflect = 0,
  kMirror = 1,
  kNearest = 2,
  kConstant = 3,
  kWrap = 4
};

Edge ParseEdge(const std::string& s);

// Map a (possibly out-of-range) index into [0, n). Returns -1 for
// Edge::kConstant out of range, meaning "use the constant value". Requires n
// >= 1.
QUAGGA_ALWAYS_INLINE Index EdgeIndex(Index i, Index n, Edge e) noexcept {
  if (i >= 0 && i < n) return i;
  switch (e) {
    case Edge::kConstant:
      return -1;
    case Edge::kNearest:
      return i < 0 ? 0 : n - 1;
    case Edge::kWrap: {
      Index r = i % n;
      return r < 0 ? r + n : r;
    }
    case Edge::kReflect: {
      const Index p = 2 * n;
      Index r = i % p;
      if (r < 0) r += p;
      return r < n ? r : p - 1 - r;
    }
    case Edge::kMirror: {
      if (n == 1) return 0;
      const Index p = 2 * n - 2;
      Index r = i % p;
      if (r < 0) r += p;
      return r < n ? r : p - r;
    }
  }
  return 0;
}

}  // namespace quagga

#endif  // QUAGGA_BASE_EDGES_HPP_
