// Copyright 2026 The quagga Authors

#include "quagga/base/edges.hpp"

#include <stdexcept>
#include <string>

namespace quagga {

Edge ParseEdge(const std::string& s) {
  if (s == "reflect") return Edge::kReflect;
  if (s == "mirror") return Edge::kMirror;
  if (s == "nearest") return Edge::kNearest;
  if (s == "constant") return Edge::kConstant;
  if (s == "wrap") return Edge::kWrap;
  throw std::invalid_argument(
      "unknown edge mode '" + s +
      "' (expected reflect, mirror, nearest, constant or wrap)");
}

}  // namespace quagga
