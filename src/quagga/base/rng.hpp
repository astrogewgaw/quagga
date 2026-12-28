// Copyright 2026 The quagga Authors
//
// Counter-based random numbers: a value is a pure function of (seed, counter),
// so results never depend on thread count or iteration order.

#ifndef QUAGGA_BASE_RNG_HPP_
#define QUAGGA_BASE_RNG_HPP_

#include <cmath>
#include <cstdint>

#include "quagga/base/config.hpp"

namespace quagga::rng {

// SplitMix64 finaliser (Steele, Lea & Flood 2014); a good 64-bit mixer.
QUAGGA_ALWAYS_INLINE std::uint64_t Mix64(std::uint64_t z) noexcept {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// 64 random bits for (seed, counter).
QUAGGA_ALWAYS_INLINE std::uint64_t Bits(std::uint64_t seed,
                                        std::uint64_t counter) noexcept {
  return Mix64(Mix64(seed + 0x9E3779B97F4A7C15ULL) ^
               (counter * 0xD1B54A32D192ED03ULL + 1));
}

// Uniform double in (0, 1) (never 0, so log() is safe).
QUAGGA_ALWAYS_INLINE double Uniform(std::uint64_t seed,
                                    std::uint64_t counter) noexcept {
  return (static_cast<double>(Bits(seed, counter) >> 11) + 0.5) * 0x1.0p-53;
}

// Standard normal for (seed, counter), via Box–Muller on a pair of uniforms;
// even/odd counters share a pair and get the cos/sin branches.
inline double Normal(std::uint64_t seed, std::uint64_t counter) noexcept {
  const std::uint64_t pair = counter >> 1;
  const double u1 = Uniform(seed, 2 * pair);
  const double u2 = Uniform(seed, 2 * pair + 1);
  const double r = std::sqrt(-2.0 * std::log(u1));
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  return (counter & 1) ? r * std::sin(kTwoPi * u2) : r * std::cos(kTwoPi * u2);
}

}  // namespace quagga::rng

#endif  // QUAGGA_BASE_RNG_HPP_
