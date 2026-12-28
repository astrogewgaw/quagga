// Copyright 2026 The quagga Authors
//
// 64-byte aligned scratch buffers.

#ifndef QUAGGA_BASE_ALIGNED_HPP_
#define QUAGGA_BASE_ALIGNED_HPP_

#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

#include "quagga/base/config.hpp"

namespace quagga {

inline constexpr std::size_t kAlign = 64;

namespace internal {
struct AlignedFree {
  void operator()(void* p) const noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
  }
};

inline void* AlignedMalloc(std::size_t bytes) {
  if (bytes == 0) bytes = kAlign;
  bytes =
      (bytes + kAlign - 1) / kAlign * kAlign;  // aligned_alloc needs a multiple
#if defined(_MSC_VER)
  void* p = _aligned_malloc(bytes, kAlign);
#else
  void* p = std::aligned_alloc(kAlign, bytes);
#endif
  if (!p) throw std::bad_alloc();
  return p;
}
}  // namespace internal

// Owning, 64-byte aligned, uninitialised array of trivially-copyable T.
template <typename T>
class AlignedBuffer {
 public:
  AlignedBuffer() = default;
  explicit AlignedBuffer(std::size_t n)
      : ptr_(static_cast<T*>(internal::AlignedMalloc(n * sizeof(T)))),
        size_(n) {}

  T* data() noexcept { return ptr_.get(); }
  const T* data() const noexcept { return ptr_.get(); }
  std::size_t size() const noexcept { return size_; }
  T& operator[](std::size_t i) noexcept { return ptr_.get()[i]; }
  const T& operator[](std::size_t i) const noexcept { return ptr_.get()[i]; }

  void zero() noexcept { std::memset(ptr_.get(), 0, size_ * sizeof(T)); }
  void fill(T v) noexcept {
    for (std::size_t i = 0; i < size_; ++i) ptr_.get()[i] = v;
  }
  // Grow (never shrink) without preserving contents.
  void reserve(std::size_t n) {
    if (n > size_) *this = AlignedBuffer(n);
  }

 private:
  std::unique_ptr<T, internal::AlignedFree> ptr_;
  std::size_t size_ = 0;
};

}  // namespace quagga

#endif  // QUAGGA_BASE_ALIGNED_HPP_
