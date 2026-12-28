// Copyright 2026 The quagga Authors
//
// Mask utilities. Masks are uint8 (bool) arrays, nonzero = flagged.

#ifndef QUAGGA_FILTERS_MASK_HPP_
#define QUAGGA_FILTERS_MASK_HPP_

#include <cstdint>

#include "quagga/base/config.hpp"
#include "quagga/base/view.hpp"

namespace quagga {

// Binary dilation with a (size_r x size_c) rectangle of ones, i.e.
// scipy.ndimage.binary_dilation(mask, np.ones((size_r, size_c))). Separable:
// a sliding count along rows (vectorised across columns), then along columns.
// Pixels outside the array count as unflagged. For a structure of length s
// along an axis, output i is set if any input in [i - (s - 1 - s/2), i + s/2]
// is set (scipy's convention, which mirrors the structure; identical for odd
// s).
void Dilate(View2D<const std::uint8_t> m, Index size_r, Index size_c,
            std::uint8_t* out, int nthreads = 0);

}  // namespace quagga

#endif  // QUAGGA_FILTERS_MASK_HPP_
