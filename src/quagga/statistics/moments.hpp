// Copyright 2026 The quagga Authors
//
// Moments of dynamic spectra along either axis, NaN/mask aware.
//
// ColumnMoments: per column, over rows (axis 0) -> count, mean, var, skew,
//                 excess kurtosis, lag-1 autocorrelation.
// RowMoments:    per row, over columns (axis 1) -> the same.
// For (nchans, nsamples) dynamic spectra, RowMoments gives per-channel
// statistics over time and ColumnMoments per-sample statistics over channels.
//
// Definitions (population / biased, as scipy.stats with bias=True):
//   var  = m2 * n / (n - ddof),  skew = m3 / m2^1.5,  kurt = m4 / m2^2 - 3
//   lag1 = mean over valid pairs of (x_i - mu)(x_{i-1} - mu), divided by m2
// where m_k are central moments about the mean of valid samples. A sample is
// valid if it is not masked and (for float data) not NaN; a pair is valid if
// both members are. Zero-variance lanes give NaN skew/kurt/lag1; empty lanes
// give NaN everywhere (count 0).
//
// Numerics: sums are accumulated in double about a per-lane pivot (the first
// valid value) to avoid cancellation. Column sums use fixed 1024-row blocks
// combined in block order, so results are bit-identical for any thread count.

#ifndef QUAGGA_STATISTICS_MOMENTS_HPP_
#define QUAGGA_STATISTICS_MOMENTS_HPP_

#include <cstdint>
#include <type_traits>

#include "quagga/base/config.hpp"
#include "quagga/base/simd.hpp"

namespace quagga::kernels {

// Number of per-channel accumulators used by ColSums:
// n, s1, s2, s3, s4, pair_n, pair_prod, pair_cur, pair_prev.
inline constexpr int kColAcc = 9;

// Accumulate column sums for rows [r0, r1) and channels [c0, c1).
//  x, mask : full arrays (row stride `stride`); mask may be null.
//  pivot   : per-channel pivot, indexed by absolute channel.
//  acc     : kColAcc arrays, the k-th at acc + k * acc_stride, indexed by
//            absolute channel; accumulated into (caller zeroes).
//  prevd/prevw : scratch of length (c1 - c0).
template <typename T>
struct ColSums {
  template <typename Arch>
  void operator()(Arch, const T* x, const std::uint8_t* mask, Index stride,
                  Index r0, Index r1, Index c0, Index c1, const double* pivot,
                  double* acc, Index acc_stride, double* prevd,
                  double* prevw) const;
};

// Values per row written by RowSums.
inline constexpr int kRowAcc = 10;

// Row sums for rows [r0, r1): out[kRowAcc*i + {0..5}] = n, pivot, s1, s2,
// s3, s4 (sums of (x - pivot)^k over valid samples of row i); with `lag`
// also {6..9} = valid pairs, sum d_j d_{j-1}, sum d_j over pairs, sum
// d_{j-1} over pairs (d = x - pivot), else zeros.
template <typename T>
struct RowSums {
  template <typename Arch>
  void operator()(Arch, const T* x, const std::uint8_t* mask, Index stride,
                  Index ncols, Index r0, Index r1, bool lag, double* out) const;
};

template <typename T>
QUAGGA_ALWAYS_INLINE bool ValidValue(T v) noexcept {
  if constexpr (std::is_floating_point_v<T>) {
    return v == v;  // not NaN (no -ffast-math)
  } else {
    (void)v;
    return true;
  }
}

template <typename T>
template <typename Arch>
void ColSums<T>::operator()(Arch, const T* x, const std::uint8_t* mask,
                            Index stride, Index r0, Index r1, Index c0,
                            Index c1, const double* pivot, double* acc,
                            Index acc_stride, double* prevd,
                            double* prevw) const {
  const Index w = c1 - c0;
  double* QUAGGA_RESTRICT s0 = acc + 0 * acc_stride + c0;
  double* QUAGGA_RESTRICT s1 = acc + 1 * acc_stride + c0;
  double* QUAGGA_RESTRICT s2 = acc + 2 * acc_stride + c0;
  double* QUAGGA_RESTRICT s3 = acc + 3 * acc_stride + c0;
  double* QUAGGA_RESTRICT s4 = acc + 4 * acc_stride + c0;
  double* QUAGGA_RESTRICT pn = acc + 5 * acc_stride + c0;
  double* QUAGGA_RESTRICT pp = acc + 6 * acc_stride + c0;
  double* QUAGGA_RESTRICT pa = acc + 7 * acc_stride + c0;
  double* QUAGGA_RESTRICT pb = acc + 8 * acc_stride + c0;
  const double* QUAGGA_RESTRICT piv = pivot + c0;
  double* QUAGGA_RESTRICT pd = prevd;
  double* QUAGGA_RESTRICT pw = prevw;

  // Previous row (for lag-1 pairs crossing into this block).
  if (r0 > 0) {
    const T* QUAGGA_RESTRICT row = x + (r0 - 1) * stride + c0;
    const std::uint8_t* mrow = mask ? mask + (r0 - 1) * stride + c0 : nullptr;
    for (Index j = 0; j < w; ++j) {
      const bool ok = ValidValue(row[j]) && !(mrow && mrow[j]);
      pw[j] = ok ? 1.0 : 0.0;
      pd[j] = ok ? static_cast<double>(row[j]) - piv[j] : 0.0;
    }
  } else {
    for (Index j = 0; j < w; ++j) {
      pw[j] = 0.0;
      pd[j] = 0.0;
    }
  }

  // Register-blocked main loop: kChunk channels at a time, all rows, with
  // the 11 running values in local arrays (kept in registers) instead of
  // memory. Per-channel operation order is the same as the plain loop
  // below, so results do not depend on the blocking.
  constexpr Index kChunk = 16;
  const Index wmain = mask ? 0 : (w / kChunk) * kChunk;
  for (Index cj = 0; cj < wmain; cj += kChunk) {
    double ln[kChunk], l1[kChunk], l2[kChunk], l3[kChunk], l4[kChunk],
        lpn[kChunk], lpp[kChunk], lpa[kChunk], lpb[kChunk], lpd[kChunk],
        lpw[kChunk], lpv[kChunk];
    for (Index k = 0; k < kChunk; ++k) {
      ln[k] = s0[cj + k];
      l1[k] = s1[cj + k];
      l2[k] = s2[cj + k];
      l3[k] = s3[cj + k];
      l4[k] = s4[cj + k];
      lpn[k] = pn[cj + k];
      lpp[k] = pp[cj + k];
      lpa[k] = pa[cj + k];
      lpb[k] = pb[cj + k];
      lpd[k] = pd[cj + k];
      lpw[k] = pw[cj + k];
      lpv[k] = piv[cj + k];
    }
    for (Index i = r0; i < r1; ++i) {
      const T* QUAGGA_RESTRICT row = x + i * stride + c0 + cj;
      QUAGGA_SIMD()
      for (Index k = 0; k < kChunk; ++k) {
        const auto v = static_cast<double>(row[k]);
        const bool ok = ValidValue(row[k]);
        const double wt = ok ? 1.0 : 0.0;
        const double d = ok ? v - lpv[k] : 0.0;
        const double d2 = d * d;
        ln[k] += wt;
        l1[k] += d;
        l2[k] += d2;
        l3[k] += d2 * d;
        l4[k] += d2 * d2;
        lpn[k] += wt * lpw[k];
        lpp[k] += d * lpd[k];
        lpa[k] += d * lpw[k];
        lpb[k] += lpd[k] * wt;
        lpd[k] = d;
        lpw[k] = wt;
      }
    }
    for (Index k = 0; k < kChunk; ++k) {
      s0[cj + k] = ln[k];
      s1[cj + k] = l1[k];
      s2[cj + k] = l2[k];
      s3[cj + k] = l3[k];
      s4[cj + k] = l4[k];
      pn[cj + k] = lpn[k];
      pp[cj + k] = lpp[k];
      pa[cj + k] = lpa[k];
      pb[cj + k] = lpb[k];
      pd[cj + k] = lpd[k];
      pw[cj + k] = lpw[k];
    }
  }

  for (Index i = r0; i < r1; ++i) {
    const T* QUAGGA_RESTRICT row = x + i * stride + c0;
    if (mask) {
      const std::uint8_t* QUAGGA_RESTRICT mrow = mask + i * stride + c0;
      QUAGGA_SIMD()
      for (Index j = 0; j < w; ++j) {
        const auto v = static_cast<double>(row[j]);
        const bool ok = ValidValue(row[j]) & (mrow[j] == 0);
        const double wt = ok ? 1.0 : 0.0;
        const double d = ok ? v - piv[j] : 0.0;
        const double d2 = d * d;
        s0[j] += wt;
        s1[j] += d;
        s2[j] += d2;
        s3[j] += d2 * d;
        s4[j] += d2 * d2;
        pn[j] += wt * pw[j];
        pp[j] += d * pd[j];
        pa[j] += d * pw[j];
        pb[j] += pd[j] * wt;
        pd[j] = d;
        pw[j] = wt;
      }
    } else {
      QUAGGA_SIMD()
      for (Index j = wmain; j < w; ++j) {
        const auto v = static_cast<double>(row[j]);
        const bool ok = ValidValue(row[j]);
        const double wt = ok ? 1.0 : 0.0;
        const double d = ok ? v - piv[j] : 0.0;
        const double d2 = d * d;
        s0[j] += wt;
        s1[j] += d;
        s2[j] += d2;
        s3[j] += d2 * d;
        s4[j] += d2 * d2;
        pn[j] += wt * pw[j];
        pp[j] += d * pd[j];
        pa[j] += d * pw[j];
        pb[j] += pd[j] * wt;
        pd[j] = d;
        pw[j] = wt;
      }
    }
  }
}

template <typename T>
template <typename Arch>
void RowSums<T>::operator()(Arch, const T* x, const std::uint8_t* mask,
                            Index stride, Index ncols, Index r0, Index r1,
                            bool lag, double* out) const {
  for (Index i = r0; i < r1; ++i) {
    const T* QUAGGA_RESTRICT row = x + i * stride;
    const std::uint8_t* QUAGGA_RESTRICT mrow =
        mask ? mask + i * stride : nullptr;
    // Pivot: first valid value.
    double piv = 0.0;
    for (Index j = 0; j < ncols; ++j) {
      if (ValidValue(row[j]) && !(mrow && mrow[j])) {
        piv = static_cast<double>(row[j]);
        break;
      }
    }
    double n = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
    if (mrow) {
      QUAGGA_SIMD(reduction(+ : n, s1, s2, s3, s4))
      for (Index j = 0; j < ncols; ++j) {
        const bool ok = ValidValue(row[j]) & (mrow[j] == 0);
        const double d = ok ? static_cast<double>(row[j]) - piv : 0.0;
        const double d2 = d * d;
        n += ok ? 1.0 : 0.0;
        s1 += d;
        s2 += d2;
        s3 += d2 * d;
        s4 += d2 * d2;
      }
    } else {
      QUAGGA_SIMD(reduction(+ : n, s1, s2, s3, s4))
      for (Index j = 0; j < ncols; ++j) {
        const bool ok = ValidValue(row[j]);
        const double d = ok ? static_cast<double>(row[j]) - piv : 0.0;
        const double d2 = d * d;
        n += ok ? 1.0 : 0.0;
        s1 += d;
        s2 += d2;
        s3 += d2 * d;
        s4 += d2 * d2;
      }
    }
    double pn = 0, pp = 0, pa = 0, pb = 0;
    if (lag && mrow) {
      QUAGGA_SIMD(reduction(+ : pn, pp, pa, pb))
      for (Index j = 1; j < ncols; ++j) {
        const bool okc = ValidValue(row[j]) & (mrow[j] == 0);
        const bool okp = ValidValue(row[j - 1]) & (mrow[j - 1] == 0);
        const double dc = okc ? static_cast<double>(row[j]) - piv : 0.0;
        const double dp = okp ? static_cast<double>(row[j - 1]) - piv : 0.0;
        const double wc = okc ? 1.0 : 0.0, wp = okp ? 1.0 : 0.0;
        pn += wc * wp;
        pp += dc * dp;
        pa += dc * wp;
        pb += dp * wc;
      }
    } else if (lag) {
      QUAGGA_SIMD(reduction(+ : pn, pp, pa, pb))
      for (Index j = 1; j < ncols; ++j) {
        const bool okc = ValidValue(row[j]);
        const bool okp = ValidValue(row[j - 1]);
        const double dc = okc ? static_cast<double>(row[j]) - piv : 0.0;
        const double dp = okp ? static_cast<double>(row[j - 1]) - piv : 0.0;
        const double wc = okc ? 1.0 : 0.0, wp = okp ? 1.0 : 0.0;
        pn += wc * wp;
        pp += dc * dp;
        pa += dc * wp;
        pb += dp * wc;
      }
    }
    double* o = out + kRowAcc * (i - r0);
    o[0] = n;
    o[1] = piv;
    o[2] = s1;
    o[3] = s2;
    o[4] = s3;
    o[5] = s4;
    o[6] = pn;
    o[7] = pp;
    o[8] = pa;
    o[9] = pb;
  }
}

#define QUAGGA_MOMENTS_KERNELS_T(EXTERN, A, T)                             \
  EXTERN template void ColSums<T>::operator()<A>(                          \
      A, const T*, const std::uint8_t*, Index, Index, Index, Index, Index, \
      const double*, double*, Index, double*, double*) const;              \
  EXTERN template void RowSums<T>::operator()<A>(                          \
      A, const T*, const std::uint8_t*, Index, Index, Index, Index, bool,  \
      double*) const;

#define QUAGGA_MOMENTS_KERNELS(EXTERN, A)            \
  QUAGGA_MOMENTS_KERNELS_T(EXTERN, A, std::uint8_t)  \
  QUAGGA_MOMENTS_KERNELS_T(EXTERN, A, std::uint16_t) \
  QUAGGA_MOMENTS_KERNELS_T(EXTERN, A, float)

#define QUAGGA_X_(A) QUAGGA_MOMENTS_KERNELS(extern, A)
QUAGGA_FOR_EACH_ARCH(QUAGGA_X_)
#undef QUAGGA_X_

}  // namespace quagga::kernels

#ifndef QUAGGA_ARCH
#include <cmath>
#include <limits>
#include <vector>

#include "quagga/base/aligned.hpp"
#include "quagga/base/parallel.hpp"
#include "quagga/base/runtime.hpp"
#include "quagga/base/view.hpp"

namespace quagga {

// Output lanes (length = ncols for ColumnMoments, nrows for RowMoments).
// Any pointer may be null to skip that output.
struct MomentsOut {
  double* count = nullptr;
  double* mean = nullptr;
  double* var = nullptr;
  double* skew = nullptr;
  double* kurt = nullptr;
  double* lag1 = nullptr;
};

namespace internal {

inline void FinalizeMoments(double n, double piv, double s1, double s2,
                            double s3, double s4, double ddof, Index k,
                            const MomentsOut& o) {
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  if (o.count) o.count[k] = n;
  if (n <= 0) {
    if (o.mean) o.mean[k] = kNan;
    if (o.var) o.var[k] = kNan;
    if (o.skew) o.skew[k] = kNan;
    if (o.kurt) o.kurt[k] = kNan;
    return;
  }
  const double m = s1 / n, e2 = s2 / n, e3 = s3 / n, e4 = s4 / n;
  const double m2 = m * m;
  double c2 = e2 - m2;
  if (c2 < 0) c2 = 0;
  const double c3 = e3 - 3 * m * e2 + 2 * m2 * m;
  const double c4 = e4 - 4 * m * e3 + 6 * m2 * e2 - 3 * m2 * m2;
  if (o.mean) o.mean[k] = piv + m;
  if (o.var) o.var[k] = (n - ddof) > 0 ? c2 * n / (n - ddof) : kNan;
  // Treat variance at round-off level of the pivot-shifted data as zero.
  const bool flat = c2 <= 1e-14 * (e2 > 0 ? e2 : 1.0);
  if (o.skew) o.skew[k] = flat ? kNan : c3 / (c2 * std::sqrt(c2));
  if (o.kurt) o.kurt[k] = flat ? kNan : c4 / (c2 * c2) - 3.0;
}

// lag1 from the totals n, s1, s2 and the pair sums pn, pp, pa, pb.
inline double FinalizeLag1(double n, double s1, double s2, double pn, double pp,
                           double pa, double pb) {
  if (n <= 0 || pn <= 0) return std::numeric_limits<double>::quiet_NaN();
  const double m = s1 / n;
  const double c2 = s2 / n - m * m;
  const double cov = (pp - m * (pa + pb)) / pn + m * m;
  const bool flat = c2 <= 1e-14 * (s2 / n > 0 ? s2 / n : 1.0);
  return flat ? std::numeric_limits<double>::quiet_NaN() : cov / c2;
}

}  // namespace internal

// Per-column moments over rows. `mask` (same shape/stride as x, 1 = flagged)
// may be null. ddof applies to var only.
template <typename T>
void ColumnMoments(View2D<const T> x, const std::uint8_t* mask, double ddof,
                   const MomentsOut& out, int nthreads = 0) {
  constexpr Index kBlock =
      1024;                     // rows per partial sum (fixed => deterministic)
  constexpr Index kTile = 256;  // channels per task (L1-sized accumulators)
  const Index nr = x.rows, nc = x.cols, st = x.stride;
  if (nc == 0) return;
  const int nt = ResolveThreads(nthreads);

  // Pivot: first valid value per channel.
  std::vector<double> pivot(static_cast<std::size_t>(nc), 0.0);
  QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
  for (Index j = 0; j < nc; ++j) {
    for (Index i = 0; i < nr; ++i) {
      const T v = x.data[i * st + j];
      if (kernels::ValidValue(v) && !(mask && mask[i * st + j])) {
        pivot[j] = static_cast<double>(v);
        break;
      }
    }
  }

  const Index nblocks = nr > 0 ? (nr + kBlock - 1) / kBlock : 0;
  // Channels accumulate independently, so the tile width only changes the
  // work split, never the result. Short blocks (few row blocks) get narrower
  // tiles so every thread has work.
  Index tile = kTile;
  while (tile > 32 &&
         nblocks * ((nc + tile - 1) / tile) < 4 * static_cast<Index>(nt)) {
    tile /= 2;
  }
  const Index ntiles = (nc + tile - 1) / tile;
  const Index per_block = kernels::kColAcc * nc;
  AlignedBuffer<double> partial(static_cast<std::size_t>(nblocks * per_block));
  partial.zero();

  QUAGGA_OMP(parallel num_threads(nt))
  {
    AlignedBuffer<double> prevd(kTile), prevw(kTile);
    QUAGGA_OMP_FOR(schedule(static))
    for (Index task = 0; task < nblocks * ntiles; ++task) {
      const Index b = task / ntiles, t = task % ntiles;
      const Index r0 = b * kBlock, r1 = (r0 + kBlock < nr) ? r0 + kBlock : nr;
      const Index c0 = t * tile, c1 = (c0 + tile < nc) ? c0 + tile : nc;
      simd::Dispatch(kernels::ColSums<T>{}, x.data, mask, st, r0, r1, c0, c1,
                     pivot.data(), partial.data() + b * per_block, nc,
                     prevd.data(), prevw.data());
    }
  }

  QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
  for (Index j = 0; j < nc; ++j) {
    double a[kernels::kColAcc] = {};
    for (Index b = 0; b < nblocks; ++b) {
      const double* p = partial.data() + b * per_block;
      for (int k = 0; k < kernels::kColAcc; ++k) a[k] += p[k * nc + j];
    }
    internal::FinalizeMoments(a[0], pivot[j], a[1], a[2], a[3], a[4], ddof, j,
                              out);
    if (out.lag1) {
      out.lag1[j] =
          internal::FinalizeLag1(a[0], a[1], a[2], a[5], a[6], a[7], a[8]);
    }
  }
}

// Per-row moments over columns.
template <typename T>
void RowMoments(View2D<const T> x, const std::uint8_t* mask, double ddof,
                const MomentsOut& out, int nthreads = 0) {
  constexpr Index kRows = 64;
  const Index nr = x.rows;
  const int nt = ResolveThreads(nthreads);
  const Index nchunks = (nr + kRows - 1) / kRows;
  QUAGGA_OMP(parallel num_threads(nt))
  {
    double buf[kernels::kRowAcc * kRows];
    QUAGGA_OMP_FOR(schedule(static))
    for (Index c = 0; c < nchunks; ++c) {
      const Index r0 = c * kRows, r1 = (r0 + kRows < nr) ? r0 + kRows : nr;
      simd::Dispatch(kernels::RowSums<T>{}, x.data, mask, x.stride, x.cols, r0,
                     r1, out.lag1 != nullptr, buf);
      for (Index i = r0; i < r1; ++i) {
        const double* o = buf + kernels::kRowAcc * (i - r0);
        internal::FinalizeMoments(o[0], o[1], o[2], o[3], o[4], o[5], ddof, i,
                                  out);
        if (out.lag1) {
          out.lag1[i] =
              internal::FinalizeLag1(o[0], o[2], o[3], o[6], o[7], o[8], o[9]);
        }
      }
    }
  }
}

}  // namespace quagga
#endif  // QUAGGA_ARCH

#endif  // QUAGGA_STATISTICS_MOMENTS_HPP_
