// Moments of dynamic spectra along either axis, NaN/mask aware.
//
// column_moments: per column, over rows (axis 0) -> count, mean, var, skew,
//                 excess kurtosis, lag-1 autocorrelation.
// row_moments:    per row, over columns (axis 1) -> the same.
// For (nchans, nsamples) dynamic spectra, row_moments gives per-channel
// statistics over time and column_moments per-sample statistics over channels.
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
#pragma once

#include <cstdint>
#include <type_traits>

#include "quagga/core/config.hpp"
#include "quagga/core/simd.hpp"

namespace quagga {
  namespace kernels {

    // Number of per-channel accumulators used by col_sums.
    inline constexpr int kColAcc = 9;  // n, s1, s2, s3, s4, pair_n, pair_prod, pair_cur, pair_prev

    // Accumulate column sums for rows [r0, r1) and channels [c0, c1).
    //  x, mask : full arrays (row stride `stride`); mask may be null.
    //  pivot   : per-channel pivot, indexed by absolute channel.
    //  acc     : kColAcc arrays, the k-th at acc + k * acc_stride, indexed by
    //            absolute channel; accumulated into (caller zeroes).
    //  prevd/prevw : scratch of length (c1 - c0).
    template <class T> struct col_sums {
      template <class Arch> void operator()(Arch, const T* x, const std::uint8_t* mask,
                                            index_t stride, index_t r0, index_t r1, index_t c0,
                                            index_t c1, const double* pivot, double* acc,
                                            index_t acc_stride, double* prevd, double* prevw) const;
    };

    // Values per row written by row_sums.
    inline constexpr int kRowAcc = 10;

    // Row sums for rows [r0, r1): out[kRowAcc*i + {0..5}] = n, pivot, s1, s2,
    // s3, s4 (sums of (x - pivot)^k over valid samples of row i); with `lag`
    // also {6..9} = valid pairs, sum d_j d_{j-1}, sum d_j over pairs, sum
    // d_{j-1} over pairs (d = x - pivot), else zeros.
    template <class T> struct row_sums {
      template <class Arch> void operator()(Arch, const T* x, const std::uint8_t* mask,
                                            index_t stride, index_t ncols, index_t r0, index_t r1,
                                            bool lag, double* out) const;
    };

    template <class T> QUAGGA_ALWAYS_INLINE bool valid_value(T v) noexcept {
      if constexpr (std::is_floating_point_v<T>) {
        return v == v;  // not NaN (no -ffast-math)
      } else {
        (void)v;
        return true;
      }
    }

    template <class T> template <class Arch>
    void col_sums<T>::operator()(Arch, const T* x, const std::uint8_t* mask, index_t stride,
                                 index_t r0, index_t r1, index_t c0, index_t c1,
                                 const double* pivot, double* acc, index_t acc_stride,
                                 double* prevd, double* prevw) const {
      const index_t w = c1 - c0;
      double* QUAGGA_RESTRICT n_ = acc + 0 * acc_stride + c0;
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
        for (index_t j = 0; j < w; ++j) {
          const bool ok = valid_value(row[j]) && !(mrow && mrow[j]);
          pw[j] = ok ? 1.0 : 0.0;
          pd[j] = ok ? static_cast<double>(row[j]) - piv[j] : 0.0;
        }
      } else {
        for (index_t j = 0; j < w; ++j) {
          pw[j] = 0.0;
          pd[j] = 0.0;
        }
      }

      // Register-blocked main loop: kChunk channels at a time, all rows, with
      // the 11 running values in local arrays (kept in registers) instead of
      // memory. Per-channel operation order is the same as the plain loop
      // below, so results do not depend on the blocking.
      constexpr index_t kChunk = 16;
      const index_t wmain = mask ? 0 : (w / kChunk) * kChunk;
      for (index_t cj = 0; cj < wmain; cj += kChunk) {
        double ln[kChunk], l1[kChunk], l2[kChunk], l3[kChunk], l4[kChunk], lpn[kChunk], lpp[kChunk],
            lpa[kChunk], lpb[kChunk], lpd[kChunk], lpw[kChunk], lpv[kChunk];
        for (index_t k = 0; k < kChunk; ++k) {
          ln[k] = n_[cj + k];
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
        for (index_t i = r0; i < r1; ++i) {
          const T* QUAGGA_RESTRICT row = x + i * stride + c0 + cj;
          QUAGGA_SIMD()
          for (index_t k = 0; k < kChunk; ++k) {
            const double v = static_cast<double>(row[k]);
            const bool ok = valid_value(row[k]);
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
        for (index_t k = 0; k < kChunk; ++k) {
          n_[cj + k] = ln[k];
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

      for (index_t i = r0; i < r1; ++i) {
        const T* QUAGGA_RESTRICT row = x + i * stride + c0;
        if (mask) {
          const std::uint8_t* QUAGGA_RESTRICT mrow = mask + i * stride + c0;
          QUAGGA_SIMD()
          for (index_t j = 0; j < w; ++j) {
            const double v = static_cast<double>(row[j]);
            const bool ok = valid_value(row[j]) & (mrow[j] == 0);
            const double wt = ok ? 1.0 : 0.0;
            const double d = ok ? v - piv[j] : 0.0;
            const double d2 = d * d;
            n_[j] += wt;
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
          for (index_t j = wmain; j < w; ++j) {
            const double v = static_cast<double>(row[j]);
            const bool ok = valid_value(row[j]);
            const double wt = ok ? 1.0 : 0.0;
            const double d = ok ? v - piv[j] : 0.0;
            const double d2 = d * d;
            n_[j] += wt;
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

    template <class T> template <class Arch>
    void row_sums<T>::operator()(Arch, const T* x, const std::uint8_t* mask, index_t stride,
                                 index_t ncols, index_t r0, index_t r1, bool lag,
                                 double* out) const {
      for (index_t i = r0; i < r1; ++i) {
        const T* QUAGGA_RESTRICT row = x + i * stride;
        const std::uint8_t* QUAGGA_RESTRICT mrow = mask ? mask + i * stride : nullptr;
        // Pivot: first valid value.
        double piv = 0.0;
        for (index_t j = 0; j < ncols; ++j) {
          if (valid_value(row[j]) && !(mrow && mrow[j])) {
            piv = static_cast<double>(row[j]);
            break;
          }
        }
        double n = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
        if (mrow) {
          QUAGGA_SIMD(reduction(+ : n, s1, s2, s3, s4))
          for (index_t j = 0; j < ncols; ++j) {
            const bool ok = valid_value(row[j]) & (mrow[j] == 0);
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
          for (index_t j = 0; j < ncols; ++j) {
            const bool ok = valid_value(row[j]);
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
          for (index_t j = 1; j < ncols; ++j) {
            const bool okc = valid_value(row[j]) & (mrow[j] == 0);
            const bool okp = valid_value(row[j - 1]) & (mrow[j - 1] == 0);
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
          for (index_t j = 1; j < ncols; ++j) {
            const bool okc = valid_value(row[j]);
            const bool okp = valid_value(row[j - 1]);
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

#define QUAGGA_MOMENTS_KERNELS_T(EXTERN, A, T)                                               \
  EXTERN template void col_sums<T>::operator()<A>(                                           \
      A, const T*, const std::uint8_t*, index_t, index_t, index_t, index_t, index_t,         \
      const double*, double*, index_t, double*, double*) const;                              \
  EXTERN template void row_sums<T>::operator()<A>(A, const T*, const std::uint8_t*, index_t, \
                                                  index_t, index_t, index_t, bool, double*) const;

#define QUAGGA_MOMENTS_KERNELS(EXTERN, A)            \
  QUAGGA_MOMENTS_KERNELS_T(EXTERN, A, std::uint8_t)  \
  QUAGGA_MOMENTS_KERNELS_T(EXTERN, A, std::uint16_t) \
  QUAGGA_MOMENTS_KERNELS_T(EXTERN, A, float)

#define QUAGGA_X_(A) QUAGGA_MOMENTS_KERNELS(extern, A)
    QUAGGA_FOR_EACH_ARCH(QUAGGA_X_)
#undef QUAGGA_X_

  }  // namespace kernels
}  // namespace quagga

#ifndef QUAGGA_ARCH
#  include <cmath>
#  include <limits>
#  include <vector>

#  include "quagga/core/aligned.hpp"
#  include "quagga/core/parallel.hpp"
#  include "quagga/core/runtime.hpp"
#  include "quagga/core/view.hpp"

namespace quagga {

  // Output lanes (length = ncols for column_moments, nrows for row_moments).
  // Any pointer may be null to skip that output.
  struct MomentsOut {
    double* count = nullptr;
    double* mean = nullptr;
    double* var = nullptr;
    double* skew = nullptr;
    double* kurt = nullptr;
    double* lag1 = nullptr;
  };

  namespace detail {

    inline void finalize_moments(double n, double piv, double s1, double s2, double s3, double s4,
                                 double ddof, index_t k, const MomentsOut& o) {
      constexpr double nan = std::numeric_limits<double>::quiet_NaN();
      if (o.count) o.count[k] = n;
      if (n <= 0) {
        if (o.mean) o.mean[k] = nan;
        if (o.var) o.var[k] = nan;
        if (o.skew) o.skew[k] = nan;
        if (o.kurt) o.kurt[k] = nan;
        return;
      }
      const double m = s1 / n, e2 = s2 / n, e3 = s3 / n, e4 = s4 / n;
      const double m2 = m * m;
      double c2 = e2 - m2;
      if (c2 < 0) c2 = 0;
      const double c3 = e3 - 3 * m * e2 + 2 * m2 * m;
      const double c4 = e4 - 4 * m * e3 + 6 * m2 * e2 - 3 * m2 * m2;
      if (o.mean) o.mean[k] = piv + m;
      if (o.var) o.var[k] = (n - ddof) > 0 ? c2 * n / (n - ddof) : nan;
      // Treat variance at round-off level of the pivot-shifted data as zero.
      const bool flat = c2 <= 1e-14 * (e2 > 0 ? e2 : 1.0);
      if (o.skew) o.skew[k] = flat ? nan : c3 / (c2 * std::sqrt(c2));
      if (o.kurt) o.kurt[k] = flat ? nan : c4 / (c2 * c2) - 3.0;
    }

    // lag1 from the totals n, s1, s2 and the pair sums pn, pp, pa, pb.
    inline double finalize_lag1(double n, double s1, double s2, double pn, double pp, double pa,
                                double pb) {
      if (n <= 0 || pn <= 0) return std::numeric_limits<double>::quiet_NaN();
      const double m = s1 / n;
      const double c2 = s2 / n - m * m;
      const double cov = (pp - m * (pa + pb)) / pn + m * m;
      const bool flat = c2 <= 1e-14 * (s2 / n > 0 ? s2 / n : 1.0);
      return flat ? std::numeric_limits<double>::quiet_NaN() : cov / c2;
    }

  }  // namespace detail

  // Per-column moments over rows. `mask` (same shape/stride as x, 1 = flagged)
  // may be null. ddof applies to var only.
  template <class T> void column_moments(View2D<const T> x, const std::uint8_t* mask, double ddof,
                                         const MomentsOut& out, int nthreads = 0) {
    constexpr index_t kBlock = 1024;  // rows per partial sum (fixed => deterministic)
    constexpr index_t kTile = 256;    // channels per task (L1-sized accumulators)
    const index_t nr = x.rows, nc = x.cols, st = x.stride;
    if (nc == 0) return;
    const int nt = resolve_threads(nthreads);

    // Pivot: first valid value per channel.
    std::vector<double> pivot(static_cast<std::size_t>(nc), 0.0);
    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (index_t j = 0; j < nc; ++j) {
      for (index_t i = 0; i < nr; ++i) {
        const T v = x.data[i * st + j];
        if (kernels::valid_value(v) && !(mask && mask[i * st + j])) {
          pivot[j] = static_cast<double>(v);
          break;
        }
      }
    }

    const index_t nblocks = nr > 0 ? (nr + kBlock - 1) / kBlock : 0;
    // Channels accumulate independently, so the tile width only changes the
    // work split, never the result. Short blocks (few row blocks) get narrower
    // tiles so every thread has work.
    index_t tile = kTile;
    while (tile > 32 && nblocks * ((nc + tile - 1) / tile) < 4 * static_cast<index_t>(nt))
      tile /= 2;
    const index_t ntiles = (nc + tile - 1) / tile;
    const index_t per_block = kernels::kColAcc * nc;
    AlignedBuffer<double> partial(static_cast<std::size_t>(nblocks * per_block));
    partial.zero();

    QUAGGA_OMP(parallel num_threads(nt))
    {
      AlignedBuffer<double> prevd(kTile), prevw(kTile);
      QUAGGA_OMP_FOR(schedule(static))
      for (index_t task = 0; task < nblocks * ntiles; ++task) {
        const index_t b = task / ntiles, t = task % ntiles;
        const index_t r0 = b * kBlock, r1 = (r0 + kBlock < nr) ? r0 + kBlock : nr;
        const index_t c0 = t * tile, c1 = (c0 + tile < nc) ? c0 + tile : nc;
        simd::dispatch(kernels::col_sums<T>{}, x.data, mask, st, r0, r1, c0, c1, pivot.data(),
                       partial.data() + b * per_block, nc, prevd.data(), prevw.data());
      }
    }

    QUAGGA_OMP_PARALLEL_FOR(num_threads(nt) schedule(static))
    for (index_t j = 0; j < nc; ++j) {
      double a[kernels::kColAcc] = {};
      for (index_t b = 0; b < nblocks; ++b) {
        const double* p = partial.data() + b * per_block;
        for (int k = 0; k < kernels::kColAcc; ++k) a[k] += p[k * nc + j];
      }
      detail::finalize_moments(a[0], pivot[j], a[1], a[2], a[3], a[4], ddof, j, out);
      if (out.lag1) out.lag1[j] = detail::finalize_lag1(a[0], a[1], a[2], a[5], a[6], a[7], a[8]);
    }
  }

  // Per-row moments over columns.
  template <class T> void row_moments(View2D<const T> x, const std::uint8_t* mask, double ddof,
                                      const MomentsOut& out, int nthreads = 0) {
    constexpr index_t kRows = 64;
    const index_t nr = x.rows;
    const int nt = resolve_threads(nthreads);
    const index_t nchunks = (nr + kRows - 1) / kRows;
    QUAGGA_OMP(parallel num_threads(nt))
    {
      double buf[kernels::kRowAcc * kRows];
      QUAGGA_OMP_FOR(schedule(static))
      for (index_t c = 0; c < nchunks; ++c) {
        const index_t r0 = c * kRows, r1 = (r0 + kRows < nr) ? r0 + kRows : nr;
        simd::dispatch(kernels::row_sums<T>{}, x.data, mask, x.stride, x.cols, r0, r1,
                       out.lag1 != nullptr, buf);
        for (index_t i = r0; i < r1; ++i) {
          const double* o = buf + kernels::kRowAcc * (i - r0);
          detail::finalize_moments(o[0], o[1], o[2], o[3], o[4], o[5], ddof, i, out);
          if (out.lag1)
            out.lag1[i] = detail::finalize_lag1(o[0], o[2], o[3], o[6], o[7], o[8], o[9]);
        }
      }
    }
  }

}  // namespace quagga
#endif  // QUAGGA_ARCH
