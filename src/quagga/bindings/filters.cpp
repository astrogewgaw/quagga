// Copyright 2026 The quagga Authors
//
// Bindings: filter building blocks on (nchans, nsamples) data (affine
// transforms, flat-sample detection, baseline regression, subband MAD, IQRM).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <cstdint>
#include <string>
#include <vector>

#include "quagga/bindings/bindings.hpp"
#include "quagga/bindings/convert.hpp"
#include "quagga/filters/baseline.hpp"
#include "quagga/filters/iqrm.hpp"
#include "quagga/filters/mad.hpp"
#include "quagga/filters/transform.hpp"

namespace quagga::bindings {

namespace {

using Vec1D =
    nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Dbl1D =
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Dbl2D =
    nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Idx1D =
    nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

const float* OptVec(const Vec1D& v, std::size_t n, const char* name) {
  if (!v.is_valid()) return nullptr;
  if (v.shape(0) != n) {
    throw std::invalid_argument(std::string(name) + " has length " +
                                std::to_string(v.shape(0)) + ", expected " +
                                std::to_string(n));
  }
  return v.data();
}

std::vector<Index> SubbandLimits(const Idx1D& limits, std::size_t nrows) {
  if (limits.shape(0) < 2) {
    throw std::invalid_argument("limits needs at least two entries");
  }
  std::vector<Index> l(limits.shape(0));
  for (std::size_t s = 0; s < l.size(); ++s) {
    l[s] = static_cast<Index>(limits.data()[s]);
  }
  internal::CheckLimits(l.data(), static_cast<Index>(l.size() - 1),
                        static_cast<Index>(nrows));
  return l;
}

template <typename T>
void BindSubbandMadFor(nb::module_& m) {
  m.def(
      "subband_mad",
      [](const CArray2D<const T>& x, const MaskArg& mask, const Idx1D& limits,
         double scale, int nthreads) {
        const std::size_t nr = x.shape(0), nc = x.shape(1);
        const std::uint8_t* mp = MaskPtr(mask, nr, nc);
        const std::vector<Index> l = SubbandLimits(limits, nr);
        const std::size_t ns = l.size() - 1;
        auto mad = NewArray<double, 2>({ns, nc}),
             med = NewArray<double, 2>({ns, nc});
        {
          nb::gil_scoped_release release;
          SubbandMad(View(x), mp, l.data(), static_cast<Index>(ns), scale,
                     mad.data(), med.data(), nthreads);
        }
        return nb::make_tuple(mad, med);
      },
      nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
      nb::arg("limits").noconvert(), nb::arg("scale"), nb::arg("nthreads"),
      "(mad * scale, median) per channel subband and sample; shape (nsub, "
      "nsamples).");
}

template <typename T>
void BindFiltersFor(nb::module_& m) {
  m.def(
      "affine",
      [](const CArray2D<const T>& x, const MaskArg& mask, const Vec1D& a,
         const Vec1D& b, const Vec1D& c, const Vec1D& r, bool keep_masked,
         double fill, const std::string& out_dtype, int nthreads) {
        const std::size_t nr = x.shape(0), nc = x.shape(1);
        const std::uint8_t* mp = MaskPtr(mask, nr, nc);
        AffineCoeffs k{OptVec(a, nr, "a"), OptVec(b, nr, "b"),
                       OptVec(c, nr, "c"), OptVec(r, nc, "r")};
        auto run = [&](auto tag) {
          using Out = decltype(tag);
          auto out = NewArray<Out, 2>({nr, nc});
          {
            nb::gil_scoped_release release;
            Affine<T, Out>(View(x), mp, k, keep_masked, fill, Out{},
                           ViewMut(out), nthreads);
          }
          return nb::object(nb::cast(out));
        };
        if (out_dtype == "float32") return run(float{});
        if (out_dtype == "uint8") return run(std::uint8_t{});
        if (out_dtype == "uint16") return run(std::uint16_t{});
        throw std::invalid_argument(
            "out_dtype must be float32, uint8 or uint16");
      },
      nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
      nb::arg("a").none().noconvert(), nb::arg("b").none().noconvert(),
      nb::arg("c").none().noconvert(), nb::arg("r").none().noconvert(),
      nb::arg("keep_masked"), nb::arg("fill"), nb::arg("out_dtype"),
      nb::arg("nthreads"),
      "out = a[i] * x + b[i] * r[j] + c[i] as out_dtype (integers: round half "
      "to even, "
      "clip; NaN -> 0).");

  m.def(
      "weighted_col_sum",
      [](const CArray2D<const T>& x, const Dbl1D& w, int nthreads) {
        if (w.shape(0) != x.shape(0)) {
          throw std::invalid_argument("w must have nchans values");
        }
        auto out = NewArray<double, 1>({x.shape(1)});
        {
          nb::gil_scoped_release release;
          WeightedColSum(View(x), w.data(), out.data(), nthreads);
        }
        return out;
      },
      nb::arg("x").noconvert(), nb::arg("w").noconvert(), nb::arg("nthreads"),
      "out[j] = sum_i w[i] * x[i, j] (rows with w = 0 skipped).");

  m.def(
      "flat_columns",
      [](const CArray2D<const T>& x, const MaskArg& mask, int nthreads) {
        const std::uint8_t* mp = MaskPtr(mask, x.shape(0), x.shape(1));
        auto out = NewArray<bool, 1>({x.shape(1)});
        {
          nb::gil_scoped_release release;
          FlatColumns(View(x), mp, reinterpret_cast<std::uint8_t*>(out.data()),
                      nthreads);
        }
        return out;
      },
      nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
      nb::arg("nthreads"),
      "Samples whose valid values are all equal across channels (and their "
      "neighbours).");

  m.def(
      "regress_rows",
      [](const CArray2D<const T>& x, const MaskArg& mask, const Dbl1D& r,
         int nthreads) {
        const std::size_t nr = x.shape(0), nc = x.shape(1);
        const std::uint8_t* mp = MaskPtr(mask, nr, nc);
        if (r.shape(0) != nc) {
          throw std::invalid_argument("r must have nsamples values");
        }
        auto slope = NewArray<double, 1>({nr}),
             icpt = NewArray<double, 1>({nr});
        {
          nb::gil_scoped_release release;
          RegressRows(View(x), mp, r.data(), slope.data(), icpt.data(),
                      nthreads);
        }
        return nb::make_tuple(slope, icpt);
      },
      nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
      nb::arg("r").noconvert(), nb::arg("nthreads"),
      "(slope, intercept) of x[i, :] ~ slope * r + intercept.");

  BindSubbandMadFor<T>(m);

  m.def(
      "flag_subbands",
      [](const CArray2D<const T>& x, const MaskArg& mask, const Idx1D& limits,
         const Dbl2D& center, const Dbl2D& cut, bool two_sided, int nthreads) {
        const std::size_t nr = x.shape(0), nc = x.shape(1);
        const std::uint8_t* mp = MaskPtr(mask, nr, nc);
        const std::vector<Index> l = SubbandLimits(limits, nr);
        const std::size_t ns = l.size() - 1;
        if (center.shape(0) != ns || center.shape(1) != nc ||
            cut.shape(0) != ns || cut.shape(1) != nc) {
          throw std::invalid_argument(
              "center and cut must have shape (nsub, nsamples)");
        }
        auto out = NewArray<bool, 2>({nr, nc});
        std::int64_t added = 0;
        {
          nb::gil_scoped_release release;
          added = FlagSubbands(View(x), mp, l.data(), static_cast<Index>(ns),
                               center.data(), cut.data(), two_sided,
                               reinterpret_cast<std::uint8_t*>(out.data()),
                               nthreads);
        }
        return nb::make_tuple(out, added);
      },
      nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
      nb::arg("limits").noconvert(), nb::arg("center").noconvert(),
      nb::arg("cut").noconvert(), nb::arg("two_sided"), nb::arg("nthreads"),
      "(outliers outside mask, number flagged).");
}

}  // namespace

void BindFilters(nb::module_& m) {
  BindSubbandMadFor<double>(m);

  m.def(
      "iqrm_mask",
      [](const Dbl1D& x, Index radius, double threshold) {
        const std::size_t n = x.shape(0);
        auto out = NewArray<bool, 1>({n});
        nb::gil_scoped_release release;
        IqrmMask(x.data(), static_cast<Index>(n), radius, threshold,
                 reinterpret_cast<std::uint8_t*>(out.data()));
        return out;
      },
      nb::arg("x").noconvert(), nb::arg("radius"), nb::arg("threshold"),
      "IQRM outlier mask of a 1-D statistic (NaN = known bad).");

  m.def(
      "affine_inplace",
      [](CArray2D<float> x, const MaskArg& mask, const Vec1D& a, const Vec1D& b,
         const Vec1D& c, const Vec1D& r, bool keep_masked, double fill,
         int nthreads) {
        const std::size_t nr = x.shape(0), nc = x.shape(1);
        const std::uint8_t* mp = MaskPtr(mask, nr, nc);
        AffineCoeffs k{OptVec(a, nr, "a"), OptVec(b, nr, "b"),
                       OptVec(c, nr, "c"), OptVec(r, nc, "r")};
        nb::gil_scoped_release release;
        View2D<float> v = ViewMut(x);
        Affine<float, float>(v, mp, k, keep_masked, fill, 0.0f, v, nthreads);
      },
      nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
      nb::arg("a").none().noconvert(), nb::arg("b").none().noconvert(),
      nb::arg("c").none().noconvert(), nb::arg("r").none().noconvert(),
      nb::arg("keep_masked"), nb::arg("fill"), nb::arg("nthreads"),
      "In-place float32 affine transform.");

  BindFiltersFor<std::uint8_t>(m);
  BindFiltersFor<std::uint16_t>(m);
  BindFiltersFor<float>(m);
}

}  // namespace quagga::bindings
