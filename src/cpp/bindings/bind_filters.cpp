// Bindings: Phase 2 filter building blocks (affine transforms, lane fills,
// STRIPE patch detection and baseline regression, subband MAD).
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <cstdint>
#include <string>
#include <vector>

#include "common.hpp"
#include "quagga/core/transform.hpp"
#include "quagga/filters/iqrm.hpp"
#include "quagga/filters/mad.hpp"
#include "quagga/filters/stripe.hpp"

namespace quagga::bindings {

  namespace {

    using Vec1D = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using Dbl1D = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using Dbl2D = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    using Bool1D = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using Idx1D = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

    const float* opt_vec(const Vec1D& v, std::size_t n, const char* name) {
      if (!v.is_valid()) return nullptr;
      if (v.shape(0) != n)
        throw std::invalid_argument(std::string(name) + " has length " + std::to_string(v.shape(0))
                                    + ", expected " + std::to_string(n));
      return v.data();
    }

    const std::uint8_t* lane_flags(const Bool1D& v, std::size_t n, const char* name) {
      if (v.shape(0) != n)
        throw std::invalid_argument(std::string(name) + " has length " + std::to_string(v.shape(0))
                                    + ", expected " + std::to_string(n));
      return reinterpret_cast<const std::uint8_t*>(v.data());
    }

    std::vector<index_t> subband_limits(const Idx1D& limits, std::size_t ncols) {
      if (limits.shape(0) < 2) throw std::invalid_argument("limits needs at least two entries");
      std::vector<index_t> l(limits.shape(0));
      for (std::size_t s = 0; s < l.size(); ++s) l[s] = static_cast<index_t>(limits.data()[s]);
      detail::check_limits(l.data(), static_cast<index_t>(l.size() - 1),
                           static_cast<index_t>(ncols));
      return l;
    }

    template <class T> void bind_subband_mad_t(nb::module_& m) {
      m.def(
          "subband_mad",
          [](CArray2D<const T> x, MaskArg mask, Idx1D limits, double scale, int nthreads) {
            const std::size_t nr = x.shape(0), nc = x.shape(1);
            const std::uint8_t* mp = mask_ptr(mask, nr, nc);
            const std::vector<index_t> l = subband_limits(limits, nc);
            const std::size_t ns = l.size() - 1;
            auto mad = new_array<double, 2>({nr, ns}), med = new_array<double, 2>({nr, ns});
            {
              nb::gil_scoped_release release;
              subband_mad(view(x), mp, l.data(), static_cast<index_t>(ns), scale, mad.data(),
                          med.data(), nthreads);
            }
            return nb::make_tuple(mad, med);
          },
          nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
          nb::arg("limits").noconvert(), nb::arg("scale"), nb::arg("nthreads"),
          "(mad * scale, median) per row and subband; shape (nsamples, nsub).");
    }

    template <class T> void bind_filters_t(nb::module_& m) {
      m.def(
          "affine",
          [](CArray2D<const T> x, MaskArg mask, Vec1D a, Vec1D b, Vec1D c, Vec1D r,
             bool keep_masked, double fill, const std::string& out_dtype, int nthreads) {
            const std::size_t nr = x.shape(0), nc = x.shape(1);
            const std::uint8_t* mp = mask_ptr(mask, nr, nc);
            AffineCoeffs k{opt_vec(a, nc, "a"), opt_vec(b, nc, "b"), opt_vec(c, nc, "c"),
                           opt_vec(r, nr, "r")};
            auto run = [&](auto tag) {
              using Out = decltype(tag);
              auto out = new_array<Out, 2>({nr, nc});
              {
                nb::gil_scoped_release release;
                affine<T, Out>(view(x), mp, k, keep_masked, fill, Out{}, view_mut(out), nthreads);
              }
              return nb::object(nb::cast(out));
            };
            if (out_dtype == "float32") return run(float{});
            if (out_dtype == "uint8") return run(std::uint8_t{});
            if (out_dtype == "uint16") return run(std::uint16_t{});
            throw std::invalid_argument("out_dtype must be float32, uint8 or uint16");
          },
          nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
          nb::arg("a").none().noconvert(), nb::arg("b").none().noconvert(),
          nb::arg("c").none().noconvert(), nb::arg("r").none().noconvert(), nb::arg("keep_masked"),
          nb::arg("fill"), nb::arg("out_dtype"), nb::arg("nthreads"),
          "out = a[j] * x + r[i] * b[j] + c[j] as out_dtype (integers: round half to even, "
          "clip; NaN -> 0).");

      m.def(
          "row_weighted_sum",
          [](CArray2D<const T> x, Dbl1D w, int nthreads) {
            if (w.shape(0) != x.shape(1)) throw std::invalid_argument("w must have nchans values");
            auto out = new_array<double, 1>({x.shape(0)});
            {
              nb::gil_scoped_release release;
              row_weighted_sum(view(x), w.data(), out.data(), nthreads);
            }
            return out;
          },
          nb::arg("x").noconvert(), nb::arg("w").noconvert(), nb::arg("nthreads"),
          "out[i] = sum_j w[j] * x[i, j].");

      m.def(
          "patch_detect",
          [](CArray2D<const T> x, MaskArg mask, int nthreads) {
            const std::uint8_t* mp = mask_ptr(mask, x.shape(0), x.shape(1));
            auto out = new_array<bool, 1>({x.shape(0)});
            {
              nb::gil_scoped_release release;
              patch_detect(view(x), mp, reinterpret_cast<std::uint8_t*>(out.data()), nthreads);
            }
            return out;
          },
          nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(), nb::arg("nthreads"),
          "Rows with zero variance (and their neighbours).");

      m.def(
          "fill_rows",
          [](CArray2D<T> x, Bool1D rows, MaskArg mask, const std::string& method, double value,
             std::uint64_t seed, int nthreads) {
            const std::uint8_t* rp = lane_flags(rows, x.shape(0), "rows");
            const std::uint8_t* mp = mask_ptr(mask, x.shape(0), x.shape(1));
            const FillMethod fm = parse_fill(method);
            nb::gil_scoped_release release;
            return fill_rows(view_mut(x), rp, mp, fm, value, seed, nthreads);
          },
          nb::arg("x").noconvert(), nb::arg("rows").noconvert(), nb::arg("mask").none().noconvert(),
          nb::arg("method"), nb::arg("value"), nb::arg("seed"), nb::arg("nthreads"),
          "Replace flagged rows in place.");

      m.def(
          "fill_channels",
          [](CArray2D<T> x, Bool1D chans, Dbl1D mean, Dbl1D std, std::uint64_t seed, int nthreads) {
            const std::size_t nc = x.shape(1);
            const std::uint8_t* cp = lane_flags(chans, nc, "chans");
            if (mean.shape(0) != nc) throw std::invalid_argument("mean must have nchans values");
            if (std.is_valid() && std.shape(0) != nc)
              throw std::invalid_argument("std must have nchans values");
            nb::gil_scoped_release release;
            return fill_channels(view_mut(x), cp, mean.data(),
                                 std.is_valid() ? std.data() : nullptr, seed, nthreads);
          },
          nb::arg("x").noconvert(), nb::arg("chans").noconvert(), nb::arg("mean").noconvert(),
          nb::arg("std").none().noconvert(), nb::arg("seed"), nb::arg("nthreads"),
          "Replace flagged channels in place with mean + std * N(0, 1).");

      m.def(
          "regress_columns",
          [](CArray2D<const T> x, MaskArg mask, Dbl1D r, int nthreads) {
            const std::size_t nr = x.shape(0), nc = x.shape(1);
            const std::uint8_t* mp = mask_ptr(mask, nr, nc);
            if (r.shape(0) != nr) throw std::invalid_argument("r must have nsamples values");
            auto slope = new_array<double, 1>({nc}), icpt = new_array<double, 1>({nc});
            {
              nb::gil_scoped_release release;
              regress_columns(view(x), mp, r.data(), slope.data(), icpt.data(), nthreads);
            }
            return nb::make_tuple(slope, icpt);
          },
          nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(), nb::arg("r").noconvert(),
          nb::arg("nthreads"), "(slope, intercept) of x[:, j] ~ slope * r + intercept.");

      bind_subband_mad_t<T>(m);

      m.def(
          "flag_subbands",
          [](CArray2D<const T> x, MaskArg mask, Idx1D limits, Dbl2D center, Dbl2D cut,
             bool two_sided, int nthreads) {
            const std::size_t nr = x.shape(0), nc = x.shape(1);
            const std::uint8_t* mp = mask_ptr(mask, nr, nc);
            const std::vector<index_t> l = subband_limits(limits, nc);
            const std::size_t ns = l.size() - 1;
            if (center.shape(0) != nr || center.shape(1) != ns || cut.shape(0) != nr
                || cut.shape(1) != ns)
              throw std::invalid_argument("center and cut must have shape (nsamples, nsub)");
            auto out = new_array<bool, 2>({nr, nc});
            std::int64_t added = 0;
            {
              nb::gil_scoped_release release;
              added = flag_subbands(view(x), mp, l.data(), static_cast<index_t>(ns), center.data(),
                                    cut.data(), two_sided,
                                    reinterpret_cast<std::uint8_t*>(out.data()), nthreads);
            }
            return nb::make_tuple(out, added);
          },
          nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
          nb::arg("limits").noconvert(), nb::arg("center").noconvert(), nb::arg("cut").noconvert(),
          nb::arg("two_sided"), nb::arg("nthreads"), "(mask | outliers, number newly flagged).");
    }

  }  // namespace

  void bind_filters(nb::module_& m) {
    bind_subband_mad_t<double>(m);

    m.def(
        "iqrm_mask",
        [](Dbl1D x, index_t radius, double threshold) {
          const std::size_t n = x.shape(0);
          auto out = new_array<bool, 1>({n});
          nb::gil_scoped_release release;
          iqrm_mask(x.data(), static_cast<index_t>(n), radius, threshold,
                    reinterpret_cast<std::uint8_t*>(out.data()));
          return out;
        },
        nb::arg("x").noconvert(), nb::arg("radius"), nb::arg("threshold"),
        "IQRM outlier mask of a 1-D statistic (NaN = known bad).");

    m.def(
        "affine_inplace",
        [](CArray2D<float> x, MaskArg mask, Vec1D a, Vec1D b, Vec1D c, Vec1D r, bool keep_masked,
           double fill, int nthreads) {
          const std::size_t nr = x.shape(0), nc = x.shape(1);
          const std::uint8_t* mp = mask_ptr(mask, nr, nc);
          AffineCoeffs k{opt_vec(a, nc, "a"), opt_vec(b, nc, "b"), opt_vec(c, nc, "c"),
                         opt_vec(r, nr, "r")};
          nb::gil_scoped_release release;
          View2D<float> v = view_mut(x);
          affine<float, float>(v, mp, k, keep_masked, fill, 0.0f, v, nthreads);
        },
        nb::arg("x").noconvert(), nb::arg("mask").none().noconvert(),
        nb::arg("a").none().noconvert(), nb::arg("b").none().noconvert(),
        nb::arg("c").none().noconvert(), nb::arg("r").none().noconvert(), nb::arg("keep_masked"),
        nb::arg("fill"), nb::arg("nthreads"), "In-place float32 affine transform.");

    bind_filters_t<std::uint8_t>(m);
    bind_filters_t<std::uint16_t>(m);
    bind_filters_t<float>(m);
  }

}  // namespace quagga::bindings
