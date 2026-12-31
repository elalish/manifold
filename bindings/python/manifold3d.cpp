// Copyright 2022 The Manifold Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// nanobind includes Python.h, which must come before any standard header: it
// sets feature macros such as _POSIX_C_SOURCE that they would set otherwise.
#include "nanobind/nanobind.h"
// (keep the above first)
#include <optional>
#include <string>

#include "autogen_docstrings.inl"  // generated in build folder
#include "manifold/cross_section.h"
#include "manifold/manifold.h"
#include "manifold/polygon.h"
#include "nanobind/ndarray.h"
#include "nanobind/operators.h"
#include "nanobind/stl/function.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/pair.h"
#include "nanobind/stl/tuple.h"
#include "nanobind/stl/variant.h"
#include "nanobind/stl/vector.h"

namespace nb = nanobind;
using namespace manifold;

template <class T>
struct la_name {};
template <>
struct la_name<vec3> {
  static constexpr char const name[] = "Doublex3";
  static constexpr char const multi_input_name[] = "DoubleNx3Input";
  static constexpr char const multi_name[] = "DoubleNx3";
};
template <>
struct la_name<vec2> {
  static constexpr char const name[] = "Doublex2";
  static constexpr char const multi_input_name[] = "DoubleNx2Input";
  static constexpr char const multi_name[] = "DoubleNx2";
};
template <>
struct la_name<ivec3> {
  static constexpr char const name[] = "Intx3";
  static constexpr char const multi_input_name[] = "IntNx3";
  static constexpr char const multi_name[] = "IntNx3";
};
template <>
struct la_name<mat3x4> {
  static constexpr char const name[] = "Double3x4";
};
template <>
struct la_name<mat2x3> {
  static constexpr char const name[] = "Double2x3";
};

// handle la::vecN
template <class T, int N>
struct nb::detail::type_caster<la::vec<T, N>> {
  using la_type = la::vec<T, N>;
  NB_TYPE_CASTER(la_type, const_name(la_name<la_type>::name));

  bool from_python(handle src, uint8_t flags, cleanup_list* cleanup) noexcept {
    size_t size;
    PyObject* temp;
    PyObject** o = seq_get(src.ptr(), &size, &temp);
    bool success = o != nullptr && size == N;
    make_caster<T> t_cast;
    for (size_t i = 0; success && i < size; i++) {
      success = t_cast.from_python(o[i], flags, cleanup);
      if (success) value[i] = t_cast.value;
    }
    Py_XDECREF(temp);
    return success;
  }
  static handle from_cpp(la_type vec, rv_policy policy,
                         cleanup_list* cleanup) noexcept {
    nb::list out;
    for (int i = 0; i < N; i++) out.append(vec[i]);
    return out.release();
  }
};

// handle la::matMxN
template <class T, int C, int R>
struct nb::detail::type_caster<la::mat<T, R, C>> {
  using la_type = la::mat<T, R, C>;
  using numpy_type = nb::ndarray<nb::numpy, T, nb::shape<R, C>>;
  NB_TYPE_CASTER(la_type, const_name(la_name<la_type>::name));

  bool from_python(handle src, uint8_t flags, cleanup_list* cleanup) noexcept {
    size_t rows;
    PyObject* temp;
    PyObject** o = seq_get(src.ptr(), &rows, &temp);
    bool success = o != nullptr && rows == R;
    for (size_t i = 0; success && i < R; i++) {
      size_t cols;
      PyObject* row_temp;
      PyObject** row = seq_get(o[i], &cols, &row_temp);
      success = row != nullptr && cols == C;
      make_caster<T> t_cast;
      for (size_t j = 0; success && j < C; j++) {
        success = t_cast.from_python(row[j], flags, cleanup);
        if (success) value[j][i] = t_cast.value;
      }
      Py_XDECREF(row_temp);
    }
    Py_XDECREF(temp);
    return success;
  }
  static handle from_cpp(la_type mat, rv_policy policy,
                         cleanup_list* cleanup) noexcept {
    std::array<T, R * C> buffer;
    for (int i = 0; i < R; i++) {
      for (int j = 0; j < C; j++) {
        // py is (Rows, Cols), la is (Cols, Rows)
        buffer[i * C + j] = mat[j][i];
      }
    }
    numpy_type arr{buffer.data(), {R, C}, nb::handle()};
    // we must copy the underlying data
    return make_caster<numpy_type>::from_cpp(arr, rv_policy::copy, cleanup);
  }
};

// handle std::vector<la::vecN>
template <class T, int N>
struct nb::detail::type_caster<std::vector<la::vec<T, N>>> {
  using la_type = la::vec<T, N>;
  using numpy_type = nb::ndarray<nb::numpy, T, nb::shape<-1, N>>;
  NB_TYPE_CASTER(std::vector<la_type>,
                 io_name(la_name<la_type>::multi_input_name,
                         la_name<la_type>::multi_name));

  bool from_python(handle src, uint8_t flags, cleanup_list* cleanup) noexcept {
    make_caster<numpy_type> arr_cast;
    if (arr_cast.from_python(src, flags, cleanup)) {
      size_t num_vec = arr_cast.value.shape(0);
      value.resize(num_vec);
      for (size_t i = 0; i < num_vec; i++) {
        for (int j = 0; j < N; j++) {
          value[i][j] = arr_cast.value(i, j);
        }
      }
    } else {
      size_t num_vec;
      PyObject* temp;
      PyObject** o = seq_get(src.ptr(), &num_vec, &temp);
      bool success = o != nullptr;
      if (success) value.resize(num_vec);
      for (size_t i = 0; success && i < num_vec; i++) {
        make_caster<la_type> vec_cast;
        success = vec_cast.from_python(o[i], flags, cleanup);
        if (success) value[i] = vec_cast.value;
      }
      Py_XDECREF(temp);
      return success;
    }
    return true;
  }
  static handle from_cpp(Value vec, rv_policy policy,
                         cleanup_list* cleanup) noexcept {
    static_assert(sizeof(la_type) == N * sizeof(T),
                  "vector -> numpy requires packed structs");
    numpy_type arr{vec.data(), {vec.size(), N}, nb::handle()};
    // vec stays alive through the copy. An intermediate scalar buffer would
    // add another full copy: ndarray's move policy copies too. Keep NumPy's
    // ownership of the result, including its writeability and resize support.
    return make_caster<numpy_type>::from_cpp(arr, rv_policy::copy, cleanup);
  }
};

// handle VecView<la::vecN>
template <class T, int N>
struct nb::detail::type_caster<manifold::VecView<la::vec<T, N>>> {
  using la_type = la::vec<T, N>;
  using numpy_type = nb::ndarray<nb::numpy, T, nb::shape<-1, N>>;
  NB_TYPE_CASTER(manifold::VecView<la_type>,
                 const_name(la_name<la_type>::multi_name));

  static handle from_cpp(Value vec, rv_policy policy,
                         cleanup_list* cleanup) noexcept {
    size_t num_vec = vec.size();
    // assume packed struct
    static_assert(alignof(la::vec<T, N>) <= (N * sizeof(T)),
                  "VecView -> numpy requires packed structs");
    static_assert(sizeof(la::vec<T, N>) == (N * sizeof(T)),
                  "VecView -> numpy requires packed structs");
    numpy_type arr{vec.data(), {num_vec, N}, nb::handle()};
    // we must copy the underlying data
    return make_caster<numpy_type>::from_cpp(arr, rv_policy::copy, cleanup);
  }
};

template <typename T>
std::vector<T> toVector(const T* arr, size_t size) {
  return std::vector<T>(arr, arr + size);
}

using namespace manifold_docstrings;

Box ToBox(const std::vector<double>& bounds) {
  // Same format as Manifold.bounding_box
  if (bounds.size() != 6)
    throw std::runtime_error("bounds must have 6 elements");
  // Box's two-point constructor would sort the corners.
  Box box;
  box.min = vec3(bounds[0], bounds[1], bounds[2]);
  box.max = vec3(bounds[3], bounds[4], bounds[5]);
  return box;
}

using RangeCallback = std::function<nb::object(
    std::tuple<double, double, double, double, double, double>)>;

LevelSetRangeQuery RangeQuery(const RangeCallback& range) {
  if (!range) return {};
  return [&range](const Box& b) {
    return bool(nb::bool_(
        range({b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z})));
  };
}

// Wraps sdf, a function from an (N, 3) array of points to their N values, as
// the batch function of LevelSetBatch. LevelSetBatch calls it only from the
// calling thread, so it is safe to call into Python.
std::function<void(VecView<const vec3>, VecView<double>)> BatchSdf(
    const nb::callable& sdf) {
  return [&sdf](VecView<const vec3> points, VecView<double> values) {
    using Points = nb::ndarray<nb::numpy, const double, nb::shape<-1, 3>>;
    // A copy, so sdf may keep the array after it returns.
    const nb::object array =
        nb::cast(Points(&points.data()->x, {points.size(), 3}, nb::handle()),
                 nb::rv_policy::copy);
    const nb::object result = sdf(array);
    nb::ndarray<double, nb::shape<-1>, nb::c_contig> resultArray;
    std::vector<double> resultList;
    // An array, or else any sequence of numbers such as a list.
    bool valid = nb::try_cast(result, resultArray);
    if (valid) {
      resultList.assign(resultArray.data(),
                        resultArray.data() + resultArray.shape(0));
    } else {
      valid = nb::try_cast(result, resultList);
    }
    if (!valid || resultList.size() != values.size())
      throw std::runtime_error("sdf must return an array of " +
                               std::to_string(values.size()) + " values");
    std::copy(resultList.begin(), resultList.end(), values.data());
  };
}

// Copies the array that a batch warp function returned.
void CopyVerts(const nb::object& array, VecView<vec3> verts) {
  nb::ndarray<double, nb::shape<-1, 3>, nanobind::c_contig> points;
  if (!nb::try_cast(array, points) || points.ndim() != 2 ||
      points.shape(0) != verts.size())
    throw std::runtime_error("Invalid vector shape, expected (" +
                             std::to_string(verts.size()) + ", 3)");
  if (verts.size() > 0)
    std::copy(points.data(), points.data() + verts.size() * 3,
              &verts.data()->x);
}

// Releases the GIL while the C++ call runs. Used on the calls that observe an
// ExecutionContext, so another Python thread can cancel them.
using release_gil = nb::call_guard<nb::gil_scoped_release>;

// The factories take `quality=` as an int or a CircularQuality.
using QualityArg = std::optional<std::variant<CircularQuality, int>>;
CircularQuality ToQuality(const QualityArg& quality) {
  if (!quality) return {};
  if (const int* segments = std::get_if<int>(&*quality)) return {*segments};
  return std::get<CircularQuality>(*quality);
}

// Thrown for a Manifold with an error status. The module's translator turns it
// into ManifoldError, or ManifoldCancelled for Error.Cancelled, with the status
// as `code`. It needs no GIL, so calls that release the GIL can throw it.
struct StatusError : std::exception {
  Manifold::Error code;
  explicit StatusError(Manifold::Error code) : code(code) {}
  const char* what() const noexcept override { return ToString(code); }
};

// Checks a call's Manifold result, or an input the call evaluates anyway.
// Every error path leaves an empty Manifold, so Status() is only asked of an
// empty one.
Manifold Check(Manifold m) {
  if (m.IsEmpty()) {
    const Manifold::Error code = m.Status();
    if (code != Manifold::Error::NoError) throw StatusError(code);
  }
  return m;
}

// strip original :params: and replace with ours
const std::string manifold__rotate_xyz =
    manifold__rotate__x_degrees__y_degrees__z_degrees;
const std::string manifold__rotate__degrees =
    manifold__rotate_xyz.substr(0, manifold__rotate_xyz.find(":param")) +
    ":param degrees: [X, Y, Z] rotation in degrees.";

NB_MODULE(manifold3d, m) {
  m.doc() = "Python binding for the Manifold library.";

  // The finest relative precision, and the precision of a Manifold made from a
  // Mesh64.
  m.attr("MIN_RELATIVE_PRECISION") = kMinRelativePrecision;

  nb::class_<CircularQuality>(m, "CircularQuality")
      .def(
          "__init__",
          [](CircularQuality* self, int segments, double minAngle,
             double minEdgeLength) {
            new (self) CircularQuality{segments, minAngle, minEdgeLength};
          },
          nb::arg("segments") = CircularQuality{}.segments,
          nb::arg("min_angle") = CircularQuality{}.minAngle,
          nb::arg("min_edge_length") = CircularQuality{}.minEdgeLength)
      .def_rw("segments", &CircularQuality::segments)
      .def_rw("min_angle", &CircularQuality::minAngle)
      .def_rw("min_edge_length", &CircularQuality::minEdgeLength)
      .def("segments_for", &CircularQuality::SegmentsFor, nb::arg("radius"),
           circular_quality__segments_for__radius)
      .def_static("for_divisions", &CircularQuality::ForDivisions,
                  nb::arg("divisions"), nb::arg("degrees"),
                  circular_quality__for_divisions__divisions__degrees);

  // nb::exception would only set the message, so this translator builds the
  // instance itself to give it `code`.
  static PyObject* errorTypes[2];
  errorTypes[0] = PyErr_NewExceptionWithDoc(
      "manifold3d.ManifoldError",
      "Raised by a call that evaluates a Manifold with an error status. "
      "`code` holds the Error, and the message is str(code).",
      PyExc_Exception, nullptr);
  errorTypes[1] = PyErr_NewExceptionWithDoc(
      "manifold3d.ManifoldCancelled",
      "The ManifoldError raised when an ExecutionContext was cancelled. "
      "`code` is Error.Cancelled.",
      errorTypes[0], nullptr);
  m.attr("ManifoldError") = nb::handle(errorTypes[0]);
  m.attr("ManifoldCancelled") = nb::handle(errorTypes[1]);
  nb::register_exception_translator([](const std::exception_ptr& p, void*) {
    try {
      std::rethrow_exception(p);
    } catch (const StatusError& e) {
      nb::handle type =
          errorTypes[e.code == Manifold::Error::Cancelled ? 1 : 0];
      nb::object exc = type(e.what());
      exc.attr("code") = e.code;
      PyErr_SetObject(type.ptr(), exc.ptr());
    }
  });

  m.def("triangulate", &Triangulate, nb::arg("polygons"),
        nb::arg("epsilon") = -1, nb::arg("allow_convex") = true,
        triangulate__polygons__epsilon__allow_convex);

  m.def(
      "version",
      []() {
        const auto v = Version();
        return std::make_tuple(v[0], v[1], v[2]);
      },
      "Returns the version of the Manifold library.\n\n"
      ":return: Version as (major, minor, patch).");

  nb::class_<Manifold>(
      m, "Manifold",
      "A solid, an oriented 2-manifold triangle mesh. A failed construction "
      "or operation gives a Manifold with an error status, which raises "
      "ManifoldError, with the status as `code`, once a call evaluates it. "
      "Calls that return a Manifold check their result, and queries such as "
      "to_mesh(), volume() and is_empty() check their inputs. Booleans, "
      "transforms, trim_by_plane() and with_context() never raise, and "
      "status() reads the error without raising. A cancelled "
      "ExecutionContext raises ManifoldCancelled from the calls that observe "
      "it. Empty input gives an empty result with no error.")
      .def(nb::init<>(), manifold__manifold)
      .def(
          "__init__",
          [](Manifold* self, const MeshGL& mesh) {
            new (self) Manifold(Check(Manifold(mesh)));
          },
          nb::arg("mesh"), manifold__manifold__mesh_gl)
      .def(
          "__init__",
          [](Manifold* self, const MeshGL64& mesh) {
            new (self) Manifold(Check(Manifold(mesh)));
          },
          nb::arg("mesh"), manifold__manifold__mesh_gl64)
      .def(nb::self + nb::self, manifold__operator_plus__q)
      .def(nb::self - nb::self, manifold__operator_minus__q)
      .def(nb::self ^ nb::self, manifold__operator_xor__q)
      .def(
          "hull", [](const Manifold& self) { return Check(self.Hull()); },
          manifold__hull, release_gil())
      .def_static(
          "batch_hull",
          [](std::vector<Manifold> ms) { return Check(Manifold::Hull(ms)); },
          nb::arg("manifolds"), manifold__hull__manifolds)
      .def_static(
          "hull_points",
          [](std::vector<vec3> pts) { return Check(Manifold::Hull(pts)); },
          nb::arg("points"), manifold__hull__points)
      .def(
          "convex_decomposition",
          [](const Manifold& self, double tolerance) {
            std::vector<Manifold> pieces = self.ConvexDecomposition(tolerance);
            for (const Manifold& piece : pieces) Check(piece);
            return pieces;
          },
          nb::arg("tolerance") = 0, manifold__convex_decomposition__tolerance,
          release_gil())
      .def("transform", &Manifold::Transform, nb::arg("m"),
           manifold__transform__m)
      .def("translate", &Manifold::Translate, nb::arg("v"),
           manifold__translate__v)
      .def("scale", &Manifold::Scale, nb::arg("v"), manifold__scale__v)
      .def(
          "scale",
          [](const Manifold& self, double s) { return self.Scale({s, s, s}); },
          nb::arg("s"),
          "Scale this Manifold in space. This operation can be chained. "
          "Transforms are combined and applied lazily.\n\n"
          ":param s: The scalar to multiply every vertex by component.")
      .def("mirror", &Manifold::Mirror, nb::arg("normal"),
           manifold__mirror__normal)
      .def(
          "rotate",
          [](const Manifold& self, vec3 degrees) {
            return self.Rotate(degrees.x, degrees.y, degrees.z);
          },
          nb::arg("degrees"), manifold__rotate__degrees.c_str())
      .def(
          "warp",
          [](const Manifold& self, std::function<vec3(vec3)> warp_func) {
            // need a wrapper because python cant modify a reference in-place
            return Check(
                self.Warp([&warp_func](vec3& v) { v = warp_func(v); }));
          },
          nb::arg("warp_func"), manifold__warp__warp_func)
      .def(
          "warp_batch",
          [](const Manifold& self,
             std::function<nb::object(VecView<vec3>)> warp_func) {
            // need a wrapper because python cant modify a reference in-place
            return Check(self.WarpBatch(
                [&warp_func](VecView<vec3> v) { CopyVerts(warp_func(v), v); }));
          },
          nb::arg("warp_func"), manifold__warp_batch__warp_func)
      .def(
          "set_properties",
          [](const Manifold& self, int newNumProp,
             const std::function<nb::object(
                 vec3, const nb::ndarray<nb::numpy, const double,
                                         nb::c_contig>&)>& f) {
            const int oldNumProp = self.NumProp();
            return Check(self.SetProperties(
                newNumProp,
                [newNumProp, oldNumProp, &f](double* newProps, vec3 v,
                                             const double* oldProps) {
                  auto result = f(
                      v, nb::ndarray<nb::numpy, const double, nb::c_contig>(
                             oldProps, {static_cast<unsigned long>(oldNumProp)},
                             nb::handle()));
                  nb::ndarray<double, nb::shape<-1>> array;
                  std::vector<double> vec;
                  if (nb::try_cast(result, array)) {
                    if (array.ndim() != 1 ||
                        array.shape(0) != static_cast<size_t>(newNumProp))
                      throw std::runtime_error(
                          "Invalid vector shape, expected (" +
                          std::to_string(newNumProp) + ")");
                    for (int i = 0; i < newNumProp; i++) newProps[i] = array(i);
                  } else if (nb::try_cast(result, vec)) {
                    if (vec.size() != static_cast<size_t>(newNumProp))
                      throw std::runtime_error(
                          "Invalid vector length, expected " +
                          std::to_string(newNumProp));
                    for (int i = 0; i < newNumProp; i++) newProps[i] = vec[i];
                  } else {
                    throw std::runtime_error(
                        "Callback in set_properties should return an array");
                  }
                }));
          },
          nb::arg("num_prop"), nb::arg("prop_func"),
          manifold__set_properties__num_prop__prop_func)
      .def(
          "calculate_curvature",
          [](const Manifold& self, int gaussianIdx, int meanIdx) {
            return Check(self.CalculateCurvature(gaussianIdx, meanIdx));
          },
          nb::arg("gaussian_idx"), nb::arg("mean_idx"),
          manifold__calculate_curvature__gaussian_idx__mean_idx)
      .def(
          "min_gap",
          [](const Manifold& self, const Manifold& other, double searchLength) {
            return Check(self).MinGap(Check(other), searchLength);
          },
          nb::arg("other"), nb::arg("search_length"),
          manifold__min_gap__other__search_length)
      .def(
          "ray_cast",
          [](const Manifold& self, vec3 origin, vec3 endpoint) {
            return Check(self).RayCast(origin, endpoint);
          },
          nb::arg("origin"), nb::arg("endpoint"),
          "Cast a ray segment, returning all hits sorted by distance.")
      .def(
          "nearest_point",
          [](const Manifold& self, const std::vector<vec3>& points) {
            return Check(self).NearestPoint(points);
          },
          nb::arg("points"), manifold__nearest_point__points)
      .def(
          "winding_number",
          [](const Manifold& self, const std::vector<vec3>& points) {
            return Check(self).WindingNumber(points);
          },
          nb::arg("points"),
          "Returns the winding number of this manifold around each of the "
          "given points. 0 means outside, non-zero means inside.")
      .def(
          "calculate_normals",
          [](const Manifold& self, double minSharpAngle) {
            return Check(self.CalculateNormals(minSharpAngle));
          },
          nb::arg("min_sharp_angle") = 52.5,
          manifold__calculate_normals__min_sharp_angle)
      .def(
          "flag_normals",
          [](const Manifold& self, bool hasNormals) {
            return Check(self.FlagNormals(hasNormals));
          },
          nb::arg("has_normals"), manifold__flag_normals__has_normals)
      .def(
          "smooth_by_normals",
          [](const Manifold& self) { return Check(self.SmoothByNormals()); },
          manifold__smooth_by_normals)
      .def(
          "refine",
          [](const Manifold& self, int n) { return Check(self.Refine(n)); },
          nb::arg("n"), manifold__refine__n, release_gil())
      .def(
          "refine_to_length",
          [](const Manifold& self, double length) {
            return Check(self.RefineToLength(length));
          },
          nb::arg("length"), manifold__refine_to_length__length, release_gil())
      .def(
          "refine_to_tolerance",
          [](const Manifold& self, double tolerance) {
            return Check(self.RefineToTolerance(tolerance));
          },
          nb::arg("tolerance"), manifold__refine_to_tolerance__tolerance,
          release_gil())
      .def(
          "to_mesh",
          [](const Manifold& self) { return Check(self).GetMeshGL(); },
          manifold__get_mesh_gl)
      .def(
          "to_mesh64",
          [](const Manifold& self) { return Check(self).GetMeshGL64(); },
          manifold__get_mesh_gl64)
      .def(
          "num_vert",
          [](const Manifold& self) { return Check(self).NumVert(); },
          manifold__num_vert)
      .def(
          "num_edge",
          [](const Manifold& self) { return Check(self).NumEdge(); },
          manifold__num_edge)
      .def(
          "num_tri", [](const Manifold& self) { return Check(self).NumTri(); },
          manifold__num_tri)
      .def(
          "num_prop",
          [](const Manifold& self) { return Check(self).NumProp(); },
          manifold__num_prop)
      .def(
          "num_prop_vert",
          [](const Manifold& self) { return Check(self).NumPropVert(); },
          manifold__num_prop_vert)
      .def(
          "genus", [](const Manifold& self) { return Check(self).Genus(); },
          manifold__genus)
      .def(
          "volume", [](const Manifold& self) { return Check(self).Volume(); },
          manifold__volume)
      .def(
          "centroid",
          [](const Manifold& self) { return Check(self).Centroid(); },
          manifold__centroid)
      .def(
          "surface_area",
          [](const Manifold& self) { return Check(self).SurfaceArea(); },
          manifold__surface_area)
      .def(
          "original_id",
          [](const Manifold& self) { return Check(self).OriginalID(); },
          manifold__original_id)
      .def(
          "simplify",
          [](const Manifold& self, double tolerance) {
            return Check(self.Simplify(tolerance));
          },
          nb::arg("tolerance") = 0, manifold__simplify__tolerance)
      .def(
          "remove_degenerates",
          [](const Manifold& self) { return Check(self.RemoveDegenerates()); },
          manifold__remove_degenerates)
      .def(
          "as_original",
          [](const Manifold& self, int id) {
            return Check(self.AsOriginal(id));
          },
          nb::arg("id") = -1, manifold__as_original__id)
      .def(
          "is_empty",
          [](const Manifold& self) { return Check(self).IsEmpty(); },
          manifold__is_empty)
      .def(
          "decompose",
          [](const Manifold& self) {
            std::vector<Manifold> parts = self.Decompose();
            for (const Manifold& part : parts) Check(part);
            return parts;
          },
          manifold__decompose)
      .def(
          "split",
          [](const Manifold& self, const Manifold& cutter) {
            auto [first, second] = self.Split(cutter);
            return std::make_pair(Check(first), Check(second));
          },
          nb::arg("cutter"), manifold__split__cutter)
      .def(
          "split_by_plane",
          [](const Manifold& self, vec3 normal, double originOffset) {
            auto [first, second] = self.SplitByPlane(normal, originOffset);
            return std::make_pair(Check(first), Check(second));
          },
          nb::arg("normal"), nb::arg("origin_offset"),
          manifold__split_by_plane__normal__origin_offset)
      .def("trim_by_plane", &Manifold::TrimByPlane, nb::arg("normal"),
           nb::arg("origin_offset"),
           manifold__trim_by_plane__normal__origin_offset)
      .def(
          "minkowski_sum",
          [](const Manifold& self, const Manifold& other) {
            return Check(self.MinkowskiSum(other));
          },
          nb::arg("other"), manifold__minkowski_sum__other, release_gil())
      .def(
          "minkowski_difference",
          [](const Manifold& self, const Manifold& other) {
            return Check(self.MinkowskiDifference(other));
          },
          nb::arg("other"), manifold__minkowski_difference__other,
          release_gil())
      .def(
          "sweep",
          [](const Manifold& self, const std::vector<mat3x4>& path) {
            return Check(self.Sweep(path));
          },
          nb::arg("path"), manifold__sweep__path, release_gil())
      .def(
          "sweep",
          [](const Manifold& self, int numSteps,
             std::function<vec3(vec3, double)> warp_func) {
            return Check(
                self.Sweep(numSteps, [&warp_func](vec3& v, double time) {
                  v = warp_func(v, time);
                }));
          },
          nb::arg("num_steps"), nb::arg("warp_func"),
          manifold__sweep__num_steps__warp_func)
      .def(
          "sweep_batch",
          [](const Manifold& self, int numSteps,
             std::function<nb::object(VecView<vec3>, double)> warp_func) {
            return Check(self.SweepBatch(
                numSteps, [&warp_func](VecView<vec3> v, double time) {
                  CopyVerts(warp_func(v, time), v);
                }));
          },
          nb::arg("num_steps"), nb::arg("warp_func"),
          manifold__sweep_batch__num_steps__warp_func)
      .def(
          "remove_overlaps",
          [](const Manifold& self) { return Check(self.RemoveOverlaps()); },
          manifold__remove_overlaps, release_gil())
      .def(
          "slice",
          [](const Manifold& self, double height) {
            return CrossSection(Check(self).Slice(height));
          },
          nb::arg("height") = 0.0, manifold__slice__height)
      .def(
          "project",
          [](const Manifold& self) {
            return CrossSection(Check(self).Project());
          },
          "Returns a CrossSection of the projected outline of this object onto "
          "the X-Y plane. The outline polygons are combined with the positive "
          "fill rule.")
      .def("status", &Manifold::Status, manifold__status, release_gil())
      .def("with_context", &Manifold::WithContext, nb::arg("ctx"),
           manifold__with_context__ctx)
      .def(
          "with_precision",
          [](const Manifold& self, double relPrecision) {
            return Check(self.WithPrecision(relPrecision));
          },
          nb::arg("rel_precision"), manifold__with_precision__rel_precision,
          release_gil())
      .def(
          "get_precision",
          [](const Manifold& self) {
            // GetPrecision evaluates under the attached context, so the
            // check comes after it to see a cancel.
            const double precision = self.GetPrecision();
            Check(self);
            return precision;
          },
          manifold__get_precision, release_gil())
      .def(
          "bounding_box",
          [](const Manifold& self) {
            Box b = Check(self).BoundingBox();
            return nb::make_tuple(b.min[0], b.min[1], b.min[2], b.max[0],
                                  b.max[1], b.max[2]);
          },
          "Gets the manifold bounding box as a tuple "
          "(xmin, ymin, zmin, xmax, ymax, zmax).")
      .def_static("batch_boolean", &Manifold::BatchBoolean,
                  nb::arg("manifolds"), nb::arg("op"),
                  manifold__batch_boolean__manifolds__op)
      .def_static(
          "tetrahedron", []() { return Check(Manifold::Tetrahedron()); },
          manifold__tetrahedron)
      .def_static(
          "cube",
          [](vec3 size, bool center) {
            return Check(Manifold::Cube(size, center));
          },
          nb::arg("size") = std::make_tuple(1.0, 1.0, 1.0),
          nb::arg("center") = false, manifold__cube__size__center)
      .def_static(
          "extrude",
          [](const CrossSection& crossSection, double height, int nDivisions,
             double twistDegrees, vec2 scaleTop) {
            return Check(Manifold::Extrude(crossSection.ToPolygons(), height,
                                           nDivisions, twistDegrees, scaleTop));
          },
          nb::arg("cross_section"), nb::arg("height"),
          nb::arg("n_divisions") = 0, nb::arg("twist_degrees") = 0.0f,
          nb::arg("scale_top") = std::make_tuple(1.0f, 1.0f),
          manifold__extrude__cross_section__height__n_divisions__twist_degrees__scale_top)
      .def_static(
          "revolve",
          [](const CrossSection& crossSection, const QualityArg& quality,
             double revolveDegrees) {
            return Check(Manifold::Revolve(crossSection.ToPolygons(),
                                           ToQuality(quality), revolveDegrees));
          },
          nb::arg("cross_section"), nb::arg("quality") = nb::none(),
          nb::arg("revolve_degrees") = 360.0,
          manifold__revolve__cross_section__quality__revolve_degrees)
      .def_static(
          "loft",
          [](const std::vector<CrossSection>& profiles,
             const std::vector<mat3x4>& poses) {
            std::vector<Polygons> polygons;
            for (const CrossSection& profile : profiles)
              polygons.push_back(profile.ToPolygons());
            return Check(Manifold::Loft(polygons, poses));
          },
          nb::arg("profiles"), nb::arg("poses"),
          manifold__loft__profiles__poses, release_gil())
      .def_static(
          "level_set",
          [](const std::function<double(double, double, double)>& f,
             std::vector<double> bounds, double edgeLength, double level,
             double tolerance, const RangeCallback& range) {
            std::function<double(vec3)> cppToPython = [&f](vec3 v) {
              return f(v.x, v.y, v.z);
            };
            return Check(Manifold::LevelSet(cppToPython, RangeQuery(range),
                                            ToBox(bounds), edgeLength, level,
                                            tolerance, false));
          },
          nb::arg("sdf"), nb::arg("bounds"), nb::arg("edge_length"),
          nb::arg("level") = 0.0, nb::arg("tolerance") = -1,
          nb::arg("range") = nb::none(),
          manifold__level_set__sdf__bounds__edge_length__level__tolerance__can_parallel)
      .def_static(
          "level_set_batch",
          [](const nb::callable& sdf, std::vector<double> bounds,
             double edgeLength, double level, double tolerance) {
            return Check(Manifold::LevelSetBatch(BatchSdf(sdf), ToBox(bounds),
                                                 edgeLength, level, tolerance));
          },
          nb::arg("sdf"), nb::arg("bounds"), nb::arg("edge_length"),
          nb::arg("level") = 0.0, nb::arg("tolerance") = -1,
          manifold__level_set_batch__sdf__bounds__edge_length__level__tolerance__can_parallel)
      .def_static(
          "cylinder",
          [](double height, double radiusLow, double radiusHigh,
             const QualityArg& quality, bool center) {
            return Check(Manifold::Cylinder(height, radiusLow, radiusHigh,
                                            ToQuality(quality), center));
          },
          nb::arg("height"), nb::arg("radius_low"),
          nb::arg("radius_high") = -1.0f, nb::arg("quality") = nb::none(),
          nb::arg("center") = false,
          manifold__cylinder__height__radius_low__radius_high__quality__center)
      .def_static(
          "sphere",
          [](double radius, const QualityArg& quality) {
            return Check(Manifold::Sphere(radius, ToQuality(quality)));
          },
          nb::arg("radius"), nb::arg("quality") = nb::none(),
          manifold__sphere__radius__quality)
      .def_static("reserve_ids", Manifold::ReserveIDs, nb::arg("n"),
                  manifold__reserve_ids__n);

  nb::class_<MeshGL>(m, "Mesh")
      .def(
          "__init__",
          [](MeshGL* self,
             nb::ndarray<const float, nb::shape<-1, -1>, nb::c_contig>&
                 vertProp,
             nb::ndarray<const uint32_t, nb::shape<-1, 3>, nb::c_contig>&
                 triVerts,
             const std::optional<nb::ndarray<const uint32_t, nb::shape<-1>,
                                             nb::c_contig>>& mergeFromVert,
             const std::optional<nb::ndarray<const uint32_t, nb::shape<-1>,
                                             nb::c_contig>>& mergeToVert,
             const std::optional<nb::ndarray<const uint32_t, nb::shape<-1>,
                                             nb::c_contig>>& runIndex,
             const std::optional<nb::ndarray<const uint32_t, nb::shape<-1>,
                                             nb::c_contig>>& runOriginalID,
             const std::optional<nb::ndarray<const float, nb::shape<-1, 3, 4>,
                                             nb::c_contig>>& runTransform,
             const std::optional<nb::ndarray<const uint8_t, nb::shape<-1>,
                                             nb::c_contig>>& runFlags,
             const std::optional<nb::ndarray<const uint32_t, nb::shape<-1>,
                                             nb::c_contig>>& faceID,
             const std::optional<nb::ndarray<const float, nb::shape<-1, 3, 4>,
                                             nb::c_contig>>& halfedgeTangent) {
            if (vertProp.shape(1) < 3)
              throw std::runtime_error(
                  "vert_properties must have at least 3 columns");
            new (self) MeshGL();
            self->numProp = vertProp.shape(1);
            self->vertProperties = toVector(vertProp.data(), vertProp.size());

            self->triVerts = toVector(triVerts.data(), triVerts.size());

            if (mergeFromVert.has_value())
              self->mergeFromVert =
                  toVector(mergeFromVert->data(), mergeFromVert->size());

            if (mergeToVert.has_value())
              self->mergeToVert =
                  toVector(mergeToVert->data(), mergeToVert->size());

            if (runIndex.has_value())
              self->runIndex = toVector(runIndex->data(), runIndex->size());

            if (runOriginalID.has_value())
              self->runOriginalID =
                  toVector(runOriginalID->data(), runOriginalID->size());

            if (runTransform.has_value()) {
              // Each run is a 3x4 matrix, stored column-major in C++.
              auto rt = runTransform->view();
              self->runTransform.reserve(runTransform->size());
              for (size_t run = 0; run < rt.shape(0); ++run)
                for (size_t col = 0; col < 4; ++col)
                  for (size_t row = 0; row < 3; ++row)
                    self->runTransform.push_back(rt(run, row, col));
            }

            if (runFlags.has_value()) {
              self->runFlags = toVector(runFlags->data(), runFlags->size());
            }

            if (faceID.has_value())
              self->faceID = toVector(faceID->data(), faceID->size());

            if (halfedgeTangent.has_value()) {
              self->halfedgeTangent =
                  toVector(halfedgeTangent->data(), halfedgeTangent->size());
            }
          },
          nb::arg("vert_properties"), nb::arg("tri_verts"),
          nb::arg("merge_from_vert") = nb::none(),
          nb::arg("merge_to_vert") = nb::none(),
          nb::arg("run_index") = nb::none(),
          nb::arg("run_original_id") = nb::none(),
          nb::arg("run_transform") = nb::none(),
          nb::arg("run_flags") = nb::none(), nb::arg("face_id") = nb::none(),
          nb::arg("halfedge_tangent") = nb::none())
      .def_prop_ro(
          "vert_properties",
          [](const MeshGL& self) {
            return nb::ndarray<nb::numpy, const float, nb::c_contig>(
                self.vertProperties.data(),
                {self.vertProperties.size() / self.numProp, self.numProp},
                nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "tri_verts",
          [](const MeshGL& self) {
            return nb::ndarray<nb::numpy, const uint32_t, nb::c_contig>(
                self.triVerts.data(), {self.triVerts.size() / 3, 3},
                nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "run_transform",
          [](const MeshGL& self) {
            // Transposed view of the column-major C++ storage.
            return nb::ndarray<nb::numpy, const float>(
                self.runTransform.data(), {self.runTransform.size() / 12, 3, 4},
                nb::handle(), {12, 1, 3});
          },
          nb::rv_policy::reference_internal,
          "Per-run transforms as an (n, 3, 4) array, in the layout "
          "Manifold.transform takes. Empty when the Manifold is itself an "
          "original, so use get_run_transform to read any run.")
      .def_prop_ro(
          "halfedge_tangent",
          [](const MeshGL& self) {
            return nb::ndarray<nb::numpy, const float, nb::c_contig>(
                self.halfedgeTangent.data(),
                {self.halfedgeTangent.size() / 12, 3, 4}, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "merge_from_vert",
          [](const MeshGL& self) {
            return nb::ndarray<nb::numpy, const uint32_t, nb::c_contig>(
                self.mergeFromVert.data(), {self.mergeFromVert.size()},
                nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "merge_to_vert",
          [](const MeshGL& self) {
            return nb::ndarray<nb::numpy, const uint32_t, nb::c_contig>(
                self.mergeToVert.data(), {self.mergeToVert.size()},
                nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "run_index",
          [](const MeshGL& self) {
            return nb::ndarray<nb::numpy, const uint32_t, nb::c_contig>(
                self.runIndex.data(), {self.runIndex.size()}, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "run_original_id",
          [](const MeshGL& self) {
            return nb::ndarray<nb::numpy, const uint32_t, nb::c_contig>(
                self.runOriginalID.data(), {self.runOriginalID.size()},
                nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "run_flags",
          [](const MeshGL& self) {
            return nb::ndarray<nb::numpy, const uint8_t, nb::c_contig>(
                self.runFlags.data(), {self.runFlags.size()}, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "face_id",
          [](const MeshGL& self) {
            return nb::ndarray<nb::numpy, const uint32_t, nb::c_contig>(
                self.faceID.data(), {self.faceID.size()}, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def("backside", &MeshGL::Backside, nb::arg("run"))
      .def("has_normals", &MeshGL::HasNormals, nb::arg("run"))
      .def("get_run_transform", &MeshGL::GetRunTransform, nb::arg("run"),
           "Returns the 3x4 transform of the given run, or the identity if "
           "run_transform has no entry for it.")
      .def("merge", &MeshGL::Merge, nb::arg("tolerance") = 0.0f,
           mesh_gl__merge__tolerance);

  nb::class_<MeshGL64>(m, "Mesh64")
      .def(
          "__init__",
          [](MeshGL64* self,
             nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig>&
                 vertProp,
             nb::ndarray<const uint64_t, nb::shape<-1, 3>, nb::c_contig>&
                 triVerts,
             const std::optional<nb::ndarray<const uint64_t, nb::shape<-1>,
                                             nb::c_contig>>& mergeFromVert,
             const std::optional<nb::ndarray<const uint64_t, nb::shape<-1>,
                                             nb::c_contig>>& mergeToVert,
             const std::optional<nb::ndarray<const uint64_t, nb::shape<-1>,
                                             nb::c_contig>>& runIndex,
             const std::optional<nb::ndarray<const uint32_t, nb::shape<-1>,
                                             nb::c_contig>>& runOriginalID,
             const std::optional<nb::ndarray<const double, nb::shape<-1, 3, 4>,
                                             nb::c_contig>>& runTransform,
             const std::optional<nb::ndarray<const uint8_t, nb::shape<-1>,
                                             nb::c_contig>>& runFlags,
             const std::optional<nb::ndarray<const uint64_t, nb::shape<-1>,
                                             nb::c_contig>>& faceID,
             const std::optional<nb::ndarray<const double, nb::shape<-1, 3, 4>,
                                             nb::c_contig>>& halfedgeTangent) {
            if (vertProp.shape(1) < 3)
              throw std::runtime_error(
                  "vert_properties must have at least 3 columns");
            new (self) MeshGL64();
            self->numProp = vertProp.shape(1);
            self->vertProperties = toVector(vertProp.data(), vertProp.size());

            self->triVerts = toVector(triVerts.data(), triVerts.size());

            if (mergeFromVert.has_value())
              self->mergeFromVert =
                  toVector(mergeFromVert->data(), mergeFromVert->size());

            if (mergeToVert.has_value())
              self->mergeToVert =
                  toVector(mergeToVert->data(), mergeToVert->size());

            if (runIndex.has_value())
              self->runIndex = toVector(runIndex->data(), runIndex->size());

            if (runOriginalID.has_value())
              self->runOriginalID =
                  toVector(runOriginalID->data(), runOriginalID->size());

            if (runTransform.has_value()) {
              // Each run is a 3x4 matrix, stored column-major in C++.
              auto rt = runTransform->view();
              self->runTransform.reserve(runTransform->size());
              for (size_t run = 0; run < rt.shape(0); ++run)
                for (size_t col = 0; col < 4; ++col)
                  for (size_t row = 0; row < 3; ++row)
                    self->runTransform.push_back(rt(run, row, col));
            }

            if (runFlags.has_value()) {
              self->runFlags = toVector(runFlags->data(), runFlags->size());
            }

            if (faceID.has_value())
              self->faceID = toVector(faceID->data(), faceID->size());

            if (halfedgeTangent.has_value()) {
              self->halfedgeTangent =
                  toVector(halfedgeTangent->data(), halfedgeTangent->size());
            }
          },
          nb::arg("vert_properties"), nb::arg("tri_verts"),
          nb::arg("merge_from_vert") = nb::none(),
          nb::arg("merge_to_vert") = nb::none(),
          nb::arg("run_index") = nb::none(),
          nb::arg("run_original_id") = nb::none(),
          nb::arg("run_transform") = nb::none(),
          nb::arg("run_flags") = nb::none(), nb::arg("face_id") = nb::none(),
          nb::arg("halfedge_tangent") = nb::none())
      .def_prop_ro(
          "vert_properties",
          [](const MeshGL64& self) {
            return nb::ndarray<nb::numpy, const double, nb::c_contig>(
                self.vertProperties.data(),
                {self.vertProperties.size() / self.numProp, self.numProp},
                nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "tri_verts",
          [](const MeshGL64& self) {
            return nb::ndarray<nb::numpy, const uint64_t, nb::c_contig>(
                self.triVerts.data(), {self.triVerts.size() / 3, 3},
                nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "run_transform",
          [](const MeshGL64& self) {
            // Transposed view of the column-major C++ storage.
            return nb::ndarray<nb::numpy, const double>(
                self.runTransform.data(), {self.runTransform.size() / 12, 3, 4},
                nb::handle(), {12, 1, 3});
          },
          nb::rv_policy::reference_internal,
          "Per-run transforms as an (n, 3, 4) array, in the layout "
          "Manifold.transform takes. Empty when the Manifold is itself an "
          "original, so use get_run_transform to read any run.")
      .def_prop_ro(
          "halfedge_tangent",
          [](const MeshGL64& self) {
            return nb::ndarray<nb::numpy, const double, nb::c_contig>(
                self.halfedgeTangent.data(),
                {self.halfedgeTangent.size() / 12, 3, 4}, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "merge_from_vert",
          [](const MeshGL64& self) {
            return nb::ndarray<nb::numpy, const uint64_t, nb::c_contig>(
                self.mergeFromVert.data(), {self.mergeFromVert.size()},
                nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "merge_to_vert",
          [](const MeshGL64& self) {
            return nb::ndarray<nb::numpy, const uint64_t, nb::c_contig>(
                self.mergeToVert.data(), {self.mergeToVert.size()},
                nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "run_index",
          [](const MeshGL64& self) {
            return nb::ndarray<nb::numpy, const uint64_t, nb::c_contig>(
                self.runIndex.data(), {self.runIndex.size()}, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "run_original_id",
          [](const MeshGL64& self) {
            return nb::ndarray<nb::numpy, const uint32_t, nb::c_contig>(
                self.runOriginalID.data(), {self.runOriginalID.size()},
                nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "run_flags",
          [](const MeshGL64& self) {
            return nb::ndarray<nb::numpy, const uint8_t, nb::c_contig>(
                self.runFlags.data(), {self.runFlags.size()}, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "face_id",
          [](const MeshGL64& self) {
            return nb::ndarray<nb::numpy, const uint64_t, nb::c_contig>(
                self.faceID.data(), {self.faceID.size()}, nb::handle());
          },
          nb::rv_policy::reference_internal)
      .def("backside", &MeshGL64::Backside, nb::arg("run"))
      .def("has_normals", &MeshGL64::HasNormals, nb::arg("run"))
      .def("get_run_transform", &MeshGL64::GetRunTransform, nb::arg("run"),
           "Returns the 3x4 transform of the given run, or the identity if "
           "run_transform has no entry for it.")
      .def("merge", &MeshGL64::Merge, nb::arg("tolerance") = 0.0,
           mesh_gl__merge__tolerance);

  nb::class_<RayHit>(m, "RayHit")
      .def_ro("original_id", &RayHit::originalID)
      .def_ro("face_id", &RayHit::faceID)
      .def_ro("distance", &RayHit::distance)
      .def_ro("position", &RayHit::position)
      .def_ro("normal", &RayHit::normal)
      .def_ro("crossing", &RayHit::crossing);

  nb::class_<ExecutionContext>(
      m, "ExecutionContext",
      "Reports progress and allows cancellation. Another thread can call "
      "cancel() while Manifold.status(), with_precision(), get_precision(), "
      "refine*(), minkowski_*(), sweep(), remove_overlaps() or hull(), or this "
      "class's from_mesh() or level_set(), runs. Those calls raise "
      "ManifoldCancelled "
      "when they observe the cancel, except status(), which returns "
      "Error.Cancelled. On Python before 3.13.8, join any thread running these "
      "calls before the interpreter exits.")
      .def(nb::init<>())
      .def("cancel", &ExecutionContext::Cancel)
      .def("cancelled", &ExecutionContext::Cancelled)
      .def("progress", &ExecutionContext::Progress)
      // ctx-aware static factories: like Manifold(mesh) / level_set, but
      // run under this context so progress / cancellation are observed (these
      // ops have no source Manifold to attach via with_context).
      .def(
          "from_mesh",
          [](ExecutionContext& ctx, const MeshGL& mesh) {
            nb::gil_scoped_release release;
            return Check(ctx.FromMeshGL(mesh));
          },
          nb::arg("mesh"),
          "Ingest a Mesh into a Manifold under this context, so the ingest "
          "reports progress and observes cancellation. The result has float "
          "relative precision.")
      .def(
          "from_mesh",
          [](ExecutionContext& ctx, const MeshGL64& mesh) {
            nb::gil_scoped_release release;
            return Check(ctx.FromMeshGL(mesh));
          },
          nb::arg("mesh"),
          "Ingest a Mesh64 into a Manifold under this context, so the ingest "
          "reports progress and observes cancellation. The result has "
          "relative precision 1e-12.")
      .def(
          "level_set",
          [](ExecutionContext& ctx,
             const std::function<double(double, double, double)>& f,
             std::vector<double> bounds, double edgeLength, double level,
             double tolerance, const RangeCallback& range) {
            std::function<double(vec3)> cppToPython = [&f](vec3 v) {
              return f(v.x, v.y, v.z);
            };
            return Check(ctx.LevelSet(cppToPython, RangeQuery(range),
                                      ToBox(bounds), edgeLength, level,
                                      tolerance, false));
          },
          nb::arg("sdf"), nb::arg("bounds"), nb::arg("edge_length"),
          nb::arg("level") = 0.0, nb::arg("tolerance") = -1,
          nb::arg("range") = nb::none(),
          "Like Manifold.level_set, run under this context so the level-set "
          "evaluation reports progress and observes cancellation.")
      .def(
          "level_set_batch",
          [](ExecutionContext& ctx, const nb::callable& sdf,
             std::vector<double> bounds, double edgeLength, double level,
             double tolerance) {
            return Check(ctx.LevelSetBatch(BatchSdf(sdf), ToBox(bounds),
                                           edgeLength, level, tolerance));
          },
          nb::arg("sdf"), nb::arg("bounds"), nb::arg("edge_length"),
          nb::arg("level") = 0.0, nb::arg("tolerance") = -1,
          "Like Manifold.level_set_batch, run under this context so the "
          "level-set evaluation reports progress and observes cancellation.");

  nb::enum_<Manifold::Error> error(m, "Error");
  for (int i = 0; i <= static_cast<int>(Manifold::Error::Cancelled); ++i) {
    const auto e = static_cast<Manifold::Error>(i);
    error.value(ErrorName(e), e);
  }
  error.def(
      "__str__", [](Manifold::Error e) { return ToString(e); },
      "A short English description of the error, the same text every "
      "binding uses.");

  nb::enum_<CrossSection::JoinType>(
      m, "JoinType",
      "How CrossSection.offset closes the gap where two neighboring offset "
      "edges pull apart at a corner.")
      .value("Square", CrossSection::JoinType::Square,
             "Closes the gap with a straight edge whose midpoint is the offset "
             "distance from the corner vertex.")
      .value("Round", CrossSection::JoinType::Round,
             "Closes the gap with an arc around the corner vertex, at the "
             "offset distance.")
      .value("Miter", CrossSection::JoinType::Miter,
             "Extends both offset edges until they meet. If that point is "
             "farther from the corner vertex than the miter limit times the "
             "offset distance, the join uses Square instead.")
      .value("Bevel", CrossSection::JoinType::Bevel,
             "Connects the ends of the two offset edges with a straight "
             "edge.");

  nb::enum_<OpType>(m, "OpType", "Operation types for batch_boolean")
      .value("Add", OpType::Add)
      .value("Subtract", OpType::Subtract)
      .value("Intersect", OpType::Intersect);

  nb::class_<CrossSection>(
      m, "CrossSection",
      "Two-dimensional cross sections guaranteed to be without "
      "self-intersections, or overlaps between polygons (from construction "
      "onwards). Polygon clipping (boolean) and offsetting use Manifold's own "
      "robust floating-point predicates.")
      .def(nb::init<>(), cross_section__cross_section)
      .def(nb::init<std::vector<std::vector<vec2>>>(), nb::arg("contours"),
           cross_section__cross_section__contours)
      .def(nb::init<std::vector<vec2>>(), nb::arg("contour"),
           cross_section__cross_section__contour)
      .def_static("even_odd",
                  nb::overload_cast<const Polygons&>(&CrossSection::EvenOdd),
                  nb::arg("contours"), cross_section__even_odd__contours)
      .def_static(
          "even_odd",
          nb::overload_cast<const SimplePolygon&>(&CrossSection::EvenOdd),
          nb::arg("contour"), cross_section__even_odd__contour)
      .def_static("non_zero",
                  nb::overload_cast<const Polygons&>(&CrossSection::NonZero),
                  nb::arg("contours"), cross_section__non_zero__contours)
      .def_static(
          "non_zero",
          nb::overload_cast<const SimplePolygon&>(&CrossSection::NonZero),
          nb::arg("contour"), cross_section__non_zero__contour)
      .def("area", &CrossSection::Area, cross_section__area)
      .def("centroid", &CrossSection::Centroid, cross_section__centroid)
      .def("winding_number", &CrossSection::WindingNumber, nb::arg("points"),
           cross_section__winding_number__points)
      .def("num_vert", &CrossSection::NumVert, cross_section__num_vert)
      .def("num_contour", &CrossSection::NumContour, cross_section__num_contour)
      .def("is_empty", &CrossSection::IsEmpty, cross_section__is_empty)
      .def(
          "bounds",
          [](const CrossSection& self) {
            Rect r = self.Bounds();
            return nb::make_tuple(r.min[0], r.min[1], r.max[0], r.max[1]);
          },
          "Return bounding box of CrossSection as tuple("
          "min_x, min_y, max_x, max_y)")
      .def("translate", &CrossSection::Translate, nb::arg("v"),
           cross_section__translate__v)
      .def("rotate", &CrossSection::Rotate, nb::arg("degrees"),
           cross_section__rotate__degrees)
      .def("scale", &CrossSection::Scale, nb::arg("v"), cross_section__scale__v)
      .def(
          "scale",
          [](const CrossSection& self, double s) { return self.Scale({s, s}); },
          nb::arg("s"),
          "Scale this CrossSection in space. This operation can be chained. "
          "Transforms are combined and applied lazily."
          "\n\n"
          ":param s: The scalar to multiply every vertex by per component.")
      .def("mirror", &CrossSection::Mirror, nb::arg("normal"),
           cross_section__mirror__normal)
      .def("transform", &CrossSection::Transform, nb::arg("m"),
           cross_section__transform__m)
      .def(
          "warp",
          [](const CrossSection& self, std::function<vec2(vec2)> warp_func) {
            // need a wrapper because python cant modify a reference in-place
            return self.Warp([&warp_func](vec2& v) { v = warp_func(v); });
          },
          nb::arg("warp_func"), cross_section__warp__warp_func)
      .def(
          "warp_batch",
          [](const CrossSection& self,
             std::function<nb::object(VecView<vec2>)> warp_func) {
            // need a wrapper because python cant modify a reference in-place
            return self.WarpBatch([&warp_func](VecView<vec2> v) {
              auto tmp = warp_func(v);
              nb::ndarray<double, nb::shape<-1, 2>, nanobind::c_contig> tmpnd;
              if (!nb::try_cast(tmp, tmpnd) || tmpnd.ndim() != 2 ||
                  tmpnd.shape(0) != v.size())
                throw std::runtime_error("Invalid vector shape, expected (" +
                                         std::to_string(v.size()) + ", 2)");
              if (v.size() > 0)
                std::copy(tmpnd.data(), tmpnd.data() + v.size() * 2,
                          &v.data()->x);
            });
          },
          nb::arg("warp_func"), cross_section__warp_batch__warp_func)
      .def("simplify", &CrossSection::Simplify, nb::arg("tolerance") = 0,
           cross_section__simplify__tolerance)
      .def(
          "offset",
          [](const CrossSection& self, double delta,
             CrossSection::JoinType joinType, double miterLimit,
             const QualityArg& quality) {
            return self.Offset(delta, joinType, miterLimit, ToQuality(quality));
          },
          nb::arg("delta"),
          nb::arg("join_type") = CrossSection::JoinType::Round,
          nb::arg("miter_limit") = 2.0, nb::arg("quality") = nb::none(),
          cross_section__offset__delta__join_type__miter_limit__quality)
      .def(nb::self + nb::self, cross_section__operator_plus__q)
      .def(nb::self - nb::self, cross_section__operator_minus__q)
      .def(nb::self ^ nb::self, cross_section__operator_xor__q)
      .def(
          "hull", [](const CrossSection& self) { return self.Hull(); },
          cross_section__hull)
      .def_static(
          "batch_hull",
          [](std::vector<CrossSection> cs) { return CrossSection::Hull(cs); },
          nb::arg("cross_sections"), cross_section__hull__cross_sections)
      .def_static(
          "hull_points",
          [](std::vector<vec2> pts) { return CrossSection::Hull(pts); },
          nb::arg("points"), cross_section__hull__points)
      .def("decompose", &CrossSection::Decompose, cross_section__decompose)
      .def_static("batch_boolean", &CrossSection::BatchBoolean,
                  nb::arg("cross_sections"), nb::arg("op"),
                  cross_section__batch_boolean__cross_sections__op)
      .def("to_polygons", &CrossSection::ToPolygons, cross_section__to_polygons)
      .def(
          "extrude",
          [](const CrossSection& self, double height, int nDivisions,
             double twistDegrees, vec2 scaleTop) {
            return Check(Manifold::Extrude(self.ToPolygons(), height,
                                           nDivisions, twistDegrees, scaleTop));
          },
          nb::arg("height"), nb::arg("n_divisions") = 0,
          nb::arg("twist_degrees") = 0.0f,
          nb::arg("scale_top") = std::make_tuple(1.0f, 1.0f),
          manifold__extrude__cross_section__height__n_divisions__twist_degrees__scale_top)
      .def(
          "revolve",
          [](const CrossSection& self, const QualityArg& quality,
             double revolveDegrees) {
            return Check(Manifold::Revolve(self.ToPolygons(),
                                           ToQuality(quality), revolveDegrees));
          },
          nb::arg("quality") = nb::none(), nb::arg("revolve_degrees") = 360.0,
          manifold__revolve__cross_section__quality__revolve_degrees)
      .def(
          "sweep",
          [](const CrossSection& self, const std::vector<mat3x4>& path) {
            return Check(Manifold::Sweep(self.ToPolygons(), path));
          },
          nb::arg("path"), manifold__sweep__cross_section__path)

      .def_static("square", &CrossSection::Square, nb::arg("size"),
                  nb::arg("center") = false,
                  cross_section__square__size__center)
      .def_static(
          "circle",
          [](double radius, const QualityArg& quality) {
            return CrossSection::Circle(radius, ToQuality(quality));
          },
          nb::arg("radius"), nb::arg("quality") = nb::none(),
          cross_section__circle__radius__quality);
}
