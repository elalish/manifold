#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <type_traits>
#include <vector>

#include "manifold/cross_section.h"
#include "manifold/manifold.h"
#include "manifold/polygon.h"

using namespace emscripten;
using namespace manifold;

namespace js {
// JS indices are always Uint32Array: wasm32 memory cannot hold more verts.
template <typename T>
val ToJS(const std::vector<T>& v) {
  if constexpr (std::is_same_v<T, uint64_t>) {
    return ToJS(std::vector<uint32_t>(v.begin(), v.end()));
  } else {
    return val(typed_memory_view(v.size(), v.data())).call<val>("slice");
  }
}

// Leaves out unchanged if v is undefined.
template <typename T>
void FromJS(std::vector<T>& out, const val& v) {
  if (v == val::undefined()) return;
  if constexpr (std::is_same_v<T, uint64_t>) {
    const auto u32 = convertJSArrayToNumberVector<uint32_t>(v);
    out.assign(u32.begin(), u32.end());
  } else {
    out = convertJSArrayToNumberVector<T>(v);
  }
}

template <typename P, typename I>
val MeshGL2JS(const MeshGLP<P, I>& mesh) {
  val meshJS = val::object();
  meshJS.set("numProp", static_cast<uint32_t>(mesh.numProp));
  meshJS.set("triVerts", ToJS(mesh.triVerts));
  meshJS.set("vertProperties", ToJS(mesh.vertProperties));
  meshJS.set("mergeFromVert", ToJS(mesh.mergeFromVert));
  meshJS.set("mergeToVert", ToJS(mesh.mergeToVert));
  meshJS.set("runIndex", ToJS(mesh.runIndex));
  meshJS.set("runOriginalID", ToJS(mesh.runOriginalID));
  meshJS.set("faceID", ToJS(mesh.faceID));
  meshJS.set("halfedgeTangent", ToJS(mesh.halfedgeTangent));
  meshJS.set("runTransform", ToJS(mesh.runTransform));
  meshJS.set("runFlags", ToJS(mesh.runFlags));
  return meshJS;
}

template <typename P, typename I>
MeshGLP<P, I> MeshJS2GL(const val& mesh) {
  MeshGLP<P, I> out;
  out.numProp = mesh["numProp"].as<uint32_t>();
  FromJS(out.triVerts, mesh["triVerts"]);
  FromJS(out.vertProperties, mesh["vertProperties"]);
  FromJS(out.mergeFromVert, mesh["mergeFromVert"]);
  FromJS(out.mergeToVert, mesh["mergeToVert"]);
  FromJS(out.runIndex, mesh["runIndex"]);
  FromJS(out.runOriginalID, mesh["runOriginalID"]);
  FromJS(out.faceID, mesh["faceID"]);
  FromJS(out.halfedgeTangent, mesh["halfedgeTangent"]);
  FromJS(out.runTransform, mesh["runTransform"]);
  FromJS(out.runFlags, mesh["runFlags"]);
  return out;
}

val GetMeshJS(const Manifold& manifold) {
  return MeshGL2JS(manifold.GetMeshGL());
}

val GetMesh64JS(const Manifold& manifold) {
  return MeshGL2JS(manifold.GetMeshGL64());
}

template <typename P, typename I>
val Merge(const val& mesh, P tolerance) {
  return MeshGL2JS(MeshJS2GL<P, I>(mesh).Merge(tolerance));
}

CircularQuality DefaultCircularQuality() { return {}; }

int SegmentsFor(CircularQuality quality, double radius) {
  return quality.SegmentsFor(radius);
}

ivec3 Version() {
  const auto v = manifold::Version();
  return {v[0], v[1], v[2]};
}

Polygons PolygonsFromPacked(const val& pointsVal, const val& offsetsVal) {
  const auto flat = convertJSArrayToNumberVector<double>(pointsVal);
  const auto offsets = convertJSArrayToNumberVector<uint32_t>(offsetsVal);
  Polygons out;
  if (offsets.size() < 2) return out;
  out.reserve(offsets.size() - 1);
  for (size_t i = 1; i < offsets.size(); ++i) {
    const uint32_t start = offsets[i - 1];
    const uint32_t end = offsets[i];
    SimplePolygon poly;
    poly.reserve(end - start);
    for (uint32_t j = start; j < end; ++j) {
      poly.emplace_back(flat[2 * j], flat[2 * j + 1]);
    }
    out.push_back(std::move(poly));
  }
  return out;
}

val PolygonsToPacked(const CrossSection& cs) {
  const auto polygons = cs.ToPolygons();
  std::vector<double> points;
  std::vector<uint32_t> offsets;
  points.reserve(2 * cs.NumVert());
  offsets.reserve(polygons.size() + 1);
  offsets.push_back(0);
  for (const auto& polygon : polygons) {
    for (const auto& point : polygon) {
      points.push_back(point.x);
      points.push_back(point.y);
    }
    offsets.push_back(static_cast<uint32_t>(points.size() / 2));
  }
  val out = val::object();
  out.set("points", ToJS(points));
  out.set("offsets", ToJS(offsets));
  return out;
}

val TriangulatePacked(const val& pointsVal, const val& offsetsVal,
                      double epsilon, bool allowConvex) {
  const auto triangles = Triangulate(PolygonsFromPacked(pointsVal, offsetsVal),
                                     epsilon, allowConvex);
  std::vector<uint32_t> indices;
  indices.reserve(3 * triangles.size());
  for (const auto& tri : triangles) {
    indices.push_back(tri[0]);
    indices.push_back(tri[1]);
    indices.push_back(tri[2]);
  }
  return ToJS(indices);
}
}  // namespace js

namespace cross_js {
CrossSection OfPolygons(std::vector<std::vector<vec2>> polygons) {
  return CrossSection(polygons);
}

CrossSection OfPolygonsPacked(const val& pointsVal, const val& offsetsVal) {
  return CrossSection(js::PolygonsFromPacked(pointsVal, offsetsVal));
}

CrossSection EvenOdd(const val& pointsVal, const val& offsetsVal) {
  return CrossSection::EvenOdd(js::PolygonsFromPacked(pointsVal, offsetsVal));
}

CrossSection NonZero(const val& pointsVal, const val& offsetsVal) {
  return CrossSection::NonZero(js::PolygonsFromPacked(pointsVal, offsetsVal));
}

CrossSection Union(const CrossSection& a, const CrossSection& b) {
  return a + b;
}

CrossSection Difference(const CrossSection& a, const CrossSection& b) {
  return a - b;
}

CrossSection Intersection(const CrossSection& a, const CrossSection& b) {
  return a ^ b;
}

CrossSection UnionN(const std::vector<CrossSection>& cross_sections) {
  return CrossSection::BatchBoolean(cross_sections, OpType::Add);
}

CrossSection DifferenceN(const std::vector<CrossSection>& cross_sections) {
  return CrossSection::BatchBoolean(cross_sections, OpType::Subtract);
}

CrossSection IntersectionN(const std::vector<CrossSection>& cross_sections) {
  return CrossSection::BatchBoolean(cross_sections, OpType::Intersect);
}

CrossSection Transform(CrossSection& cross_section, const val& mat) {
  std::vector<double> array = convertJSArrayToNumberVector<double>(mat);
  mat2x3 matrix;
  for (const int col : {0, 1, 2})
    for (const int row : {0, 1}) matrix[col][row] = array[col * 3 + row];
  return cross_section.Transform(matrix);
}

CrossSection Warp(CrossSection& cross_section, uintptr_t funcPtr) {
  void (*f)(vec2&) = reinterpret_cast<void (*)(vec2&)>(funcPtr);
  return cross_section.Warp(f);
}

CrossSection WarpBatch(CrossSection& cross_section, uintptr_t funcPtr) {
  void (*f)(uintptr_t, size_t) =
      reinterpret_cast<void (*)(uintptr_t, size_t)>(funcPtr);

  return cross_section.WarpBatch([&](manifold::VecView<manifold::vec2> vecs) {
    const size_t n = vecs.size();

    // Flatten
    std::vector<double> flat;
    flat.resize(n * 2);
    for (size_t i = 0; i < n; ++i) {
      const manifold::vec2& v = vecs[i];
      flat[i * 2 + 0] = v[0];
      flat[i * 2 + 1] = v[1];
    }

    f(reinterpret_cast<uintptr_t>(flat.data()), n);

    // Copy back to vecs
    for (size_t i = 0; i < n; ++i) {
      manifold::vec2& v = vecs[i];
      v[0] = flat[i * 2 + 0];
      v[1] = flat[i * 2 + 1];
    }
  });
}

CrossSection Offset(CrossSection& cross_section, double delta, int join_type,
                    double miter_limit, CircularQuality quality) {
  auto jt = join_type == 0   ? CrossSection::JoinType::Square
            : join_type == 1 ? CrossSection::JoinType::Round
            : join_type == 2 ? CrossSection::JoinType::Miter
                             : CrossSection::JoinType::Bevel;
  return cross_section.Offset(delta, jt, miter_limit, quality);
}

void CollectVertices(std::vector<vec2>& verts, const CrossSection& cs) {
  auto polys = cs.ToPolygons();
  for (auto poly : polys) verts.insert(verts.end(), poly.begin(), poly.end());
}
}  // namespace cross_js

namespace man_js {
template <typename P, typename I>
Manifold FromMeshJS(const val& mesh) {
  return Manifold(js::MeshJS2GL<P, I>(mesh));
}

Manifold Union(const Manifold& a, const Manifold& b) { return a + b; }

Manifold Difference(const Manifold& a, const Manifold& b) { return a - b; }

Manifold Intersection(const Manifold& a, const Manifold& b) { return a ^ b; }

Manifold UnionN(const std::vector<Manifold>& manifolds) {
  return Manifold::BatchBoolean(manifolds, OpType::Add);
}

Manifold DifferenceN(const std::vector<Manifold>& manifolds) {
  return Manifold::BatchBoolean(manifolds, OpType::Subtract);
}

Manifold IntersectionN(const std::vector<Manifold>& manifolds) {
  return Manifold::BatchBoolean(manifolds, OpType::Intersect);
}

Manifold Transform(Manifold& manifold, const val& mat) {
  std::vector<double> array = convertJSArrayToNumberVector<double>(mat);
  mat3x4 matrix;
  for (const int col : {0, 1, 2, 3})
    for (const int row : {0, 1, 2}) matrix[col][row] = array[col * 4 + row];
  return manifold.Transform(matrix);
}

std::vector<mat3x4> ToPoses(const val& path) {
  std::vector<double> array = convertJSArrayToNumberVector<double>(path);
  std::vector<mat3x4> poses(array.size() / 16);
  for (size_t i = 0; i < poses.size(); ++i)
    for (const int col : {0, 1, 2, 3})
      for (const int row : {0, 1, 2})
        poses[i][col][row] = array[i * 16 + col * 4 + row];
  return poses;
}

Manifold Sweep(Manifold& manifold, const val& path) {
  return manifold.Sweep(ToPoses(path));
}

Manifold SweepPolygons(const Polygons& crossSection, const val& path) {
  return Manifold::Sweep(crossSection, ToPoses(path));
}

Manifold SweepWarp(Manifold& manifold, int numSteps, uintptr_t funcPtr) {
  void (*f)(vec3&, double) = reinterpret_cast<void (*)(vec3&, double)>(funcPtr);
  return manifold.Sweep(numSteps, f);
}

Manifold SweepBatch(Manifold& manifold, int numSteps, uintptr_t funcPtr) {
  void (*f)(vec3*, size_t, double) =
      reinterpret_cast<void (*)(vec3*, size_t, double)>(funcPtr);
  return manifold.SweepBatch(numSteps, [f](VecView<vec3> verts, double time) {
    f(verts.data(), verts.size(), time);
  });
}

Manifold Warp(Manifold& manifold, uintptr_t funcPtr) {
  void (*f)(vec3&) = reinterpret_cast<void (*)(vec3&)>(funcPtr);
  return manifold.Warp(f);
}

Manifold WarpBatch(Manifold& manifold, uintptr_t funcPtr) {
  void (*f)(uintptr_t, size_t) =
      reinterpret_cast<void (*)(uintptr_t, size_t)>(funcPtr);

  return manifold.WarpBatch([&](manifold::VecView<manifold::vec3> vecs) {
    const size_t n = vecs.size();

    // Flatten
    std::vector<double> flat;
    flat.resize(n * 3);
    for (size_t i = 0; i < n; ++i) {
      const manifold::vec3& v = vecs[i];
      flat[i * 3 + 0] = v[0];
      flat[i * 3 + 1] = v[1];
      flat[i * 3 + 2] = v[2];
    }

    f(reinterpret_cast<uintptr_t>(flat.data()), n);

    // Copy back to vecs
    for (size_t i = 0; i < n; ++i) {
      manifold::vec3& v = vecs[i];
      v[0] = flat[i * 3 + 0];
      v[1] = flat[i * 3 + 1];
      v[2] = flat[i * 3 + 2];
    }
  });
}

Manifold SetProperties(Manifold& manifold, int numProp, uintptr_t funcPtr) {
  void (*f)(double*, vec3, const double*) =
      reinterpret_cast<void (*)(double*, vec3, const double*)>(funcPtr);
  return manifold.SetProperties(numProp, f);
}

Manifold SetNormals(Manifold& manifold, uintptr_t funcPtr) {
  void (*f)(vec3*, const vec3*, const double*) =
      reinterpret_cast<void (*)(vec3*, const vec3*, const double*)>(funcPtr);
  return manifold.SetNormals([f](vec3 position, const double* oldProp) {
    vec3 normal(0.0);
    f(&normal, &position, oldProp);
    return normal;
  });
}

LevelSetRangeQuery RangeQuery(uintptr_t rangePtr) {
  if (!rangePtr) return {};
  auto f = reinterpret_cast<int (*)(const vec3&, const vec3&)>(rangePtr);
  return [f](const Box& box) { return f(box.min, box.max) != 0; };
}

Manifold LevelSet(uintptr_t funcPtr, Box bounds, double edgeLength,
                  double level, double tolerance, uintptr_t rangePtr) {
  double (*f)(const vec3&) = reinterpret_cast<double (*)(const vec3&)>(funcPtr);
  return Manifold::LevelSet(f, RangeQuery(rangePtr), bounds, edgeLength, level,
                            tolerance, false);
}

std::function<void(manifold::VecView<const vec3>, manifold::VecView<double>)>
BatchSdf(uintptr_t funcPtr) {
  static_assert(sizeof(vec3) == 3 * sizeof(double),
                "the JS callback reads points as packed doubles");
  void (*f)(uintptr_t, uintptr_t, size_t) =
      reinterpret_cast<void (*)(uintptr_t, uintptr_t, size_t)>(funcPtr);
  return [f](manifold::VecView<const vec3> points,
             manifold::VecView<double> values) {
    f(reinterpret_cast<uintptr_t>(points.data()),
      reinterpret_cast<uintptr_t>(values.data()), points.size());
  };
}

Manifold LevelSetBatch(uintptr_t funcPtr, Box bounds, double edgeLength,
                       double level, double tolerance) {
  return Manifold::LevelSetBatch(BatchSdf(funcPtr), bounds, edgeLength, level,
                                 tolerance, false);
}

// ctx-aware static factories: like the plain factories above, but run under an
// ExecutionContext so progress / cancellation are observed (these ops have no
// source Manifold to attach via withContext). Bound as ExecutionContext methods
// (first arg is the receiver).
template <typename P, typename I>
Manifold ExecutionContextFromMesh(ExecutionContext& ctx, const val& mesh) {
  return ctx.FromMeshGL(js::MeshJS2GL<P, I>(mesh));
}

Manifold ExecutionContextLevelSet(ExecutionContext& ctx, uintptr_t funcPtr,
                                  Box bounds, double edgeLength, double level,
                                  double tolerance, uintptr_t rangePtr) {
  double (*f)(const vec3&) = reinterpret_cast<double (*)(const vec3&)>(funcPtr);
  return ctx.LevelSet(f, RangeQuery(rangePtr), bounds, edgeLength, level,
                      tolerance, false);
}

Manifold ExecutionContextLevelSetBatch(ExecutionContext& ctx, uintptr_t funcPtr,
                                       Box bounds, double edgeLength,
                                       double level, double tolerance) {
  return ctx.LevelSetBatch(BatchSdf(funcPtr), bounds, edgeLength, level,
                           tolerance, false);
}

std::string Status(Manifold& manifold) { return ErrorName(manifold.Status()); }

std::vector<Manifold> Split(Manifold& a, Manifold& b) {
  auto [r1, r2] = a.Split(b);
  return {r1, r2};
}

std::vector<Manifold> SplitByPlane(Manifold& m, vec3 normal,
                                   double originOffset) {
  auto [a, b] = m.SplitByPlane(normal, originOffset);
  return {a, b};
}

std::vector<RayHit> RayCast(const Manifold& m, vec3 origin, vec3 endpoint) {
  return m.RayCast(origin, endpoint);
}

void CollectVertices(std::vector<vec3>& verts, const Manifold& manifold) {
  const MeshGL64 mesh = manifold.GetMeshGL64();
  const auto numVert = mesh.NumVert();
  for (size_t v = 0; v < numVert; ++v) {
    verts.push_back(mesh.GetVertPos(v));
  }
}
}  // namespace man_js
