// Copyright 2021 The Manifold Authors.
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

#include "manifold/polygon.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <memory>
#include <optional>
#include <utility>

#include "manifold/manifold.h"
#include "manifold/optional_assert.h"
#include "parallel.h"
#include "polygon_internal.h"
#include "triangulator.h"
#include "utils.h"

#ifdef MANIFOLD_DEBUG
#include <iomanip>
#endif

namespace {
using namespace manifold;

constexpr int TRIANGULATOR_VERBOSE_LEVEL = 3;

// it seems that MSVC cannot optimize la::determinant(mat2(a, b))
constexpr double determinant2x2(vec2 a, vec2 b) {
  return a.x * b.y - a.y * b.x;
}

#ifdef MANIFOLD_DEBUG
/**
 * Returns true if the triangle is clockwise and its height, measured from its
 * longest side, is more than epsilon.
 */
bool IsTurned(vec2 p0, vec2 p1, vec2 p2, double epsilon) {
  const double area = determinant2x2(p1 - p0, p2 - p0);
  const double longest2 = std::max(
      {la::length2(p1 - p0), la::length2(p2 - p1), la::length2(p0 - p2)});
  // Written so that NaN counts as turned.
  return !(area >= 0 || area * area <= longest2 * epsilon * epsilon);
}

struct PolyEdge {
  int startVert, endVert;
};

std::vector<PolyEdge> Halfedges2Edges(const HalfedgeTriangulation& result) {
  std::vector<PolyEdge> halfedges;
  halfedges.reserve(result.halfedges.size());
  for (const Halfedge& edge : result.halfedges) {
    halfedges.push_back({edge.startVert, edge.endVert});
  }
  return halfedges;
}

void CheckTopology(const std::vector<PolyEdge>& halfedges) {
  DEBUG_ASSERT(halfedges.size() % 2 == 0, topologyErr,
               "Odd number of halfedges.");
  size_t n_edges = halfedges.size() / 2;
  std::vector<PolyEdge> forward(halfedges.size()), backward(halfedges.size());

  auto end = std::copy_if(halfedges.begin(), halfedges.end(), forward.begin(),
                          [](PolyEdge e) { return e.endVert > e.startVert; });
  DEBUG_ASSERT(
      static_cast<size_t>(std::distance(forward.begin(), end)) == n_edges,
      topologyErr, "Half of halfedges should be forward.");
  forward.resize(n_edges);

  end = std::copy_if(halfedges.begin(), halfedges.end(), backward.begin(),
                     [](PolyEdge e) { return e.endVert < e.startVert; });
  DEBUG_ASSERT(
      static_cast<size_t>(std::distance(backward.begin(), end)) == n_edges,
      topologyErr, "Half of halfedges should be backward.");
  backward.resize(n_edges);

  std::for_each(backward.begin(), backward.end(),
                [](PolyEdge& e) { std::swap(e.startVert, e.endVert); });
  auto cmp = [](const PolyEdge& a, const PolyEdge& b) {
    return a.startVert < b.startVert ||
           (a.startVert == b.startVert && a.endVert < b.endVert);
  };
  std::stable_sort(forward.begin(), forward.end(), cmp);
  std::stable_sort(backward.begin(), backward.end(), cmp);
  for (size_t i = 0; i < n_edges; ++i) {
    DEBUG_ASSERT(forward[i].startVert == backward[i].startVert &&
                     forward[i].endVert == backward[i].endVert,
                 topologyErr, "Not manifold.");
  }
}

void CheckTopology(const HalfedgeTriangulation& result) {
  CheckTopology(Halfedges2Edges(result));
}

void CheckGeometry(const std::vector<ivec3>& triangles,
                   const PolygonsIdx& polys, double epsilon) {
  std::unordered_map<int, vec2> vertPos;
  for (const auto& poly : polys) {
    for (size_t i = 0; i < poly.size(); ++i) {
      vertPos[poly[i].idx] = poly[i].pos;
    }
  }
  DEBUG_ASSERT(std::none_of(triangles.begin(), triangles.end(),
                            [&vertPos, epsilon](const ivec3& tri) {
                              return IsTurned(vertPos[tri[0]], vertPos[tri[1]],
                                              vertPos[tri[2]], epsilon);
                            }),
               geometryErr, "triangulation is not entirely CCW!");
}

void CheckGeometry(const HalfedgeTriangulation& result,
                   const PolygonsIdx& polys, double epsilon) {
  CheckGeometry(result.Triangles(), polys, epsilon);
}

void Dump(const PolygonsIdx& polys, double epsilon) {
  std::cout << std::setprecision(19);
  std::cout << "Polygon 0 " << epsilon << " " << polys.size() << std::endl;
  for (auto poly : polys) {
    std::cout << poly.size() << std::endl;
    for (auto v : poly) {
      std::cout << v.pos.x << " " << v.pos.y << std::endl;
    }
  }
  std::cout << "# ... " << std::endl;
  for (auto poly : polys) {
    std::cout << "show(array([" << std::endl;
    for (auto v : poly) {
      std::cout << "  [" << v.pos.x << ", " << v.pos.y << "]," << std::endl;
    }
    std::cout << "]))" << std::endl;
  }
}

std::atomic<int> numFailures(0);

void PrintFailure(const std::exception& e, const PolygonsIdx& polys,
                  std::vector<ivec3>& triangles, double epsilon) {
  // only print the first triangulation failure
  if (numFailures.fetch_add(1) != 0) return;
  std::cout << std::setprecision(19);
  std::cout << "-----------------------------------" << std::endl;
  std::cout << "Triangulation failed! Precision = " << epsilon << std::endl;
  std::cout << e.what() << std::endl;
  if (triangles.size() > 1000 &&
      ManifoldParams().verbose < TRIANGULATOR_VERBOSE_LEVEL) {
    std::cout << "Output truncated due to producing " << triangles.size()
              << " triangles." << std::endl;
    return;
  }
  Dump(polys, epsilon);
  std::cout << "produced this triangulation:" << std::endl;
  for (size_t j = 0; j < triangles.size(); ++j) {
    std::cout << triangles[j][0] << ", " << triangles[j][1] << ", "
              << triangles[j][2] << std::endl;
  }
}
#endif

/**
 * Tests if the input polygons are convex by searching for any reflex vertices.
 * Exactly colinear edges and zero-length edges are treated conservatively as
 * reflex. Does not check for overlaps.
 */
bool IsConvex(const PolygonsIdx& polys, double epsilon) {
  const auto isLeft = [](vec2 edge) {
    return edge.x < 0 || (edge.x == 0 && edge.y < 0);
  };
  for (const SimplePolygonIdx& poly : polys) {
    const vec2 firstEdge = poly[0].pos - poly[poly.size() - 1].pos;
    // Zero-length edges come out NaN, which is not convex below.
    vec2 lastEdge = la::normalize(firstEdge);
    // Twice for each time that the contour goes around.
    int numChange = 0;
    for (size_t v = 0; v < poly.size(); ++v) {
      const vec2 edge =
          v + 1 < poly.size() ? poly[v + 1].pos - poly[v].pos : firstEdge;
      const double det = determinant2x2(lastEdge, edge);
      // An edge shorter than epsilon can hide that the contour turns back.
      if (!(det > 0) || (det < epsilon && la::dot(lastEdge, edge) < epsilon))
        return false;
      if (isLeft(edge) != isLeft(lastEdge) && ++numChange > 2) return false;
      lastEdge = la::normalize(edge);
    }
  }
  return true;
}

/**
 * Triangulates a set of convex polygons. Each pass clips every other vertex of
 * the remaining ring, halving it, until one triangle is left. The first
 * passes, which make most of the triangles, add only short edges, and no
 * vertex touches more than about 2 log2(n) triangles. Short edges keep
 * triangle bounding boxes small, which keeps later booleans fast.
 */
HalfedgeTriangulation TriangulateConvex(const PolygonsIdx& polys) {
  const size_t numTri = manifold::transform_reduce(
      polys.begin(), polys.end(), 0_uz,
      [](size_t a, size_t b) { return a + b; },
      [](const SimplePolygonIdx& poly) { return poly.size() - 2; });
  HalfedgeTriangulation result;
  result.AddContours(polys);
  result.ReserveTriangles(numTri);
  // The halfedges outside of the remaining edges.
  std::vector<int> ring;
  std::vector<int> next;
  int contour = 0;
  for (const SimplePolygonIdx& poly : polys) {
    ring.clear();
    for (size_t i = 0; i < poly.size(); ++i) ring.push_back(contour++);
    while (ring.size() > 3) {
      next.clear();
      size_t i = 0;
      for (; i + 1 < ring.size(); i += 2)
        next.push_back(result.AddTriangle(ring[i], ring[i + 1]));
      if (i < ring.size()) next.push_back(ring[i]);
      ring.swap(next);
    }
    if (ring.size() == 3)
      ring = {result.AddTriangle(ring[0], ring[1]), ring[2]};
    result.Pair(ring[0], ring[1]);
  }
  return result;
}

template <typename GetTriangulator>
HalfedgeTriangulation TriangulateIdxHalfedgesImpl(
    const PolygonsIdx& polys, double epsilon, bool allowConvex,
    GetTriangulator getTriangulator, bool checkCCW) {
  // Contours with fewer than 3 verts have no area.
  const auto isShort = [](const SimplePolygonIdx& poly) {
    return poly.size() < 3;
  };
  if (std::any_of(polys.begin(), polys.end(), isShort)) {
    PolygonsIdx filtered;
    std::remove_copy_if(polys.begin(), polys.end(),
                        std::back_inserter(filtered), isShort);
    return TriangulateIdxHalfedgesImpl(filtered, epsilon, allowConvex,
                                       getTriangulator, checkCCW);
  }

  HalfedgeTriangulation result;
  double updatedEpsilon = epsilon;
#ifdef MANIFOLD_DEBUG
  try {
#endif
    if (allowConvex && IsConvex(polys, epsilon)) {  // fast path
      result = TriangulateConvex(polys);
    } else {
      auto& triangulator = getTriangulator();
      result = triangulator.Triangulate(polys, epsilon);
      updatedEpsilon = triangulator.GetPrecision();
    }
    result.epsilon = updatedEpsilon;
#ifdef MANIFOLD_DEBUG
    result.CheckPairs();
    if (ManifoldParams().intermediateChecks) {
      CheckTopology(result);
      if (checkCCW && !ManifoldParams().processOverlaps) {
        CheckGeometry(result, polys, 2 * updatedEpsilon);
      }
    }
  } catch (const geometryErr& e) {
    if (!ManifoldParams().suppressErrors) {
      std::vector<ivec3> triangles = result.Triangles();
      PrintFailure(e, polys, triangles, updatedEpsilon);
    }
    throw;
  } catch (const std::exception& e) {
    std::vector<ivec3> triangles = result.Triangles();
    PrintFailure(e, polys, triangles, updatedEpsilon);
    throw;
  }
#endif
  return result;
}
}  // namespace

namespace manifold {

struct PolygonTriangulator::Impl {
  Triangulator triangulator;
};

PolygonTriangulator::PolygonTriangulator() = default;

PolygonTriangulator::~PolygonTriangulator() = default;

HalfedgeTriangulation PolygonTriangulator::Triangulate(const PolygonsIdx& polys,
                                                       double epsilon) {
  if (!impl_) impl_ = std::make_unique<Impl>();
  return impl_->triangulator.Triangulate(polys, epsilon);
}

double PolygonTriangulator::GetPrecision() const {
  return impl_->triangulator.GetPrecision();
}

/**
 * @brief Triangulates epsilon-valid polygons. Invalid input can produce
 * overlapping output that remains manifold and follows input edge directions.
 *
 * @param polys The set of polygons, wound CCW and representing multiple
 * polygons and/or holes. These have 2D-projected positions as well as
 * references back to the original vertices.
 * @param epsilon The value of &epsilon;, bounding the uncertainty of the
 * input. Triangles can be clockwise by up to twice this value, measured as the
 * height from their longest side, since two verts that touch can both be off.
 * @param allowConvex If true (default), the triangulator will use a fast
 * triangulation if the input is convex, falling back to a slower one if not.
 * The triangle quality may be lower, so set to false to disable this
 * optimization.
 * @return HalfedgeTriangulation The contour and triangle halfedges,
 * referencing the original vertex indices.
 */
HalfedgeTriangulation TriangulateIdxHalfedges(const PolygonsIdx& polys,
                                              double epsilon,
                                              bool allowConvex) {
  std::optional<Triangulator> triangulator;
  return TriangulateIdxHalfedgesImpl(
      polys, epsilon, allowConvex,
      [&]() -> Triangulator& { return triangulator.emplace(); },
      /*checkCCW=*/true);
}

HalfedgeTriangulation TriangulateIdxHalfedges(const PolygonsIdx& polys,
                                              double epsilon, bool allowConvex,
                                              PolygonTriangulator& triangulator,
                                              bool checkCCW) {
  return TriangulateIdxHalfedgesImpl(
      polys, epsilon, allowConvex,
      [&]() -> PolygonTriangulator& { return triangulator; }, checkCCW);
}

std::vector<ivec3> TriangulateIdx(const PolygonsIdx& polys, double epsilon,
                                  bool allowConvex) {
  HalfedgeTriangulation result =
      TriangulateIdxHalfedges(polys, epsilon, allowConvex);
  std::vector<ivec3> triangles = result.Triangles();
  return triangles;
}

/**
 * @brief Triangulates a set of &epsilon;-valid polygons. If the input is not
 * &epsilon;-valid, the triangulation may overlap, but will always return a
 * manifold result that matches the input edge directions.
 *
 * @param polygons The set of polygons, wound CCW and representing multiple
 * polygons and/or holes.
 * @param epsilon The value of &epsilon;, bounding the uncertainty of the
 * input. Triangles can be clockwise by up to twice this value, measured as the
 * height from their longest side, since two verts that touch can both be off.
 * @param allowConvex If true (default), the triangulator will use a fast
 * triangulation if the input is convex, falling back to a slower one if not.
 * The triangle quality may be lower, so set to false to disable this
 * optimization.
 * @return std::vector<ivec3> The triangles, referencing the original
 * polygon points in order.
 */
std::vector<ivec3> Triangulate(const Polygons& polygons, double epsilon,
                               bool allowConvex) {
  int idx = 0;
  PolygonsIdx polygonsIndexed;
  for (const auto& poly : polygons) {
    SimplePolygonIdx simpleIndexed;
    for (const vec2& polyVert : poly) {
      simpleIndexed.push_back({polyVert, idx++});
    }
    polygonsIndexed.push_back(simpleIndexed);
  }
  return TriangulateIdx(polygonsIndexed, epsilon, allowConvex);
}

}  // namespace manifold
