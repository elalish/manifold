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
#include <map>
#include <memory>
#if defined(__has_include)
#if __has_include(<memory_resource>)
#include <memory_resource>
#endif
#endif
#include <optional>
#include <set>
#include <utility>

// Apple libc++ defines this only for deployment targets with PMR support.
// A build without threads usually has no compiled libc++ either, so it would
// have to supply the pool resource itself. The pool is only an optimization,
// so skip it there.
#if defined(__cpp_lib_memory_resource) && \
    __cpp_lib_memory_resource >= 201603L && !defined(MANIFOLD_NO_THREADS)
#define MANIFOLD_POLYGON_HAS_PMR
#endif

#include "collider.h"
#include "manifold/manifold.h"
#include "manifold/optional_assert.h"
#include "parallel.h"
#include "polygon_internal.h"
#include "utils.h"

#ifdef MANIFOLD_DEBUG
#include <iomanip>
#endif

namespace {
using namespace manifold;

constexpr int TRIANGULATOR_VERBOSE_LEVEL = 3;

constexpr double kBest = -std::numeric_limits<double>::infinity();

// it seems that MSVC cannot optimize la::determinant(mat2(a, b))
constexpr double determinant2x2(vec2 a, vec2 b) {
  return a.x * b.y - a.y * b.x;
}

#ifdef MANIFOLD_DEBUG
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
  DEBUG_ASSERT(std::all_of(triangles.begin(), triangles.end(),
                           [&vertPos, epsilon](const ivec3& tri) {
                             return CCW(vertPos[tri[0]], vertPos[tri[1]],
                                        vertPos[tri[2]], epsilon) >= 0;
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

#define PRINT(msg)                                            \
  if (ManifoldParams().verbose >= TRIANGULATOR_VERBOSE_LEVEL) \
    std::cout << msg << std::endl;
#else
#define PRINT(msg)
#endif

/**
 * Tests if the input polygons are convex by searching for any reflex vertices.
 * Exactly colinear edges and zero-length edges are treated conservatively as
 * reflex. Does not check for overlaps.
 */
bool IsConvex(const PolygonsIdx& polys, double epsilon) {
  for (const SimplePolygonIdx& poly : polys) {
    const vec2 firstEdge = poly[0].pos - poly[poly.size() - 1].pos;
    // Zero-length edges comes out NaN, which won't trip the early return, but
    // it's okay because that zero-length edge will also get tested
    // non-normalized and will trip det == 0.
    vec2 lastEdge = la::normalize(firstEdge);
    for (size_t v = 0; v < poly.size(); ++v) {
      const vec2 edge =
          v + 1 < poly.size() ? poly[v + 1].pos - poly[v].pos : firstEdge;
      const double det = determinant2x2(lastEdge, edge);
      if (det <= 0 || (std::abs(det) < epsilon && la::dot(lastEdge, edge) < 0))
        return false;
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
  std::vector<int> ring;
  std::vector<int> next;
  for (const SimplePolygonIdx& poly : polys) {
    ring.clear();
    for (const PolyVert& v : poly) ring.push_back(v.idx);
    while (ring.size() > 3) {
      next.clear();
      const size_t size = ring.size();
      size_t i = 0;
      for (; i + 1 < size; i += 2) {
        result.AddTriangle(ring[i], ring[i + 1], ring[(i + 2) % size]);
        next.push_back(ring[i]);
      }
      if (i < size) next.push_back(ring[i]);
      ring.swap(next);
    }
    if (ring.size() == 3) result.AddTriangle(ring[0], ring[1], ring[2]);
  }
  return result;
}

/**
 * Ear-clipping triangulator based on David Eberly's approach from Geometric
 * Tools, but adjusted to handle epsilon-valid polygons, and including a
 * fallback that ensures a manifold triangulation even for overlapping polygons.
 * This is reduced from an O(n^2) algorithm by means of our BVH Collider.
 *
 * The main adjustments for robustness involve clipping the sharpest ears first
 * (a known technique to get higher triangle quality), and doing an exhaustive
 * search to determine ear convexity exactly if the first geometric result is
 * within epsilon.
 */

template <typename NodeAllocator = std::allocator<std::byte>>
class EarClip {
 public:
  explicit EarClip(const NodeAllocator& allocator = NodeAllocator())
      : holes_(MaxX(), NodeListAllocator(allocator)),
        hole2BBox_(std::less<VertItr>(), HoleBoxAllocator(allocator)),
        earsQueue_(MinCost(), NodeListAllocator(allocator)) {}

  HalfedgeTriangulation Triangulate(const PolygonsIdx& polys, double epsilon) {
    ZoneScoped;

    Reset(epsilon);

    size_t numVert = 0;
    for (const SimplePolygonIdx& poly : polys) {
      numVert += poly.size();
    }
    polygon_.reserve(numVert + 2 * polys.size());

    Initialize(polys);

    for (VertItr v = polygon_.begin(); v != polygon_.end(); ++v) {
      ClipIfDegenerate(v);
    }

    for (const VertItr first : starts_) {
      FindStart(first);
    }

    if (holes_.size() >= kMinColliderHoles) BuildEdgeCollider();
    for (const VertItr start : holes_) {
      CutKeyhole(start);
    }
    edgeCollider_.reset();

    for (const VertItr start : simples_) {
      TriangulatePoly(start);
    }

    return std::move(result_);
  }

  double GetPrecision() const { return epsilon_; }

 private:
  struct Vert;
  using VertItr = typename std::vector<Vert>::iterator;
  using VertItrC = typename std::vector<Vert>::const_iterator;
  struct MaxX {
    bool operator()(const VertItr& a, const VertItr& b) const {
      return a->pos.x > b->pos.x;
    }
  };
  struct MinCost {
    bool operator()(const VertItr& a, const VertItr& b) const {
      return a->cost < b->cost;
    }
  };
  using NodeListAllocator = typename std::allocator_traits<
      NodeAllocator>::template rebind_alloc<VertItr>;
  using HoleBoxAllocator = typename std::allocator_traits<
      NodeAllocator>::template rebind_alloc<std::pair<const VertItr, Rect>>;
  using HoleQueue = std::multiset<VertItr, MaxX, NodeListAllocator>;
  using HoleBoxes =
      std::map<VertItr, Rect, std::less<VertItr>, HoleBoxAllocator>;
  using EarQueue = std::multiset<VertItr, MinCost, NodeListAllocator>;
  using qItr = typename EarQueue::iterator;

  // Finds a polygon's verts inside a box. Each leaf of collider_ bounds a
  // bucket of up to kBucketSize nearby points. Small polygons have no
  // collider_, and Query checks all of their points.
  class IdxCollider {
   public:
    void Clear() {
      points_.clear(false);
      collider_.reset();
      clipsUntilRebuild_ = 0;
    }

    bool Empty() const { return points_.empty(); }

    template <typename ForEach>
    void Build(ForEach forEachVert) {
      ZoneScoped;
      points_.clear(false);
      collider_.reset();
      forEachVert([this](VertItr v) { points_.push_back({v->pos, v}); });

      const size_t n = points_.size();
      clipsUntilRebuild_ = n > kRebuildMinVerts ? (n + 1) / 2 : 0;
      if (n > kLinearScanThreshold) BuildCollider();
      for (size_t i = 0; i < n; ++i) {
        points_[i].vert->collider_idx = static_cast<int>(i);
      }
    }

    // Excludes a point from later queries. Returns true when the caller should
    // rebuild.
    bool Disable(int idx) {
      points_[idx].pos = vec2(NAN);  // Rect::Contains(NAN) is false.
      return clipsUntilRebuild_ > 0 && --clipsUntilRebuild_ == 0;
    }

    template <typename F>
    void Query(Rect box, F f) const {
      if (!collider_) {
        for (const Point& p : points_) {
          if (box.Contains(p.pos)) f(p.vert);
        }
        return;
      }
      const Box query(vec3(box.min, 0), vec3(box.max, 0));
      auto visit = [&](int, int bucket) {
        const size_t begin = static_cast<size_t>(bucket) * kBucketSize;
        const size_t end = std::min(begin + kBucketSize, points_.size());
        for (size_t i = begin; i < end; ++i) {
          const Point& p = points_[i];
          if (box.Contains(p.pos)) f(p.vert);
        }
      };
      auto recorder = MakeSimpleRecorder(visit);
      collider_->Collisions(
          recorder, [&query](int) -> const Box& { return query; }, 1, false);
    }

   private:
    struct Point {
      vec2 pos;
      VertItr vert;
    };

    static constexpr size_t kBucketSize = 8;
    static constexpr size_t kLinearScanThreshold = 2 * kBucketSize;
    // For smaller polygons, rebuilding takes longer than checking the disabled
    // points.
    static constexpr size_t kRebuildMinVerts = 1024;

    // Sorts points so that each run of kBucketSize points is close together. A
    // Collider with sequential leaf codes splits its leaves at the largest
    // power of two. Splitting the points at the same place keeps the points
    // under each Collider node close together too.
    static void SortIntoBuckets(VecView<Point> points) {
      if (points.size() <= kBucketSize) return;
      Rect bounds;
      for (const Point& p : points) bounds.Union(p.pos);
      const vec2 size = bounds.Size();
      const int axis = size.x > size.y ? 0 : 1;
      size_t half = kBucketSize;
      while (2 * half < points.size()) half *= 2;
      std::nth_element(points.begin(), points.begin() + half, points.end(),
                       [axis](const Point& a, const Point& b) {
                         return a.pos[axis] < b.pos[axis];
                       });
      SortIntoBuckets(points.view(0, half));
      SortIntoBuckets(points.view(half));
    }

    void BuildCollider() {
      SortIntoBuckets(points_);
      const size_t numBuckets =
          (points_.size() + kBucketSize - 1) / kBucketSize;
      bucketBoxes_.clear(false);
      bucketBoxes_.resize(numBuckets);
      for (size_t i = 0; i < points_.size(); ++i) {
        bucketBoxes_[i / kBucketSize].Union(vec3(points_[i].pos, 0));
      }
      bucketOrder_.resize_nofill(numBuckets);
      sequence(bucketOrder_.begin(), bucketOrder_.end());
      collider_.emplace(bucketBoxes_, bucketOrder_);
    }

    Vec<Point> points_;
    Vec<Box> bucketBoxes_;
    Vec<uint32_t> bucketOrder_;
    std::optional<Collider> collider_;
    size_t clipsUntilRebuild_ = 0;
  };

  // The flat list where all the Verts are stored. Not used much for traversal.
  std::vector<Vert> polygon_;
  // Initial contour starts, kept as scratch storage between calls.
  std::vector<VertItr> starts_;
  // The set of right-most starting points, one for each negative-area contour.
  HoleQueue holes_;
  // The set of starting points, one for each positive-area contour.
  std::vector<VertItr> outers_;
  // The set of starting points, one for each simple polygon.
  std::vector<VertItr> simples_;
  // Maps each hole (by way of starting point) to its bounding box.
  HoleBoxes hole2BBox_;
  // A priority queue of valid ears - the multiset allows them to be updated.
  EarQueue earsQueue_;
  // Per-polygon collision data, kept as scratch storage between calls.
  IdxCollider collider_;
  // The output triangulation, represented directly as halfedges.
  HalfedgeTriangulation result_;
  // Bounding box of the entire set of polygons
  Rect bBox_;
  // Working epsilon: max of float error and input value.
  double epsilon_;
  // The outer polygons' edges, for CutKeyhole to search. Leaf i bounds the edge
  // from polygon_[i] to its next vert. Leaves of unjoined holes are empty. A
  // leaf's box can include earlier positions of its edge.
  std::optional<Collider> edgeCollider_;
  // With fewer holes, building edgeCollider_ costs more than it saves.
  static constexpr size_t kMinColliderHoles = 16;

  // A circularly-linked list representing the polygon(s) that still need to be
  // triangulated. This gets smaller as ears are clipped until it degenerates to
  // two points and terminates.
  struct Vert {
    int mesh_idx;
    // Index of this vert in collider_, or -1 before BuildVertCollider runs.
    int collider_idx;
    double cost;
    qItr ear;
    vec2 pos, rightDir;
    VertItr left, right;

    // Shorter than half of epsilon, to be conservative so that it doesn't
    // cause CW triangles that exceed epsilon due to rounding error.
    bool IsShort(double epsilon) const {
      const vec2 edge = right->pos - pos;
      return la::dot(edge, edge) * 4 < epsilon * epsilon;
    }

    // Like CCW, returns 1 if v is on the inside of the angle formed at this
    // vert, -1 on the outside, and 0 if it's within epsilon of the boundary.
    // Ensure v is more than epsilon from pos, as case this will not return 0.
    int Interior(vec2 v, double epsilon) const {
      const vec2 diff = v - pos;
      if (la::dot(diff, diff) < epsilon * epsilon) {
        return 0;
      }
      return CCW(pos, left->pos, right->pos, epsilon) +
             CCW(pos, right->pos, v, epsilon) + CCW(pos, v, left->pos, epsilon);
    }

    // Returns true if Vert is on the inside of the edge that goes from tail to
    // tail->right. This will walk the edges if necessary until a clear answer
    // is found (beyond epsilon). If toLeft is true, this Vert will walk its
    // edges to the left. This should be chosen so that the edges walk in the
    // same general direction - tail always walks to the right.
    bool InsideEdge(VertItr tail, double epsilon, bool toLeft) const {
      const double p2 = epsilon * epsilon;
      VertItr nextL = left->right;
      VertItr nextR = tail->right;
      VertItr center = tail;
      VertItr last = center;

      while (nextL != nextR && tail != nextR &&
             nextL != (toLeft ? right : left)) {
        const vec2 edgeL = nextL->pos - center->pos;
        const double l2 = la::dot(edgeL, edgeL);
        if (l2 <= p2) {
          nextL = toLeft ? nextL->left : nextL->right;
          continue;
        }

        const vec2 edgeR = nextR->pos - center->pos;
        const double r2 = la::dot(edgeR, edgeR);
        if (r2 <= p2) {
          nextR = nextR->right;
          continue;
        }

        const vec2 vecLR = nextR->pos - nextL->pos;
        const double lr2 = la::dot(vecLR, vecLR);
        if (lr2 <= p2) {
          last = center;
          center = nextL;
          nextL = toLeft ? nextL->left : nextL->right;
          if (nextL == nextR) break;
          nextR = nextR->right;
          continue;
        }

        int convexity = CCW(nextL->pos, center->pos, nextR->pos, epsilon);
        if (center != last) {
          convexity += CCW(last->pos, center->pos, nextL->pos, epsilon) +
                       CCW(nextR->pos, center->pos, last->pos, epsilon);
        }
        if (convexity != 0) return convexity > 0;

        if (l2 < r2) {
          center = nextL;
          nextL = toLeft ? nextL->left : nextL->right;
        } else {
          center = nextR;
          nextR = nextR->right;
        }
        last = center;
      }
      // The whole polygon is degenerate - consider this to be convex.
      return true;
    }

    // Returns true for convex or colinear ears.
    bool IsConvex(double epsilon) const {
      return CCW(left->pos, pos, right->pos, epsilon) >= 0;
    }

    // Subtly different from !IsConvex because IsConvex will return true for
    // colinear non-folded verts, while IsReflex will always check until actual
    // certainty is determined.
    bool IsReflex(double epsilon) const {
      return !left->InsideEdge(left->right, epsilon, true);
    }

    // Returns the x-value on this edge corresponding to the start.y value,
    // returning NAN if the edge does not cross the value from below to above,
    // right of start - all within a epsilon tolerance. If onTop != 0, this
    // restricts which end is allowed to terminate within the epsilon band.
    double InterpY2X(vec2 start, int onTop, double epsilon) const {
      if (la::abs(pos.y - start.y) <= epsilon) {
        if (right->pos.y <= start.y + epsilon || onTop == 1) {
          return NAN;
        } else {
          return pos.x;
        }
      } else if (pos.y < start.y - epsilon) {
        if (right->pos.y > start.y + epsilon) {
          return pos.x + (start.y - pos.y) * (right->pos.x - pos.x) /
                             (right->pos.y - pos.y);
        } else if (right->pos.y < start.y - epsilon || onTop == -1) {
          return NAN;
        } else {
          return right->pos.x;
        }
      } else {
        return NAN;
      }
    }

    // This finds the cost of this vert relative to one of the two closed sides
    // of the ear. Points are valid even when they touch, so long as their edge
    // goes to the outside. No need to check the other side, since all verts are
    // processed in the EarCost loop.
    double SignedDist(VertItr v, vec2 unit, double epsilon) const {
      double d = determinant2x2(unit, v->pos - pos);
      if (std::abs(d) < epsilon) {
        double dR = determinant2x2(unit, v->right->pos - pos);
        if (std::abs(dR) > epsilon) return dR;
        double dL = determinant2x2(unit, v->left->pos - pos);
        if (std::abs(dL) > epsilon) return dL;
      }
      return d;
    }

    // Find the cost of Vert v within this ear, where openSide is the unit
    // vector from Verts right to left - passed in for reuse.
    double Cost(VertItr v, vec2 openSide, double epsilon) const {
      double cost = std::min(SignedDist(v, rightDir, epsilon),
                             SignedDist(v, left->rightDir, epsilon));

      const double openCost = determinant2x2(openSide, v->pos - right->pos);
      return std::min(cost, openCost);
    }

    // This is the expensive part of the algorithm, checking this ear against
    // every Vert to ensure none are inside. The Collider brings the total
    // triangulator cost down from O(n^2) to O(nlogn) for most large polygons.
    //
    // Think of a cost as vaguely a distance metric - 0 is right on the edge of
    // being invalid. cost > epsilon is definitely invalid. Cost < -epsilon
    // is definitely valid, so every priority cost stays below -epsilon and
    // never changes which ears are valid.
    //
    // EarClip ranks collinear ears by sharpness, so it clips folded ears,
    // which double back, first, with costs near -2 - epsilon. It ranks other
    // valid ears by the length of their open side, shortest first, with costs
    // in (-2 - epsilon, -1.5 - epsilon] for open sides up to scale, the
    // bounding box diagonal.
    //
    // Short ears add short edges, which keeps the search below fast, since its
    // box spans the open side, and keeps triangle bounding boxes small for
    // later booleans. Sharpness doesn't serve as the ranking: on a smooth
    // contour the sharpest ears are also the longest.
    double EarCost(double epsilon, double scale,
                   const IdxCollider& collider) const {
      vec2 openSide = left->pos - right->pos;
      const vec2 center = 0.5 * (left->pos + right->pos);
      const double openLength = la::length(openSide);
      const double radius = openLength / 2;
      openSide = la::normalize(openSide);

      if (CCW(pos, left->pos, right->pos, epsilon) == 0) {
        // Clip folded ears first
        return la::dot(left->rightDir, rightDir) - 1 - epsilon;
      }
      double totalCost = -1 - epsilon - scale / (scale + openLength);

      Rect earBox = Rect(vec2(center.x - radius, center.y - radius),
                         vec2(center.x + radius, center.y + radius));
      earBox.Union(pos);
      earBox.min -= epsilon;
      earBox.max += epsilon;

      const int lid = left->mesh_idx;
      const int rid = right->mesh_idx;
      collider.Query(earBox, [&](VertItr test) {
        if (test->mesh_idx != mesh_idx && test->mesh_idx != lid &&
            test->mesh_idx != rid) {  // Skip duplicated verts
          const double cost = Cost(test, openSide, epsilon);
          if (cost >= -epsilon && cost > totalCost) totalCost = cost;
        }
      });
      return totalCost;
    }

    void PrintVert() const {
#ifdef MANIFOLD_DEBUG
      if (ManifoldParams().verbose < TRIANGULATOR_VERBOSE_LEVEL) return;
      std::cout << "vert: " << mesh_idx << ", left: " << left->mesh_idx
                << ", right: " << right->mesh_idx << ", cost: " << cost
                << std::endl;
#endif
    }
  };

  static vec2 SafeNormalize(vec2 v) {
    vec2 n = la::normalize(v);
    return std::isfinite(n.x) ? n : vec2(0, 0);
  }

  // This function and JoinPolygons are the only functions that affect the
  // circular list data structure. This helps ensure it remains circular.
  static void Link(VertItr left, VertItr right) {
    left->right = right;
    right->left = left;
    left->rightDir = SafeNormalize(right->pos - left->pos);
  }

  // When an ear vert is clipped, its neighbors get linked, so they get unlinked
  // from it, but it is still linked to them.
  static bool Clipped(VertItr v) { return v->right->left != v; }

  void Reset(double epsilon) {
    // Clear iterator-owning containers before invalidating polygon_.
    earsQueue_.clear();
    holes_.clear();
    hole2BBox_.clear();
    starts_.clear();
    outers_.clear();
    simples_.clear();
    collider_.Clear();
    polygon_.clear();

    result_ = {};
    bBox_ = {};
    epsilon_ = epsilon;
    edgeCollider_.reset();
  }

  static Box EdgeBox(VertItrC v) {
    return Box(vec3(v->pos, 0), vec3(v->right->pos, 0));
  }

  void UpdateEdge(VertItrC v) {
    if (!edgeCollider_) return;
    edgeCollider_->ExpandLeaf(static_cast<int>(v - polygon_.cbegin()),
                              EdgeBox(v));
  }

  void BuildEdgeCollider() {
    // Leave room for the two verts that JoinPolygons appends for each hole.
    const size_t numVert = polygon_.size() + 2 * holes_.size();
    Vec<Box> boxes(numVert, Box());
    for (const VertItr first : outers_) {
      Loop(first, [&](VertItr v) { boxes[v - polygon_.begin()] = EdgeBox(v); });
    }
    // Use vert order in place of Morton codes to keep neighboring edges
    // together.
    Vec<uint32_t> order(numVert);
    sequence(order.begin(), order.end());
    edgeCollider_.emplace(boxes, order);
  }

  // Apply func to each un-clipped vert in a polygon and return an un-clipped
  // vert.
  template <typename F>
  VertItrC Loop(VertItr first, F func) const {
    VertItr v = first;
    do {
      if (Clipped(v)) {
        // Update first to an un-clipped vert so we will return to it instead
        // of infinite-looping.
        first = v->right->left;
        if (!Clipped(first)) {
          v = first;
          if (v->right == v->left) {
            return polygon_.end();
          }
          func(v);
        }
      } else {
        if (v->right == v->left) {
          return polygon_.end();
        }
        func(v);
      }
      v = v->right;
    } while (v != first);
    return v;
  }

  // Remove this vert from the circular list and output a corresponding
  // triangle.
  void ClipEar(VertItrC ear) {
    Link(ear->left, ear->right);
    UpdateEdge(ear->left);
    if (ear->collider_idx >= 0 && collider_.Disable(ear->collider_idx)) {
      BuildVertCollider(ear->right);
    }
    if (ear->left->mesh_idx != ear->mesh_idx &&
        ear->mesh_idx != ear->right->mesh_idx &&
        ear->right->mesh_idx != ear->left->mesh_idx) {
      // Filter out topological degenerates, which can form in bad
      // triangulations of polygons with holes, due to vert duplication.
      result_.AddTriangle(ear->left->mesh_idx, ear->mesh_idx,
                          ear->right->mesh_idx);
    } else {
      PRINT("Topological degenerate!");
    }
  }

  // If an ear will make a degenerate triangle, clip it early to avoid
  // difficulty in key-holing. This function is recursive, as the process of
  // clipping may cause the neighbors to degenerate.
  void ClipIfDegenerate(VertItr ear) {
    if (Clipped(ear)) {
      return;
    }
    if (ear->left == ear->right) {
      return;
    }
    if (ear->IsShort(epsilon_) ||
        (CCW(ear->left->pos, ear->pos, ear->right->pos, epsilon_) == 0 &&
         la::dot(ear->left->pos - ear->pos, ear->right->pos - ear->pos) > 0)) {
      ClipEar(ear);
      ClipIfDegenerate(ear->left);
      ClipIfDegenerate(ear->right);
    }
  }

  // Build the circular list polygon structures.
  void Initialize(const PolygonsIdx& polys) {
    starts_.reserve(polys.size());
    const auto invalidItr = polygon_.begin();
    for (const SimplePolygonIdx& poly : polys) {
      auto vert = poly.begin();
      polygon_.push_back({vert->idx,
                          -1,
                          0.0,
                          earsQueue_.end(),
                          vert->pos,
                          {0, 0},
                          invalidItr,
                          invalidItr});
      const VertItr first = std::prev(polygon_.end());

      bBox_.Union(first->pos);
      VertItr last = first;
      // This is not the real rightmost start, but just an arbitrary vert for
      // now to identify each polygon.
      starts_.push_back(first);

      for (++vert; vert != poly.end(); ++vert) {
        bBox_.Union(vert->pos);

        polygon_.push_back({vert->idx,
                            -1,
                            0.0,
                            earsQueue_.end(),
                            vert->pos,
                            {0, 0},
                            invalidItr,
                            invalidItr});
        VertItr next = std::prev(polygon_.end());

        Link(last, next);
        last = next;
      }
      Link(last, first);
    }

    if (epsilon_ < 0) epsilon_ = bBox_.Scale() * kMinRelativePrecision;

    result_.AddContours(polys);
    // Slightly more than enough, since each hole can cause two extra triangles.
    result_.ReserveTriangles(polygon_.size() + 2 * starts_.size());
  }

  // Find the actual rightmost starts after degenerate removal. Also calculate
  // the polygon bounding boxes. Only holes need rightmost starts, and the CCW
  // check is to handle degenerate cases for them - the other contour starts are
  // arbitrary.
  void FindStart(VertItr first) {
    const vec2 origin = first->pos;

    VertItr start = first;
    double maxX = -std::numeric_limits<double>::infinity();
    Rect bBox;
    // Kahan summation
    double area = 0;
    double areaCompensation = 0;

    auto AddPoint = [&](VertItr v) {
      bBox.Union(v->pos);
      const double area1 =
          determinant2x2(v->pos - origin, v->right->pos - origin);
      const double t1 = area + area1;
      areaCompensation += (area - t1) + area1;
      area = t1;

      if (v->pos.x > maxX && v->IsReflex(epsilon_)) {
        maxX = v->pos.x;
        start = v;
      }
    };

    if (Loop(first, AddPoint) == polygon_.end()) {
      // No polygon left if all ears were degenerate and already clipped.
      return;
    }

    area += areaCompensation;
    const vec2 size = bBox.Size();
    const double minArea = epsilon_ * std::max(size.x, size.y);

    if (std::isfinite(maxX) && area < -minArea) {
      holes_.insert(start);
      hole2BBox_.insert({start, bBox});
    } else {
      simples_.push_back(start);
      if (area > minArea) {
        outers_.push_back(start);
      }
    }
  }

  // All holes must be key-holed (attached to an outer polygon) before ear
  // clipping can commence.
  void CutKeyhole(const VertItr start) {
    const Rect bBox = hole2BBox_[start];
    const int onTop = start->pos.y >= bBox.max.y - epsilon_   ? 1
                      : start->pos.y <= bBox.min.y + epsilon_ ? -1
                                                              : 0;
    VertItr connector = polygon_.end();
    double connectorX = 0;

    // Pad the band to allow for rounding.
    const double inf = std::numeric_limits<double>::infinity();
    Box band(vec3(start->pos - 2 * epsilon_, 0),
             {inf, start->pos.y + 2 * epsilon_, 0});
    auto CheckEdge = [&](VertItr edge) {
      const double x = edge->InterpY2X(start->pos, onTop, epsilon_);
      if (std::isfinite(x) && start->InsideEdge(edge, epsilon_, true) &&
          (connector == polygon_.end() ||
           // Use InsideEdge to break ties at the same x.
           (x != connectorX && CCW({x, start->pos.y}, connector->pos,
                                   connector->right->pos, epsilon_) == 1) ||
           (connector->pos.y < edge->pos.y
                ? edge->InsideEdge(connector, epsilon_, false)
                : !connector->InsideEdge(edge, epsilon_, false)))) {
        connector = edge;
        connectorX = x;
        // InterpY2X can return the x of a nearby endpoint, but CCW tests
        // against the line through edge, so include both.
        const vec2 dir = edge->right->pos - edge->pos;
        const double lineX =
            edge->pos.x + (start->pos.y - edge->pos.y) * dir.x / dir.y;
        band.max.x = std::max(x, lineX) + 2 * epsilon_;
      }
    };

    ForOuterEdgesNear(band, CheckEdge);

    if (connector == polygon_.end()) {
      PRINT("hole did not find an outer contour!");
      simples_.push_back(start);
      return;
    }

    connector = FindCloserBridge(start, connector);

    JoinPolygons(start, connector);

#ifdef MANIFOLD_DEBUG
    if (ManifoldParams().verbose >= TRIANGULATOR_VERBOSE_LEVEL) {
      std::cout << "connected " << start->mesh_idx << " to "
                << connector->mesh_idx << std::endl;
    }
#endif
  }

  // This converts the initial guess for the keyhole location into the final one
  // and returns it. It does so by finding any reflex verts inside the triangle
  // containing the best connection and the initial horizontal line.
  VertItr FindCloserBridge(VertItr start, VertItr edge) {
    VertItr connector =
        edge->pos.x < start->pos.x          ? edge->right
        : edge->right->pos.x < start->pos.x ? edge
        : edge->right->pos.y - start->pos.y > start->pos.y - edge->pos.y
            ? edge
            : edge->right;
    if (la::abs(connector->pos.y - start->pos.y) <= epsilon_) {
      return connector;
    }
    const double above = connector->pos.y > start->pos.y ? 1 : -1;

    auto CheckVert = [&](VertItr vert) {
      const double inside =
          above * CCW(start->pos, vert->pos, connector->pos, epsilon_);
      if (vert->pos.x > start->pos.x - epsilon_ &&
          vert->pos.y * above > start->pos.y * above - epsilon_ &&
          (inside > 0 || (inside == 0 && vert->pos.x < connector->pos.x &&
                          vert->pos.y * above < connector->pos.y * above)) &&
          vert->InsideEdge(edge, epsilon_, true) && vert->IsReflex(epsilon_)) {
        connector = vert;
      }
    };

    // Pad the box to allow for rounding.
    Box box = EdgeBox(edge);
    box.Union(vec3(start->pos, 0));
    box.min -= 2 * epsilon_;
    box.max += 2 * epsilon_;
    ForOuterEdgesNear(box, CheckVert);

    return connector;
  }

  // Calls f on at least every outer polygon vert whose edge overlaps box. f can
  // shrink box during the search.
  template <typename F>
  void ForOuterEdgesNear(const Box& box, F f) {
    if (!edgeCollider_) {
      for (const VertItr first : outers_) Loop(first, f);
      return;
    }
    auto visit = [&](int, int leaf) {
      const VertItr v = polygon_.begin() + leaf;
      // Like Loop, skip clipped verts and polygons of two verts.
      if (!Clipped(v) && v->right != v->left) f(v);
    };
    auto recorder = MakeSimpleRecorder(visit);
    edgeCollider_->Collisions(
        recorder, [&box](int) -> const Box& { return box; }, 1, false);
  }

  // Creates a keyhole between the start vert of a hole and the connector vert
  // of an outer polygon. To do this, both verts are duplicated and reattached.
  // This process may create degenerate ears, so these are clipped if necessary
  // to keep from confusing subsequent key-holing operations.
  void JoinPolygons(VertItr start, VertItr connector) {
    polygon_.push_back(*start);
    const VertItr newStart = std::prev(polygon_.end());
    polygon_.push_back(*connector);
    const VertItr newConnector = std::prev(polygon_.end());

    start->right->left = newStart;
    connector->left->right = newConnector;
    Link(start, connector);
    Link(newConnector, newStart);
    // The edge to newConnector needs no update, since newConnector has the same
    // position as connector.
    for (VertItr v = newConnector; v != connector; v = v->right) UpdateEdge(v);

    ClipIfDegenerate(start);
    ClipIfDegenerate(newStart);
    ClipIfDegenerate(connector);
    ClipIfDegenerate(newConnector);
  }

  // Recalculate the cost of the Vert v ear, updating it in the queue by
  // removing and reinserting it.
  void ProcessEar(VertItr v, const IdxCollider& collider) {
    if (v->ear != earsQueue_.end()) {
      earsQueue_.erase(v->ear);
      v->ear = earsQueue_.end();
    }
    if (v->IsShort(epsilon_)) {
      v->cost = kBest;
      v->ear = earsQueue_.insert(v);
    } else if (v->IsConvex(2 * epsilon_)) {
      v->cost = v->EarCost(epsilon_, la::length(bBox_.Size()), collider);
      v->ear = earsQueue_.insert(v);
    } else {
      v->cost = 1;  // not used, but marks reflex verts for debug
    }
  }

  void BuildVertCollider(VertItr start) {
    collider_.Build([&](auto visit) { Loop(start, visit); });
  }

  // The main ear-clipping loop. This is called once for each simple polygon -
  // all holes have already been key-holed and joined to an outer polygon.
  void TriangulatePoly(VertItr start) {
    ZoneScoped;

    BuildVertCollider(start);

    if (collider_.Empty()) {
      PRINT("Empty poly");
      return;
    }

    // A simple polygon always creates two fewer triangles than it has verts.
    int numTri = -2;
    earsQueue_.clear();

    auto QueueVert = [&](VertItr v) {
      ProcessEar(v, collider_);
      ++numTri;
      v->PrintVert();
    };

    VertItrC v = Loop(start, QueueVert);
    if (v == polygon_.end()) return;
    Dump(v);

    while (numTri > 0) {
      const qItr ear = earsQueue_.begin();
      if (ear != earsQueue_.end()) {
        v = *ear;
        // Cost should always be negative, generally < -epsilon.
        v->PrintVert();
        earsQueue_.erase(ear);
      } else {
        PRINT("No ear found!");
      }

      ClipEar(v);
      --numTri;

      ProcessEar(v->left, collider_);
      ProcessEar(v->right, collider_);
      // This is a backup vert that is used if the queue is empty (geometrically
      // invalid polygon), to ensure manifoldness.
      v = v->right;
    }

    DEBUG_ASSERT(v->right == v->left, logicErr, "Triangulator error!");
    PRINT("Finished poly");
  }

  void Dump(VertItrC start) const {
#ifdef MANIFOLD_DEBUG
    if (ManifoldParams().verbose < TRIANGULATOR_VERBOSE_LEVEL) return;
    VertItrC v = start;
    std::cout << "show(array([" << std::setprecision(15) << std::endl;
    do {
      std::cout << "  [" << v->pos.x << ", " << v->pos.y << "],# "
                << v->mesh_idx << ", cost: " << v->cost << std::endl;
      v = v->right;
    } while (v != start);
    std::cout << "  [" << v->pos.x << ", " << v->pos.y << "],# " << v->mesh_idx
              << std::endl;
    std::cout << "]))" << std::endl;

    v = start;
    std::cout << "polys.push_back({" << std::setprecision(15) << std::endl;
    do {
      std::cout << "    {" << v->pos.x << ", " << v->pos.y << "},  //"
                << std::endl;
      v = v->right;
    } while (v != start);
    std::cout << "});" << std::endl;
#endif
  }
};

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
    if (ManifoldParams().intermediateChecks) {
      CheckTopology(result);
      if (checkCCW && !ManifoldParams().processOverlaps) {
        CheckGeometry(result, polys, 2 * updatedEpsilon);
      }
    }
#endif
    result.Finalize();
#ifdef MANIFOLD_DEBUG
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
#ifdef MANIFOLD_POLYGON_HAS_PMR
  using PmrAllocator = std::pmr::polymorphic_allocator<std::byte>;

  // Retain freed nodes for reuse by subsequent triangulations on this worker.
  // The pool grows from its upstream resource when a larger input needs it and
  // is declared first so it outlives the containers that use it.
  std::pmr::unsynchronized_pool_resource nodeMemoryResource_;
  EarClip<PmrAllocator> earClip_{PmrAllocator(&nodeMemoryResource_)};
#else
  EarClip<> earClip_;
#endif
};

PolygonTriangulator::PolygonTriangulator() = default;

PolygonTriangulator::~PolygonTriangulator() = default;

HalfedgeTriangulation PolygonTriangulator::Triangulate(const PolygonsIdx& polys,
                                                       double epsilon) {
  if (!impl_) impl_ = std::make_unique<Impl>();
  return impl_->earClip_.Triangulate(polys, epsilon);
}

double PolygonTriangulator::GetPrecision() const {
  return impl_->earClip_.GetPrecision();
}

/**
 * @brief Triangulates epsilon-valid polygons. Invalid input can produce
 * overlapping output that remains manifold and follows input edge directions.
 *
 * @param polys The set of polygons, wound CCW and representing multiple
 * polygons and/or holes. These have 2D-projected positions as well as
 * references back to the original vertices.
 * @param epsilon The value of &epsilon;, bounding the uncertainty of the
 * input.
 * @param allowConvex If true (default), the triangulator will use a fast
 * triangulation if the input is convex, falling back to ear-clipping if not.
 * The triangle quality may be lower, so set to false to disable this
 * optimization.
 * @return HalfedgeTriangulation The contour and triangle halfedges,
 * referencing the original vertex indices.
 */
HalfedgeTriangulation TriangulateIdxHalfedges(const PolygonsIdx& polys,
                                              double epsilon,
                                              bool allowConvex) {
  std::optional<EarClip<>> triangulator;
  return TriangulateIdxHalfedgesImpl(
      polys, epsilon, allowConvex,
      [&]() -> EarClip<>& { return triangulator.emplace(); },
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
 * input.
 * @param allowConvex If true (default), the triangulator will use a fast
 * triangulation if the input is convex, falling back to ear-clipping if not.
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
