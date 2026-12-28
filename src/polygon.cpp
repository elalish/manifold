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

#include "collider.h"
#include "manifold/manifold.h"
#include "manifold/optional_assert.h"
#include "parallel.h"
#include "polygon_internal.h"
#include "tree2d.h"
#include "utils.h"

#ifdef MANIFOLD_DEBUG
#include <iomanip>
#endif

namespace {
using namespace manifold;

constexpr int TRIANGULATOR_VERBOSE_LEVEL = 3;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kBest = -kInf;

// it seems that MSVC cannot optimize la::determinant(mat2(a, b))
constexpr double determinant2x2(vec2 a, vec2 b) {
  return a.x * b.y - a.y * b.x;
}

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

class EarClip {
 public:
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

    std::stable_sort(holes_.begin(), holes_.end(), MaxX());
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

  double GetPrecision() const { return epsilon_ / 2; }

 private:
  struct Vert;
  using VertItr = std::vector<Vert>::iterator;
  using VertItrC = std::vector<Vert>::const_iterator;
  struct MaxX {
    bool operator()(const VertItr& a, const VertItr& b) const {
      // Of holes that start in the same place, one can be between the sides of
      // another one, which has to go first.
      return a->pos.x > b->pos.x || (a->pos.x == b->pos.x && a->cost < b->cost);
    }
  };
  // An entry of the queue, which is out of date if its vert has another id.
  struct Ear {
    double cost;
    int id;
    // False if this ear was not checked yet for verts that are inside of it.
    bool isChecked;
    VertItr vert;
    // The queue has the smallest cost on top, and of equal ones the oldest.
    bool operator<(const Ear& other) const {
      return cost > other.cost || (cost == other.cost && id > other.id);
    }
  };

  struct IdxCollider {
    Vec<PolyVert> points;
    std::vector<VertItr> itr;
    size_t clipsUntilRebuild = 0;
  };

  // The flat list where all the Verts are stored. Not used much for traversal.
  std::vector<Vert> polygon_;
  // Initial contour starts, kept as scratch storage between calls.
  std::vector<VertItr> starts_;
  // The set of right-most starting points, one for each negative-area contour.
  std::vector<VertItr> holes_;
  // The set of starting points, one for each positive-area contour.
  std::vector<VertItr> outers_;
  // The set of starting points, one for each simple polygon.
  std::vector<VertItr> simples_;
  // A heap of valid ears. An updated ear is added again with a new id.
  std::vector<Ear> earsQueue_;
  int numEars_;
  // Per-polygon collision data, kept as scratch storage between calls.
  IdxCollider collider_;
  // The output triangulation, represented directly as halfedges.
  HalfedgeTriangulation result_;
  // Bounding box of the entire set of polygons
  Rect bBox_;
  // Working epsilon: twice the input value (or float error, if that is
  // negative), since two verts that belong together can both be off by it.
  double epsilon_;
  // The outer polygons' edges, for CutKeyhole to search. Leaf i bounds the edge
  // from polygon_[i] to its next vert. Leaves of unjoined holes are empty. A
  // leaf's box can include earlier positions of its edge.
  std::optional<Collider> edgeCollider_;
  // With fewer holes, building edgeCollider_ costs more than it saves.
  static constexpr size_t kMinColliderHoles = 16;

  // The two sides of a contour at pos, as vectors away from it. The filled side
  // is counterclockwise from out to in.
  struct Corner {
    vec2 pos, out, in;

    // The angle of the filled side, as measured by Turn.
    double Angle() const { return Turn(out, in); }
  };

  // Increases with the counterclockwise angle from a to b, from 0 up to 4 for a
  // full turn.
  static double Turn(vec2 a, vec2 b) {
    const double x = la::dot(a, b);
    const double y = determinant2x2(a, b);
    const double turn = 1 - x / (std::abs(x) + std::abs(y));
    return y < 0 ? 4 - turn : turn;
  }

  // A circularly-linked list representing the polygon(s) that still need to be
  // triangulated. This gets smaller as ears are clipped until it degenerates to
  // two points and terminates.
  struct Vert {
    int mesh_idx;
    // Assigned after key-holing; degenerate clipping happens before the tree.
    int collider_idx;
    double cost;
    // The id of this ear in the queue, or -1.
    int ear;
    // What is on the other side of the edge to the right: a halfedge, or, if
    // this is one side of a keyhole, ~i for the edge of polygon_[i].
    int across;
    vec2 pos, rightDir;
    VertItr left, right;

    // Shorter than half of epsilon, to be conservative so that it doesn't
    // cause CW triangles that exceed epsilon due to rounding error.
    bool IsShort(double epsilon) const {
      const vec2 edge = right->pos - pos;
      return la::dot(edge, edge) * 4 < epsilon * epsilon;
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
      return !IsTurned(left->pos, pos, right->pos, epsilon);
    }

    // Subtly different from !IsConvex because IsConvex will return true for
    // colinear non-folded verts, while IsReflex will always check until actual
    // certainty is determined.
    bool IsReflex(double epsilon) const {
      return !left->InsideEdge(left->right, epsilon, true);
    }

    // Returns the corner at this vert. Its sides go to the closest verts along
    // the contour that are more than epsilon away.
    Corner GetCorner(double epsilon) const {
      const auto IsNear = [&](VertItr v) {
        return la::length2(v->pos - pos) <= epsilon * epsilon;
      };
      VertItr next = right;
      while (next != left && IsNear(next)) next = next->right;
      VertItr prev = left;
      while (prev != right && IsNear(prev)) prev = prev->left;
      return {pos, next->pos - pos, prev->pos - pos};
    }

    // Returns the x-value of the line through this edge at the given y-value.
    double XAt(double y) const {
      const vec2 dir = right->pos - pos;
      return pos.x + (y - pos.y) * dir.x / dir.y;
    }

    // This finds the cost of this vert relative to one of the two closed sides
    // of the ear. Points are valid even when they touch, so long as their edge
    // goes to the outside. No need to check the other side, since all verts are
    // processed in the EarCost loop.
    double SignedDist(VertItr v, vec2 unit, double epsilon) const {
      const double d = determinant2x2(unit, v->pos - pos);
      if (std::abs(d) >= epsilon) return d;
      // Use the neighbor that turns away more from this side. The other one can
      // be along the side, and off only because it is far away.
      const double dR = determinant2x2(unit, v->right->pos - pos);
      const double dL = determinant2x2(unit, v->left->pos - pos);
      const bool useLeft = std::abs(dL) * la::length(v->right->pos - v->pos) >
                           std::abs(dR) * la::length(v->left->pos - v->pos);
      const double dN = useLeft ? dL : dR;
      return std::abs(dN) > epsilon ? dN : d;
    }

    // Find the cost of Vert v within this ear, where openSide is the unit
    // vector from Verts right to left - passed in for reuse.
    double Cost(VertItr v, vec2 openSide, double epsilon) const {
      const double cost = std::min(SignedDist(v, rightDir, epsilon),
                                   SignedDist(v, left->rightDir, epsilon));

      if (cost > epsilon && la::length2(v->pos - pos) < 2 * epsilon * epsilon) {
        // The contour touches the tip of this ear, where it can also go around
        // the outside. Then its two edges are more outside than inside.
        double inside = 0;
        for (const VertItr next : {v->left, v->right}) {
          const vec2 dir = next->pos - v->pos;
          inside += (std::min(determinant2x2(rightDir, dir),
                              determinant2x2(left->rightDir, dir)) +
                     epsilon) /
                    la::length(dir);
        }
        if (inside < 0) return kBest;
      }

      const double openCost = determinant2x2(openSide, v->pos - right->pos);
      return std::min(cost, openCost);
    }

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
    double PriorityCost(double epsilon, double scale, bool isFlat) const {
      if (isFlat) return la::dot(left->rightDir, rightDir) - 1 - epsilon;
      // Clip ears that are turned around a bit after all others. Several of
      // them in a row can add up to more than epsilon.
      if (determinant2x2(left->rightDir, rightDir) < 0) return -epsilon;
      return -1 - epsilon -
             scale / (scale + la::length(left->pos - right->pos));
    }

    // This is the expensive part of the algorithm, checking this ear against
    // every Vert to ensure none are inside. The Collider brings the total
    // triangulator cost down from O(n^2) to O(nlogn) for most large polygons.
    // Returns the highest cost of the ones that are, or kBest.
    double InsideCost(double epsilon, IdxCollider& collider) const {
      double maxCost = kBest;
      const vec2 openSide = la::normalize(left->pos - right->pos);
      Rect earBox(left->pos, right->pos);
      earBox.Union(pos);
      earBox.min -= epsilon;
      earBox.max += epsilon;

      const int lid = left->mesh_idx;
      const int rid = right->mesh_idx;
      QueryTwoDTree(collider.points, earBox, [&](PolyVert point) {
        const VertItr test = collider.itr[point.idx];
        if (test->mesh_idx != mesh_idx && test->mesh_idx != lid &&
            test->mesh_idx != rid) {  // Skip duplicated verts
          const double cost = Cost(test, openSide, epsilon);
          if (cost >= -epsilon && cost > maxCost) maxCost = cost;
        }
      });
      return maxCost;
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
    starts_.clear();
    outers_.clear();
    simples_.clear();
    collider_.itr.clear();
    collider_.points.clear(false);
    polygon_.clear();

    result_ = {};
    bBox_ = {};
    epsilon_ = epsilon;
    edgeCollider_.reset();
  }

  int Index(VertItrC v) const {
    return static_cast<int>(v - polygon_.cbegin());
  }

  static Box EdgeBox(VertItrC v) {
    return Box(vec3(v->pos, 0), vec3(v->right->pos, 0));
  }

  void UpdateEdge(VertItrC v) {
    if (!edgeCollider_) return;
    edgeCollider_->ExpandLeaf(Index(v), EdgeBox(v));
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

  // Joins what is across from two edges, so that they become a pair.
  void JoinAcross(int a, int b) {
    if (a >= 0 && b >= 0) {
      result_.Pair(a, b);
      return;
    }
    if (a < 0) polygon_[~a].across = b;
    if (b < 0) polygon_[~b].across = a;
  }

  // Remove this vert from the circular list and output a corresponding
  // triangle.
  void ClipEar(VertItrC ear) {
    const VertItr left = ear->left;
    const VertItr right = ear->right;
    Link(left, right);
    UpdateEdge(left);
    if (ear->collider_idx >= 0) {
      collider_.points[ear->collider_idx].idx = -1;
      // Disabled points still occupy tree nodes and leaves. Rebuild large
      // colliders after half have been clipped, so later ears search the
      // remaining polygon. Small colliders have no rebuild scheduled.
      if (collider_.clipsUntilRebuild > 0 &&
          --collider_.clipsUntilRebuild == 0) {
        BuildVertCollider(right);
      }
    }
    if (ear->mesh_idx == right->mesh_idx) {
      // Topological degenerates can form due to vert duplication. An edge from
      // a vert to itself has no pair, and nothing uses its across value.
      PRINT("Topological degenerate!");
    } else if (left->mesh_idx == ear->mesh_idx) {
      PRINT("Topological degenerate!");
      left->across = ear->across;
      if (left->across < 0) polygon_[~left->across].across = ~Index(left);
    } else if (left->mesh_idx == right->mesh_idx) {
      PRINT("Topological degenerate!");
      JoinAcross(left->across, ear->across);
    } else {
      const int edge =
          result_.AddTriangle(left->mesh_idx, ear->mesh_idx, right->mesh_idx);
      JoinAcross(left->across, edge);
      JoinAcross(ear->across, edge + 1);
      left->across = edge + 2;
    }
    // Two verts are left, so their two edges are a pair.
    if (right->right == left && left->mesh_idx != right->mesh_idx)
      JoinAcross(left->across, right->across);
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
    // Half, to not remove more here than the input value allows.
    const double epsilon = epsilon_ / 2;
    if (ear->IsShort(epsilon) ||
        (CCW(ear->left->pos, ear->pos, ear->right->pos, epsilon) == 0 &&
         la::dot(ear->left->pos - ear->pos, ear->right->pos - ear->pos) > 0)) {
      ClipEar(ear);
      ClipIfDegenerate(ear->left);
      ClipIfDegenerate(ear->right);
    }
  }

  bool IsNear(vec2 a, vec2 b) const {
    return la::length2(a - b) <= epsilon_ * epsilon_;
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
                          -1,
                          static_cast<int>(polygon_.size()),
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
                            -1,
                            static_cast<int>(polygon_.size()),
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
    epsilon_ *= 2;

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
    double maxX = -kInf;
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

      // A contour can pass its start more than once. Then only the narrowest
      // corner there is open to the outside of the hole.
      const bool isSame = maxX > -kInf && IsNear(v->pos, start->pos);
      if ((v->pos.x > maxX || isSame) && v->IsReflex(epsilon_)) {
        v->cost = v->GetCorner(epsilon_).Angle();
        if (isSame && v->cost >= start->cost) return;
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
      holes_.push_back(start);
    } else {
      simples_.push_back(start);
      if (area > minArea) {
        outers_.push_back(start);
      }
    }
  }

  // Returns true if the hole, which touches the corner, is on its filled side.
  // The hole itself is counterclockwise from hole.in to hole.out, so these have
  // to come in between out and in, except for rounding.
  bool IsBetween(vec2 out, const Corner& hole, vec2 in) const {
    double first = Turn(out, hole.in);
    const double last = Turn(out, hole.out);
    if (first > last) first -= 4;
    const auto Slack = [this](vec2 a, vec2 b) {
      return epsilon_ / la::length(a) + epsilon_ / la::length(b);
    };
    return first >= -Slack(out, hole.in) &&
           last <= Turn(out, in) + Slack(in, hole.out);
  }

  // Returns true if the corner is open to the hole, which means that a straight
  // line to it starts on the filled side.
  bool IsOpenTo(const Corner& corner, const Corner& hole) const {
    if (IsNear(corner.pos, hole.pos))
      return IsBetween(corner.out, hole, corner.in);
    const vec2 diff = hole.pos - corner.pos;
    // The distance to the left of the line along dir.
    const auto Dist = [&](vec2 dir) {
      return determinant2x2(SafeNormalize(dir), diff);
    };
    const auto Touches = [&](vec2 side) {
      return std::abs(Dist(side)) <= epsilon_ && la::dot(side, diff) > 0 &&
             la::dot(side, diff) < la::length2(side);
    };
    // If the hole touches a side, then what counts is where it goes from there.
    const bool touchesOut = Touches(corner.out);
    const bool touchesIn = Touches(corner.in);
    const bool leftOfOut = touchesOut ? IsBetween(corner.out, hole, -corner.out)
                                      : Dist(corner.out) > 0;
    const bool leftOfIn = touchesIn ? IsBetween(-corner.in, hole, corner.in)
                                    : Dist(-corner.in) > 0;
    if (touchesOut != touchesIn) return touchesOut ? leftOfOut : leftOfIn;
    return corner.Angle() < 2 ? leftOfOut && leftOfIn : leftOfOut || leftOfIn;
  }

  // All holes must be key-holed (attached to an outer polygon) before ear
  // clipping can commence. This finds the closest vert or edge to the right of
  // start, within epsilon of its height.
  //
  // Contours can touch, so several corners can be in the same place, of which
  // only some are open to the hole. If the keyhole went to one of the others,
  // then the contour would cross itself there. Of several open corners, the
  // narrowest one is the right one, since it is inside of the others.
  void CutKeyhole(const VertItr start) {
    const Corner hole = start->GetCorner(epsilon_);
    const double y = start->pos.y;
    VertItr connector = polygon_.end();
    double connectorX = kInf;
    // Infinite if the connector is an edge.
    double connectorAngle = kInf;

    // Pad the band to allow for rounding.
    Box band(vec3(start->pos - 2 * epsilon_, 0), {kInf, y + 2 * epsilon_, 0});
    const auto IsLevel = [&](VertItr v) {
      return std::abs(v->pos.y - y) <= epsilon_;
    };
    auto CheckEdge = [&](VertItr v) {
      const bool isVert = IsLevel(v);
      if (isVert ? v->pos.x < start->pos.x - epsilon_
                 : !(v->pos.y < y && v->right->pos.y > y && !IsLevel(v->right)))
        return;
      const vec2 edge = v->right->pos - v->pos;
      const Corner corner =
          isVert ? v->GetCorner(epsilon_) : Corner{v->pos, edge, -edge};
      if (!IsOpenTo(corner, hole)) return;

      const double x = isVert ? v->pos.x : v->XAt(y);
      const double angle = isVert ? corner.Angle() : kInf;
      bool isCloser = x < connectorX;
      if (isVert && connectorAngle < kInf) {
        if (IsNear(v->pos, connector->pos)) isCloser = angle < connectorAngle;
      } else if (!isVert && connectorAngle == kInf &&
                 connector != polygon_.end()) {
        // Two edges can meet close to the hole's height, so compare them in the
        // middle of the height they have in common.
        const double midY =
            (std::max(v->pos.y, connector->pos.y) +
             std::min(v->right->pos.y, connector->right->pos.y)) /
            2;
        isCloser = v->XAt(midY) < connector->XAt(midY);
      }
      if (!isCloser) return;
      connector = v;
      connectorX = x;
      connectorAngle = angle;
      band.max.x = x + 2 * epsilon_;
    };

    ForOuterEdgesNear(band, CheckEdge);

    if (connector == polygon_.end()) {
      PRINT("hole did not find an outer contour!");
      simples_.push_back(start);
      return;
    }

    if (connectorAngle == kInf)
      connector = FindCloserBridge(start, connector, hole);

    JoinPolygons(start, connector);

#ifdef MANIFOLD_DEBUG
    if (ManifoldParams().verbose >= TRIANGULATOR_VERBOSE_LEVEL) {
      std::cout << "connected " << start->mesh_idx << " to "
                << connector->mesh_idx << std::endl;
    }
#endif
  }

  // This converts the initial guess for the keyhole location into the final one
  // and returns it. It does so by finding any open corners inside the triangle
  // containing the best connection and the initial horizontal line.
  VertItr FindCloserBridge(VertItr start, VertItr edge, const Corner& hole) {
    VertItr connector =
        edge->pos.x < start->pos.x          ? edge->right
        : edge->right->pos.x < start->pos.x ? edge
        : edge->right->pos.y - start->pos.y > start->pos.y - edge->pos.y
            ? edge
            : edge->right;
    Corner best = connector->GetCorner(epsilon_);
    double bestAngle = IsOpenTo(best, hole) ? best.Angle() : kInf;
    const double above = connector->pos.y > start->pos.y ? 1 : -1;
    const double end = connector->pos.y * above + epsilon_;

    auto CheckVert = [&](VertItr vert) {
      if (vert->pos.x < start->pos.x - epsilon_ ||
          vert->pos.y * above < start->pos.y * above - epsilon_ ||
          vert->pos.y * above > end ||
          CCW(edge->pos, edge->right->pos, vert->pos, 2 * epsilon_) < 0)
        return;
      const bool isSame = IsNear(vert->pos, connector->pos);
      const double inside =
          above * CCW(start->pos, vert->pos, connector->pos, epsilon_);
      if (!isSame &&
          (inside < 0 ||
           (inside == 0 && la::length2(vert->pos - start->pos) >
                               la::length2(connector->pos - start->pos))))
        return;
      const Corner corner = vert->GetCorner(epsilon_);
      if (!IsOpenTo(corner, hole)) return;
      const double angle = corner.Angle();
      if (isSame && angle >= bestAngle) return;
      connector = vert;
      bestAngle = angle;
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

    start->across = ~Index(newConnector);
    newConnector->across = ~Index(start);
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

  // Update the Vert v ear in the queue, if it is one.
  void ProcessEar(VertItr v) {
    v->ear = -1;
    if (v->IsShort(epsilon_)) {
      AddEar(v, kBest, true);
    } else if (v->IsConvex(epsilon_)) {
      const bool isFlat =
          CCW(v->pos, v->left->pos, v->right->pos, epsilon_) == 0;
      const double scale = la::length(bBox_.Size());
      AddEar(v, v->PriorityCost(epsilon_, scale, isFlat), isFlat);
    } else {
      v->cost = 1;  // not used, but marks reflex verts for debug
    }
  }

  void AddEar(VertItr v, double cost, bool isChecked) {
    v->cost = cost;
    v->ear = numEars_++;
    earsQueue_.push_back({cost, v->ear, isChecked, v});
    std::push_heap(earsQueue_.begin(), earsQueue_.end());
  }

  // Returns the best ear and removes it from the queue, or returns end(). Ears
  // are checked only when they come up, since most of them change before that.
  VertItr PopEar() {
    while (!earsQueue_.empty()) {
      std::pop_heap(earsQueue_.begin(), earsQueue_.end());
      const Ear ear = earsQueue_.back();
      earsQueue_.pop_back();
      if (ear.vert->ear != ear.id) continue;
      if (ear.isChecked) return ear.vert;
      const double cost = ear.vert->InsideCost(epsilon_, collider_);
      if (cost <= ear.cost) return ear.vert;
      AddEar(ear.vert, cost, true);
    }
    return polygon_.end();
  }

  // Create a collider of all vertices in this polygon, each expanded by
  // epsilon_. Each ear uses this BVH to quickly find a subset of vertices to
  // check for cost.
  void BuildVertCollider(VertItr start) {
    ZoneScoped;
    collider_.points.clear(false);
    collider_.itr.clear();
    Loop(start, [this](VertItr v) {
      // NaN is never inside of anything, but would confuse the sorting.
      if (!std::isfinite(v->pos.x + v->pos.y)) return;
      collider_.points.push_back(
          {v->pos, static_cast<int>(collider_.itr.size())});
      collider_.itr.push_back(v);
    });

    BuildTwoDTree(collider_.points);
    // Rebuilding small trees costs more than retaining their disabled points.
    collider_.clipsUntilRebuild =
        collider_.points.size() > 1024 ? (collider_.points.size() + 1) / 2 : 0;
    for (size_t i = 0; i < collider_.points.size(); ++i)
      collider_.itr[collider_.points[i].idx]->collider_idx =
          static_cast<int>(i);
  }

  // The main ear-clipping loop. This is called once for each simple polygon -
  // all holes have already been key-holed and joined to an outer polygon.
  void TriangulatePoly(VertItr start) {
    ZoneScoped;

    BuildVertCollider(start);

    // A simple polygon always creates two fewer triangles than it has verts.
    int numTri = -2;
    earsQueue_.clear();
    numEars_ = 0;

    auto QueueVert = [&](VertItr v) {
      ProcessEar(v);
      ++numTri;
      v->PrintVert();
    };

    VertItrC v = Loop(start, QueueVert);
    if (v == polygon_.end()) return;
    Dump(v);

    while (numTri > 0) {
      const VertItr ear = PopEar();
      if (ear != polygon_.end()) {
        v = ear;
        // Cost should always be negative, generally < -epsilon.
        v->PrintVert();
      } else {
        PRINT("No ear found!");
      }

      ClipEar(v);
      --numTri;

      ProcessEar(v->left);
      ProcessEar(v->right);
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
  EarClip earClip_;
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
 * input. Triangles can be clockwise by up to twice this value, measured as the
 * height from their longest side, since two verts that touch can both be off.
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
  std::optional<EarClip> triangulator;
  return TriangulateIdxHalfedgesImpl(
      polys, epsilon, allowConvex,
      [&]() -> EarClip& { return triangulator.emplace(); },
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
