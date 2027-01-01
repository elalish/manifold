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

#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include "impl.h"
#include "parallel.h"
#include "shared.h"

namespace {
using namespace manifold;

ivec3 TriOf(int edge) {
  ivec3 triEdge;
  triEdge[0] = edge;
  triEdge[1] = NextHalfedge(triEdge[0]);
  triEdge[2] = NextHalfedge(triEdge[1]);
  return triEdge;
}

bool Is01Longest(vec3 v0, vec3 v1, vec3 v2) {
  const vec3 e[3] = {v1 - v0, v2 - v1, v0 - v2};
  double l[3];
  for (int i : {0, 1, 2}) l[i] = la::dot(e[i], e[i]);
  return l[0] > l[1] && l[0] > l[2];
}
}  // namespace

namespace manifold {

/**
 * Duplicates just enough verts to covert an even-manifold to a proper
 * 2-manifold, splitting non-manifold verts and edges with too many triangles.
 */
void Manifold::Impl::CleanupTopology() {
  if (!halfedge_.size()) return;
  DEBUG_ASSERT(IsManifold(), logicErr, "polygon mesh is not manifold!");
  halfedge_.MakeUnique();

  // In the case of a very bad triangulation, it is possible to create pinched
  // verts. They must be removed before edge collapse.
  SplitPinchedVerts();
  DedupeEdges();
}

/**
 * Removes all degenerate triangles, as well as collapsing coplanar edges that
 * are not important boundaries.
 *
 * Before collapsing edges, the mesh is checked for duplicate edges (more than
 * one pair of triangles sharing the same edge), which are removed by
 * duplicating one vert and adding two triangles. These degenerate triangles are
 * likely to be collapsed again in the subsequent simplification.
 *
 * Note when an edge collapse would result in something non-manifold, the
 * vertices are duplicated in such a way as to remove handles or separate
 * meshes, thus decreasing the Genus(). It only increases when meshes that have
 * collapsed to just a pair of triangles are removed entirely.
 *
 * Verts with index less than firstNewVert will be skipped for expensive checks,
 * but short edges will still be collapsed. This is used to avoid re-checking
 * verts that have already been processed in a previous boolean operation.
 *
 * Rather than actually removing the edges, this step merely marks them for
 * removal, by setting vertPos to NaN and halfedge to {-1, -1, -1, -1}.
 */
void Manifold::Impl::RemoveDegenerates(int firstNewVert) {
  if (halfedge_.empty()) return;
  halfedge_.MakeUnique();

  CleanupTopology();

  Vec<int> scratch;
  auto collapseShortEdges = [&](bool keepNewVerts) {
    int shortCollapsed = 0;
    const int numHalfedge = halfedge_.size();
    for (int edge = 0; edge < numHalfedge; ++edge) {
      if (!halfedge_.Valid(edge) ||
          length2(vertPos_[halfedge_.End(edge)] -
                  vertPos_[halfedge_.Start(edge)]) > epsilon_ * epsilon_)
        continue;

      // Before the colinear pass, always collapse forward halfedges so that
      // new verts are retained, which in turn allow more colinear edges to be
      // collapsed below. After it, keep the older vert instead, which is an
      // input vert whenever either one is. We can't skip the other halfedges
      // because as other edges collapse and swap verts, their direction may
      // change.
      CollapseDegenerate(halfedge_.IsForward(edge) == keepNewVerts
                             ? edge
                             : halfedge_.Pair(edge),
                         scratch);
      ++shortCollapsed;
    }
    return shortCollapsed;
  };
  // A triangle flat along its face normal, but not along its own normal, only
  // needs its normal replaced. This moves no geometry.
  auto replaceFlatNormals = [&]() {
    for (int tri = 0; tri < NumTri(); ++tri) {
      if (!halfedge_.Valid(3 * tri) || !IsFlat(tri, faceNormal_[tri])) continue;
      const vec3 v0 = vertPos_[halfedge_.Start(3 * tri)];
      const vec3 normal =
          SafeNormalize(la::cross(vertPos_[halfedge_.Start(3 * tri + 1)] - v0,
                                  vertPos_[halfedge_.Start(3 * tri + 2)] - v0));
      if (normal != vec3(0.0) && !IsFlat(tri, normal))
        faceNormal_[tri] = normal;
    }
  };

  const int shortCollapsed = collapseShortEdges(true);
#ifdef MANIFOLD_DEBUG
  if (ManifoldParams().verbose >= 2) {
    std::cout << "collapsed " << shortCollapsed << " short edges" << std::endl;
  }
#endif

  int swapped = SwapDegenerateEdges(scratch, false);
#ifdef MANIFOLD_DEBUG
  if (ManifoldParams().verbose >= 2) {
    std::cout << "swapped " << swapped << " edges" << std::endl;
  }
#endif

  int colinear = 0;
  for (int edge = 0; edge < static_cast<int>(halfedge_.size()); ++edge) {
    if (!halfedge_.Valid(edge)) continue;

    if (Colinear(edge)) {
      CollapseDegenerate(edge, scratch);
      ++colinear;
    }
  }
#ifdef MANIFOLD_DEBUG
  if (ManifoldParams().verbose >= 2) {
    std::cout << "collapsed " << colinear << " long edges" << std::endl;
  }
#endif

  // The passes above can leave short edges and stale normals, which may be
  // what kept the first swap pass from removing a flat triangle. Swapping again
  // starts only near the triangles still flat, so that it changes nothing the
  // first pass already cleaned.
  const int secondShortCollapsed = collapseShortEdges(false);
  replaceFlatNormals();
  swapped += SwapDegenerateEdges(scratch, true);
  replaceFlatNormals();
#ifdef MANIFOLD_DEBUG
  if (ManifoldParams().verbose >= 2) {
    std::cout << "swapped " << swapped << " edges in total" << std::endl;
  }
#endif

  if (shortCollapsed > 0 || secondShortCollapsed > 0 || colinear > 0 ||
      swapped > 0 ||
      (!halfedgeTangent_.empty() &&
       halfedgeTangent_.size() != halfedge_.size())) {
    halfedgeTangent_.clear();
  }

  // Merging verts causes their normals to change
  CalculateVertNormals();
}

bool Manifold::Impl::Colinear(int edge) const {
  const int pair = halfedge_.Pair(edge);
  const ivec3 tri0edge = TriOf(edge);
  const ivec3 tri1edge = TriOf(pair);
  const int startVert = halfedge_.Start(tri0edge[0]);
  const int endVert = halfedge_.Start(tri0edge[1]);
  const vec3 pNew = vertPos_[endVert];
  const vec3 pOld = vertPos_[startVert];

  auto alignedProps = [&](int current, const vec3& pNext) {
    if (Continuous(current)) return true;
    const vec3 across = pNext - pNew;
    return length2(cross(across, pOld - pNew)) <=
           epsilon_ * epsilon_ * length2(across);
  };

  // Where the surface folds back onto itself, the part that lies on itself must
  // not grow, or it could go through other faces.
  auto growsFold = [&](int current) {
    const vec3 normal = faceNormal_[current / 3];
    if (la::dot(normal, faceNormal_[halfedge_.Pair(current) / 3]) > -0.5)
      return false;
    const vec3 begin = vertPos_[halfedge_.Start(current)];
    const vec3 along = vertPos_[halfedge_.End(current)] - begin;
    return la::dot(cross(along, pNew - begin), normal) <
           -epsilon_ * la::length(along);
  };

  // Orbit startVert
  int start = halfedge_.Pair(tri1edge[1]);
  vec3 pLast = vertPos_[halfedge_.Start(tri1edge[2])];
  if (!alignedProps(start, pLast) || growsFold(start)) return false;

  int current = start;
  while (current != tri0edge[2]) {
    current = NextHalfedge(current);
    vec3 pNext = vertPos_[halfedge_.End(current)];
    const int tri = current / 3;

    // TODO: use faceNormal offsets instead to avoid error stacking.
    if (la::abs(la::dot(pNew - pOld, faceNormal_[tri])) > epsilon_)
      return false;

    // Don't collapse edge if it would cause a triangle to invert.
    const mat2x3 projection = GetAxisAlignedProjection(faceNormal_[tri]);
    const int ccw = CCW(projection * pNext, projection * pLast,
                        projection * pNew, epsilon_);
    if (ccw <= 0 || !alignedProps(current, pNext) || growsFold(current))
      return false;
    // A third set of properties belongs to a triangle without an area, between
    // two seams along the edge. It has no value for the new place.
    const int prop = halfedge_.Prop(current);
    if (NumProp() > 0 && prop != halfedge_.Prop(tri0edge[0]) &&
        prop != halfedge_.Prop(tri1edge[1]))
      return false;

    pLast = pNext;
    current = halfedge_.Pair(current);
  }

  return true;
}

Manifold::Impl::Merger Manifold::Impl::CheckEdge(int edge) const {
  const int pair = halfedge_.Pair(edge);
  const int start = halfedge_.Start(edge);
  const int end = halfedge_.End(edge);
  const vec3 delta = vertPos_[end] - vertPos_[start];
  const double lenSq = la::dot(delta, delta);
  const vec3 mid = vertPos_[start] + delta / 2;
  if (lenSq < epsilon_ * epsilon_) {
    return {0, Merger::kShort, 0.5, mid};
  }
  mat3 A(0.);
  vec3 b(0.);
  double c = 0;
  // Cost of the midpoint from the face planes alone, without property bounds.
  double cFaces = 0;

  auto addCost = [&](vec3 normal, vec3 pos) {
    A += la::outerprod(normal, normal);
    double d = la::dot(normal, pos - mid);
    b += normal * d;
    c += d * d;
    return d * d;
  };

  int firstEdge = edge;

  auto addTri = [&](int current) {
    if (current == firstEdge) {
      return;  // don't double-count the collapsing triangles.
    }
    const vec3 normal = faceNormal_[halfedge_.Tri(current)];
    const vec3 pos = vertPos_[halfedge_.Start(current)];

    // Equal-weighted per triangle, keeps the cost in terms of distance.
    // Angle-weighting like pseudo-normals may be better, but it is more
    // expensive to compute and may be less stable on degenerates.
    cFaces += addCost(normal, pos);

    if (!Continuous(current)) {
      // Penalize motion across an edge that contains a property boundary.
      addCost(SafeNormalize(
                  la::cross(normal, vertPos_[halfedge_.End(current)] - pos)),
              pos);
    }
  };
  ForVert(firstEdge, addTri);
  firstEdge = halfedge_.Pair(edge);
  ForVert(firstEdge, addTri);

  // Constrain the solution to the plane containing the edge and its normal.
  const mat3x2 P = {delta, (faceNormal_[edge / 3] + faceNormal_[pair / 3]) / 2};
  // Epsilon stabilizes the inverse, driving the solution toward the midpoint.
  const mat2 A2 = transpose(P) * A * P;
  const vec2 b2 = transpose(P) * b;
  vec2 u = inverse(A2) * b2;
  // A2 is singular, for example, when the faces on either side of the edge
  // point in opposite directions, as on a zero-volume fold. Collapsing it to
  // the midpoint costs nothing only if the midpoint lies on the planes of the
  // faces around it.
  if (!std::isfinite(u[0])) return {cFaces, cFaces, 0.5, mid};
  // u[0] is the interpolation along the collapsed edge, which is used to
  // interpolate the properties. It is clamped to avoid extrapolation.
  u[0] = la::clamp(u[0], -0.5, 0.5);
  // Cost has units of length^2.
  const double cost =
      std::max(0.0, la::dot(u, A2 * u) - 2 * la::dot(b2, u) + c);
  return {cost, cost, u[0] + 0.5, mid + P * u};
}

bool Manifold::Impl::Continuous(int edge) const {
  const int pair = halfedge_.Pair(edge);
  const TriRef ref0 = meshRelation_.triRef[halfedge_.Tri(edge)];
  const TriRef ref1 = meshRelation_.triRef[halfedge_.Tri(pair)];
  return ref0.meshID == ref1.meshID && ref0.faceID == ref1.faceID &&
         (NumProp() == 0 || (halfedge_.Prop(edge) == halfedge_.PropEnd(pair) &&
                             halfedge_.Prop(pair) == halfedge_.PropEnd(edge)));
}

Manifold::Impl::TriResult Manifold::Impl::IsDegenerate(int tri) const {
  if (!halfedge_.Valid(3 * tri)) return {true, -1};
  const mat3 v = {vertPos_[halfedge_.Start(3 * tri)],
                  vertPos_[halfedge_.Start(3 * tri + 1)],
                  vertPos_[halfedge_.Start(3 * tri + 2)]};
  const mat3 edgeVec = {v[0] - v[1], v[1] - v[2], v[2] - v[0]};
  const vec3 edgeLen2 = {length2(edgeVec[0]), length2(edgeVec[1]),
                         length2(edgeVec[2])};
  const int edge = argmax(edgeLen2);
  return {IsColinear(edgeVec[edge], edgeVec[Next3(edge)], epsilon_), edge};
}

bool Manifold::Impl::IsFolded(int edge) const {
  const vec3 base = vertPos_[halfedge_.Start(edge)];
  const vec3 edgeVec = vertPos_[halfedge_.End(edge)] - base;
  const vec3 crossProd =
      cross(edgeVec, vertPos_[halfedge_.End(NextHalfedge(edge))] - base);
  const vec3 opposite =
      vertPos_[halfedge_.End(NextHalfedge(halfedge_.Pair(edge)))] - base;
  return dot(crossProd, cross(opposite, edgeVec)) < 0 &&
         dot(crossProd, opposite) * dot(crossProd, opposite) <=
             length2(crossProd) * epsilon_ * epsilon_;
}

bool Manifold::Impl::Swappable(int edge) const {
  const int pair = halfedge_.Pair(edge);
  const ivec4 quadEdge = {edge, NextHalfedge(edge), PrevHalfedge(edge),
                          PrevHalfedge(pair)};

  int tri = edge / 3;
  mat2x3 projection = GetAxisAlignedProjection(faceNormal_[tri]);
  vec3 v[4];
  vec2 vp[4];
  for (int i : {0, 1, 2, 3}) {
    const int vert = halfedge_.Start(quadEdge[i]);
    v[i] = vertPos_[vert];
    vp[i] = projection * v[i];
  }

  if (CCW(vp[0], vp[1], vp[2], epsilon_) > 0 || !Is01Longest(v[0], v[1], v[2]))
    return false;

  // Switch to neighbor's projection.
  edge = pair;
  tri = edge / 3;
  projection = GetAxisAlignedProjection(faceNormal_[tri]);
  for (int i : {0, 1, 2, 3}) vp[i] = projection * v[i];

  return Is01Longest(v[1], v[0], v[3]) ||
         (CCW(vp[1], vp[0], vp[3], epsilon_) > 0 &&
          CCW(vp[1], vp[2], vp[3], epsilon_) > 0 &&
          CCW(vp[2], vp[0], vp[3], epsilon_) > 0);
}

void Manifold::Impl::SwapEdge(int edge, double a) {
  Vec<TriRef>& triRef = meshRelation_.triRef;

  const int pair = halfedge_.Pair(edge);
  const ivec3 tri0edge = TriOf(edge);
  const ivec3 tri1edge = TriOf(pair);

  // The 0-verts are swapped to the opposite 2-verts.
  halfedge_.SetStart(tri0edge[0], halfedge_.Start(tri1edge[2]));
  halfedge_.SetStart(tri1edge[0], halfedge_.Start(tri0edge[2]));
  PairUp(tri0edge[0], halfedge_.Pair(tri1edge[2]));
  PairUp(tri1edge[0], halfedge_.Pair(tri0edge[2]));
  PairUp(tri0edge[2], tri1edge[2]);
  // Both triangles are now subsets of the neighboring triangle.
  const int tri0 = halfedge_.Tri(tri0edge[0]);
  const int tri1 = halfedge_.Tri(tri1edge[0]);
  faceNormal_[tri0] = faceNormal_[tri1];
  triRef[tri0] = triRef[tri1];

  const int numProp = NumProp();
  if (numProp > 0) {
    const int propIdx0 = halfedge_.Prop(tri1edge[0]);
    const int propIdx1 = halfedge_.Prop(tri1edge[1]);
    const int midProp = halfedge_.Prop(tri0edge[2]);
    const bool isContinuous = halfedge_.Prop(tri0edge[0]) == propIdx1 &&
                              halfedge_.Prop(tri0edge[1]) == propIdx0;
    halfedge_.SetProp(tri0edge[1], halfedge_.Prop(tri1edge[0]));
    halfedge_.SetProp(tri0edge[0], halfedge_.Prop(tri1edge[2]));
    if (isContinuous) {
      halfedge_.SetProp(tri1edge[0], midProp);
    } else {
      const int newProp = properties_.size() / numProp;
      for (int p = 0; p < numProp; ++p) {
        properties_.push_back(a * properties_[numProp * propIdx0 + p] +
                              (1 - a) * properties_[numProp * propIdx1 + p]);
      }
      halfedge_.SetProp(tri1edge[0], newProp);
      halfedge_.SetProp(tri0edge[2], newProp);
    }
  }

  // if the new edge already exists, duplicate the verts and split the mesh.
  int current = halfedge_.Pair(tri1edge[0]);
  const int endVert = halfedge_.End(tri1edge[1]);
  while (current != tri0edge[1]) {
    current = NextHalfedge(current);
    if (halfedge_.End(current) == endVert) {
      FormLoop(tri0edge[2], current);
      RemoveIfFolded(tri0edge[2]);
      return;
    }
    current = halfedge_.Pair(current);
  }
}

void Manifold::Impl::Decimate(double tolerance) {
  if (!halfedge_.size()) return;
  halfedge_.MakeUnique();

  CleanupTopology();
  ZoneScopedN("CollapseEdges");

  Vec<int> edges(halfedge_.size());
  auto end = edges.end();
  std::iota(edges.begin(), end, 0);
  Vec<bool> vertsVisited(vertPos_.size(), false);
  Vec<double> totalCost(vertPos_.size(), 0);
  size_t totalCollapsed = 0;
  size_t totalSwapped = 0;
  Vec<Merger> merger(edges.size(), {});
  tolerance = std::max(epsilon_, tolerance);
  const double maxCost = tolerance * tolerance;
  Vec<int> scratchBuffer;
  scratchBuffer.reserve(10);

  Vec<int> candidates;
  candidates.reserve(edges.size());
  while (edges.begin() != end) {
    for_each(
        autoPolicy(end - edges.begin(), 1e4), edges.begin(), end,
        [&](int edge) {
          const int pair = halfedge_.Pair(edge);
          if (!halfedge_.Valid(edge)) return;

          // Optimization: only calculate for forward halfedges, then copy
          // result to the pair. However, this conflicts with the above
          // optimization because forward halfedges with two retained verts
          // get discarded, but can later become edges with new verts,
          // which are then needed.
          if (!halfedge_.IsForward(edge)) return;

          if (merger[edge].Valid() && !vertsVisited[halfedge_.Start(edge)] &&
              !vertsVisited[halfedge_.End(edge)] &&
              !vertsVisited[halfedge_.End(NextHalfedge(edge))] &&
              !vertsVisited[halfedge_.End(NextHalfedge(pair))])
            return;

          // Swappable edges differ on forward and backward, so check before the
          // forward-only optimization.
          const bool swapEdge = Swappable(edge);
          if (swapEdge || Swappable(pair)) {
            const vec3 v0 = vertPos_[halfedge_.Start(edge)];
            const double l01 = la::length(vertPos_[halfedge_.End(edge)] - v0);
            const double l02 = la::length(
                vertPos_[halfedge_.End(NextHalfedge(swapEdge ? edge : pair))] -
                v0);
            const double a = std::max(0.0, std::min(1.0, l02 / l01));
            merger[swapEdge ? edge : pair] = {0, Merger::kSwap,
                                              swapEdge ? a : 1 - a, vec3(NAN)};
            return;
          }

          // Optimization: only recalculate when an edge has collapsed into
          // this one. Technically its cost can also change from a
          // neighbor's collapse, but probably not enough to worry about,
          // and this is a much cheaper check.
          if (merger[edge].Valid() && !vertsVisited[halfedge_.Start(edge)] &&
              !vertsVisited[halfedge_.End(edge)])
            return;

          Merger edgeCost = CheckEdge(edge);

          edgeCost.totalCost += std::max(totalCost[halfedge_.Start(edge)],
                                         totalCost[halfedge_.End(edge)]);
          merger[edge] = edgeCost;
          // Forward edge optimization is enabled, so copy the result to
          // the pair.
          edgeCost.a = 1 - edgeCost.a;
          merger[pair] = edgeCost;
        });
    candidates.clear(false);
    for (auto it = edges.begin(); it != end; ++it) {
      const int edge = *it;
      if (halfedge_.Valid(edge) && merger[edge].totalCost <= maxCost)
        candidates.push_back(edge);
    }
    if (candidates.empty()) break;
    stable_sort(candidates.begin(), candidates.end(), [&](int a, int b) {
      return merger[a].totalCost < merger[b].totalCost;
    });
    std::fill(vertsVisited.begin(), vertsVisited.end(), false);
    auto itr = candidates.begin();
    size_t numCollapsed = 0;
    size_t numSwapped = 0;
    // Collapse short edges first so that long edges calculate correct cost.
    const bool shortCollapse = merger[*itr].Short();
    for (; itr != candidates.end(); ++itr) {
      const int edge = *itr;
      if (!halfedge_.Valid(edge)) {
        continue;
      }
      if (shortCollapse && !merger[edge].Free()) {
        break;  // force recalculation of cost after free edges collapse.
      }
      const int startV = halfedge_.Start(edge);
      const int endV = halfedge_.End(edge);
      // Allow short merges to stack to ensure all are collapsed.
      if (!shortCollapse && (vertsVisited[startV] || vertsVisited[endV])) {
        continue;
      }
      if (merger[edge].Swap()) {
        vertsVisited[startV] = true;
        vertsVisited[endV] = true;
        vertsVisited[halfedge_.End(NextHalfedge(edge))] = true;
        vertsVisited[halfedge_.End(NextHalfedge(halfedge_.Pair(edge)))] = true;
        SwapEdge(edge, merger[edge].a);
        vertsVisited.resize(vertPos_.size(), true);
        totalCost.resize(vertPos_.size(), 0);
        ++numSwapped;
        continue;
      }
      const bool didCollapse = CollapseEdge(edge, scratchBuffer, merger[edge]);
      vertsVisited.resize(vertPos_.size(), true);
      totalCost.resize(vertPos_.size(), 0);
      if (didCollapse) {
        totalCost[startV] += merger[edge].addedCost;
        totalCost[endV] += merger[edge].addedCost;
        vertsVisited[startV] = true;
        vertsVisited[endV] = true;
        ++numCollapsed;
      }
    }
    end = std::partition(edges.begin(), end,
                         [&](int edge) { return halfedge_.Valid(edge); });
    // std::cout << "short? " << shortCollapse << ", collapsed: " <<
    // numCollapsed
    //           << ", swapped: " << numSwapped
    //           << ", edges left: " << (end - edges.begin()) << ", "
    //           << itr - edges.begin() << std::endl;
    totalCollapsed += numCollapsed;
    totalSwapped += numSwapped;
    if (numCollapsed == 0 && numSwapped == 0) break;

    for_each_n(autoPolicy(NumTri(), 1e4), countAt(0), NumTri(), [&](int tri) {
      if (!halfedge_.Valid(3 * tri)) return;
      bool update = false;
      for (const int i : {0, 1, 2})
        update |= vertsVisited[halfedge_.Start(3 * tri + i)];
      if (!update) return;

      const vec3 center = vertPos_[halfedge_.Start(3 * tri)];
      faceNormal_[tri] = SafeNormalize(
          la::cross(vertPos_[halfedge_.Start(3 * tri + 1)] - center,
                    vertPos_[halfedge_.Start(3 * tri + 2)] - center));
    });
  }
  if (totalCollapsed > 0 || totalSwapped > 0 ||
      (!halfedgeTangent_.empty() &&
       halfedgeTangent_.size() != halfedge_.size())) {
    halfedgeTangent_.clear();
  }
  // Merging verts causes their normals to change
  CalculateVertNormals();

#ifdef MANIFOLD_DEBUG
  if (ManifoldParams().verbose >= 2 && totalCollapsed > 0) {
    std::cout << "collapsed " << totalCollapsed << " edges" << std::endl;
  }
#endif
}

// Swaps the long edge of every degenerate triangle until none remain, using a
// work stack of triangles. Any triangle touched by a swap or split is
// re-queued, since its degeneracy or its neighbor's blocking condition may
// have changed. With nearFlatOnly, the stack starts only from triangles that
// share a vert with one NumDegenerateTris() counts. Returns the number of
// swaps.
int Manifold::Impl::SwapDegenerateEdges(Vec<int>& scratch, bool nearFlatOnly) {
  // Per-edge cap guards against swap cycles between coincident triangulations.
  constexpr uint8_t kMaxSwapsPerEdge = 255;
  std::vector<uint8_t> swapCount(halfedge_.size(), 0);
  std::vector<int> stack;
  std::vector<bool> nearFlat(nearFlatOnly ? NumVert() : 0, false);
  for (int tri = 0; tri < NumTri(); ++tri) {
    if (nearFlatOnly && halfedge_.Valid(3 * tri) &&
        IsFlat(tri, faceNormal_[tri]))
      for (int i : {0, 1, 2}) nearFlat[halfedge_.Start(3 * tri + i)] = true;
  }
  for (int tri = 0; tri < NumTri(); ++tri) {
    if (nearFlatOnly && (!halfedge_.Valid(3 * tri) ||
                         !(nearFlat[halfedge_.Start(3 * tri)] ||
                           nearFlat[halfedge_.Start(3 * tri + 1)] ||
                           nearFlat[halfedge_.Start(3 * tri + 2)])))
      continue;
    stack.push_back(tri);
  }
  // Each split adds a vert and two triangles. Capping splits at the starting
  // triangle count caps the mesh size, and with it the swaps (per-edge cap).
  // Like the per-edge swap cap, running out leaves any remaining degenerate
  // triangles in place.
  int splitsLeft = NumTri();

  int swaps = 0;
  while (!stack.empty()) {
    const int tri = stack.back();
    stack.pop_back();
    if (!halfedge_.Valid(3 * tri)) continue;

    const auto triResult = IsDegenerate(tri);
    if (!triResult.colinear) continue;
    const int edge = 3 * tri + triResult.longEdge;
    const int pair = halfedge_.Pair(edge);
    uint8_t& count = swapCount[std::min(edge, pair)];
    if (count >= kMaxSwapsPerEdge) continue;

    // A swap is only allowed if it either reduces the number of degenerate
    // triangles, or both stay degenerate but their longest edges get shorter.
    const auto pairResult = IsDegenerate(pair / 3);
    if (pairResult.colinear && pairResult.longEdge != pair % 3) continue;

    const int neighborTris[4] = {halfedge_.Pair(NextHalfedge(edge)) / 3,
                                 halfedge_.Pair(PrevHalfedge(edge)) / 3,
                                 halfedge_.Pair(NextHalfedge(pair)) / 3,
                                 halfedge_.Pair(PrevHalfedge(pair)) / 3};

    const int newCenter = PrevHalfedge(edge);
    const int newCenterPair = PrevHalfedge(pair);
    const vec3 next = vertPos_[halfedge_.Start(newCenter)];
    const vec3 last = vertPos_[halfedge_.Start(newCenterPair)];
    const vec3 base = vertPos_[halfedge_.Start(edge)];
    const vec3 end = vertPos_[halfedge_.End(edge)];
    const vec3 a = next - base;
    const vec3 edgeVec = end - base;

    if (!pairResult.colinear) {
      const vec3 newDiag = next - last;
      if (IsColinear(newDiag, base - last, epsilon_) ||
          IsColinear(newDiag, end - last, epsilon_)) {
        const int longEdge = 3 * (pair / 3) + pairResult.longEdge;
        if (longEdge != pair && dot(last - base, end - next) < 0) {
          // Out of splits, the triangle stays in place rather than taking the
          // swap that the split exists to avoid.
          if (splitsLeft == 0) continue;
          if (SplitQuad(longEdge, NextHalfedge(longEdge) == pair)) {
            --splitsLeft;
            ++count;
            swapCount.resize(halfedge_.size(), 0);
            const int numTri = NumTri();
            for (int t :
                 {tri, pair / 3, numTri - 1, numTri - 2, neighborTris[0],
                  neighborTris[1], neighborTris[2], neighborTris[3]})
              stack.push_back(t);
            continue;
          }
        }
      }
    }

    SwapEdge(edge, dot(a, edgeVec) / length2(edgeVec));
    ++count;
    ++swaps;

    if (length2(next - last) < epsilon_ * epsilon_)
      CollapseDegenerate(newCenter, scratch);

    for (int t : {tri, pair / 3, neighborTris[0], neighborTris[1],
                  neighborTris[2], neighborTris[3]})
      stack.push_back(t);
  }
  return swaps;
}

// Where two neighboring triangles lie on each other, removes the part that both
// cover. Swapping their edge does that if the apex of one is on the other. If
// it is past that, one new triangle is still turned over, and lies on the next
// one, so this goes on there. If the apex is on none of them, two of their
// sides cross, and one gets a new vert there. Only the first swap can be
// between two faces. The solid doesn't change, only sheets without a volume go.
// Follow this by RemoveDegenerates() if it returns true, since it leaves
// triangles without an area.
bool Manifold::Impl::SwapFolds() {
  // The caps guard against cycles.
  constexpr uint8_t kMaxSwapsPerEdge = 16;
  constexpr int kMaxSteps = 16;
  std::vector<uint8_t> swapCount(halfedge_.size(), 0);
  std::vector<int> stack;
  for (int edge = 0; edge < static_cast<int>(halfedge_.size()); ++edge) {
    if (halfedge_.Valid(edge) && halfedge_.IsForward(edge) &&
        la::dot(faceNormal_[edge / 3], faceNormal_[halfedge_.Pair(edge) / 3]) <
            -0.5)
      stack.push_back(edge);
  }
  const auto push = [&](int tri) {
    for (int i : {0, 1, 2}) stack.push_back(3 * tri + i);
  };
  const auto apex = [&](int edge) {
    return halfedge_.Start(PrevHalfedge(edge));
  };
  const auto areaVec = [&](int edge) {
    const vec3 start = vertPos_[halfedge_.Start(edge)];
    return cross(vertPos_[halfedge_.End(edge)] - start,
                 vertPos_[apex(edge)] - start);
  };
  // How many swaps it takes until the apex of an edge is on the last triangle,
  // or zero if that doesn't happen.
  const auto countSwaps = [&](int edge, int& last) {
    last = halfedge_.Pair(edge);
    const vec3 up = SafeNormalize(areaVec(last));
    const vec3 tip = vertPos_[apex(edge)];
    vec3 start = vertPos_[halfedge_.Start(edge)];
    vec3 end = vertPos_[halfedge_.End(edge)];
    for (int i = 1; i <= kMaxSteps; ++i) {
      const vec3 next = vertPos_[apex(last)];
      if (la::dot(cross(start - end, next - end), up) < 0 ||
          la::abs(la::dot(next - tip, up)) > epsilon_)
        break;
      const double atEnd = la::dot(cross(end - next, tip - next), up);
      const double atStart = la::dot(cross(start - tip, next - tip), up);
      if (atEnd >= -epsilon_ * la::length(end - next) &&
          atStart >= -epsilon_ * la::length(start - next))
        return i;
      if ((atEnd < 0) == (atStart < 0)) break;
      (atEnd < 0 ? start : end) = next;
      const int side = atEnd < 0 ? PrevHalfedge(last) : NextHalfedge(last);
      if (!Continuous(side)) break;
      last = halfedge_.Pair(side);
    }
    return 0;
  };
  // Cuts the triangle of an edge where one of its sides crosses one of the
  // other triangle's, so that its new apex is on that. Returns whether it did.
  const auto cut = [&](int edge) {
    const int pair = halfedge_.Pair(edge);
    const vec3 tip = vertPos_[apex(edge)];
    const vec3 next = vertPos_[apex(pair)];
    const vec3 start = vertPos_[halfedge_.Start(edge)];
    const vec3 end = vertPos_[halfedge_.End(edge)];
    const vec3 up = SafeNormalize(areaVec(pair));
    const double size = la::dot(areaVec(pair), up);
    const double pastEnd = la::dot(cross(next - end, tip - end), up);
    const double pastStart = la::dot(cross(tip - start, next - start), up);
    if ((pastEnd > 0) == (pastStart > 0)) return false;
    const double part = size / (size + std::max(pastEnd, pastStart));
    const vec3 from = pastEnd > 0 ? start : end;
    if (std::min(part, 1 - part) * la::length(tip - from) <= epsilon_)
      return false;
    if (pastEnd > 0)
      SplitEdge(PrevHalfedge(edge), 1 - part);
    else
      SplitEdge(NextHalfedge(edge), part);
    return true;
  };
  const int numProp = NumProp();
  // Each cut adds triangles, so there can only be as many as folds.
  size_t cutsLeft = stack.size();
  bool didSwap = false;
  while (!stack.empty()) {
    int edge = stack.back();
    stack.pop_back();
    if (!halfedge_.Valid(edge)) continue;
    int pair = halfedge_.Pair(edge);
    if (IsDegenerate(edge / 3).colinear || IsDegenerate(pair / 3).colinear ||
        !IsFolded(edge) || !IsFolded(pair) ||
        swapCount[std::min(edge, pair)]++ >= kMaxSwapsPerEdge)
      continue;
    // Start with the smaller one, whose apex is more likely on the other.
    if (length2(areaVec(edge)) > length2(areaVec(pair))) std::swap(edge, pair);
    int last = -1;
    int numSwap = countSwaps(edge, last);
    if (numSwap == 0) {
      if (cutsLeft == 0 || !cut(edge)) continue;
      --cutsLeft;
      didSwap = true;
      swapCount.resize(halfedge_.size(), 0);
      const int numTri = NumTri();
      for (int tri : {edge / 3, pair / 3, numTri - 2, numTri - 1}) push(tri);
      continue;
    }
    didSwap = true;
    int newProp = -1;
    if (numProp > 0 && !Continuous(edge)) {
      // The apex is not on the edge, as SwapEdge() assumes.
      const ivec3 tri = TriOf(last);
      mat3 pos;
      for (int i : {0, 1, 2}) pos[i] = vertPos_[halfedge_.Start(tri[i])];
      const vec3 uvw = GetBarycentric(vertPos_[apex(edge)], pos, epsilon_);
      newProp = properties_.size() / numProp;
      for (int p = 0; p < numProp; ++p) {
        double value = 0;
        for (int i : {0, 1, 2})
          value += uvw[i] * properties_[numProp * halfedge_.Prop(tri[i]) + p];
        properties_.push_back(value);
      }
    }
    const vec3 up = SafeNormalize(areaVec(pair));
    for (; numSwap > 0 && edge >= 0; --numSwap) {
      pair = halfedge_.Pair(edge);
      if (apex(edge) == apex(pair)) {
        RemoveIfFolded(edge);
        break;
      }
      // Both new triangles are in the plane of the pair.
      SwapEdge(edge, 0);
      push(edge / 3);
      push(pair / 3);
      if (newProp >= 0)
        for (int e : {pair, PrevHalfedge(edge)})
          if (halfedge_.Valid(e)) halfedge_.SetProp(e, newProp);
      // One of them can still be turned over. SwapEdge() removes it if that
      // triangle existed on the other side already.
      const ivec2 outer = {edge, NextHalfedge(pair)};
      edge = -1;
      for (int e : {outer[0], outer[1]})
        if (halfedge_.Valid(e) &&
            la::dot(areaVec(e), up) <
                -epsilon_ * la::length(vertPos_[halfedge_.End(e)] -
                                       vertPos_[halfedge_.Start(e)]))
          edge = e;
    }
    swapCount.resize(halfedge_.size(), 0);
  }
  return didSwap;
}

// Faces in one plane can be apart by rounding, with a film between them that
// exact numbers can't see as empty. After RemoveDegenerates(), its two sides
// lie on each other. Returns whether there were any.
bool Manifold::Impl::RemoveFolds() {
  constexpr int kMaxPasses = 4;
  int i = 0;
  for (; i < kMaxPasses && SwapFolds(); ++i) RemoveDegenerates();
  return i > 0;
}

// Returns true if another halfedge leaving this edge's startVert also ends at
// its endVert.
bool Manifold::Impl::IsDuplicated(const int edge) const {
  const int endVert = halfedge_.End(edge);
  bool duplicated = false;
  ForVert(edge, [&](int current) {
    if (current != edge && halfedge_.End(current) == endVert) duplicated = true;
  });
  return duplicated;
}

// Deduplicate the given 4-manifold edge by duplicating endVert, thus making
// the edges distinct. Also duplicates startVert if it becomes pinched.
void Manifold::Impl::DedupeEdge(const int edge) {
  // Orbit endVert
  const int nextEdge = NextHalfedge(edge);
  const int startVert = halfedge_.Start(edge);
  const int endVert = halfedge_.Start(nextEdge);
  int current = halfedge_.Pair(nextEdge);
  while (current != edge) {
    const int vert = halfedge_.Start(current);
    if (vert == startVert) {
      // Single topological unit needs 2 faces added to be split
      const int newVert = vertPos_.size();
      vertPos_.push_back(vertPos_[endVert]);
      current = halfedge_.Pair(NextHalfedge(current));
      const int opposite = halfedge_.Pair(nextEdge);

      UpdateVert(newVert, current, opposite);

      int newHalfedge = halfedge_.size();
      int oldFace = current / 3;
      int outsideVert = halfedge_.Start(current);
      // Each new triangle extends its neighbor, including the properties.
      int endProp = halfedge_.Prop(NextHalfedge(current));
      halfedge_.push_back(endVert, -1, endProp);
      halfedge_.push_back(newVert, -1, endProp);
      halfedge_.push_back(outsideVert, -1, halfedge_.Prop(current));
      PairUp(newHalfedge + 2, halfedge_.Pair(current));
      PairUp(newHalfedge + 1, current);
      if (meshRelation_.triRef.size() > 0)
        meshRelation_.triRef.push_back(meshRelation_.triRef[oldFace]);
      if (faceNormal_.size() > 0) faceNormal_.push_back(faceNormal_[oldFace]);

      newHalfedge += 3;
      oldFace = opposite / 3;
      outsideVert = halfedge_.Start(opposite);
      endProp = halfedge_.Prop(NextHalfedge(opposite));
      halfedge_.push_back(newVert, -1, endProp);
      halfedge_.push_back(endVert, -1, endProp);
      halfedge_.push_back(outsideVert, -1, halfedge_.Prop(opposite));
      PairUp(newHalfedge + 2, halfedge_.Pair(opposite));
      PairUp(newHalfedge + 1, opposite);
      PairUp(newHalfedge, newHalfedge - 3);
      if (meshRelation_.triRef.size() > 0)
        meshRelation_.triRef.push_back(meshRelation_.triRef[oldFace]);
      if (faceNormal_.size() > 0) faceNormal_.push_back(faceNormal_[oldFace]);

      break;
    }

    current = halfedge_.Pair(NextHalfedge(current));
  }

  if (current == edge) {
    // Separate topological unit needs no new faces to be split
    const int newVert = vertPos_.size();
    vertPos_.push_back(vertPos_[endVert]);

    ForVert(NextHalfedge(current), [this, newVert](int e) {
      halfedge_.SetStart(e, newVert);
      halfedge_.SetEnd(halfedge_.Pair(e), newVert);
    });
  }

  // Orbit startVert
  const int pair = halfedge_.Pair(edge);
  current = halfedge_.Pair(NextHalfedge(pair));
  while (current != pair) {
    const int vert = halfedge_.Start(current);
    if (vert == endVert) {
      break;  // Connected: not a pinched vert
    }
    current = halfedge_.Pair(NextHalfedge(current));
  }

  if (current == pair) {
    // Split the pinched vert the previous split created.
    const int newVert = vertPos_.size();
    vertPos_.push_back(vertPos_[endVert]);

    ForVert(NextHalfedge(current), [this, newVert](int e) {
      halfedge_.SetStart(e, newVert);
      halfedge_.SetEnd(halfedge_.Pair(e), newVert);
    });
  }
}

// Adds a vert at a fraction of an edge, which cuts both of its triangles in
// two.
void Manifold::Impl::SplitEdge(int edge, double fraction) {
  const ivec3 tri0 = TriOf(edge);
  const ivec3 tri1 = TriOf(halfedge_.Pair(edge));
  const int end = halfedge_.End(edge);
  const int vert = vertPos_.size();
  vertPos_.push_back(
      la::lerp(vertPos_[halfedge_.Start(edge)], vertPos_[end], fraction));
  // The first part of the edge and its pair stay in their triangles.
  const int new0 = halfedge_.size();
  const int new1 = new0 + 3;
  const int outer0 = halfedge_.Pair(tri0[1]);
  const int outer1 = halfedge_.Pair(tri1[2]);
  const int numProp = NumProp();
  const auto addProp = [&](int from, int to) {
    if (numProp == 0) return -1;
    const int prop0 = halfedge_.Prop(from), prop1 = halfedge_.Prop(to);
    for (int p = 0; p < numProp; ++p)
      properties_.push_back(la::lerp(properties_[numProp * prop0 + p],
                                     properties_[numProp * prop1 + p],
                                     fraction));
    return static_cast<int>(properties_.size() / numProp) - 1;
  };
  const bool isShared = numProp > 0 &&
                        halfedge_.Prop(tri0[0]) == halfedge_.Prop(tri1[1]) &&
                        halfedge_.Prop(tri0[1]) == halfedge_.Prop(tri1[0]);
  const int mid0 = addProp(tri0[0], tri0[1]);
  const int mid1 = isShared ? mid0 : addProp(tri1[1], tri1[0]);
  halfedge_.push_back(vert, -1, mid0);
  halfedge_.push_back(end, -1, halfedge_.Prop(tri0[1]));
  halfedge_.push_back(halfedge_.Start(tri0[2]), -1, halfedge_.Prop(tri0[2]));
  halfedge_.push_back(end, -1, halfedge_.Prop(tri1[0]));
  halfedge_.push_back(vert, -1, mid1);
  halfedge_.push_back(halfedge_.Start(tri1[2]), -1, halfedge_.Prop(tri1[2]));
  halfedge_.SetProp(tri0[1], mid0);
  halfedge_.SetProp(tri1[0], mid1);
  halfedge_.SetStart(tri0[1], vert);
  halfedge_.SetStart(tri1[0], vert);
  PairUp(new0, new1);
  PairUp(new0 + 1, outer0);
  PairUp(new0 + 2, tri0[1]);
  PairUp(new1 + 1, tri1[2]);
  PairUp(new1 + 2, outer1);
  for (const int tri : {tri0[0] / 3, tri1[0] / 3}) {
    faceNormal_.push_back(vec3(faceNormal_[tri]));
    meshRelation_.triRef.push_back(TriRef(meshRelation_.triRef[tri]));
  }
}

// edge and the opposite side of its quad (formed with the neighboring
// triangle across nextDiag ? Next(edge) : Prev(edge)) are split: a
// new vert is inserted along edge, nearest to the center of the opposite
// side. The quad becomes three triangles fanned around the new vert, and the
// triangle across edge is split in two. Returns false, leaving the mesh
// unchanged, if next is colinear with last-end.
// This method is necessary because of a case of two tris where one is
// degenerate and the other is not, yet when their shared edge is swapped, still
// one of the two resulting tris is degenerate. None of the edges are short, so
// there is no way to remove the degeneracy without inserting a new vert, which
// is what we do here.
bool Manifold::Impl::SplitQuad(int edge, bool nextDiag) {
  const int pair = halfedge_.Pair(edge);
  const int next0 = NextHalfedge(edge);
  const int prev0 = PrevHalfedge(edge);
  const int dp = halfedge_.Pair(nextDiag ? next0 : prev0);
  const int h1 = nextDiag ? PrevHalfedge(dp) : NextHalfedge(dp);
  const int nextP0 = NextHalfedge(pair);
  const int prevP0 = PrevHalfedge(pair);

  // Quad verts, named as at the call site: base->end is the diagonal, last is
  // the apex of edge's triangle, and next is the apex of the other triangle.
  const int edgeStart = halfedge_.Start(edge);
  const int edgeEnd = halfedge_.End(edge);
  const int base = nextDiag ? halfedge_.Start(prev0) : edgeStart;
  const int end = nextDiag ? edgeEnd : halfedge_.Start(prev0);
  const int last = nextDiag ? edgeStart : edgeEnd;
  const int next = nextDiag ? halfedge_.Start(h1) : halfedge_.End(h1);
  const int c = halfedge_.Start(prevP0);

  // If the triangle across edge also holds next, it shares an outer edge of
  // the quad and the split would pair halfedges that it overwrites.
  if (c == next) return false;

  // A colinear next would make the fan triangle containing it degenerate.
  if (IsColinear(vertPos_[end] - vertPos_[last],
                 vertPos_[next] - vertPos_[last], epsilon_))
    return false;

  // New vert along edge, nearest to the center of h1.
  const vec3 ps = vertPos_[edgeStart];
  const vec3 edgeVec = vertPos_[edgeEnd] - ps;
  const vec3 center =
      (vertPos_[halfedge_.Start(h1)] + vertPos_[halfedge_.End(h1)]) / 2;
  const double len2 = la::dot(edgeVec, edgeVec);
  const double t =
      len2 > 0 ? la::clamp(la::dot(center - ps, edgeVec) / len2, 0.0, 1.0)
               : 0.5;
  // A new vert at (or within epsilon of) either end of edge would only add a
  // zero-length edge, leaving the degeneracy in place to be split again
  // without end.
  if (t * t * len2 <= epsilon_ * epsilon_ ||
      (1 - t) * (1 - t) * len2 <= epsilon_ * epsilon_)
    return false;
  const int m = vertPos_.size();
  vertPos_.push_back(ps + t * edgeVec);

  // Gather everything needed before halfedges are overwritten.
  const int extC0 = halfedge_.Pair(prevP0);  // c -> edgeEnd
  const int extC1 = halfedge_.Pair(nextP0);  // edgeStart -> c
  // Outer edges of the quad.
  const int extA = halfedge_.Pair(nextDiag ? prev0 : next0);
  const int extB0 =
      halfedge_.Pair(nextDiag ? NextHalfedge(dp) : PrevHalfedge(dp));
  const int extB1 = halfedge_.Pair(h1);

  // Props of edgeStart/edgeEnd/the diagonal vert off edge, in triA and triC.
  int pStartA = -1, pEndA = -1, pDiagA = -1, pNext = -1;
  int pEndC = -1, pStartC = -1, pC = -1, pM = -1, pMC = -1;
  const int numProp = NumProp();
  if (numProp > 0) {
    pStartA = halfedge_.Prop(edge);
    pEndA = halfedge_.Prop(next0);
    pDiagA = halfedge_.Prop(prev0);
    pEndC = halfedge_.Prop(pair);
    pStartC = halfedge_.Prop(nextP0);
    pC = halfedge_.Prop(prevP0);
    auto interp = [&](int prop0, int prop1, double a) {
      const int newProp = properties_.size() / numProp;
      for (int p = 0; p < numProp; ++p) {
        properties_.push_back((1 - a) * properties_[numProp * prop0 + p] +
                              a * properties_[numProp * prop1 + p]);
      }
      return newProp;
    };
    pM = interp(pStartA, pEndA, t);
    pMC =
        (pStartA == pStartC && pEndA == pEndC) ? pM : interp(pStartC, pEndC, t);
    // triB becomes part of triA's face, so its props are interpolated from
    // triA's diagonal, unless both are from the same mesh and already share
    // props there.
    const int pBase = nextDiag ? pDiagA : pStartA;
    const int pEnd = nextDiag ? pEndA : pDiagA;
    if (meshRelation_.triRef[dp / 3].meshID ==
            meshRelation_.triRef[edge / 3].meshID &&
        halfedge_.Prop(dp) == pBase &&
        halfedge_.Prop(NextHalfedge(dp)) == pEnd) {
      pNext = halfedge_.Prop(PrevHalfedge(dp));
    } else {
      const vec3 diag = vertPos_[end] - vertPos_[base];
      const double a = la::dot(vertPos_[next] - vertPos_[base], diag);
      pNext = interp(pBase, pEnd, la::clamp(a / length2(diag), 0.0, 1.0));
    }
  }

  const int triA = edge / 3;
  const int triB = h1 / 3;
  const int triC = pair / 3;
  const int triN = NumTri();
  const int triS = triN + 1;
  for (int i = 0; i < 6; ++i) halfedge_.push_back(-1, -1, -1);
  // The caller passes edge from the nondegenerate triangle, so triB is
  // degenerate and the fan lies in triA's face, while triB's normal and ref may
  // come from another face.
  if (meshRelation_.triRef.size() > 0) {
    const TriRef refA = meshRelation_.triRef[triA];
    const TriRef refC = meshRelation_.triRef[triC];
    meshRelation_.triRef[triB] = refA;
    meshRelation_.triRef.push_back(refA);
    meshRelation_.triRef.push_back(refC);
  }
  if (faceNormal_.size() > 0) {
    const vec3 normalA = faceNormal_[triA];
    const vec3 normalC = faceNormal_[triC];
    faceNormal_[triB] = normalA;
    faceNormal_.push_back(normalA);
    faceNormal_.push_back(normalC);
  }

  auto setTri = [&](int tri, ivec3 verts, ivec3 props) {
    for (int i : {0, 1, 2}) {
      halfedge_.SetStart(3 * tri + i, verts[i]);
      halfedge_.SetProp(3 * tri + i, props[i]);
    }
  };

  // The triangle across edge is split into (edgeEnd, m, c), (m, edgeStart, c).
  setTri(triC, {edgeEnd, m, c}, {pEndC, pMC, pC});
  setTri(triS, {m, edgeStart, c}, {pMC, pStartC, pC});
  PairUp(3 * triC + 2, extC0);
  PairUp(3 * triS + 1, extC1);
  PairUp(3 * triC + 1, 3 * triS + 2);

  if (nextDiag) {
    // Fan: (last, m, base), (m, end, next), (m, next, base).
    setTri(triA, {last, m, base}, {pStartA, pM, pDiagA});
    setTri(triB, {m, end, next}, {pM, pEndA, pNext});
    setTri(triN, {m, next, base}, {pM, pNext, pDiagA});
    PairUp(3 * triA, 3 * triS);
    PairUp(3 * triA + 1, 3 * triN + 2);
    PairUp(3 * triA + 2, extA);
    PairUp(3 * triB, 3 * triC);
    PairUp(3 * triB + 1, extB0);
    PairUp(3 * triB + 2, 3 * triN);
    PairUp(3 * triN + 1, extB1);
  } else {
    // Fan: (m, last, end), (base, m, next), (m, end, next).
    setTri(triA, {m, last, end}, {pM, pEndA, pDiagA});
    setTri(triB, {base, m, next}, {pStartA, pM, pNext});
    setTri(triN, {m, end, next}, {pM, pDiagA, pNext});
    PairUp(3 * triA, 3 * triC);
    PairUp(3 * triA + 1, extA);
    PairUp(3 * triA + 2, 3 * triN);
    PairUp(3 * triB, 3 * triS);
    PairUp(3 * triB + 1, 3 * triN + 2);
    PairUp(3 * triB + 2, extB0);
    PairUp(3 * triN + 1, extB1);
  }
  return true;
}

void Manifold::Impl::PairUp(int edge0, int edge1) {
  halfedge_.SetPair(edge0, edge1);
  halfedge_.SetPair(edge1, edge0);
}

// Traverses CW around startEdge.endVert from startEdge to endEdge
// (edgeEdge.endVert must == startEdge.endVert), updating each edge to point
// to vert instead.
void Manifold::Impl::UpdateVert(int vert, int startEdge, int endEdge) {
  int current = startEdge;
  while (current != endEdge) {
    halfedge_.SetEnd(current, vert);
    current = NextHalfedge(current);
    halfedge_.SetStart(current, vert);
    current = halfedge_.Pair(current);
    DEBUG_ASSERT(current != startEdge, logicErr, "infinite loop in decimator!");
  }
}

// In the event that the edge collapse would create a non-manifold edge,
// instead we duplicate the two verts and attach the manifolds the other way
// across this edge.
void Manifold::Impl::FormLoop(int current, int end) {
  int startVert = vertPos_.size();
  vertPos_.push_back(vertPos_[halfedge_.Start(current)]);
  int endVert = vertPos_.size();
  vertPos_.push_back(vertPos_[halfedge_.End(current)]);

  int oldMatch = halfedge_.Pair(current);
  int newMatch = halfedge_.Pair(end);

  UpdateVert(startVert, oldMatch, newMatch);
  UpdateVert(endVert, end, current);

  PairUp(current, newMatch);
  PairUp(end, oldMatch);

  RemoveIfFolded(end);
}

void Manifold::Impl::CollapseTri(const ivec3& triEdge) {
  if (halfedge_.Pair(triEdge[1]) == -1) return;
  int pair1 = halfedge_.Pair(triEdge[1]);
  int pair2 = halfedge_.Pair(triEdge[2]);
  PairUp(pair1, pair2);
  for (int i : {0, 1, 2}) {
    halfedge_.Set(triEdge[i], -1, -1, halfedge_.Prop(triEdge[i]));
  }
}

void Manifold::Impl::RemoveIfFolded(int edge) {
  const ivec3 tri0edge = TriOf(edge);
  const ivec3 tri1edge = TriOf(halfedge_.Pair(edge));
  if (halfedge_.Pair(tri0edge[1]) == -1) return;
  if (halfedge_.Start(tri0edge[2]) == halfedge_.Start(tri1edge[2])) {
    if (halfedge_.Pair(tri0edge[1]) == tri1edge[2]) {
      if (halfedge_.Pair(tri0edge[2]) == tri1edge[1]) {
        for (int i : {0, 1, 2})
          vertPos_[halfedge_.Start(tri0edge[i])] = vec3(NAN);
      } else {
        vertPos_[halfedge_.Start(tri0edge[1])] = vec3(NAN);
      }
    } else {
      if (halfedge_.Pair(tri0edge[2]) == tri1edge[1]) {
        vertPos_[halfedge_.Start(tri1edge[1])] = vec3(NAN);
      }
    }
    PairUp(halfedge_.Pair(tri0edge[1]), halfedge_.Pair(tri1edge[2]));
    PairUp(halfedge_.Pair(tri0edge[2]), halfedge_.Pair(tri1edge[1]));
    for (int i : {0, 1, 2}) {
      halfedge_.Set(tri0edge[i], -1, -1, -1);
      halfedge_.Set(tri1edge[i], -1, -1, -1);
    }
  }
}

// Collapses the given degenerate edge by removing startVert. May split the
// mesh topologically if the collapse would have resulted in a 4-manifold
// edge. Do not collapse an edge if startVert is pinched - the vert would be
// marked NaN, but other edges could still be pointing to it.
void Manifold::Impl::CollapseDegenerate(const int edge, Vec<int>& edges) {
  const int pair = halfedge_.Pair(edge);
  if (pair < 0) return;
  const ivec3 tri0edge = TriOf(edge);
  const ivec3 tri1edge = TriOf(pair);
  const int startVert = halfedge_.Start(tri0edge[0]);
  const int endVert = halfedge_.Start(tri0edge[1]);

  // Orbit endVert
  edges.clear();
  {
    int current = halfedge_.Pair(tri0edge[1]);
    while (current != tri1edge[2]) {
      current = NextHalfedge(current);
      edges.push_back(current);
      current = halfedge_.Pair(current);
    }
  }

  int start = halfedge_.Pair(tri1edge[1]);
  // Remove toRemove.startVert and replace with endVert.
  vertPos_[startVert] = vec3(NAN);
  CollapseTri(tri1edge);

  const int startProp0 = halfedge_.Prop(tri0edge[0]);
  const int endProp0 = halfedge_.Prop(tri0edge[1]);
  const int startProp1 = halfedge_.Prop(tri1edge[1]);
  const int endProp1 = halfedge_.Prop(tri1edge[0]);
  // Orbit startVert
  int current = start;
  while (current != tri0edge[2]) {
    current = NextHalfedge(current);

    if (NumProp() > 0) {
      if (halfedge_.Prop(current) == startProp0) {
        halfedge_.SetProp(current, endProp0);
      } else if (halfedge_.Prop(current) == startProp1) {
        halfedge_.SetProp(current, endProp1);
      }
    }

    const int vert = halfedge_.End(current);
    const int next = halfedge_.Pair(current);
    for (size_t i = 0; i < edges.size(); ++i) {
      if (vert == halfedge_.End(edges[i])) {
        FormLoop(edges[i], current);
        start = next;
        edges.resize(i);
        break;
      }
    }
    current = next;
  }

  UpdateVert(endVert, start, tri0edge[2]);
  CollapseTri(tri0edge);
  RemoveIfFolded(start);
}

// Collapses the given edge by removing startVert and moving endVert to an
// optimized location in the plane of the edge and its normal - returns false
// if the edge is not collapsed, due to inverting a triangle or exceeding our
// Delaunay metric. May split the mesh topologically if the collapse would
// have resulted in a 4-manifold edge. Do not collapse an edge if startVert is
// pinched - the vert would be marked NaN, but other edges could still be
// pointing to it.
bool Manifold::Impl::CollapseEdge(const int edge, Vec<int>& edges,
                                  const Merger& merger) {
  edges.resize(0);
  Vec<TriRef>& triRef = meshRelation_.triRef;

  const int pair = halfedge_.Pair(edge);
  if (pair < 0) return false;

  const ivec3 tri0edge = TriOf(edge);
  const ivec3 tri1edge = TriOf(pair);
  const int startVert = halfedge_.Start(tri0edge[0]);
  const int endVert = halfedge_.Start(tri0edge[1]);

  if (!merger.Short()) {
    int firstEdge = edge;
    double oldWorst = 0;
    double newWorst = 0;
    bool collapse = true;
    auto checkTri = [&](int current) {
      const int last = halfedge_.Pair(PrevHalfedge(current));
      if (!collapse || current == firstEdge || last == firstEdge) {
        return;  // ignore the collapsing triangles.
      }
      const vec3 pOld = vertPos_[halfedge_.Start(current)];
      const vec3 pCurr = vertPos_[halfedge_.End(current)];
      const vec3 pLast = vertPos_[halfedge_.End(last)];
      const mat3 oldEdges(normalize(pOld - pLast), normalize(pLast - pCurr),
                          normalize(pCurr - pOld));
      const mat3 newEdges(normalize(merger.newPos - pLast),
                          normalize(pLast - pCurr),
                          normalize(pCurr - merger.newPos));
      if (la::dot(la::cross(newEdges[1], newEdges[0]),
                  faceNormal_[current / 3]) < 0) {
        collapse = false;
        return;
      }
      for (const int i : {0, 1, 2}) {
        oldWorst = std::max(oldWorst, la::dot(oldEdges[i], oldEdges[Next3(i)]));
        newWorst = std::max(newWorst, la::dot(newEdges[i], newEdges[Next3(i)]));
      }
    };
    ForVert(firstEdge, checkTri);
    if (!collapse) return false;
    firstEdge = halfedge_.Pair(edge);
    ForVert(firstEdge, checkTri);
    if (!collapse) return false;
    // Reject a collapse that would worsen the Delaunay condition too much,
    // which is equivalent to having no obtuse angles. This would be a
    // threshold of zero on this dot product, but 0.5 is used to allow obtuse
    // angles up to 120 degrees to allow more edges to collapse. Planar cases
    // (small cost) relax this threshold to allow generic polygon
    // triangulation, but not so much as to create new degenerate triangles.
    const double threshold =
        merger.addedCost > epsilon_ * epsilon_ ? 0.5 : 0.99;
    if (newWorst > threshold && newWorst > oldWorst) return false;
  }

  // Orbit endVert
  {
    int current = halfedge_.Pair(tri0edge[1]);
    while (current != tri1edge[2]) {
      current = NextHalfedge(current);
      edges.push_back(current);
      current = halfedge_.Pair(current);
    }
  }

  const int startProp0 = halfedge_.Prop(tri0edge[0]);
  const int endProp0 = halfedge_.Prop(tri0edge[1]);
  const int startProp1 = halfedge_.Prop(tri1edge[1]);
  const int endProp1 = halfedge_.Prop(tri1edge[0]);
  const size_t numProp = NumProp();
  for (int p = 0; p < numProp; ++p) {
    properties_[numProp * endProp0 + p] =
        la::lerp(properties_[numProp * startProp0 + p],
                 properties_[numProp * endProp0 + p], merger.a);
    if (endProp1 != endProp0)
      properties_[numProp * endProp1 + p] =
          la::lerp(properties_[numProp * startProp1 + p],
                   properties_[numProp * endProp1 + p], merger.a);
  }

  int start = halfedge_.Pair(tri1edge[1]);
  // Remove toRemove.startVert and replace with endVert.
  vertPos_[startVert] = vec3(NAN);
  vertPos_[endVert] = merger.newPos;
  CollapseTri(tri1edge);

  // Orbit startVert
  int current = start;
  while (current != tri0edge[2]) {
    current = NextHalfedge(current);
    if (numProp > 0) {
      if (halfedge_.Prop(current) == startProp0) {
        halfedge_.SetProp(current, endProp0);
      } else if (halfedge_.Prop(current) == startProp1) {
        halfedge_.SetProp(current, endProp1);
      }
    }
    const int vert = halfedge_.End(current);
    const int next = halfedge_.Pair(current);
    for (size_t i = 0; i < edges.size(); ++i) {
      if (vert == halfedge_.End(edges[i])) {
        FormLoop(edges[i], current);
        start = next;
        edges.resize(i);
        break;
      }
    }
    current = next;
  }

  UpdateVert(endVert, start, tri0edge[2]);
  CollapseTri(tri0edge);
  RemoveIfFolded(start);
  return true;
}

void Manifold::Impl::SplitPinchedVerts() {
  ZoneScoped;

  auto nbEdges = halfedge_.size();
#if MANIFOLD_PAR == 1
  if (nbEdges > 1e4) {
    std::mutex mutex;
    std::vector<size_t> pinched;
    // This parallelized version is non-trivial so we can't reuse the code
    //
    // The idea here is to identify cycles of halfedges that can be iterated
    // through using ForVert. Pinched verts are vertices where there are
    // multiple cycles associated with the vertex. Each cycle is identified
    // with the smallest halfedge index within the cycle, and when there are
    // multiple cycles associated with the same starting vertex but with
    // different ids, it means we have a pinched vertex. This check is done by
    // using a single atomic cas operation, the expected case is either
    // invalid id (the vertex was not processed) or with the same id.
    //
    // The local store is to store the processed halfedges, so to avoid
    // repetitive processing. Note that it only approximates the processed
    // halfedges because it is thread local. This is why we need a vector to
    // deduplicate the probematic halfedges we found.
    std::vector<std::atomic<size_t>> largestEdge(NumVert());
    for_each(ExecutionPolicy::Par, countAt(0_uz), countAt(NumVert()),
             [&largestEdge](size_t i) {
               largestEdge[i].store(std::numeric_limits<size_t>::max());
             });
    tbb::combinable<std::vector<bool>> store(
        [nbEdges]() { return std::vector<bool>(nbEdges, false); });
    tbb::parallel_for(
        tbb::blocked_range<size_t>(0, nbEdges),
        [&store, &mutex, &pinched, &largestEdge, this](const auto& r) {
          auto& local = store.local();
          std::vector<size_t> pinchedLocal;
          for (auto i = r.begin(); i < r.end(); ++i) {
            if (local[i]) continue;
            local[i] = true;
            const int vert = halfedge_.Start(i);
            if (vert == -1) continue;
            size_t smallest = i;
            ForVert(i, [&local, &smallest](int current) {
              local[current] = true;
              smallest = std::min(smallest, static_cast<size_t>(current));
            });
            size_t got = std::numeric_limits<size_t>::max();
            if (!largestEdge[vert].compare_exchange_strong(got, smallest) &&
                got != smallest) {
              // we know that there is another loop...
              // put all to pinched
              pinchedLocal.push_back(smallest);
              pinchedLocal.push_back(got);
            }
          }
          if (!pinchedLocal.empty()) {
            std::lock_guard<std::mutex> lock(mutex);
            pinched.insert(pinched.end(), pinchedLocal.begin(),
                           pinchedLocal.end());
          }
        });

    manifold::stable_sort(pinched.begin(), pinched.end());
    pinched.resize(std::distance(
        pinched.begin(), manifold::unique(pinched.begin(), pinched.end())));
    std::unordered_set<int> processedVerts;
    for (size_t i : pinched) {
      const int startVert = halfedge_.Start(i);
      if (processedVerts.find(startVert) == processedVerts.end()) {
        processedVerts.insert(startVert);
        continue;
      }
      vertPos_.push_back(vertPos_[startVert]);
      const int vert = NumVert() - 1;
      ForVert(i, [this, vert](int current) {
        halfedge_.SetStart(current, vert);
        halfedge_.SetEnd(halfedge_.Pair(current), vert);
      });
    }
  } else
#endif
  {
    std::vector<bool> vertProcessed(NumVert(), false);
    std::vector<bool> halfedgeProcessed(nbEdges, false);
    for (size_t i = 0; i < nbEdges; ++i) {
      if (halfedgeProcessed[i]) continue;
      int vert = halfedge_.Start(i);
      if (vert == -1) continue;
      if (vertProcessed[vert]) {
        vertPos_.push_back(vertPos_[vert]);
        vert = NumVert() - 1;
        ForVert(i, [this, &halfedgeProcessed, vert](int current) {
          halfedgeProcessed[current] = true;
          halfedge_.SetStart(current, vert);
          halfedge_.SetEnd(halfedge_.Pair(current), vert);
        });
      } else {
        vertProcessed[vert] = true;
        ForVert(i, [&halfedgeProcessed](int current) {
          halfedgeProcessed[current] = true;
        });
      }
    }
  }
}

void Manifold::Impl::DedupeEdges() {
  while (1) {
    ZoneScopedN("DedupeEdge");

    const size_t nbEdges = halfedge_.size();
    std::vector<size_t> duplicates;
    auto localLoop = [&](size_t start, size_t end, std::vector<bool>& local,
                         std::vector<size_t>& results) {
      // Iterate over all halfedges that start with the same vertex, and check
      // for halfedges with the same ending vertex.
      // Note: we use Vec and linear search when the number of neighbor is
      // small because unordered_set requires allocations and is expensive.
      // We switch to unordered_set when the number of neighbor is
      // larger to avoid making things quadratic.
      // We do it in two pass, the first pass to find the minimal halfedges
      // with the target start and end verts, the second pass flag all the
      // duplicated halfedges that are not having the minimal index as
      // duplicates. This ensures deterministic result.
      //
      // The local store is to store the processed halfedges, so to avoid
      // repetitive processing. Note that it only approximates the processed
      // halfedges because it is thread local.
      Vec<std::pair<int, int>> endVerts;
      std::unordered_map<int, int> endVertSet;
      for (auto i = start; i < end; ++i) {
        if (local[i]) continue;
        const int startVert = halfedge_.Start(i);
        const int endVert = halfedge_.End(i);
        if (startVert == -1 || endVert == -1) continue;
        // we want to keep the allocation
        endVerts.clear(false);
        endVertSet.clear();

        // first iteration, populate entries
        // this makes sure we always report the same set of entries
        ForVert(i, [&local, &endVerts, &endVertSet, this](int current) {
          local[current] = true;
          const int startVert = halfedge_.Start(current);
          const int endV = halfedge_.End(current);
          if (startVert == -1 || endV == -1) return;
          if (endVertSet.empty()) {
            auto iter = std::find_if(endVerts.begin(), endVerts.end(),
                                     [endV](const std::pair<int, int>& pair) {
                                       return pair.first == endV;
                                     });
            if (iter != endVerts.end()) {
              iter->second = std::min(iter->second, current);
            } else {
              endVerts.push_back({endV, current});
              if (endVerts.size() > 32) {
                endVertSet.insert(endVerts.begin(), endVerts.end());
                endVerts.clear(false);
              }
            }
          } else {
            auto pair = endVertSet.insert({endV, current});
            if (!pair.second)
              pair.first->second = std::min(pair.first->second, current);
          }
        });
        // second iteration, actually check for duplicates
        // we always report the same set of duplicates, excluding the smallest
        // halfedge in the set of duplicates
        ForVert(i, [&endVerts, &endVertSet, &results, this](int current) {
          const int startVert = halfedge_.Start(current);
          const int endV = halfedge_.End(current);
          if (startVert == -1 || endV == -1) return;
          if (endVertSet.empty()) {
            auto iter = std::find_if(endVerts.begin(), endVerts.end(),
                                     [endV](const std::pair<int, int>& pair) {
                                       return pair.first == endV;
                                     });
            if (iter->second != current) results.push_back(current);
          } else {
            auto iter = endVertSet.find(endV);
            if (iter->second != current) results.push_back(current);
          }
        });
      }
    };
#if MANIFOLD_PAR == 1
    if (nbEdges > 1e4) {
      std::mutex mutex;
      tbb::combinable<std::vector<bool>> store(
          [nbEdges]() { return std::vector<bool>(nbEdges, false); });
      tbb::parallel_for(
          tbb::blocked_range<size_t>(0, nbEdges),
          [&store, &mutex, &duplicates, &localLoop](const auto& r) {
            auto& local = store.local();
            std::vector<size_t> duplicatesLocal;
            localLoop(r.begin(), r.end(), local, duplicatesLocal);
            if (!duplicatesLocal.empty()) {
              std::lock_guard<std::mutex> lock(mutex);
              duplicates.insert(duplicates.end(), duplicatesLocal.begin(),
                                duplicatesLocal.end());
            }
          });
    } else
#endif
    {
      std::vector<bool> local(nbEdges, false);
      localLoop(0, nbEdges, local, duplicates);
    }

    // Repairing one halfedge can resolve another, so use the same order
    // whether the duplicates were collected serially or in parallel.
    manifold::stable_sort(duplicates.begin(), duplicates.end());
    duplicates.erase(std::unique(duplicates.begin(), duplicates.end()),
                     duplicates.end());

    size_t numFlagged = 0;
    for (size_t i : duplicates) {
      // An earlier repair in this pass may already have resolved this entry.
      // Repairing it anyway would relabel an orbit to a copy of the wrong
      // vertex, moving triangle corners. The outer loop collects again, so
      // skipping it loses nothing.
      if (!IsDuplicated(i)) continue;
      DedupeEdge(i);
      numFlagged++;
    }

    if (numFlagged == 0) break;

#ifdef MANIFOLD_DEBUG
    if (ManifoldParams().verbose >= 2) {
      std::cout << "found " << numFlagged << " duplicate edges to split"
                << std::endl;
    }
#endif
  }
}
}  // namespace manifold
