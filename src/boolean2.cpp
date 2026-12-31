// Copyright 2026 The Manifold Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Polygons-typed API over the Boolean2 arrangement pipeline.

#include "boolean2.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "manifold/optional_assert.h"

namespace manifold {

namespace {

bool AllFinite(const Polygons& polys) {
  for (const auto& loop : polys) {
    for (const vec2& v : loop) {
      if (!la::all(la::isfinite(v))) return false;
    }
  }
  return true;
}

void AccumulateBounds(const Polygons& polys, Rect& box) {
  for (const auto& loop : polys) {
    for (const vec2& v : loop) {
      box.Union(v);
    }
  }
}

// Classify the CCW turn from `ref` to `dir` for deterministic polar ordering.
// Group 0 is (0, pi], group 1 is (pi, 2pi), and group 2 is the zero turn.
// A zero turn is ordered last so loop tracing does not immediately reverse
// over the incoming edge when any positive turn is available.
int CcwTurnGroup(vec2 ref, vec2 dir) {
  const double cross = la::cross(ref, dir);
  if (cross > 0) return 0;
  if (cross < 0) return 1;
  return la::dot(ref, dir) < 0 ? 0 : 2;
}

// Order outgoing candidates for loop extraction by the smallest positive CCW
// turn from the reverse incoming direction. Collinear ties prefer the nearer
// endpoint, then stable edge id, so extraction is deterministic.
bool CcwTurnLess(vec2 ref, vec2 a, int edgeA, vec2 b, int edgeB) {
  const int groupA = CcwTurnGroup(ref, a);
  const int groupB = CcwTurnGroup(ref, b);
  if (groupA != groupB) return groupA < groupB;

  const double cross = la::cross(a, b);
  if (cross != 0) return cross > 0;

  const double dist2A = la::dot(a, a);
  const double dist2B = la::dot(b, b);
  if (dist2A != dist2B) return dist2A < dist2B;
  return edgeA < edgeB;
}

void PushLoopIfNondegenerate(const std::vector<vec2>& verts, const int* begin,
                             const int* end, Polygons& polys) {
  if (end - begin >= 3) {
    SimplePolygon loop;
    loop.reserve(end - begin);
    for (const int* v = begin; v != end; ++v) loop.push_back(verts[*v]);
    polys.push_back(std::move(loop));
  }
}

// loopVerts is a scratch buffer, consumed.
void PushSimpleLoops(const std::vector<vec2>& verts,
                     std::vector<int>& loopVerts, Polygons& polys,
                     std::vector<int>& positions) {
  // positions is a shared scratch buffer mapping vertex IDs to active-path
  // indices, or -1 if absent.
  // Each input occurrence enters and leaves the active path at most once.
  size_t size = 0;
  for (size_t read = 0; read < loopVerts.size(); ++read) {
    const int vertex = loopVerts[read];
    const int previous = positions[vertex];
    if (previous < 0) {
      positions[vertex] = static_cast<int>(size);
      loopVerts[size++] = vertex;
      continue;
    }
    PushLoopIfNondegenerate(verts, loopVerts.data() + previous,
                            loopVerts.data() + size, polys);
    for (size_t i = previous + 1; i < size; ++i) positions[loopVerts[i]] = -1;
    size = previous + 1;
  }
  loopVerts.resize(size);
  // Reset remaining entries to empty the shared table for the next contour.
  for (int vertex : loopVerts) positions[vertex] = -1;
  PushLoopIfNondegenerate(verts, loopVerts.data(),
                          loopVerts.data() + loopVerts.size(), polys);
}

void AppendInput(const Polygons& polys, int mult, std::vector<vec2>& verts,
                 std::vector<EdgeM>& edges) {
  for (const auto& loop : polys) {
    if (loop.size() < 3) continue;
    const int base = static_cast<int>(verts.size());
    const int n = static_cast<int>(loop.size());
    verts.insert(verts.end(), loop.begin(), loop.end());
    edges.resize(edges.size() + n);
    EdgeM* to = edges.data() + edges.size() - n;
    for (int i = 0; i < n; ++i) to[i] = {base + i, base + i + 1, mult};
    to[n - 1].v1 = base;  // the last edge closes the contour
  }
}

// `bSign` is +1 for Add/Intersect-style accumulation and -1 for Subtract.
// `length` and `joined` are those of ArrangeAndClean2D.
Polygons ApplyFillRule(const Polygons& a, const Polygons& b, int bSign,
                       WindRule rule, double length = -1,
                       bool* joined = nullptr) {
  DEBUG_ASSERT(bSign == 1 || bSign == -1, logicErr,
               "Boolean2 input multiplicity must be +/-1");
  if (!AllFinite(a) || !AllFinite(b)) return {};

  std::vector<vec2> verts;
  std::vector<EdgeM> edges;
  size_t numVert = 0;
  for (const Polygons* polys : {&a, &b})
    for (const auto& loop : *polys) numVert += loop.size();
  verts.reserve(numVert);
  edges.reserve(numVert);
  AppendInput(a, 1, verts, edges);
  AppendInput(b, bSign, verts, edges);
  if (verts.empty()) return {};

  const OverlapResult r = ArrangeAndClean2D(verts, edges, rule, length, joined);
  return OutEdgesToPolygons(r.verts, r.edges);
}

}  // namespace

// Flatten manifold::Polygons into the lower-level (verts, edges) input.
// Each loop becomes a sequence of edges with mult=+1.
std::pair<std::vector<vec2>, std::vector<EdgeM>> PolygonsToInput(
    const Polygons& polys) {
  std::vector<vec2> verts;
  std::vector<EdgeM> edges;
  AppendInput(polys, 1, verts, edges);
  return {std::move(verts), std::move(edges)};
}

// Walk retained directed sub-edges into regularized polygon loops.
Polygons OutEdgesToPolygons(const std::vector<vec2>& verts,
                            const std::vector<EdgeM>& edges) {
  const int nE = static_cast<int>(edges.size());
  const int nV = static_cast<int>(verts.size());
  // The edges that leave vertex v, in increasing order, are outgoing[first[v]]
  // up to outgoing[first[v + 1]]. The next-pointer loop scans each list with
  // deterministic cross/dot comparisons.
  // While the edges are counted and placed, entry v + 1 of `first` is where
  // the next one of vertex v goes, which ends as the start of vertex v + 1.
  std::vector<int> first(nV + 2, 0), outgoing(nE);
  for (const EdgeM& e : edges) ++first[e.v0 + 2];
  for (int v = 1; v <= nV; ++v) first[v + 1] += first[v];
  for (int i = 0; i < nE; ++i) outgoing[first[edges[i].v0 + 1]++] = i;
  std::vector<bool> visited(nE, false);
  std::vector<int> positions(verts.size(), -1);
  Polygons polys;
  std::vector<int> loopVerts;
  loopVerts.reserve(nE);
  for (int start = 0; start < nE; ++start) {
    if (visited[start]) continue;
    const int startV = edges[start].v0;
    loopVerts.clear();
    int cur = start;
    bool closed = false;
    while (cur >= 0 && !visited[cur]) {
      visited[cur] = true;
      loopVerts.push_back(edges[cur].v0);
      const int destV = edges[cur].v1;
      // The next-pointer scan skips visited edges (including `start`), so
      // detect closure by the walk reaching startV rather than by re-selecting
      // the start edge as `next`.
      if (destV == startV) {
        closed = true;
        break;
      }
      if (destV < 0 || destV >= nV || first[destV] == first[destV + 1]) {
        cur = -1;
        break;
      }
      // Continue with the smallest positive clockwise turn from the reverse
      // incoming edge. The filled region lies to the left of each edge, so at
      // a vertex where two regions touch, this turn stays on the region the
      // walk is tracing, and regions that touch only at points become separate
      // loops. A walk can still reach a vertex twice, as where a hole touches
      // its outer contour, and PushSimpleLoops splits it into simple loops
      // there. Negating y turns clockwise order into the counterclockwise
      // order that CcwTurnLess compares.
      const vec2 vp = verts[destV];
      const vec2 back = verts[edges[cur].v0] - vp;
      const vec2 ref(back.x, -back.y);
      int next = -1;
      vec2 bestDir(0, 0);
      for (int k = first[destV]; k < first[destV + 1]; ++k) {
        const int e = outgoing[k];
        if (visited[e]) continue;
        const vec2 out = verts[edges[e].v1] - vp;
        const vec2 d(out.x, -out.y);
        if (next < 0 || CcwTurnLess(ref, d, e, bestDir, next)) {
          next = e;
          bestDir = d;
        }
      }
      cur = next;
    }
    if (!closed) {
      DEBUG_ASSERT(false, logicErr,
                   "retained directed edges must form closed walks");
      continue;
    }
    if (loopVerts.size() >= 3) {
      PushSimpleLoops(verts, loopVerts, polys, positions);
    }
  }
  return polys;
}

// Apply a winding rule to one polygon set. This is fill-rule application - what
// construction and Offset use to resolve self-intersections - as opposed to
// CrossSection::Simplify, which decimates at a user-designated tolerance.
Polygons ApplyFillRule(const Polygons& polys, WindRule rule) {
  return ApplyFillRule(polys, {}, 1, rule);
}

namespace {
// True when the boxes are more than `gap` apart in x or y.
bool Apart(const Rect& a, const Rect& b, double gap) {
  return a.max.x + gap < b.min.x || b.max.x + gap < a.min.x ||
         a.max.y + gap < b.min.y || b.max.y + gap < a.min.y;
}
}  // namespace

double CleanupLengthFloor(const Polygons& a, const Polygons& b) {
  Rect box;
  AccumulateBounds(a, box);
  AccumulateBounds(b, box);
  return CleanupLengthFloor(box.Scale());
}

// Binary boolean over one combined edge set; Subtract flips B's multiplicity.
//
// A contour whose box is more than the cleanup's length from the other
// operand's box can neither meet the other operand nor be joined to it by the
// cleanup. If its own operand is the output of an operation that cleaned at
// half this operation's length or more (`aCleaned`, `bCleaned`, which are
// rounded down to a power of two, as is the length they are compared with),
// its contours do not overlap one another. Boolean2D copies or drops such
// contours without arranging them. A copy keeps what the arrangement might
// have joined: a feature between half the length and the length, or a vertex
// that one cleanup left near an edge. Within the length both results are
// valid.
//
// If the cleanup joins anything in the contours that are arranged, it can move
// an edge across a copied contour of the same operand, so Boolean2D then
// arranges all contours.
Polygons Boolean2D(const Polygons& a, const Polygons& b, OpType op,
                   double aCleaned, double bCleaned) {
  const int bSign = op == OpType::Subtract ? -1 : 1;
  const WindRule rule =
      op == OpType::Intersect ? WindRule::Intersect : WindRule::Add;
  Rect boundsA, boundsB;
  AccumulateBounds(a, boundsA);
  AccumulateBounds(b, boundsB);
  if (!boundsA.IsFinite() || !boundsB.IsFinite())
    return ApplyFillRule(a, b, bSign, rule);
  const double scale = std::max(boundsA.Scale(), boundsB.Scale());
  const double gap = CleanupLength(scale);
  if (op == OpType::Intersect && Apart(boundsA, boundsB, gap)) return {};
  // A length of zero says nothing: it is also what an operand has that no
  // operation cleaned.
  const double needed = CleanupLengthFloor(scale);
  const bool aIsClean = needed > 0 && aCleaned >= needed;
  const bool bIsClean = needed > 0 && bCleaned >= needed;
  if (!aIsClean && !bIsClean) return ApplyFillRule(a, b, bSign, rule);

  enum Route : uint8_t { kArrange, kDrop, kCopy };
  // `keep` is whether the result includes contours outside `other`. Returns
  // whether any contour skips the arrangement.
  auto routeAll = [&](const Polygons& polys, const Rect& other, bool isClean,
                      bool keep, std::vector<Route>& routes) {
    routes.assign(polys.size(), kArrange);
    if (!isClean) return false;
    bool any = false;
    for (size_t i = 0; i < polys.size(); ++i) {
      Rect box;
      for (const vec2& v : polys[i]) box.Union(v);
      if (!Apart(box, other, gap)) continue;
      routes[i] = keep ? kCopy : kDrop;
      any = true;
    }
    return any;
  };
  std::vector<Route> routesA, routesB;
  const bool skippedA =
      routeAll(a, boundsB, aIsClean, op != OpType::Intersect, routesA);
  const bool skippedB =
      routeAll(b, boundsA, bIsClean, op == OpType::Add, routesB);
  if (!skippedA && !skippedB) return ApplyFillRule(a, b, bSign, rule);
  // The bounds ignore NaN coordinates, so check for them before copying
  // contours.
  if (!AllFinite(a) || !AllFinite(b)) return {};

  // The output is the copies from `a`, the arranged contours, then the copies
  // from `b`.
  Polygons out, arrangedA, arrangedB, copiedB;
  for (size_t i = 0; i < a.size(); ++i) {
    if (routesA[i] == kArrange) arrangedA.push_back(a[i]);
    if (routesA[i] == kCopy) out.push_back(a[i]);
  }
  for (size_t i = 0; i < b.size(); ++i) {
    if (routesB[i] == kArrange) arrangedB.push_back(b[i]);
    if (routesB[i] == kCopy) copiedB.push_back(b[i]);
  }
  // The fill rule outputs nothing under Subtract when no contour of `a` is
  // left, and under Intersect when either operand has none left.
  const bool arrange = op == OpType::Add
                           ? !arrangedA.empty() || !arrangedB.empty()
                           : !arrangedA.empty() &&
                                 (op == OpType::Subtract || !arrangedB.empty());
  if (arrange) {
    bool joined = false;
    Polygons filled =
        ApplyFillRule(arrangedA, arrangedB, bSign, rule, gap, &joined);
    if (joined && (!out.empty() || !copiedB.empty()))
      return ApplyFillRule(a, b, bSign, rule);
    out.insert(out.end(), std::make_move_iterator(filled.begin()),
               std::make_move_iterator(filled.end()));
  }
  out.insert(out.end(), std::make_move_iterator(copiedB.begin()),
             std::make_move_iterator(copiedB.end()));
  return out;
}

// The signed area of a closed loop. It subtracts one vertex before it
// multiplies, so that the products are of the size of the loop.
double SignedArea(const SimplePolygon& loop) {
  if (loop.size() < 3) return 0.0;
  const auto& r = loop[0];
  double sum = 0.0;
  for (size_t i = 0; i < loop.size(); ++i) {
    const auto& a = loop[i];
    const auto& b = loop[(i + 1) % loop.size()];
    sum += la::cross(a - r, b - r);
  }
  return 0.5 * sum;
}

double TotalSignedArea(const Polygons& polys) {
  double total = 0.0;
  for (const auto& loop : polys) total += SignedArea(loop);
  return total;
}

// A tolerance for the scale L: Smith's bound for a length rounded up to a
// power of two, times the caller's budget of adjustments.
double EpsilonFromScale(double L, int k_budget) {
  constexpr double kU = 1.110223024625156540423631668e-16;
  constexpr double kAlphaCoeff = 12.37;
  if (L <= 0) return 0;
  int expBits;
  std::frexp(L, &expBits);
  return std::ldexp((k_budget + 1) * kAlphaCoeff * kU, expBits);
}

}  // namespace manifold
