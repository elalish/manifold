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

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "manifold/common.h"

namespace manifold {

struct EdgeM {
  int v0, v1;
  int mult = 1;
};

double SignedArea(const SimplePolygon& loop);
double TotalSignedArea(const Polygons& polys);
int PointWinding(vec2 p, const Polygons& paths);
// About 1e4 ulps of L, between 1.4 and 2.7 times CleanupLength(L). The
// Boolean and the fill rule do not use it. Simplify uses it as the lower limit
// of its tolerance. Offset uses it for edges too short to have a direction,
// for straight corners and as a margin near a collapse. DecomposeByContainment
// uses it to decide whether a hole that touches an outline is inside it.
double EpsilonFromScale(double L, int k_budget = 1000);

enum class WindRule {
  Add,
  Intersect,
  EvenOdd,
  NonZero,
};

struct OverlapResult {
  std::vector<vec2> verts;
  std::vector<EdgeM> edges;
  // The grid point of each input vertex. The grid points are the first
  // vertices of `verts`, and the crossings follow them.
  std::vector<int> inputVert2Grid;
  // Counts of work, which only the tests of the cost read. From the first
  // arrangement: the pairs of edges that its search looked at, the spans that
  // the walks of the winding looked at, the ones of them that took an exact
  // product, and how many times it cut its strips. From the cleanup: the
  // pairs of edges that its search looked at, and the pairs that it kept in
  // its list.
  struct Cost {
    size_t pairsSeen = 0, walkSeen = 0, walkTested = 0, stripsCut = 0;
    size_t snapSeen = 0, snapKept = 0;
  } cost;
};

// The exact arrangement of the edges, and the pieces that bound the fill.
// The edges must close, as the edges of contours do: at each grid point, the
// multiplicities of the edges that end there add up to those of the edges
// that start there. Vertices that round to one grid point count as one. Only
// a build with asserts checks this.
// Vertices, edges, crossings and pieces are counted in `int`: the input and
// its arrangement must have fewer than 2^31 of each, and its edges fewer than
// 2^31 parts in the strips of the search (about 2^28 slanted edges). Nothing
// checks this.
// The vertices must be finite. Nothing here checks this: a caller must.
OverlapResult Arrange2D(const std::vector<vec2>& verts,
                        const std::vector<EdgeM>& edges, WindRule rule);
// Every piece of the arrangement, with the winding number on its right. The
// winding number on its left is right + mult.
struct WoundEdge {
  int v0, v1, mult, right;
};
struct Windings2D {
  std::vector<vec2> verts;
  std::vector<WoundEdge> edges;
};
// The exact arrangement of the edges, with all of its pieces, then the cleanup
// with this length, as in ArrangeAndClean2D. The pieces close as well, so they
// can go through it with their multiplicities. No cleanup if it's zero.
Windings2D ArrangeWindings2D(const std::vector<vec2>& verts,
                             const std::vector<EdgeM>& edges, double length);
// The length of the cleanup, for the largest coordinate of an operation's
// input: what is nearer than this is joined. It is the finest precision of the
// 3D Boolean.
inline double CleanupLength(double scale) {
  return kMinRelativePrecision * scale;
}
// The least CleanupLength of the scales that share a power of two with
// `scale`. An operation records it for its result, so results of nearby scales
// compare equal. Zero for a scale that is not finite, and for one below about
// 2.7e-312, where the length is too small for a double.
inline double CleanupLengthFloor(double scale) {
  if (!std::isfinite(scale)) return 0;
  int exponent;
  std::frexp(scale, &exponent);
  return CleanupLength(std::ldexp(0.5, exponent));
}
// Arrange2D, then the cleanup: where the result has a vertex within `length`
// of another vertex, or of an edge that it is not an end of, joins them and
// arranges once more. A `length` below zero is CleanupLength of the largest
// coordinate, and one of zero gives what Arrange2D gives. `inputVert2Grid` is
// that of the last arrangement, so after a join it is not for the input.
// `*joined`, if given, is whether the cleanup joined anything. The length can
// be any finite number, however much larger than the input. One that is not
// finite gives an empty result. The vertices must be finite, as for
// Arrange2D. The fill rule in boolean2.cpp, which calls this, checks that
// first and gives an empty result for others.
//
// The guarantee: a point further than two lengths from the boundary of the
// exact result is inside this result if and only if it is inside the exact
// one. An end of an edge moves by one length at most, and a vertex put into
// an edge moves the edge by one more.
//
// The cleanup runs once, and the second arrangement is not checked again. So
// the result can still hold a vertex within `length` of an edge or of another
// vertex, in two ways. A join moves edges by up to `length`, which can put
// one next to a vertex that was further away before. And two vertices closer
// than `length` can become two different vertices, up to two lengths apart,
// when an earlier vertex that stays is within `length` of only one of them.
// Both are valid results, and the next operation may join them. The result
// can also hold a vertex on a straight edge, where another edge touched or
// crossed it, and in rare cases features about a grid step in size, from the
// second arrangement's own rounded crossings.
OverlapResult ArrangeAndClean2D(const std::vector<vec2>& verts,
                                const std::vector<EdgeM>& edges, WindRule rule,
                                double length = -1, bool* joined = nullptr);

std::pair<std::vector<vec2>, std::vector<EdgeM>> PolygonsToInput(
    const Polygons& polys);
Polygons OutEdgesToPolygons(const std::vector<vec2>& verts,
                            const std::vector<EdgeM>& edges);

// Regularize one polygon set under `rule`, which decides how the input's own
// winding is read: Positive (Add), EvenOdd, or NonZero. The output is
// normal-oriented and positive, so this is the only place the rule is visible.
// No default: every caller states which rule it wants, since only CrossSection
// construction has a reason to pick anything but Add. Fill-rule application,
// not tolerance decimation.
Polygons ApplyFillRule(const Polygons& polys, WindRule rule);
// CleanupLengthFloor of the largest coordinate of both.
double CleanupLengthFloor(const Polygons& a, const Polygons& b);
// `aCleaned` and `bCleaned` are the CleanupLengthFloor of the operation that
// made `a` and `b`, or zero if they are not the output of one. See Boolean2D in
// boolean2.cpp.
Polygons Boolean2D(const Polygons& a, const Polygons& b, OpType op,
                   double aCleaned = 0, double bCleaned = 0);

// Polygon offset backing CrossSection::Offset.
Polygons Offset(const Polygons& in, double delta, JoinType jt,
                double miterLimit = 2.0, const CircularQuality& quality = {});

// Group regularized simple loops into outer-ring components with their
// directly contained holes, backing CrossSection::Decompose.
std::vector<Polygons> DecomposeByContainment(const Polygons& polys);

}  // namespace manifold
