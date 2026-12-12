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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../src/boolean2.h"
#include "manifold/common.h"
#include "manifold/cross_section.h"
#include "manifold/manifold.h"
#include "test.h"

using namespace manifold;

namespace {

SimplePolygon RandomTopologicalRing(int n, uint64_t seed) {
  // std::mt19937_64 is portable, but std::uniform_real_distribution and
  // std::shuffle are not, and std::cos/std::sin vary by a ULP across libm
  // implementations. Build the ring from raw engine output with portable
  // integer/float arithmetic only, so the points are bit-identical on every
  // platform; with boolean2's exact predicates the resulting topology is then
  // portable too.
  std::mt19937_64 rng(seed);
  auto unit = [&rng]() {
    return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
  };
  std::vector<vec2> verts(n);
  for (int i = 0; i < n; ++i) verts[i] = {unit(), unit()};

  std::vector<int> order(n);
  for (int i = 0; i < n; ++i) order[i] = i;
  for (int i = n - 1; i > 0; --i) {
    const int j = static_cast<int>(rng() % static_cast<uint64_t>(i + 1));
    std::swap(order[i], order[j]);
  }

  SimplePolygon ring;
  ring.reserve(n);
  for (int i : order) ring.push_back(verts[i]);
  return ring;
}

template <typename Edge>
std::map<int, int> ComputeBalance(const std::vector<Edge>& edges) {
  std::map<int, int> balance;
  for (const auto& edge : edges) {
    balance[edge.v0] += edge.mult;
    balance[edge.v1] -= edge.mult;
  }
  return balance;
}

// The predicates below are an independent oracle for validating engine
// output, deliberately not reusing the engine's IntersectSegments (that
// would be circular) or the house CCW (whose zero band normalizes by the
// longer edge from p0, not by perpendicular distance). Each uses an exact
// distance-from-line band: |cross(d, p - a)| <= eps * |d|. They run only on
// retained engine output, where the validator has already rejected eps-zero
// edges, so |b - a| > eps holds and the band is well-defined - this is not a
// general collinearity test for sub-eps segments.
bool ValidVertId(int v, const std::vector<vec2>& verts) {
  return 0 <= v && v < static_cast<int>(verts.size());
}

bool PointsCollinearWithinEps(vec2 a, vec2 b, vec2 p, double eps) {
  const vec2 d = b - a;
  const double len2 = dot(d, d);
  if (len2 == 0.0) return false;
  return std::fabs(la::cross(d, p - a)) <= eps * la::length(d);
}

bool SegmentsHavePositiveCollinearOverlap(vec2 a0, vec2 a1, vec2 b0, vec2 b1,
                                          double eps) {
  if (!PointsCollinearWithinEps(a0, a1, b0, eps) ||
      !PointsCollinearWithinEps(a0, a1, b1, eps)) {
    return false;
  }
  const vec2 spread = la::abs(a1 - a0);
  const int axis = spread.x >= spread.y ? 0 : 1;
  const double aMin = std::min(Coord(a0, axis), Coord(a1, axis));
  const double aMax = std::max(Coord(a0, axis), Coord(a1, axis));
  const double bMin = std::min(Coord(b0, axis), Coord(b1, axis));
  const double bMax = std::max(Coord(b0, axis), Coord(b1, axis));
  return std::min(aMax, bMax) - std::max(aMin, bMin) > eps;
}

int StrictSide(vec2 a, vec2 b, vec2 p, double eps) {
  const vec2 d = b - a;
  const double threshold = eps * la::length(d);
  const double area = la::cross(d, p - a);
  return (area > threshold) - (area < -threshold);
}

bool SegmentsHaveStrictCrossing(vec2 a0, vec2 a1, vec2 b0, vec2 b1,
                                double eps) {
  const int b0Side = StrictSide(a0, a1, b0, eps);
  const int b1Side = StrictSide(a0, a1, b1, eps);
  const int a0Side = StrictSide(b0, b1, a0, eps);
  const int a1Side = StrictSide(b0, b1, a1, eps);
  return b0Side * b1Side < 0 && a0Side * a1Side < 0;
}

bool PointInSegmentInteriorBand(vec2 p, vec2 a, vec2 b, double eps) {
  const vec2 d = b - a;
  const double len2 = dot(d, d);
  if (len2 == 0.0) return false;
  const double along = dot(p - a, d);
  if (along <= 0.0 || along >= len2) return false;
  return std::fabs(la::cross(d, p - a)) <= eps * la::length(d);
}

// Independent oracle for the arrangement RemoveOverlaps2D retains - its
// predicates are not reused from the engine, so it can't rubber-stamp a bug.
// Checks: retained verts finite; merged input verts >eps apart while
// constructed intersection verts (id >= numMergedVerts) need only be exactly
// distinct - eps quantization applies to input features, not constructed
// points; edges valid and non-degenerate (non-eps-zero between input verts);
// edge balance conserved (per-vertex signed multiplicity matches the input's,
// zero for introduced verts); no two non-adjacent edges strictly cross.
::testing::AssertionResult CheckRetainedGraphValidity(
    const OverlapResult& result, const std::vector<EdgeM>& inputEdges,
    const std::vector<int>& inputVert2Merged, int numMergedVerts, double eps) {
  auto fail = [](const std::string& msg) {
    return ::testing::AssertionFailure() << msg;
  };

  for (int v = 0; v < static_cast<int>(result.verts.size()); ++v) {
    if (!la::all(la::isfinite(result.verts[v]))) {
      std::ostringstream out;
      out << "non-finite retained vertex " << v << " = (" << result.verts[v].x
          << ", " << result.verts[v].y << ")";
      return fail(out.str());
    }
  }

  const double eps2 = eps * eps;
  for (int a = 0; a < static_cast<int>(result.verts.size()); ++a) {
    for (int b = a + 1; b < static_cast<int>(result.verts.size()); ++b) {
      const vec2 d = result.verts[b] - result.verts[a];
      if (b < numMergedVerts && dot(d, d) <= eps2) {
        std::ostringstream out;
        out << "retained input vertices " << a << " and " << b
            << " remain within epsilon";
        return fail(out.str());
      }
      if (result.verts[a] == result.verts[b]) {
        std::ostringstream out;
        out << "retained vertices " << a << " and " << b
            << " have identical coordinates";
        return fail(out.str());
      }
    }
  }

  for (int i = 0; i < static_cast<int>(result.edges.size()); ++i) {
    const auto& edge = result.edges[i];
    if (!ValidVertId(edge.v0, result.verts) ||
        !ValidVertId(edge.v1, result.verts)) {
      std::ostringstream out;
      out << "retained edge " << i << " has invalid verts " << edge.v0 << " -> "
          << edge.v1;
      return fail(out.str());
    }
    const vec2 edgeVec = result.verts[edge.v1] - result.verts[edge.v0];
    const bool inputEdgeVerts =
        edge.v0 < numMergedVerts && edge.v1 < numMergedVerts;
    if (inputEdgeVerts ? dot(edgeVec, edgeVec) <= eps2
                       : result.verts[edge.v0] == result.verts[edge.v1]) {
      std::ostringstream out;
      out << "retained edge " << i << " is degenerate: " << edge.v0 << " -> "
          << edge.v1;
      return fail(out.str());
    }
  }

  std::vector<EdgeM> remapped;
  remapped.reserve(inputEdges.size());
  for (const auto& edge : inputEdges) {
    if (edge.v0 < 0 || edge.v0 >= static_cast<int>(inputVert2Merged.size()) ||
        edge.v1 < 0 || edge.v1 >= static_cast<int>(inputVert2Merged.size())) {
      std::ostringstream out;
      out << "input edge has verts outside inputVert2Merged: " << edge.v0
          << " -> " << edge.v1;
      return fail(out.str());
    }
    const int a = inputVert2Merged[edge.v0];
    const int b = inputVert2Merged[edge.v1];
    if (a != b) remapped.push_back({a, b, edge.mult});
  }

  const auto expected = ComputeBalance(remapped);
  const auto actual = ComputeBalance(result.edges);
  for (const auto& [v, actualBalance] : actual) {
    if (v < 0 || v >= static_cast<int>(result.verts.size())) {
      std::ostringstream out;
      out << "retained balance references invalid vertex " << v;
      return fail(out.str());
    }
    (void)actualBalance;
  }
  for (int v = 0; v < static_cast<int>(result.verts.size()); ++v) {
    const int expectedBalance =
        expected.count(v) ? expected.find(v)->second : 0;
    const int actualBalance = actual.count(v) ? actual.find(v)->second : 0;
    const int target = (v < numMergedVerts) ? expectedBalance : 0;
    if (actualBalance != target) {
      std::ostringstream out;
      out << "retained balance mismatch at vertex " << v << ": expected "
          << target << ", got " << actualBalance;
      return fail(out.str());
    }
  }

  for (int i = 0; i < static_cast<int>(result.edges.size()); ++i) {
    const auto& a = result.edges[i];
    for (int j = i + 1; j < static_cast<int>(result.edges.size()); ++j) {
      const auto& b = result.edges[j];
      if (a.v0 == b.v0 || a.v0 == b.v1 || a.v1 == b.v0 || a.v1 == b.v1) {
        continue;
      }
      const vec2 a0 = result.verts[a.v0];
      const vec2 a1 = result.verts[a.v1];
      const vec2 b0 = result.verts[b.v0];
      const vec2 b1 = result.verts[b.v1];
      if (SegmentsHaveStrictCrossing(a0, a1, b0, b1, eps)) {
        std::ostringstream out;
        out << "retained edges " << i << " and " << j
            << " still have a strict crossing";
        return fail(out.str());
      }
      // Boundary chains involving constructed verts may legitimately run
      // parallel within eps of each other (thin faces and winding
      // staircases the eps snap used to fuse), so the eps-band collinearity
      // check applies to input-vert edges only; for constructed-vert pairs
      // flag construction-noise-scale coincidence - the double-cover
      // signature - via the alpha bound.
      const bool inputPair = a.v0 < numMergedVerts && a.v1 < numMergedVerts &&
                             b.v0 < numMergedVerts && b.v1 < numMergedVerts;
      const double collinearBand =
          inputPair
              ? eps
              : EpsilonFromScale(
                    std::max({std::fabs(a0.x), std::fabs(a0.y), std::fabs(a1.x),
                              std::fabs(a1.y), std::fabs(b0.x), std::fabs(b0.y),
                              std::fabs(b1.x), std::fabs(b1.y)}),
                    0);
      if (SegmentsHavePositiveCollinearOverlap(a0, a1, b0, b1, collinearBand)) {
        std::ostringstream out;
        out << "retained edges " << i << " and " << j
            << " still have positive collinear overlap";
        return fail(out.str());
      }
    }
  }

  // Constructed verts (id >= numMergedVerts) may sit within eps of an edge
  // they don't constructionally lie on; only input verts are attached at eps.
  for (int e = 0; e < static_cast<int>(result.edges.size()); ++e) {
    const auto& edge = result.edges[e];
    const vec2 a = result.verts[edge.v0];
    const vec2 b = result.verts[edge.v1];
    for (int v = 0;
         v < numMergedVerts && v < static_cast<int>(result.verts.size()); ++v) {
      if (v == edge.v0 || v == edge.v1) continue;
      if (PointInSegmentInteriorBand(result.verts[v], a, b, eps)) {
        std::ostringstream out;
        out << "retained input vertex " << v
            << " lies in the interior band of edge " << e << " (" << edge.v0
            << " -> " << edge.v1 << ")";
        return fail(out.str());
      }
    }
  }

  return ::testing::AssertionSuccess();
}

std::vector<EdgeM> EdgesFromOverlapResult(const OverlapResult& result) {
  std::vector<EdgeM> edges;
  edges.reserve(result.edges.size());
  for (const auto& edge : result.edges) {
    edges.push_back({edge.v0, edge.v1, edge.mult});
  }
  return edges;
}

OverlapResult CleanupPassLikeIterate(const OverlapResult& result, double eps) {
  return RemoveOverlaps2D(result.verts, EdgesFromOverlapResult(result), eps,
                          /*debug=*/false, WindRule::Add);
}

// Determinism/idempotence check: two arrangements equal up to eps-quantization,
// comparing sorted per-edge keys (endpoints rounded to eps*0.01 and canonically
// ordered, with signed multiplicity).
void ExpectSameFingerprint(const OverlapResult& a, const OverlapResult& b,
                           double eps) {
  using Fingerprint =
      std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int>>;
  auto fingerprint = [eps](const OverlapResult& r) {
    const double quantum = eps * 0.01;
    auto q = [quantum](double x) {
      return static_cast<int64_t>(std::round(x / quantum));
    };
    Fingerprint fp;
    fp.reserve(r.edges.size());
    for (const auto& edge : r.edges) {
      vec2 p0 = r.verts[edge.v0];
      vec2 p1 = r.verts[edge.v1];
      auto k0 = std::make_pair(q(p0.x), q(p0.y));
      auto k1 = std::make_pair(q(p1.x), q(p1.y));
      int mult = edge.mult;
      if (k1 < k0) {
        std::swap(k0, k1);
        mult = -mult;
      }
      fp.emplace_back(k0.first, k0.second, k1.first, k1.second, mult);
    }
    manifold::stable_sort(fp.begin(), fp.end());
    return fp;
  };

  const auto fpA = fingerprint(a);
  const auto fpB = fingerprint(b);
  EXPECT_EQ(fpA, fpB) << "fingerprints differ: lhs edges=" << a.edges.size()
                      << " rhs edges=" << b.edges.size();
}

std::pair<std::vector<vec2>, std::vector<EdgeM>> CombinedInput(
    const Polygons& a, const Polygons& b, int bMult) {
  auto [verts, edges] = PolygonsToInput(a);
  auto [bVerts, bEdges] = PolygonsToInput(b);
  const int base = static_cast<int>(verts.size());
  verts.insert(verts.end(), bVerts.begin(), bVerts.end());
  for (auto edge : bEdges) {
    edge.v0 += base;
    edge.v1 += base;
    edge.mult *= bMult;
    edges.push_back(edge);
  }
  return {std::move(verts), std::move(edges)};
}

}  // namespace

// Constructed verts may sit closer than eps only around a genuinely sub-eps
// crossing tangle. Inputs whose features are all far above eps must not
// silently acquire sub-eps output verts.
TEST(CrossSectionComplex, CleanInputsKeepEpsSeparatedVerts) {
  const Polygons a = {{{0., 0.}, {4., 0.}, {4., 4.}, {0., 4.}}};
  const Polygons b = {{{2., 2.}, {6., 2.}, {6., 6.}, {2., 6.}}};
  const double eps = InferEps(a, b);
  const Polygons out = Boolean2D(a, b, OpType::Add);
  const double eps2 = eps * eps;
  std::vector<vec2> outVerts;
  for (const auto& loop : out) {
    for (const vec2& v : loop) outVerts.push_back(v);
  }
  ASSERT_GT(outVerts.size(), 0u);
  for (size_t i = 0; i < outVerts.size(); ++i) {
    for (size_t j = i + 1; j < outVerts.size(); ++j) {
      const vec2 d = outVerts[j] - outVerts[i];
      EXPECT_GT(dot(d, d), eps2) << "clean union produced verts " << i
                                 << " and " << j << " within eps";
    }
  }
}

// Edge balance at a vertex is the signed sum of incident edge multiplicities
// (outgoing minus incoming); a valid arrangement conserves it. Asserts
// RemoveOverlaps2D does so through a boolean Add on a hard mixed-scale input
// (1e-6 alongside 1024). Replicated inline (CheckRetainedGraphValidity isn't
// public).
TEST(CrossSectionComplex, RemoveOverlaps2DTopologyMixedScale) {
  // Inputs A and B exactly as the BooleanRobustness fuzz target
  // constructs them from the counterexample raw polygons. The
  // topology check is on the OUTPUT of the boolean Add, not the
  // raw inputs.
  const Polygons polysA = {
      {{-1e-6, 1e-6}, {-1e-6, -1e-6}, {-0.0, 0.0}, {1.0, 1024.0}},
      {{1024.0, 1024.0}, {1.0, 1.0}, {1e-6, -1e-6}}};
  const Polygons polysB = {
      {{0.0, 1.0},
       {1e-6, 1024.0},
       {-1.0, -1024.0},
       {-0.0, 1024.0},
       {1.0, -1.0}},
      {{-260.66988565137592, -0.0},
       {0.0, -414.46576455279967},
       {-1.0, -1024.0}},
      {{1.0, 1.0}, {-1e-6, -0.0}, {1.0, 1024.0}, {1e-6, 0.0}},
      {{-111.03407576117854, 0.0},
       {560.59976308273758, 2.9313131393310714},
       {-1024.0, 1.0},
       {89.678187020143696, 0.0},
       {1024.0, 1.0}}};
  const CrossSection a(polysA);
  const CrossSection b(polysB);
  const auto result = a + b;
  const auto resultPolys = result.ToPolygons();

  // Run RemoveOverlaps2D on the Boolean's output and check that the
  // per-vertex edge balance is preserved (sum of mult on outgoing
  // minus incoming) for surviving verts, zero for newly-introduced.
  const auto [verts, edges] = manifold::PolygonsToInput(resultPolys);
  if (verts.empty()) GTEST_SKIP() << "Boolean output collapsed to empty";
  const double eps = manifold::InferEps(resultPolys, {});
  const auto overlapResult = manifold::RemoveOverlaps2D(verts, edges, eps);

  std::vector<manifold::EdgeM> remapped;
  for (const auto& edge : edges) {
    const int aIdx = overlapResult.inputVert2Merged[edge.v0];
    const int bIdx = overlapResult.inputVert2Merged[edge.v1];
    if (aIdx != bIdx) remapped.push_back({aIdx, bIdx, edge.mult});
  }
  const auto expected = ComputeBalance(remapped);
  const auto actual = ComputeBalance(overlapResult.edges);
  for (int v = 0; v < static_cast<int>(overlapResult.verts.size()); ++v) {
    const int expectedBalance =
        expected.count(v) ? expected.find(v)->second : 0;
    const int actualBalance = actual.count(v) ? actual.find(v)->second : 0;
    const int target = (v < overlapResult.numMergedVerts) ? expectedBalance : 0;
    EXPECT_EQ(actualBalance, target)
        << "Vertex " << v
        << " edge-balance mismatch after RemoveOverlaps2D on boolean "
        << "Add result: expected=" << target << " actual=" << actualBalance;
  }
}

TEST(CrossSectionComplex, MergeVertsTransitiveChainCanDriftPastEps) {
  const double eps = 1.0;
  const std::vector<vec2> verts = {{0.0, 0.0},  {0.99, 0.0}, {1.98, 0.0},
                                   {2.97, 0.0}, {3.96, 0.0}, {10.0, 0.0},
                                   {20.0, 0.0}};

  const VertexMerge merged = MergeVerts(verts, eps);

  ASSERT_EQ(merged.inputVert2Merged.size(), verts.size());
  ASSERT_EQ(merged.verts.size(), 3);
  for (int i = 0; i < 5; ++i)
    EXPECT_EQ(merged.inputVert2Merged[i], merged.inputVert2Merged[0]);
  EXPECT_NE(merged.inputVert2Merged[5], merged.inputVert2Merged[0]);
  EXPECT_NE(merged.inputVert2Merged[6], merged.inputVert2Merged[0]);

  EXPECT_NEAR(merged.verts[0].x, 1.98, 1e-12);
  EXPECT_NEAR(merged.verts[0].y, 0.0, 1e-12);
  const vec2 endpointDrift = verts.front() - merged.verts[0];
  EXPECT_GT(std::hypot(endpointDrift.x, endpointDrift.y), eps);
}

TEST(CrossSectionComplex, MergeVertsExactDuplicatesMatchSingleCopy) {
  // A chain a - b - c and a lone point d, the chain points copied once each,
  // plus far points so the copies take the sorted sweep (32 or more points).
  const vec2 a(0, 0), b(0.75, 0), c(1.5, 0), d(5, 0);
  std::vector<vec2> single = {a, d, b, c};
  std::vector<vec2> duplicates = {a, d, b, c, b, c, a};
  const std::vector<int> copyOf = {0, 1, 2, 3, 2, 3, 0};
  for (int i = 0; i < 26; ++i) {
    single.push_back({10.0 + 3 * i, 0});
    duplicates.push_back(single.back());
  }
  const VertexMerge once = MergeVerts(single, /*eps=*/1.0);
  const VertexMerge repeated = MergeVerts(duplicates, /*eps=*/1.0);

  EXPECT_EQ(repeated.verts, once.verts);
  for (size_t i = 0; i < duplicates.size(); ++i) {
    const int s = i < copyOf.size() ? copyOf[i] : static_cast<int>(i) - 3;
    EXPECT_EQ(repeated.inputVert2Merged[i], once.inputVert2Merged[s]);
  }
}

TEST(CrossSectionComplex, MergeVertsCopiesWeightTheCentroid) {
  // Chain 0 - 1 - 2 at eps 1.5: one component, represented by the input
  // vertex nearest its centroid. One copy each puts the centroid at x = 1.
  // 30 copies of the origin pull it to x = 3/32, nearest the origin.
  const std::vector<vec2> once = {{0, 0}, {1, 0}, {2, 0}};
  EXPECT_EQ(MergeVerts(once, 1.5).verts, std::vector<vec2>({{1, 0}}));
  std::vector<vec2> weighted(30, vec2(0, 0));
  weighted.push_back({1, 0});
  weighted.push_back({2, 0});
  const VertexMerge merge = MergeVerts(weighted, 1.5);
  EXPECT_EQ(merge.verts, std::vector<vec2>({{0, 0}}));
  EXPECT_EQ(merge.inputVert2Merged, std::vector<int>(weighted.size(), 0));
}

TEST(CrossSectionComplex, MergeVertsJoinsCopiesWithoutNearPairs) {
  const std::vector<vec2> square = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
  std::vector<vec2> copies;
  for (int k = 0; k < 8; ++k)
    copies.insert(copies.end(), square.begin(), square.end());
  const VertexMerge merge = MergeVerts(copies, 1e-6);
  EXPECT_EQ(merge.verts, square);
  for (size_t i = 0; i < copies.size(); ++i)
    EXPECT_EQ(merge.inputVert2Merged[i], merge.inputVert2Merged[i % 4]);
}

TEST(CrossSectionComplex, DuplicateContoursMatchSingleContour) {
  const std::vector<SimplePolygon> contours = {
      {{0, 0}, {2, 0}, {1, 1}},
      {{0, 0}, {3, 0}, {3, 1}, {1, 1}, {1, 3}, {0, 3}},
      {{-2, -1}, {2, -1}, {2, 1}, {-2, 1}},
  };
  for (const SimplePolygon& contour : contours) {
    const Polygons expected = CrossSection(contour).ToPolygons();
    for (const int copies : {2, 17, 2000}) {
      Polygons input(copies, contour);
      EXPECT_EQ(CrossSection(input).ToPolygons(), expected)
          << "copies=" << copies;
    }
  }
}

TEST(CrossSectionComplex, VertexMergeIdempotenceTightCluster) {
  const std::vector<vec2> verts = {{-564.24299726366871, -1.},
                                   {-564.25684749526681, -1.},
                                   {-564.25684749526681, -1.},
                                   {-564.25684749526681, 1.3146737456995536},
                                   {-564.25684749526681, 3.334547678102286},
                                   {-564.25684749526681, 924.18159456764056},
                                   {-564.25684749526681, -5.0212043784034019},
                                   {-564.2434248982521, -3.442978883496882},
                                   {-564.25684749526681, -882.0023276178074},
                                   {-564.25684749526681, -3.0103861859513601},
                                   {-564.25684749526681, -218.03838880073647},
                                   {-560.99098110791851, 1.1654515551817912},
                                   {-564.24548426671515, -361.18598495388369},
                                   {-564.25684749526681, -0.040195183151324976},
                                   {-564.25684749526681, -229.62237726036881},
                                   {-564.24797363468235, -3.4005396935541334},
                                   {-564.25105014358735, -0.37374103257085878},
                                   {-564.25684749526681, 3.993690857296496},
                                   {-564.25684749526681, 1.1420137899457909},
                                   {-564.2650553505373, 210.83410884574982},
                                   {-564.25684749526681, -3.4038895533070526},
                                   {-564.25684749526681, -4.3056143084054153},
                                   {-564.25684749526681, -2.8446598710193314},
                                   {-564.25684749526681, 0.90992952485448519},
                                   {-564.25684749526681, -5.1663919232428848},
                                   {-564.25684749526681, -502.42923749613101},
                                   {-564.25684749526681, -2.3459351240317718},
                                   {-564.2565950636108, 223.16662739130152},
                                   {-564.25684749526681, 810.70082359638945},
                                   {-564.25684749526681, -3.395314716558568},
                                   {-564.25684749526681, 0.055697227037768471},
                                   {-564.25684749526681, -1.6836095819963903}};
  const double eps = std::pow(10.0, -2.0433270966230594);
  const auto m1 = MergeVerts(verts, eps);
  ASSERT_FALSE(m1.verts.empty());
  const auto m2 = MergeVerts(m1.verts, eps);
  EXPECT_EQ(m2.verts.size(), m1.verts.size())
      << "MergeVerts not idempotent: pass1=" << m1.verts.size()
      << " pass2=" << m2.verts.size() << " (n=" << verts.size()
      << ", eps=" << eps << ")";
}

namespace {
// Timed: many verts sharing an x, like the ends of stacked horizontal edges.
void ExpectPairsMerge(const std::vector<vec2>& verts, double eps,
                      int repetitions) {
  for (int i = 0; i < repetitions; ++i) {
    const VertexMerge merged = MergeVerts(verts, eps);
    ASSERT_EQ(merged.verts.size(), verts.size() / 2);
    for (size_t v = 0; v < verts.size(); v += 2) {
      ASSERT_EQ(merged.inputVert2Merged[v], merged.inputVert2Merged[v + 1]);
    }
  }
}
}  // namespace

TEST(CrossSectionComplex, MergeVertsChainAcrossSlabs) {
  // Steps of 0.875 eps put neighbors in different 2*eps slabs, so each chain
  // only connects through pairs that straddle a slab boundary.
  const double eps = 1.0;
  std::vector<vec2> verts;
  for (const double y : {0.0, 10.0}) {
    for (int i = 0; i < 64; ++i) verts.push_back({0.875 * i, y});
  }
  const VertexMerge merged = MergeVerts(verts, eps);
  ASSERT_EQ(merged.verts.size(), 2);
  for (int i = 0; i < 64; ++i) {
    EXPECT_EQ(merged.inputVert2Merged[i], merged.inputVert2Merged[0]);
    EXPECT_EQ(merged.inputVert2Merged[64 + i], merged.inputVert2Merged[64]);
  }
  EXPECT_NE(merged.inputVert2Merged[0], merged.inputVert2Merged[64]);
}

TEST(CrossSectionComplex, MergeVertsSharedColumns) {
  const double eps = 1e-6;
  std::vector<vec2> verts;
  for (int i = 0; i < 4096; ++i) {
    for (const double x : {0.0, 100.0}) {
      verts.push_back({x, 4.0 * i});
      verts.push_back({x, 4.0 * i + 0.25 * eps});
    }
  }
  ExpectPairsMerge(verts, eps, 16);
}

TEST(CrossSectionComplex, MergeVertsGrid) {
  const double eps = 1e-6;
  std::vector<vec2> verts;
  for (int i = 0; i < 256; ++i) {
    for (int j = 0; j < 256; ++j) {
      verts.push_back({double(i), double(j)});
      verts.push_back({i + 0.25 * eps, j + 0.25 * eps});
    }
  }
  ExpectPairsMerge(verts, eps, 8);
}

namespace {
// Triangle apexes sit on one long edge, just above or below it within eps,
// or clearly off it; only the first three kinds belong on its list, in order
// along the edge. With `farSquare`, a small square far away puts nearly every
// edge in one grid cell, so the lists come from the tree fallback instead.
void ExpectIncidenceAlongLongEdge(bool farSquare) {
  const double eps = 1e-6;
  std::vector<vec2> verts = {{0, 0}, {1000, 0}, {1000, -1}, {0, -1}};
  std::vector<EdgeM> edges = {{0, 1, 1}, {1, 2, 1}, {2, 3, 1}, {3, 0, 1}};
  std::vector<int> expected;
  const double offsets[] = {0.0, 0.5 * eps, -0.5 * eps, 3 * eps};
  for (int i = 0; i < 396; ++i) {
    const double x = 2.5 * i + 5;
    const int apex = static_cast<int>(verts.size());
    verts.push_back({x, offsets[i % 4]});
    verts.push_back({x + 1, 1});
    verts.push_back({x - 1, 1});
    edges.push_back({apex, apex + 1, 1});
    edges.push_back({apex + 1, apex + 2, 1});
    edges.push_back({apex + 2, apex, 1});
    if (i % 4 != 3) expected.push_back(apex);
  }
  if (farSquare) {
    const int s = static_cast<int>(verts.size());
    for (const vec2 p : {vec2(1e5, 1e5), vec2(1e5 + 10, 1e5),
                         vec2(1e5 + 10, 1e5 + 10), vec2(1e5, 1e5 + 10)})
      verts.push_back(p);
    for (int k = 0; k < 4; ++k) edges.push_back({s + k, s + (k + 1) % 4, 1});
  }
  const auto lists = BuildIncidenceLists(edges, verts, eps);
  EXPECT_EQ(lists[0], expected);
  for (size_t e = 1; e < lists.size(); ++e) EXPECT_TRUE(lists[e].empty());
}
}  // namespace

TEST(CrossSectionComplex, IncidenceListsAlongLongEdge) {
  ExpectIncidenceAlongLongEdge(false);
}

TEST(CrossSectionComplex, IncidenceListsAlongLongEdgeUnevenLayout) {
  ExpectIncidenceAlongLongEdge(true);
}

TEST(CrossSectionComplex, IncidenceClusterInRandomOrder) {
  // Timed: a dense lattice of tiny squares, listed in shuffled order, next to
  // one far square. Both the grid and coordinate-based Morton codes see the
  // whole lattice as one cell, so a tree splitting it by input order can't
  // prune.
  constexpr int kSide = 80;
  constexpr double kSize = 1e-4;
  std::vector<int> order(kSide * kSide);
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 rng(1922);
  for (int i = static_cast<int>(order.size()) - 1; i > 0; --i)
    std::swap(order[i], order[rng() % (i + 1)]);
  Polygons input;
  for (const int k : order) {
    const vec2 c(k % kSide / double(kSide), k / kSide / double(kSide));
    input.push_back(
        {c, c + vec2(kSize, 0), c + vec2(kSize, kSize), c + vec2(0, kSize)});
  }
  input.push_back(
      {{1e4, 1e4}, {1e4 + 1, 1e4}, {1e4 + 1, 1e4 + 1}, {1e4, 1e4 + 1}});
  for (int i = 0; i < 4; ++i) {
    const CrossSection result(input);
    ASSERT_EQ(result.NumContour(), kSide * kSide + 1);
    ASSERT_NEAR(result.Area(), 1 + kSide * kSide * kSize * kSize, 1e-9);
  }
}

TEST(CrossSectionComplex, IncidenceParallelDiagonalSlivers) {
  // Timed: parallel slivers at 45 degrees, so every edge's box covers many
  // vertices. Each box also spans many grid cells, too many to bin.
  constexpr int kSlivers = 2000;
  constexpr double kWidth = 1e-4;
  Polygons input;
  for (int i = 0; i < kSlivers; ++i) {
    const double x = 100.0 * i / kSlivers;
    input.push_back(
        {{x, 0}, {x + kWidth, 0}, {x + 100 + kWidth, 100}, {x + 100, 100}});
  }
  for (int i = 0; i < 2; ++i) {
    const CrossSection result(input);
    ASSERT_EQ(result.NumContour(), kSlivers);
    ASSERT_NEAR(result.Area(), kSlivers * kWidth * 100, 1e-9);
  }
}

TEST(CrossSectionComplex, IncidenceExtremeExtents) {
  // At these magnitudes the grid's cell size or scale underflows or overflows.
  const auto square = [](double side) {
    return Polygons{{{0, 0}, {side, 0}, {side, side}, {0, side}}};
  };
  EXPECT_EQ(CrossSection(square(1e-310)).NumVert(), 4);
  EXPECT_EQ(CrossSection(square(1e-320)).NumVert(), 4);
  EXPECT_EQ(CrossSection(square(1e308)).NumVert(), 4);

  // A contour on a vertical line: eps underflows to 0, so the extent in x is 0.
  EXPECT_EQ(
      CrossSection(Polygons{{{0, 0}, {0, 1e-320}, {0, 2e-320}}}).NumVert(), 0);

  // Many edges in a subnormal box, so the cell size itself underflows.
  constexpr int kSide = 64;
  const double step = 1e-320 / kSide;
  Polygons triangles;
  for (int i = 0; i < kSide; ++i) {
    for (int j = 0; j < kSide; ++j) {
      const vec2 c(i * step, j * step);
      triangles.push_back({c, c + vec2(step / 2, 0), c + vec2(0, step / 2)});
    }
  }
  EXPECT_EQ(CrossSection(triangles).NumContour(), kSide * kSide);
}

TEST(CrossSectionComplex, IncidenceUnevenLayout) {
  // Timed: detailed shapes plus one far-away square, so a grid sized from the
  // overall bounds would put almost every edge in one cell.
  auto circle = [](vec2 c, int n) {
    SimplePolygon p;
    for (int k = 0; k < n; ++k) {
      const double a = 2 * kPi * k / n;
      p.push_back(c + vec2(std::cos(a), std::sin(a)));
    }
    return p;
  };
  const Polygons input = {circle({0, 0}, 20000),
                          circle({0.5, 0}, 20000),
                          {{1e4, 1e4}, {2e4, 1e4}, {2e4, 2e4}, {1e4, 2e4}}};
  // Two unit circles 0.5 apart overlap in a lens of area
  // 2 acos(1/4) - (1/4) sqrt(15/4).
  const double circles =
      2 * kPi - (2 * std::acos(0.25) - 0.25 * std::sqrt(3.75));
  for (int i = 0; i < 4; ++i) {
    const CrossSection result(input);
    ASSERT_EQ(result.NumContour(), 2);
    ASSERT_NEAR(result.Area(), 1e8 + circles, 1e-5);
  }
}

TEST(CrossSectionComplex, IncidenceBrickWall) {
  // Timed: staggered rows of bricks, where every brick corner lands on an
  // edge of a brick in the next row. The gaps between bricks become holes,
  // except in the first and last rows.
  constexpr int kRows = 64, kCols = 48;
  Polygons bricks;
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kCols; ++c) {
      const double x = 3.0 * c + (r % 2 ? 1.5 : 0.0), y = r;
      bricks.push_back({{x, y}, {x + 2, y}, {x + 2, y + 1}, {x, y + 1}});
    }
  }
  for (int i = 0; i < 16; ++i) {
    const CrossSection wall(bricks);
    ASSERT_EQ(wall.NumContour(), 1 + (kRows - 2) * (kCols - 1));
    ASSERT_NEAR(wall.Area(), 2.0 * kRows * kCols, 1e-9);
  }
}

TEST(CrossSectionComplex, ValidatorRejectsRetainedVertsWithinEps) {
  const std::vector<vec2> verts = {{0.0, 0.0}, {10.0, 0.0}, {0.0, 10.0},
                                   {0.5, 0.5}, {20.0, 0.0}, {20.0, 10.0}};
  const std::vector<EdgeM> edges = {{0, 1, 1}, {1, 2, 1}, {2, 0, 1},
                                    {3, 4, 1}, {4, 5, 1}, {5, 3, 1}};
  const OverlapResult result{verts, edges, {0, 1, 2, 3, 4, 5}, 6};

  EXPECT_FALSE(CheckRetainedGraphValidity(
      result, edges, result.inputVert2Merged, result.numMergedVerts, 1.0));
}

TEST(CrossSectionComplex, ValidatorRejectsNearEndpointTJunction) {
  const std::vector<vec2> verts = {{0.0, 0.0},   {10.0, 0.0}, {0.5, 0.9},
                                   {10.0, 10.0}, {20.0, 5.0}, {20.0, 15.0}};
  const std::vector<EdgeM> edges = {{0, 1, 1}, {1, 3, 1}, {3, 0, 1},
                                    {2, 4, 1}, {4, 5, 1}, {5, 2, 1}};
  const OverlapResult result{verts, edges, {0, 1, 2, 3, 4, 5}, 6};

  EXPECT_FALSE(CheckRetainedGraphValidity(
      result, edges, result.inputVert2Merged, result.numMergedVerts, 1.0));
}

TEST(CrossSectionComplex, ValidatorRejectsRetainedStrictCrossing) {
  const std::vector<vec2> verts = {{0.0, 0.0},  {10.0, 10.0}, {0.0, 10.0},
                                   {10.0, 0.0}, {-10.0, 5.0}, {20.0, 5.0}};
  const std::vector<EdgeM> edges = {{0, 1, 1}, {1, 4, 1}, {4, 0, 1},
                                    {2, 3, 1}, {3, 5, 1}, {5, 2, 1}};
  const OverlapResult result{verts, edges, {0, 1, 2, 3, 4, 5}, 6};

  EXPECT_FALSE(CheckRetainedGraphValidity(
      result, edges, result.inputVert2Merged, result.numMergedVerts, 0.01));
}

TEST(CrossSectionComplex, CleanupPassMatchesValidAddSinglePass) {
  Polygons polys{RandomTopologicalRing(8, 15)};
  const double eps = InferEps(polys, {});
  const auto [verts, edges] = PolygonsToInput(polys);
  const auto pass1 =
      RemoveOverlaps2D(verts, edges, eps, /*debug=*/false, WindRule::Add);
  EXPECT_TRUE(CheckRetainedGraphValidity(pass1, edges, pass1.inputVert2Merged,
                                         pass1.numMergedVerts, eps));

  const auto pass2 = CleanupPassLikeIterate(pass1, eps);
  const auto pass2Input = EdgesFromOverlapResult(pass1);
  EXPECT_TRUE(CheckRetainedGraphValidity(
      pass2, pass2Input, pass2.inputVert2Merged, pass2.numMergedVerts, eps));
  ExpectSameFingerprint(pass1, pass2, eps);

  const auto pass3 = CleanupPassLikeIterate(pass2, eps);
  const auto pass3Input = EdgesFromOverlapResult(pass2);
  EXPECT_TRUE(CheckRetainedGraphValidity(
      pass3, pass3Input, pass3.inputVert2Merged, pass3.numMergedVerts, eps));
  ExpectSameFingerprint(pass2, pass3, eps);

  const auto pass1Polys = OutEdgesToPolygons(pass1.verts, pass1.edges);
  const auto pass2Polys = OutEdgesToPolygons(pass2.verts, pass2.edges);
  ASSERT_EQ(pass1Polys.size(), 2);
  ASSERT_EQ(pass2Polys.size(), 2);
  EXPECT_EQ(pass1Polys[0].size(), pass2Polys[0].size());
  EXPECT_EQ(pass1Polys[1].size(), pass2Polys[1].size());
  EXPECT_NEAR(TotalSignedArea(pass1Polys), TotalSignedArea(pass2Polys), 1e-12);
}

// Alternate fill rules only change which sub-edges the winding pass retains:
// `rule` is read in SweepMode::Winding and nowhere in the arrangement. So on
// the same self-intersecting input it must produce a graph the independent
// oracle still accepts, over the same vertex merge Add gets.
TEST(CrossSectionComplex, FillRulesRetainedGraphMatchAddArrangement) {
  Polygons polys{RandomTopologicalRing(8, 15)};
  const double eps = InferEps(polys, {});
  const auto [verts, edges] = PolygonsToInput(polys);

  const auto add =
      RemoveOverlaps2D(verts, edges, eps, /*debug=*/false, WindRule::Add);
  for (WindRule rule : {WindRule::EvenOdd, WindRule::NonZero}) {
    const auto filled =
        RemoveOverlaps2D(verts, edges, eps, /*debug=*/false, rule);
    EXPECT_TRUE(CheckRetainedGraphValidity(
        filled, edges, filled.inputVert2Merged, filled.numMergedVerts, eps));
    EXPECT_EQ(filled.numMergedVerts, add.numMergedVerts);
    EXPECT_EQ(filled.inputVert2Merged, add.inputVert2Merged);
    EXPECT_FALSE(OutEdgesToPolygons(filled.verts, filled.edges).empty());
  }
}

TEST(CrossSectionComplex, OffsetRoundUsesRequestedSegments) {
  SimplePolygon square = {{0, 0}, {20, 0}, {20, 20}, {0, 20}};
  const int segments = 20;
  const double delta = 5.0;

  Polygons rounded = Offset({square}, delta, JoinType::Round, 2.0, {segments});

  ASSERT_EQ(rounded.size(), 1);
  EXPECT_EQ(rounded[0].size(), segments + 4);
}

TEST(CrossSectionComplex, OffsetRoundClampsHugeSegmentCount) {
  // An absurd requested count is clamped so the vertex count cannot blow up;
  // the clamp is kMaxRoundJoinSegments == 1 << 15 (file-local in offset.cpp).
  SimplePolygon square = {{0, 0}, {20, 0}, {20, 20}, {0, 20}};
  Polygons rounded = Offset({square}, 5.0, JoinType::Round, 2.0, {1 << 20});
  ASSERT_EQ(rounded.size(), 1);
  EXPECT_EQ(rounded[0].size(), (1 << 15) + 4);
}

TEST(CrossSectionComplex, OffsetZeroDeltaRejectsNonFiniteInput) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  SimplePolygon bad = {{0.0, 0.0}, {1.0, 0.0}, {nan, 1.0}, {0.0, 1.0}};

  EXPECT_TRUE(Offset({bad}, 0.0, JoinType::Miter).empty());
}

TEST(CrossSectionComplex, OffsetExtremeFiniteEdgesStayFinite) {
  // Large-but-finite coordinates must not yield inf/nan. Collinearity uses the
  // canonical CCW predicate, whose area products saturate above ~1e77, so the
  // exercised scale stays under that (still far beyond any real input).
  const double s = 1e70;
  const double delta = 1e60;
  SimplePolygon square = {{0, 0}, {s, 0}, {s, s}, {0, s}};

  Polygons out = Offset({square}, delta, JoinType::Bevel);

  ASSERT_FALSE(out.empty());
  for (const SimplePolygon& ring : out) {
    for (const vec2& v : ring) {
      EXPECT_TRUE(la::all(la::isfinite(v)));
    }
  }
}

TEST(CrossSectionComplex, OffsetSquareJoinKeepsCapOnSharpSpike) {
  // A near-degenerate spike (base 100, height 1e-9) survives regularization but
  // drives the square-join half-angle to ~90 degrees, where cosHalf can round
  // below 0. The caps must still be emitted (area ~204, two ~unit caps) rather
  // than silently dropped (which previously shrank the area toward ~200).
  SimplePolygon spike = {{0, 0}, {100, 0}, {50, 1e-9}};

  Polygons out = Offset({spike}, 1.0, JoinType::Square);

  ASSERT_FALSE(out.empty());
  double area = 0;
  for (const SimplePolygon& ring : out) area += SignedArea(ring);
  EXPECT_GT(area, 203.0);
  EXPECT_LT(area, 206.0);
}

TEST(CrossSectionComplex, DecomposeContainmentBboxUsesTolerance) {
  const double eps = EpsilonFromScale(0.5);
  const double d = 0.25 * eps;
  SimplePolygon outer = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
  SimplePolygon hole = {
      {1 + d, 0.25}, {0.25, 0.25}, {0.25, 0.75}, {1 + d, 0.75}};

  std::vector<Polygons> components = DecomposeByContainment({outer, hole});

  ASSERT_EQ(components.size(), 1);
  ASSERT_EQ(components[0].size(), 2);
}

TEST(CrossSectionComplex, DecomposeContainmentDropsDegenerateRings) {
  SimplePolygon outer = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
  SimplePolygon line = {{0.25, 0.25}, {0.75, 0.75}};

  std::vector<Polygons> components = DecomposeByContainment({outer, {}, line});

  ASSERT_EQ(components.size(), 1);
  ASSERT_EQ(components[0].size(), 1);
  EXPECT_EQ(components[0][0].size(), outer.size());
}

TEST(CrossSectionComplex, DecomposeContainmentManyComponentsWithHoles) {
  Polygons input;
  std::vector<Polygons> expected;
  for (int i = 0; i < 160; ++i) {
    const double x = 4.0 * i;
    SimplePolygon outer = {{x, 0}, {x + 3, 0}, {x + 3, 3}, {x, 3}};
    SimplePolygon hole = {{x + 1, 1}, {x + 1, 2}, {x + 2, 2}, {x + 2, 1}};
    // The hole precedes its parent in the input.
    input.push_back(hole);
    input.push_back(outer);
    expected.push_back({outer, hole});
  }
  const Polygons original = input;
  EXPECT_EQ(DecomposeByContainment(input), expected);
  EXPECT_EQ(input, original);
}

TEST(CrossSectionComplex, DecomposeContainmentManyRingsRetainsTolerance) {
  const double eps = EpsilonFromScale(0.5);
  for (const double multiple : {0.25, 4.0}) {
    const double d = multiple * eps;
    const SimplePolygon outer = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    const SimplePolygon hole = {
        {-d, 0.25}, {-d, 0.75}, {0.75, 0.75}, {0.75, 0.25}};
    Polygons input = {outer, hole};
    for (int i = 0; i < 256; ++i) {
      const double x = 10.0 + 2.0 * i;
      input.push_back({{x, 0}, {x + 1, 0}, {x + 1, 1}, {x, 1}});
    }
    const auto components = DecomposeByContainment(input);
    ASSERT_EQ(components.size(), 257);
    EXPECT_EQ(components[0].size(), multiple < 1 ? 2 : 1);
    if (multiple < 1) {
      EXPECT_EQ(components[0][1], hole);
    }
  }
}

TEST(CrossSectionComplex, DecomposeContainmentEqualAreaParentsKeepInputOrder) {
  const SimplePolygon outer = {{0, 0}, {4, 0}, {4, 4}, {0, 4}};
  const SimplePolygon hole = {{1, 1}, {1, 2}, {2, 2}, {2, 1}};
  // The raw utility deliberately preserves overlapping positive components.
  Polygons input = {outer, outer, hole};
  for (int i = 0; i < 256; ++i) {
    const double x = 10.0 + 2.0 * i;
    input.push_back({{x, 0}, {x + 1, 0}, {x + 1, 1}, {x, 1}});
  }
  const auto components = DecomposeByContainment(input);
  ASSERT_EQ(components.size(), 258);
  EXPECT_EQ(components[0], (Polygons{outer, hole}));
  EXPECT_EQ(components[1], (Polygons{outer}));
}

TEST(CrossSectionComplex, OffsetSquareInsetCapStaysOnSolidSide) {
  // L-shape: 2x2 square minus the top-right [1,2]x[1,2] quadrant (CCW). The
  // reflex corner at (1,1) routes through the square join when inset.
  SimplePolygon L = {{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}};

  Polygons out = Offset({L}, -0.25, JoinType::Square);

  // Load-bearing: the square cap belongs on the inset (solid) side, never in
  // the removed notch (1,2)x(1,2). The wrong-side bug puts cap vertices at
  // ~(1.25,1.10)/(1.10,1.25), strictly inside the notch.
  for (const SimplePolygon& ring : out) {
    for (const vec2& v : ring) {
      const bool inNotch = v.x > 1.0 && v.x < 2.0 && v.y > 1.0 && v.y < 2.0;
      EXPECT_FALSE(inNotch) << "cap vertex (" << v.x << ", " << v.y
                            << ") is in the removed notch";
    }
  }
  // Secondary (coarse): the wrong-side cap inflates the area (~1.40 buggy vs
  // ~1.26 correct). Upper bound discriminates the two; not an equality.
  EXPECT_LT(std::fabs(TotalSignedArea(out)), 1.35);

  // Dilate is unchanged by the fix (delta == absDelta); guard it stays sane.
  Polygons grown = Offset({L}, 0.25, JoinType::Square);
  EXPECT_GT(std::fabs(TotalSignedArea(grown)), 3.0);
}

TEST(CrossSectionComplex, OffsetLargeMiterLimitStaysBounded) {
  // Thin spike: apex (0,1e6) with near-antiparallel edge normals (1+dotN ~ 1
  // ULP), so the apex miter is near-unbounded. A huge miter_limit must not let
  // MiterPoint escape; the square fallback must engage.
  SimplePolygon spike = {{-0.01291544, 0}, {0.01291544, 0}, {0, 1e6}};

  Polygons out = Offset({spike}, 1.0, JoinType::Miter, 1e10);

  double maxCoord = 0;
  for (const SimplePolygon& ring : out)
    for (const vec2& v : ring)
      maxCoord = std::max(maxCoord, la::maxelem(la::abs(v)));
  // Apex sits at y=1e6; a capped corner stays near that scale. The unclamped
  // miter escapes to ~6e7.
  EXPECT_LT(maxCoord, 1.0e7) << "miter escaped to " << maxCoord;

  bool leftCap = false;
  bool rightCap = false;
  for (const SimplePolygon& ring : out) {
    for (const vec2& v : ring) {
      if (v.y > 9.9e5 && v.y < 1.01e6) {
        leftCap |= v.x < -0.5;
        rightCap |= v.x > 0.5;
      }
    }
  }
  EXPECT_TRUE(leftCap);
  EXPECT_TRUE(rightCap);
}

TEST(CrossSectionComplex, OffsetReversalSpikeKeepsFarCap) {
  // A near-zero-width spike whose tip edges are antiparallel triggers the
  // collinear-reversal branch; the offset must still cap the far side rather
  // than collapse the tip to a single point.
  SimplePolygon spike = {
      {-100, -100}, {100, -100}, {100, -1}, {1100, -1}, {100, -1 + 5.63085e-10},
      {100, 100},   {-100, 100}};
  Polygons out = Offset({spike}, 5.0, JoinType::Miter);
  // The tip's far offset endpoint is ~(1100, 4); only the near side (1100,-6)
  // survives if the reversal cap is dropped.
  bool farCap = false;
  for (const SimplePolygon& ring : out)
    for (const vec2& v : ring)
      if (v.x > 1090.0 && v.y > 0.0) farCap = true;
  EXPECT_TRUE(farCap) << "far side of the reversal spike was dropped";
}

TEST(CrossSectionComplex, DecomposeContainmentDropsZeroAreaRing) {
  SimplePolygon outer = {{0, 0}, {10, 0}, {10, 10}, {0, 10}};
  SimplePolygon collinear = {{1, 1}, {2, 1}, {3, 1}};  // zero area, size 3
  auto comps = DecomposeByContainment({outer, collinear});
  ASSERT_EQ(comps.size(), 1);
  EXPECT_EQ(comps[0].size(), 1);  // sliver dropped, not leaked as a hole
}

TEST(CrossSectionComplex, DecomposeContainmentKeepsFiniteThinHole) {
  SimplePolygon outer = {{0, 0}, {10, 0}, {10, 10}, {0, 10}};
  SimplePolygon thinHole = {{1, 1}, {1, 1.000001}, {9, 1.000001}, {9, 1}};

  auto comps = DecomposeByContainment({outer, thinHole});

  ASSERT_EQ(comps.size(), 1);
  ASSERT_EQ(comps[0].size(), 2);
  EXPECT_NEAR(TotalSignedArea(comps[0]), 100.0 - 8e-6, 1e-12);
}

TEST(CrossSectionComplex, DecomposeContainmentKeepsNestedPositiveRing) {
  SimplePolygon A = {{0, 0}, {10, 0}, {10, 10}, {0, 10}};  // +100
  SimplePolygon B = {{3, 3}, {7, 3}, {7, 7}, {3, 7}};      // +16, inside A
  SimplePolygon H = {{4, 4}, {4, 6}, {6, 6}, {6, 4}};      // -4, inside B
  auto comps = DecomposeByContainment({A, B, H});
  double retained = 0;
  for (const auto& c : comps) retained += TotalSignedArea(c);
  // No silent area loss: the nested positive ring and its hole are kept.
  EXPECT_NEAR(retained, 112.0, 1e-9);
}

TEST(CrossSectionComplex, DecomposeContainmentToleranceIsSizeScaledOffOrigin) {
  // Off-origin rings: the containment epsilon must scale with the bbox SIZE,
  // not the coordinate magnitude. A hole sticking out by 1e-10 (above the
  // size-scaled eps, below a position-scaled one) is not contained, so it is
  // dropped. A position-based scale would inflate eps and wrongly attach it.
  const double k = 1000.0;
  const double d = 1e-10;
  SimplePolygon outer = {{k, k}, {k + 1, k}, {k + 1, k + 1}, {k, k + 1}};
  SimplePolygon hole = {{k + 1 + d, k + 0.25},
                        {k + 0.25, k + 0.25},
                        {k + 0.25, k + 0.75},
                        {k + 1 + d, k + 0.75}};
  auto comps = DecomposeByContainment({outer, hole});
  ASSERT_EQ(comps.size(), 1);
  EXPECT_EQ(comps[0].size(), 1);  // hole sticks out past the size-scaled eps
}

namespace {

SimplePolygon RegularRing(vec2 center, double radius, int n, bool hole) {
  SimplePolygon ring(n);
  for (int i = 0; i < n; ++i) {
    const double angle = (hole ? -2 : 2) * kPi * i / n;
    ring[i] = center + radius * vec2(std::cos(angle), std::sin(angle));
  }
  return ring;
}

// The weekly benchmark suite also times these. Fixed repetitions make Decompose
// time measurable without machine-dependent timing assertions.
void ExpectDecomposeConserves(const Polygons& polys, size_t numComponents,
                              int repetitions) {
  const double area = TotalSignedArea(polys);
  for (int i = 0; i < repetitions; ++i) {
    const std::vector<Polygons> comps = DecomposeByContainment(polys);
    ASSERT_EQ(comps.size(), numComponents);
    double sum = 0;
    size_t rings = 0;
    for (const Polygons& c : comps) {
      sum += TotalSignedArea(c);
      rings += c.size();
    }
    ASSERT_EQ(rings, polys.size());
    ASSERT_NEAR(sum, area, 1e-9 * area);
  }
}

}  // namespace

// Many small parts with disjoint bounding boxes, like a page of "o"s.
TEST(CrossSectionComplex, DecomposeContainmentManyHoledParts) {
  Polygons polys;
  for (int i = 0; i < 64; ++i) {
    for (int j = 0; j < 64; ++j) {
      const vec2 center(3.0 * i, 3.0 * j);
      polys.push_back(RegularRing(center, 1.0, 32, false));
      polys.push_back(RegularRing(center, 0.5, 32, true));
    }
  }
  ExpectDecomposeConserves(polys, 64 * 64, 16);
}

// Every hole lies inside one outline with many vertices: a 1024-vertex star
// whose points alternate between radii 150 and 140.
TEST(CrossSectionComplex, DecomposeContainmentPerforatedPlate) {
  SimplePolygon star(1024);
  for (int i = 0; i < 1024; ++i) {
    const double angle = 2 * kPi * i / 1024, radius = i % 2 ? 140.0 : 150.0;
    star[i] = radius * vec2(std::cos(angle), std::sin(angle));
  }
  Polygons polys = {star};
  for (int i = 0; i < 64; ++i) {
    for (int j = 0; j < 64; ++j) {
      const vec2 center(3.0 * i - 96.0, 3.0 * j - 96.0);
      polys.push_back(RegularRing(center, 0.5, 16, true));
    }
  }
  ExpectDecomposeConserves(polys, 1, 8);
}

// Every ring's bounding box contains all the smaller rings' boxes.
TEST(CrossSectionComplex, DecomposeContainmentConcentricRings) {
  Polygons polys;
  for (int i = 0; i < 128; ++i) {
    const double r = 4.0 * (128 - i);
    polys.push_back(RegularRing(vec2(0.0, 0.0), r, 64, false));
    polys.push_back(RegularRing(vec2(0.0, 0.0), r - 1, 64, true));
  }
  ExpectDecomposeConserves(polys, 128, 4);
}

// Output topology balance check fails after Add on raw
// multi-contour, near-duplicate-heavy polygons.
TEST(CrossSectionComplex, BooleanRobustnessMergeTopologyBalance) {
  const Polygons a = {{{1024., 1024.},
                       {1., 1.},
                       {9.9999999999999995e-07, -9.9999999999999995e-07}}};
  const Polygons b = {{{0., 1.},
                       {9.9999999999999995e-07, 1024.},
                       {-1., -1024.},
                       {-0., 1024.},
                       {1., -1.}},
                      {{1., 1.},
                       {-9.9999999999999995e-07, -0.},
                       {1., 1024.},
                       {9.9999999999999995e-07, 0.}},
                      {{-111.03407576117854, 0.},
                       {560.59976308273758, 2.9313131393310714},
                       {-1024., 1.},
                       {89.678187020143696, 0.},
                       {1024., 1.}},
                      {{0., 0.},
                       {3.2408667776584608, 1024.},
                       {-1000., 9.9999999999999995e-07},
                       {1024., -1.},
                       {-1., -0.}}};
  const auto [verts, edges] = CombinedInput(a, b, /*bMult=*/1);
  ASSERT_FALSE(verts.empty());
  const double eps = InferEps(a, b);
  const auto overlap =
      RemoveOverlaps2D(verts, edges, eps, /*debug=*/false, WindRule::Add);
  EXPECT_TRUE(CheckRetainedGraphValidity(
      overlap, edges, overlap.inputVert2Merged, overlap.numMergedVerts, eps));
}

// Direct-cast disconnected-component winding fallback emitted an
// open spur after Add.
TEST(CrossSectionComplex, BooleanRobustnessDirectCastKeepsExpectedArea) {
  const Polygons a = {{{-9.9999999999999995e-07, 9.9999999999999995e-07},
                       {-9.9999999999999995e-07, -9.9999999999999995e-07},
                       {-0., 0.},
                       {1., 1024.}},
                      {{1024., 1024.},
                       {1., 1.},
                       {9.9999999999999995e-07, -9.9999999999999995e-07}}};
  const Polygons b = {{{0., 1.},
                       {9.9999999999999995e-07, 1024.},
                       {-1., -1024.},
                       {-0., 1024.},
                       {1., -1.}},
                      {{1., 1.},
                       {-9.9999999999999995e-07, -0.},
                       {1., 1024.},
                       {9.9999999999999995e-07, 0.}},
                      {{-111.03407576117854, 0.},
                       {560.59976308273758, 2.9313131393310714},
                       {-1024., 1.},
                       {89.678187020143696, 0.},
                       {1024., 1.}}};
  const auto [verts, edges] = CombinedInput(a, b, /*bMult=*/1);
  ASSERT_FALSE(verts.empty());
  const double eps = InferEps(a, b);
  const auto overlap =
      RemoveOverlaps2D(verts, edges, eps, /*debug=*/false, WindRule::Add);
  EXPECT_TRUE(CheckRetainedGraphValidity(
      overlap, edges, overlap.inputVert2Merged, overlap.numMergedVerts, eps));

  const auto polys = OutEdgesToPolygons(overlap.verts, overlap.edges);
  // Exact contour count and full-precision area were brittle on this
  // un-minimized seed. The open spur this guards manifests as a degenerate
  // ring, so assert no ring is degenerate directly (a zero-area spur would
  // slip past an area-only check); the coarser area tolerance still catches
  // real area loss.
  EXPECT_FALSE(polys.empty());
  for (const auto& ring : polys)
    EXPECT_GE(ring.size(), 3u) << "degenerate ring / open spur";
  EXPECT_NEAR(TotalSignedArea(polys), 1678.2538553263785,
              1e-6 * (1.0 + 1678.2538553263785));
}

// Regression: a single closed directed ring must round-trip through
// OutEdgesToPolygons. Earlier closure logic detected closure by trying to
// re-select the start edge as `next`, which is skipped by the visited guard;
// the natural walk terminates with destV == startV instead.
TEST(CrossSectionComplex, OutEdgesToPolygonsClosesSimpleRing) {
  const std::vector<vec2> verts = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
  const std::vector<OutEdge> edges = {{0, 1}, {1, 2}, {2, 3}, {3, 0}};
  const auto polys = OutEdgesToPolygons(verts, edges);
  ASSERT_EQ(polys.size(), 1u);
  EXPECT_EQ(polys[0].size(), 4u);
}

namespace {

// Also timed by the weekly benchmark suite. Fixed repetitions make the
// optimized path measurable without machine-dependent timing assertions.
void ExpectLongLoopExtraction(int numVerts, int repetitions) {
  std::vector<vec2> verts;
  std::vector<OutEdge> edges;
  verts.reserve(numVerts);
  edges.reserve(numVerts);
  for (int i = 0; i < numVerts; ++i) {
    const double angle = 2 * kPi * i / numVerts;
    const double radius = 10 + std::cos(5 * angle);
    verts.push_back({radius * std::cos(angle), radius * std::sin(angle)});
    edges.push_back({i, (i + 1) % numVerts});
  }
  const Polygons expected = {verts};
  for (int i = 0; i < repetitions; ++i) {
    ASSERT_EQ(OutEdgesToPolygons(verts, edges), expected);
  }
}

}  // namespace

TEST(CrossSectionComplex, OutEdgesToPolygonsLongLoop2048) {
  ExpectLongLoopExtraction(2048, 256);
}

TEST(CrossSectionComplex, OutEdgesToPolygonsLongLoop8192) {
  ExpectLongLoopExtraction(8192, 64);
}

TEST(CrossSectionComplex, OutEdgesToPolygonsManySmallContours) {
  std::vector<vec2> verts;
  std::vector<OutEdge> edges;
  Polygons expected;
  for (int i = 0; i < 1024; ++i) {
    const double x = 3 * (i % 32), y = 3 * (i / 32);
    const SimplePolygon square = {
        {x, y}, {x + 1, y}, {x + 1, y + 1}, {x, y + 1}};
    const int base = static_cast<int>(verts.size());
    verts.insert(verts.end(), square.begin(), square.end());
    for (int j = 0; j < 4; ++j) {
      edges.push_back({base + j, base + (j + 1) % 4});
    }
    expected.push_back(square);
  }
  // Keep this separate from the long-loop cases: per-contour initialization
  // of a global-sized lookup table can regress inputs with many small loops.
  for (int i = 0; i < 128; ++i) {
    ASSERT_EQ(OutEdgesToPolygons(verts, edges), expected);
  }
}

TEST(CrossSectionComplex, OutEdgesToPolygonsSplitsExactRepeatedVertex) {
  const std::vector<vec2> verts = {{0, 0}, {1, 0}, {1, -1}, {2, -1}, {1, 1}};
  const std::vector<OutEdge> edges = {{0, 1}, {1, 2}, {2, 3},
                                      {3, 1}, {1, 4}, {4, 0}};
  const auto polys = OutEdgesToPolygons(verts, edges);
  ASSERT_EQ(polys.size(), 2u);
  EXPECT_EQ(polys[0].size(), 3u);
  EXPECT_EQ(polys[1].size(), 3u);
  EXPECT_NEAR(TotalSignedArea(polys), 1.0, 1e-12);
}

TEST(CrossSectionComplex,
     OutEdgesToPolygonsPreservesSplitOrderAndResetsPositions) {
  // Two pinches on one walk, followed by a separate walk sharing vertex 1.
  // Splitting must keep both the emission order and the surviving vertex order,
  // and clear the position table before processing the final walk.
  const std::vector<vec2> verts = {{0, 0},  {1, 0},  {1, -1}, {2, -1}, {2, 0},
                                   {2, -1}, {3, -1}, {3, 1},  {1, 1},  {0, 1}};
  const std::vector<OutEdge> edges = {{0, 1}, {1, 2}, {2, 3}, {3, 1}, {1, 4},
                                      {4, 5}, {5, 6}, {6, 4}, {4, 7}, {7, 0},
                                      {1, 8}, {8, 9}, {9, 1}};
  const Polygons expected = {
      {verts[1], verts[2], verts[3]},
      {verts[4], verts[5], verts[6]},
      {verts[0], verts[1], verts[4], verts[7]},
      {verts[1], verts[8], verts[9]},
  };
  EXPECT_EQ(OutEdgesToPolygons(verts, edges), expected);
}

TEST(CrossSectionComplex, OutEdgesToPolygonsKeepsNearDistinctVertex) {
  constexpr double kDelta = 1e-12;
  const std::vector<vec2> verts = {{0, 0},  {1, 0}, {1, -1},
                                   {2, -1}, {1, 1}, {1 + kDelta, 0}};
  const std::vector<OutEdge> edges = {{0, 1}, {1, 2}, {2, 3},
                                      {3, 5}, {5, 4}, {4, 0}};
  const auto polys = OutEdgesToPolygons(verts, edges);
  ASSERT_EQ(polys.size(), 1u);
  EXPECT_EQ(polys[0].size(), 6u);
  EXPECT_NEAR(TotalSignedArea(polys), 1.0 + kDelta, 1e-12);

  const CrossSection reconsumed(polys);
  EXPECT_FALSE(reconsumed.IsEmpty());
  EXPECT_NEAR(reconsumed.Area(), 1.0, 1e-9);
  const Manifold solid = Manifold::Extrude(reconsumed.ToPolygons(), 1.0);
  EXPECT_EQ(solid.Status(), Manifold::Error::NoError);
  EXPECT_NEAR(solid.Volume(), reconsumed.Area(), 1e-9);
}

TEST(CrossSectionComplex, KeepsNearDistinctPresentationVertex) {
  constexpr double kDelta = 1e-12;
  const Polygons input = {
      {{0, 0}, {1, 0}, {1, -1}, {2, -1}, {1 + kDelta, 0}, {1, 1}}};
  const auto polys = Boolean2D(input, {}, OpType::Add, /*eps=*/1e-15);
  ASSERT_EQ(polys.size(), 1u);
  EXPECT_EQ(polys[0].size(), 6u);
  EXPECT_NEAR(TotalSignedArea(polys), 1.0 + kDelta, 1e-12);
}

// A near-corner crossing stays a distinct vertex unless a source edge is
// genuinely incident to the corner. When the transversal edge misses the
// corner, the crossing is a constructed vertex kept exactly distinct from it.
// When the edge passes through the corner, the incidence pre-split makes the
// corner a shared vertex and the crossing resolves to it, so the two coincide.
// Mere proximity within the broad-phase band does not merge them.
TEST(CrossSectionComplex, NearCornerCrossingDistinctUnlessIncident) {
  constexpr double eps = 1e-6;
  const Polygons a = {{{0, 0}, {10, 0}, {10, 1}, {0, 1}}};
  auto countNear = [](const std::vector<vec2>& points, vec2 target, double r) {
    int count = 0;
    for (const vec2& p : points)
      if (dot(p - target, p - target) <= r * r) ++count;
    return count;
  };
  const vec2 corner{0, 0};

  // Not incident: b's vertical left edge crosses a's bottom edge at (xLeft, 0),
  // a perpendicular distance xLeft from corner (0, 0). At xLeft = 1.5*eps the
  // crossing is inside the proximity band but its only transversal source edge
  // is 1.5*eps off the corner, so it stays a distinct vertex.
  {
    const Polygons b = {
        {{1.5 * eps, -0.5}, {0.5, -0.5}, {0.5, 0.5}, {1.5 * eps, 0.5}}};
    auto [verts, edges] = CombinedInput(a, b, /*bMult=*/1);
    auto result =
        RemoveOverlaps2D(verts, edges, eps, /*debug=*/false, WindRule::Add);
    EXPECT_EQ(countNear(result.verts, corner, 5 * eps), 2)
        << "non-incident near-corner crossing collapsed onto the corner";
    EXPECT_TRUE(CheckRetainedGraphValidity(
        result, edges, result.inputVert2Merged, result.numMergedVerts, eps));
  }

  // Incident: b's left edge is the sloped line through corner (0, 0), running
  // from (-0.5, 0.5) down through (0, 0) to (0.5, -0.5). The incidence
  // pre-split makes (0, 0) a shared vertex, so the crossing of that edge with
  // a's bottom edge resolves to the corner and the two coincide.
  {
    const Polygons b = {{{0.5, -0.5}, {2.0, -0.5}, {2.0, 0.5}, {-0.5, 0.5}}};
    auto [verts, edges] = CombinedInput(a, b, /*bMult=*/1);
    auto result =
        RemoveOverlaps2D(verts, edges, eps, /*debug=*/false, WindRule::Add);
    EXPECT_EQ(countNear(result.verts, corner, 5 * eps), 1)
        << "genuinely incident crossing did not resolve to the corner";
    EXPECT_TRUE(CheckRetainedGraphValidity(
        result, edges, result.inputVert2Merged, result.numMergedVerts, eps));
  }
}

TEST(CrossSectionComplex, RemoveOverlapsMergesExactDuplicateCoordinates) {
  const Polygons polys = {{{0, 0}, {1, 0}, {0, 1}}, {{0, 0}, {-1, 0}, {0, -1}}};
  const auto [verts, edges] = PolygonsToInput(polys);
  ASSERT_EQ(verts.size(), 6u);
  const double eps = InferEps(polys, {});
  const auto overlap =
      RemoveOverlaps2D(verts, edges, eps, /*debug=*/false, WindRule::Add);
  ASSERT_EQ(overlap.inputVert2Merged.size(), verts.size());
  ASSERT_GE(overlap.inputVert2Merged[0], 0);
  ASSERT_LT(overlap.inputVert2Merged[0], overlap.numMergedVerts);
  ASSERT_GE(overlap.inputVert2Merged[3], 0);
  ASSERT_LT(overlap.inputVert2Merged[3], overlap.numMergedVerts);
  EXPECT_EQ(overlap.inputVert2Merged[0], overlap.inputVert2Merged[3]);
}

TEST(CrossSectionComplex, NonFiniteInputReturnsEmpty) {
  const double inf = std::numeric_limits<double>::infinity();
  Polygons bad = {{{0.0, 0.0}, {1.0, 0.0}, {inf, 1.0}, {0.0, 1.0}}};
  Polygons finite = {{{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}}};
  EXPECT_TRUE(Boolean2D(bad, finite, OpType::Add).empty());
}

// Near-degenerate cases at the eps scale.

// A near-origin degenerate Subtract whose regularized graph must stay valid; a
// missed split would leave a retained vertex inside another edge's interior
// band.
TEST(CrossSectionComplex, NearOriginSubtractStaysValid) {
  const Polygons a = {{{0, 0},
                       {0, -1.3875065265425851e-15},
                       {0.00013875065265428477, -7.4683028744398387e-16},
                       {0, 1.3875065265425851e-15}}};
  const Polygons b = {{{-2.7755575615628914e-16, -4.1136016361401099e-16},
                       {1.0547118733938987e-15, -8.4012326012156754e-16},
                       {4.0732494168083111e-05, 0.00012536172672923465},
                       {-1.609823385706477e-15, 1.7402932893545559e-17}},
                      {{3.3306690738754696e-16, -9.7814953183777337e-16},
                       {-4.9960036108132044e-16, 1.4436682794117381e-16},
                       {-0.00010663905417918063, -7.7477808007594485e-05},
                       {1.1657341758564144e-15, -2.1006658916167206e-15}}};
  const double eps = InferEps(a, b);
  const auto [verts, edges] = CombinedInput(a, b, /*bMult=*/-1);
  const auto result = RemoveOverlaps2D(verts, edges, eps);
  EXPECT_TRUE(CheckRetainedGraphValidity(result, edges, result.inputVert2Merged,
                                         result.numMergedVerts, eps));
}

// A tall thin rectangle (area d*h = 2.6) with two wider rectangles subtracted
// that overlap its left and right sides; their inner edges cross the short
// bottom edge 0.4 eps apart. The eps-scale merge fuses those near-coincident
// crossings, cancelling the subtraction cleanly back to the rectangle.
TEST(CrossSectionComplex, ShortEdgeFusion) {
  const double eps = 1e-6;
  const double d = 2.6 * eps, h = 1.0 / eps, x0 = 1.1 * eps, x1 = 1.5 * eps;
  const SimplePolygon rect = {{0, 0}, {d, 0}, {d, h}, {0, h}};
  const SimplePolygon left = {{-10 * eps, -0.20 * h},
                              {x0, -0.20 * h},
                              {x0, 0.25 * h},
                              {-10 * eps, 0.25 * h}};
  const SimplePolygon right = {{x1, -0.25 * h},
                               {d + 10 * eps, -0.25 * h},
                               {d + 10 * eps, 0.20 * h},
                               {x1, 0.20 * h}};
  const Polygons out =
      Boolean2D({rect, left, right}, {left, right}, OpType::Subtract, eps);
  EXPECT_NEAR(std::fabs(TotalSignedArea(out)), d * h, 1e-3 * d * h)
      << "subtracted rectangles did not cancel back to the rectangle";
}

// The Add/Intersect variant of the short-edge fusion above. Independent
// rectangle arithmetic: left/right are x-disjoint, each area 0.45h*1.11e-5 =
// 4.995; rect area d*h = 2.6; union = 12.59 - 0.275 - 0.22 = 12.095;
// union n (left u right) = left u right = 9.99. Those are the true areas; the
// engine fuses a sub-eps gap and lands within a loose eps*length band of them
// (see the body) - a below-resolution floor, not a regression.
TEST(CrossSectionComplex, ShortEdgeFusionAddIntersect) {
  const double eps = 1e-6;
  const double d = 2.6 * eps, h = 1.0 / eps, x0 = 1.1 * eps, x1 = 1.5 * eps;
  const SimplePolygon rect = {{0, 0}, {d, 0}, {d, h}, {0, h}};
  const SimplePolygon left = {{-10 * eps, -0.20 * h},
                              {x0, -0.20 * h},
                              {x0, 0.25 * h},
                              {-10 * eps, 0.25 * h}};
  const SimplePolygon right = {{x1, -0.25 * h},
                               {d + 10 * eps, -0.25 * h},
                               {d + 10 * eps, 0.20 * h},
                               {x1, 0.20 * h}};
  // The two probe edges sit 0.4 eps apart (x0 = 1.1 eps, x1 = 1.5 eps), so the
  // eps-scale merge fuses them - an in-budget sub-eps merge. The fused boundary
  // shifts by <= 0.4 eps, which the h = 1/eps edge levers into an O(0.4) area
  // wobble - observed 0.09 (Add) and 0.18 (Intersect), so the 5e-2 bound leaves
  // ~3-7x headroom (the feature is below the eps resolution). Intersect
  // additionally returns one contour rather than two; that is the same sub-eps
  // fusion and is accepted here, not a separate bug.
  EXPECT_NEAR(std::fabs(TotalSignedArea(Boolean2D(
                  {rect, left, right}, {left, right}, OpType::Add, eps))),
              12.095, 5e-2 * 12.095)
      << "union area outside the eps*length floor";
  EXPECT_NEAR(std::fabs(TotalSignedArea(Boolean2D(
                  {rect, left, right}, {left, right}, OpType::Intersect, eps))),
              9.99, 5e-2 * 9.99)
      << "intersection area outside the eps*length floor";
}

// A visible, large-eps repro of the near-coincident missed-crossing open walk.
// Three triangles share a corner cluster on y=0 (gaps 1.5eps/3eps); a dropped
// transversal crossing leaves the retained edges with an in/out imbalance (an
// open walk -> empty union in release / closed-walk assert in debug). Unlike
// the production case where eps is ~3e-12 of the bbox, here eps is ~17% of the
// bbox (eps=1.75, bbox ~10.3) - the whole figure is eye-resolvable. It needs an
// explicit op-eps (production InferEps would not reach the cluster). Same class
// as the disabled near-coincident-corner case; re-enable once insertion keeps
// the dropped crossing (reaches general position).
TEST(CrossSectionComplex, VisibleMissedCrossingLargeEps) {
  const double eps = 1.75;
  const std::vector<vec2> verts = {
      {100, 0},    {93.99241891, -2.888671352},  {99.58902672, -0.3730219929},
      {97.375, 0}, {93.6604499, -5.188383117},   {103.521365, 0.7557026304},
      {94.75, 0},  {103.9628746, -0.9388442207}, {102.2214598, -2.31277084}};
  std::vector<EdgeM> edges;
  for (int t = 0; t < 3; ++t)
    for (int i = 0; i < 3; ++i)
      edges.push_back({3 * t + i, 3 * t + (i + 1) % 3, 1});
  const auto r =
      RemoveOverlaps2D(verts, edges, eps, /*debug=*/false, WindRule::Add);
  std::map<int, std::pair<int, int>> deg;  // vert -> (in, out)
  for (const auto& e : r.edges) {
    deg[e.v0].second++;
    deg[e.v1].first++;
  }
  int imbalanced = 0;
  for (const auto& kv : deg)
    if (kv.second.first != kv.second.second) ++imbalanced;
  EXPECT_EQ(imbalanced, 0) << "retained edges must form closed walks (dropped "
                              "crossing -> open walk)";
}

TEST(CrossSectionComplex, SweepSharedStartPreservesSubdivisions) {
  const Polygons input = {{{0, 0}, {4, 0}, {4, 4}},
                          {{0, 0}, {6, 0}, {6, 3}},
                          {{0, 0}, {4, 4}, {0, 4}}};
  using Segment = std::pair<vec2, vec2>;
  const std::vector<Segment> expected[] = {
      {{{0, 4}, {0, 0}},
       {{0, 0}, {4, 0}},
       {{4, 4}, {0, 4}},
       {{4, 0}, {6, 0}},
       {{4, 2}, {4, 4}},
       {{6, 3}, {4, 2}},
       {{6, 0}, {6, 3}}},
      {{{0, 0}, {4, 0}}, {{4, 2}, {0, 0}}, {{4, 0}, {4, 2}}},
      {{{0, 4}, {0, 0}},
       {{0, 0}, {4, 2}},
       {{4, 4}, {0, 4}},
       {{4, 2}, {4, 0}},
       {{4, 0}, {6, 0}},
       {{4, 2}, {4, 4}},
       {{6, 3}, {4, 2}},
       {{6, 0}, {6, 3}}}};
  const WindRule rules[] = {WindRule::Add, WindRule::Intersect,
                            WindRule::EvenOdd};
  for (int r = 0; r < 3; ++r) {
    SCOPED_TRACE(r);
    auto [verts, edges] = PolygonsToInput(input);
    const auto result = SweepWinding(edges, verts, rules[r]);
    ASSERT_EQ(result.size(), expected[r].size());
    for (size_t i = 0; i < result.size(); ++i) {
      EXPECT_EQ(verts[result[i].v0], expected[r][i].first);
      EXPECT_EQ(verts[result[i].v1], expected[r][i].second);
      EXPECT_EQ(result[i].mult, 1);
    }
  }
}

TEST(CrossSectionComplex, SweepOppositeOverlappingRemainders) {
  // The clockwise inner triangle shares part of the outer triangle's base.
  // The rectangle introduces events and crossings along these opposite edges.
  const Polygons input = {{{-2, 0}, {2, 0}, {0, 2}},
                          {{-1, 0}, {0, 1}, {2, 0}},
                          {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}};
  const std::vector<std::pair<vec2, vec2>> expected = {
      {{-2, 0}, {-1, 0}},  {{-1, 1}, {-2, 0}}, {{-1, 0}, {-1, -1}},
      {{-1, -1}, {1, -1}}, {{0, 2}, {-1, 1}},  {{1, 1}, {0, 2}},
      {{1, -1}, {1, 0.5}}, {{1, 0.5}, {2, 0}}, {{2, 0}, {1, 1}}};
  auto [verts, edges] = PolygonsToInput(input);
  const auto result = SweepWinding(edges, verts, WindRule::Add);
  ASSERT_EQ(result.size(), expected.size());
  for (size_t i = 0; i < result.size(); ++i) {
    EXPECT_EQ(verts[result[i].v0], expected[i].first);
    EXPECT_EQ(verts[result[i].v1], expected[i].second);
    EXPECT_EQ(result[i].mult, 1);
  }
}

TEST(CrossSectionComplex, SweepPreservesExtremeScaleResults) {
  // Exercise direct sweep inputs without public epsilon-based preprocessing.
  for (int exponent : {-1070, -1020, -500, 0, 500, 900}) {
    SCOPED_TRACE(exponent);
    const double scale = std::ldexp(1.0, exponent);
    for (WindRule rule :
         {WindRule::Add, WindRule::Intersect, WindRule::EvenOdd}) {
      auto verts =
          std::vector<vec2>{{0, 0}, {4 * scale, 0}, {2 * scale, 4 * scale}};
      const auto original = verts;
      const std::vector<EdgeM> edges = {{0, 1, 2}, {1, 2, 2}, {2, 0, 2}};
      const auto result = SweepWinding(edges, verts, rule);
      if (exponent < -500 || rule == WindRule::EvenOdd) {
        EXPECT_TRUE(result.empty());
      } else {
        ASSERT_EQ(result.size(), 3);
        const int from[] = {2, 0, 1}, to[] = {0, 1, 2};
        for (int i = 0; i < 3; ++i) {
          EXPECT_EQ(result[i].v0, from[i]);
          EXPECT_EQ(result[i].v1, to[i]);
          EXPECT_EQ(result[i].mult, 1);
        }
      }
      EXPECT_EQ(verts, original);
    }
  }
}

TEST(CrossSectionComplex, SweepHighDegreeSharedOriginExactEdges) {
  constexpr int count = 64;
  for (bool fanIn : {false, true}) {
    SCOPED_TRACE(fanIn);
    Polygons wedges;
    for (int i = 0; i < count; ++i) {
      if (fanIn)
        wedges.push_back({{0, 0}, {-4, 2.0 * i + 1}, {-4, 2.0 * i}});
      else
        wedges.push_back({{0, 0}, {4, 2.0 * i}, {4, 2.0 * i + 1}});
    }
    for (WindRule rule :
         {WindRule::Add, WindRule::Intersect, WindRule::EvenOdd}) {
      SCOPED_TRACE(static_cast<int>(rule));
      auto [verts, edges] = PolygonsToInput(wedges);
      const auto result = SweepWinding(edges, verts, rule);
      if (rule == WindRule::Intersect) {
        EXPECT_TRUE(result.empty());
        continue;
      }
      ASSERT_EQ(result.size(), 3 * count);
      for (int i = 0; i < count; ++i) {
        if (fanIn) {
          EXPECT_EQ(result[3 * i].v0, 3 * i + 1);
          EXPECT_EQ(result[3 * i].v1, 3 * i + 2);
          EXPECT_EQ(result[3 * i + 1].v0, 3 * i + 2);
          EXPECT_EQ(result[3 * i + 1].v1, 0);
          EXPECT_EQ(result[3 * i + 2].v0, 0);
          EXPECT_EQ(result[3 * i + 2].v1, 3 * i + 1);
        } else {
          EXPECT_EQ(result[2 * i].v0, 0);
          EXPECT_EQ(result[2 * i].v1, 3 * i + 1);
          EXPECT_EQ(result[2 * i + 1].v0, 3 * i + 2);
          EXPECT_EQ(result[2 * i + 1].v1, 0);
          EXPECT_EQ(result[2 * count + i].v0, 3 * i + 1);
          EXPECT_EQ(result[2 * count + i].v1, 3 * i + 2);
        }
      }
      for (const auto& edge : result) EXPECT_EQ(edge.mult, 1);
    }
  }
}

TEST(CrossSectionComplex, SweepThreeWayCrossingsExactEdges) {
  Polygons bands;
  for (int slope : {-1, 0, 1}) {
    const double m = slope;
    bands.push_back({{-1, -m}, {1, m}, {1, m + 12}, {-1, -m + 12}});
  }
  const std::vector<std::pair<vec2, vec2>> expected[] = {{{{-1, 0}, {-1, -1}},
                                                          {{-1, -1}, {0, 0}},
                                                          {{-1, 1}, {-1, 0}},
                                                          {{-1, 11}, {-1, 1}},
                                                          {{-1, 12}, {-1, 11}},
                                                          {{-1, 13}, {-1, 12}},
                                                          {{0, 12}, {-1, 13}},
                                                          {{0, 0}, {1, -1}},
                                                          {{1, 13}, {0, 12}},
                                                          {{1, -1}, {1, 0}},
                                                          {{1, 0}, {1, 1}},
                                                          {{1, 1}, {1, 11}},
                                                          {{1, 11}, {1, 12}},
                                                          {{1, 12}, {1, 13}}},
                                                         {{{-1, 1}, {-1, 0}},
                                                          {{-1, 0}, {0, 0}},
                                                          {{-1, 11}, {-1, 1}},
                                                          {{-1, 12}, {-1, 11}},
                                                          {{0, 12}, {-1, 12}},
                                                          {{0, 0}, {1, 0}},
                                                          {{1, 12}, {0, 12}},
                                                          {{1, 0}, {1, 1}},
                                                          {{1, 1}, {1, 11}},
                                                          {{1, 11}, {1, 12}}},
                                                         {{{-1, 0}, {-1, -1}},
                                                          {{-1, -1}, {0, 0}},
                                                          {{0, 0}, {-1, 0}},
                                                          {{-1, 11}, {-1, 1}},
                                                          {{-1, 1}, {0, 0}},
                                                          {{0, 12}, {-1, 11}},
                                                          {{-1, 13}, {-1, 12}},
                                                          {{-1, 12}, {0, 12}},
                                                          {{0, 12}, {-1, 13}},
                                                          {{0, 0}, {1, -1}},
                                                          {{1, 0}, {0, 0}},
                                                          {{0, 0}, {1, 1}},
                                                          {{1, 11}, {0, 12}},
                                                          {{0, 12}, {1, 12}},
                                                          {{1, 13}, {0, 12}},
                                                          {{1, -1}, {1, 0}},
                                                          {{1, 1}, {1, 11}},
                                                          {{1, 12}, {1, 13}}}};
  const WindRule rules[] = {WindRule::Add, WindRule::Intersect,
                            WindRule::EvenOdd};
  for (int r = 0; r < 3; ++r) {
    SCOPED_TRACE(r);
    auto [verts, edges] = PolygonsToInput(bands);
    const auto result = SweepWinding(edges, verts, rules[r]);
    ASSERT_EQ(result.size(), expected[r].size());
    for (size_t i = 0; i < result.size(); ++i) {
      EXPECT_EQ(verts[result[i].v0], expected[r][i].first);
      EXPECT_EQ(verts[result[i].v1], expected[r][i].second);
      EXPECT_EQ(result[i].mult, 1);
    }
  }
}

TEST(CrossSectionComplex, SweepGivesEqualPointsOneIndex) {
  // Vertex 4 equals vertex 0 under ==, but has -0 where vertex 0 has +0. The
  // output refers to the point by the first of the two indices and adds no
  // vertex.
  std::vector<vec2> verts = {{0.0, 0.0}, {1, 0}, {1, 1}, {0, 1}, {-0.0, -0.0}};
  const std::vector<EdgeM> edges = {{0, 1}, {1, 2}, {2, 3}, {3, 4}};
  const std::vector<OutEdge> out = SweepWinding(edges, verts, WindRule::Add);
  EXPECT_EQ(out.size(), 4);
  EXPECT_EQ(verts.size(), 5);
  int atOrigin = 0;
  for (const OutEdge& e : out) {
    EXPECT_NE(e.v0, 4);
    EXPECT_NE(e.v1, 4);
    atOrigin += (e.v0 == 0) + (e.v1 == 0);
  }
  EXPECT_EQ(atOrigin, 2);
}

TEST(CrossSectionComplex, SweepPreservesSignedZeroRepresentative) {
  // Preserve the first live map-key representative when +0 and -0 compare
  // equal.
  const Polygons input = {{{-0.0, -1}, {-0.0, 1}, {-2, -0.0}, {1, 0}},
                          {{1, 1}, {-2, 2}, {2, -1}, {1, 2}, {-2, -2}}};
  auto [verts, edges] = PolygonsToInput(input);
  const auto result = OutEdgesToPolygons(
      verts, SweepWinding(edges, verts, WindRule::Intersect));
  const SimplePolygon expected = {
      {-0x1.47ae147ae148p-4, 0x1.1eb851eb851ecp-1},
      {-0.5, 0.0},
      {0.0, 0.0},
      {-0.0, 0.5},
      {0x1.2492492492492p-2, 0x1.2492492492492p-2},
      {1, 1},
      {0x1.9999999999997p-2, 0x1.3333333333333p+0},
      {0.0, 0x1.5555555555557p-1},
      {-0.0, 1},
      {-0x1.999999999999ap-2, 0x1.999999999999ap-1}};
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0].size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(result[0][i], expected[i]);
    for (int axis = 0; axis < 2; ++axis)
      EXPECT_EQ(std::signbit(result[0][i][axis]),
                std::signbit(expected[i][axis]));
  }
}

TEST(CrossSectionComplex, SignedZeroReducerPreservesPublicCoordinateBits) {
  const Polygons input = {{{0, -2}, {1, -2}, {0, 2}},
                          {{1, 2}, {-1, 1}, {-0.0, 0}},
                          {{-1, -1}, {2, -2}, {-1, 1}}};
  const Polygons actual = CrossSection(input).ToPolygons();
  // Preserve raw order and double encodings, including +0 at (0, 1.5).
  const SimplePolygon expected = {{-1, 1},
                                  {-1, -1},
                                  {0.0, -0x1.5555555555555p+0},
                                  {0.0, -2},
                                  {1, -2},
                                  {0x1.d1745d1745d17p-1, -0x1.a2e8ba2e8ba2ep+0},
                                  {2, -2},
                                  {0x1.5555555555555p-1, -0x1.5555555555555p-1},
                                  {0x1.5555555555555p-2, 0x1.5555555555555p-1},
                                  {1, 2},
                                  {0x1.c71c71c71c71cp-4, 0x1.8e38e38e38e39p+0},
                                  {0.0, 2},
                                  {0.0, 1.5}};
  auto bits = [](double value) {
    uint64_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
  };
  ASSERT_EQ(actual.size(), 1);
  ASSERT_EQ(actual[0].size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i)
    for (int axis = 0; axis < 2; ++axis)
      EXPECT_EQ(bits(actual[0][i][axis]), bits(expected[i][axis]))
          << "vertex " << i << " axis " << axis;
}

TEST(CrossSectionComplex, SweepRequeuedRemaindersExactOutput) {
  // When the arrangement sweep splits an edge, it requeues the remainder as a
  // pending edge. Inputs whose crossings are exact rarely reach the cases
  // below; in these, crossings round to points about an ulp apart. The
  // expected output keeps the resulting ulp-scale features, such as the
  // near-duplicate vertices at (2, 8/3). The first two cases reach the merge
  // of equal pending edges but don't depend on it: unmerged, the equal edges
  // are emitted separately and their multiplicities sum in the output.
  // SweepOppositeOverlappingRemainders does depend on it. The third case
  // depends on the sweep erasing an event before processing it.
  struct Case {
    const char* name;
    Polygons input;
    Polygons expected;
  };
  const Case cases[] = {
      {"two opposite remainders cancel",
       {{{1, 3}, {4, 3}, {0, 0}},
        {{1, 1}, {3, 0}, {4, 0}},
        {{1, 0}, {2, 4}, {3, 3}}},
       {{{0x1.3333333333333p0, 0x1.ccccccccccccdp-1},
         {0x1.38e38e38e38e4p0, 0x1.c71c71c71c71cp-1},
         {0x1.3b13b13b13b14p0, 0x1.d89d89d89d89dp-1}},
        {{0x1.8ba2e8ba2e8bap0, 0x1.a2e8ba2e8ba2ep-1},
         {0x1.8p0, 0x1.8p-1},
         {3, 0},
         {4, 0}}}},
      {"a remainder adds to a pending edge",
       {{{3, 3}, {0, 2}, {3, 1}, {1, 4}, {4, 0}}, {{1, 3}, {4, 3}, {4, 2}}},
       {{{0x1.e8ba2e8ba2e8bp0, 0x1.51745d1745d18p1}, {0, 2}, {3, 1}},
        {{2, 0x1.5555555555556p1},
         {0x1.ffffffffffffep0, 0x1.5555555555556p1},
         {4, 0},
         {0x1.ap1, 0x1.2p1}}}},
      {"a remainder starts at the current event",
       {{{1, 1}, {0, 2}, {3, 1}},
        {{2, 2}, {1, 4}, {4, 1}},
        {{1, 0}, {4, 3}, {0, 0}},
        {{3, 3}, {4, 1}, {2, 1}}},
       {{{0, 0}, {1, 0}, {2, 1}, {0x1.5555555555555p0, 1}},
        {{0x1.d89d89d89d89ep0, 0x1.6276276276276p0},
         {0x1.1249249249249p1, 0x1.4924924924924p0},
         {0x1.3333333333333p1, 0x1.ccccccccccccdp0}},
        {{0x1.a2e8ba2e8ba2ep1, 0x1.3a2e8ba2e8ba3p1},
         {0x1.aaaaaaaaaaaaap1, 0x1.2aaaaaaaaaaaap1},
         {4, 3}}}},
      {"a remainder starts an ulp before the current event",
       {{{3, 2}, {2, 4}, {2, 3}, {3, 3}},
        {{2, 3}, {1, 2}, {2, 2}},
        {{4, 4}, {4, 3}, {1, 2}}},
       {{{1, 2}, {2, 2}, {2, 0x1.2aaaaaaaaaaabp1}},
        {{2, 3}, {0x1.4p1, 3}, {2, 4}},
        {{1, 2}, {2, 0x1.5555555555555p1}, {2, 3}}}},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    const Polygons actual = CrossSection(c.input).ToPolygons();
    ASSERT_EQ(actual.size(), c.expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
      ASSERT_EQ(actual[i].size(), c.expected[i].size());
      for (size_t j = 0; j < actual[i].size(); ++j)
        EXPECT_EQ(actual[i][j], c.expected[i][j])
            << "polygon " << i << " vertex " << j;
    }
  }
}

namespace {

// Fixed repetitions provide a timing signal for the weekly benchmark suite.
void ExpectRepeatedSweep(const Polygons& input, int repetitions,
                         size_t expectedEdges, size_t expectedContours,
                         double expectedArea) {
  const auto [inputVerts, edges] = PolygonsToInput(input);
  for (int i = 0; i < repetitions; ++i) {
    auto verts = inputVerts;
    const auto result = SweepWinding(edges, verts, WindRule::Add);
    ASSERT_EQ(result.size(), expectedEdges);
    if (i == 0) {
      const auto polys = OutEdgesToPolygons(verts, result);
      EXPECT_EQ(polys.size(), expectedContours);
      EXPECT_NEAR(TotalSignedArea(polys), expectedArea, 1e-9);
    }
  }
}

}  // namespace

TEST(CrossSectionComplex, SweepManySeparatedContours) {
  Polygons rectangles;
  for (int i = 0; i < 512; ++i) {
    const double y = 4 * i;
    rectangles.push_back({{0, y}, {100, y}, {100, y + 1}, {0, y + 1}});
  }
  ExpectRepeatedSweep(rectangles, 32, 4 * 512, 512, 100.0 * 512);
}

TEST(CrossSectionComplex, SweepManySeparatedContoursRotated90) {
  Polygons rectangles;
  for (int i = 0; i < 512; ++i) {
    const double y = 4 * i;
    rectangles.push_back({{-y, 0}, {-y, 100}, {-y - 1, 100}, {-y - 1, 0}});
  }
  ExpectRepeatedSweep(rectangles, 32, 4 * 512, 512, 100.0 * 512);
}

TEST(CrossSectionComplex, SweepCrossingContours) {
  Polygons bands;
  for (int i = 0; i < 32; ++i) {
    const double y = 4 * i;
    bands.push_back({{0, y}, {128, y + 128}, {128, y + 129}, {0, y + 1}});
    bands.push_back({{0, y + 128}, {128, y}, {128, y + 1}, {0, y + 129}});
  }
  // Each of the 32x32 crossings contributes four corners and area 1/2;
  // the connected union surrounds 31x31 holes.
  ExpectRepeatedSweep(bands, 8, 4 * 64 + 4 * 32 * 32, 1 + 31 * 31,
                      128.0 * 64 - 0.5 * 32 * 32);
}

TEST(CrossSectionComplex, SweepCrossingMeetsStaticEvent) {
  // Two diagonals cross at (2, 2), queuing a remainder on (2, 2)->(4, 4) at an
  // existing static vertex. Triangle c starts at (2, 2) with a coincident
  // same-direction edge; dropping either contribution makes Intersect return
  // empty instead of area 4.
  const SimplePolygon a = {{0, 0}, {4, 4}, {0, 4}};
  const SimplePolygon b = {{0, 4}, {4, 0}, {4, 4}};
  const SimplePolygon c = {{2, 2}, {4, 4}, {2, 4}};

  auto [verts, edges] = PolygonsToInput({a, b, c});
  const auto out = SweepWinding(edges, verts, WindRule::Intersect);
  const auto polys = OutEdgesToPolygons(verts, out);
  EXPECT_EQ(polys.size(), 1u);
  EXPECT_NEAR(TotalSignedArea(polys), 4.0, 1e-9);
}

TEST(CrossSectionComplex, SweepManyContoursFewCrossings) {
  // 40x40 grid of unit squares crossed by 4 horizontal bars. Most events come
  // from uncrossed static endpoints, while each bar creates 160 crossings
  // along its row.
  constexpr int kSide = 40;
  constexpr int kBarRows[] = {4, 14, 24, 34};
  constexpr int kNumBars = 4;
  Polygons input;
  input.reserve(kSide * kSide + kNumBars);
  for (int y = 0; y < kSide; ++y) {
    for (int x = 0; x < kSide; ++x) {
      const double x0 = 3 * x;
      const double y0 = 3 * y;
      input.push_back({{x0, y0}, {x0 + 1, y0}, {x0 + 1, y0 + 1}, {x0, y0 + 1}});
    }
  }
  const double xMax = 3 * kSide;
  for (const int row : kBarRows) {
    const double y0 = 3 * row + 0.25;
    input.push_back({{-1, y0}, {xMax, y0}, {xMax, y0 + 0.5}, {-1, y0 + 0.5}});
  }
  const size_t uncrossed = kSide * (kSide - kNumBars);
  // Each bar fuses kSide squares into one contour with 2 vertical ends plus
  // top and bottom chains of (kSide + 1) bar segments and 3*kSide cap edges.
  const size_t edgesPerBar = 2 + 2 * ((kSide + 1) + 3 * kSide);
  const double barArea = (xMax + 1) * 0.5 + kSide * 0.5;
  ExpectRepeatedSweep(input, 16, 4 * uncrossed + kNumBars * edgesPerBar,
                      uncrossed + kNumBars, uncrossed + kNumBars * barArea);
}

TEST(CrossSectionComplex, OffsetRoundMergingContours) {
  constexpr int side = 8;
  constexpr int segments = 32;
  constexpr double delta = 1.25;
  Polygons squares;
  for (int y = 0; y < side; ++y) {
    for (int x = 0; x < side; ++x) {
      const double a = 3 * x;
      const double b = 3 * y;
      squares.push_back({{a, b}, {a + 1, b}, {a + 1, b + 1}, {a, b + 1}});
    }
  }
  const CrossSection input(squares);
  // Adjacent round offsets overlap, but diagonal pairs do not, leaving 49
  // holes.
  const double squareArea = 1 + 4 * delta + kPi * delta * delta;
  const double overlapArea = 2 * delta - 2 +
                             2 * delta * delta * std::acos(1 / delta) -
                             2 * std::sqrt(delta * delta - 1);
  const double roundArea =
      side * side * squareArea - 2 * side * (side - 1) * overlapArea;
  // Bound the inscribed arcs' area loss by one disk's faceting error per
  // square.
  const double facetLoss =
      delta * delta * (kPi - segments * std::sin(2 * kPi / segments) / 2);
  for (int i = 0; i < 16; ++i) {
    const auto result =
        input.Offset(delta, CrossSection::JoinType::Round, 2.0, {segments});
    ASSERT_EQ(result.NumContour(), 1 + (side - 1) * (side - 1));
    ASSERT_EQ(result.NumVert(), 736);
    if (i == 0) {
      EXPECT_GE(result.Area(), roundArea - side * side * facetLoss - 1e-6);
      EXPECT_LE(result.Area(), roundArea + 1e-6);
      const auto bounds = result.Bounds();
      EXPECT_EQ(bounds.min, vec2(-delta));
      EXPECT_EQ(bounds.max, vec2(3 * (side - 1) + 1 + delta));
    }
  }
}

TEST(CrossSectionComplex, OffsetMiterWavyRing) {
  // Timed: a detailed contour whose offset edges cross one another in every
  // wave, since the offset distance exceeds the waves' radius of curvature.
  constexpr int n = 4096;
  SimplePolygon ring;
  for (int i = 0; i < n; ++i) {
    const double a = 2 * kPi * i / n;
    const double r = 50 + 0.5 * std::sin(256 * a);
    ring.push_back({r * std::cos(a), r * std::sin(a)});
  }
  const CrossSection input(ring);
  // The input lies between circles of radius 49.5 (less a margin for chords)
  // and 50.5. With the default miter limit of 2, an outward offset reaches at
  // most 2 * delta past the larger circle.
  const double inner = 49.49;
  const double outer = 50.5;
  for (int i = 0; i < 2; ++i) {
    for (double delta : {1.0, -1.0}) {
      SCOPED_TRACE(delta);
      const auto result = input.Offset(delta, CrossSection::JoinType::Miter);
      ASSERT_EQ(result.NumContour(), 1);
      // The fill rule trims the crossing offset edges to 512 corners.
      EXPECT_EQ(result.NumVert(), 512);
      const double reach = delta > 0 ? 2 * delta : delta;
      EXPECT_GT(result.Area(), kPi * (inner + delta) * (inner + delta));
      EXPECT_LT(result.Area(), kPi * (outer + reach) * (outer + reach));
    }
  }
}

TEST(CrossSectionComplex, OffsetMiterCleanupChain) {
  // Timed: shrink, grow by twice as much, then shrink again. This common
  // cleanup removes details narrower than the offset and leaves the rest in
  // place. The offset is small compared to every feature, so the cost depends
  // on the number of corners rather than crossings, and each offset takes the
  // previous one's output.
  constexpr int side = 16;
  constexpr int tips = 16;
  constexpr double delta = 1.0 / 256;
  Polygons stars;
  for (int y = 0; y < side; ++y) {
    for (int x = 0; x < side; ++x) {
      SimplePolygon star;
      for (int i = 0; i < 2 * tips; ++i) {
        const double a = kPi * i / tips;
        const double r = i % 2 == 0 ? 1.0 : 0.85;
        star.push_back({3 * x + r * std::cos(a), 3 * y + r * std::sin(a)});
      }
      stars.push_back(star);
    }
  }
  const CrossSection input(stars);
  ASSERT_EQ(input.NumVert(), side * side * 2 * tips);
  CrossSection result = input;
  for (int i = 0; i < 3; ++i) {
    result = result.Offset(-delta, CrossSection::JoinType::Miter)
                 .Offset(2 * delta, CrossSection::JoinType::Miter)
                 .Offset(-delta, CrossSection::JoinType::Miter);
    ASSERT_EQ(result.NumContour(), side * side);
    // Every corner angle exceeds 60 degrees, the sharpest corner the default
    // miter limit allows, so no join is squared and the chain returns the
    // input shape.
    EXPECT_NEAR(result.Area(), input.Area(), 1e-9 * input.Area());
  }
  // Each corner stays one vertex through the whole chain.
  EXPECT_EQ(result.NumVert(), side * side * 2 * tips);
}

TEST(CrossSectionComplex, DifferenceManyContoursFewCrossings) {
  // Timed: 1600 small rings minus 16 large circles. Few edges cross, so this
  // measures the cost per edge rather than per crossing.
  constexpr int side = 40;
  constexpr int segments = 32;
  constexpr double ringRadius = 0.4;
  constexpr double holeRadius = 2.5;
  Polygons rings;
  for (int y = 0; y < side; ++y) {
    for (int x = 0; x < side; ++x) {
      SimplePolygon ring;
      for (int k = 0; k < segments; ++k) {
        const double a = 2 * kPi * k / segments;
        ring.push_back(
            {x + ringRadius * std::cos(a), y + ringRadius * std::sin(a)});
      }
      rings.push_back(ring);
    }
  }
  std::vector<CrossSection> operands = {CrossSection(rings)};
  std::vector<vec2> holeCenters;
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 4; ++i) {
      holeCenters.push_back({5.3 + 10 * i, 5.3 + 10 * j});
      operands.push_back(CrossSection::Circle(holeRadius, {segments})
                             .Translate(holeCenters.back()));
    }
  }
  // A ring inside a hole's inscribed circle is removed. Any other ring that
  // reaches inside the hole's circumscribed circle may be cut; counting those
  // bounds the area from below.
  const double inscribed = holeRadius * std::cos(kPi / segments);
  int removed = 0, cut = 0;
  for (int y = 0; y < side; ++y) {
    for (int x = 0; x < side; ++x) {
      for (const vec2& c : holeCenters) {
        const double d = la::length(vec2(x, y) - c);
        if (d + ringRadius <= inscribed) {
          ++removed;
        } else if (d - ringRadius < holeRadius) {
          ++cut;
        }
      }
    }
  }
  const double ringArea =
      segments * ringRadius * ringRadius * std::sin(2 * kPi / segments) / 2;
  const double maxArea = (side * side - removed) * ringArea;
  for (int i = 0; i < 2; ++i) {
    const auto result = CrossSection::BatchBoolean(operands, OpType::Subtract);
    ASSERT_EQ(result.NumContour(), side * side - removed);
    if (i == 0) {
      EXPECT_LE(result.Area(), maxArea + 1e-9);
      EXPECT_GE(result.Area(), maxArea - cut * ringArea);
      EXPECT_GT(cut, 0);
    }
  }
}

namespace {

constexpr int kLocalClipSide = 28;

// An accumulated section and clips that each reach a small part of it: 28x28
// annuli (1,568 contours, 50,176 vertices) and 16 small circles that each cut
// one annulus. With `bars`, the clips also include four thin diagonal bars.
// The bars pass between the annuli without touching them, but they cross the
// corners of the bounding boxes of the annuli along their path.
std::vector<CrossSection> LocalClipOperands(bool bars) {
  constexpr int side = kLocalClipSide;
  constexpr int segments = 32;
  Polygons annuli;
  for (int y = 0; y < side; ++y) {
    for (int x = 0; x < side; ++x) {
      const vec2 center(3 * x, 3 * y);
      SimplePolygon outer, inner;
      for (int i = 0; i < segments; ++i) {
        const double degrees = 360.0 * i / segments;
        const vec2 dir(cosd(degrees), sind(degrees));
        outer.push_back(center + dir);
        inner.push_back(center + 0.5 * vec2(dir.x, -dir.y));
      }
      annuli.push_back(std::move(outer));
      annuli.push_back(std::move(inner));
    }
  }
  std::vector<CrossSection> operands = {CrossSection(annuli)};
  for (int k = 0; k < 16; ++k) {
    const vec2 center(3 * ((5 * k) % side) + 0.8, 3 * ((11 * k + 3) % side));
    operands.push_back(CrossSection::Circle(0.4, {16}).Translate(center));
  }
  if (!bars) return operands;
  // The lines y = x + 1.5 + 6m pass at least 1.5 / sqrt(2) from every center.
  const double x0 = -2, x1 = 3 * side + 1;
  for (int m = -2; m < 2; ++m) {
    const double c = 1.5 + 6 * m;
    operands.push_back(CrossSection(SimplePolygon{{x0, x0 + c - 0.03},
                                                  {x1, x1 + c - 0.03},
                                                  {x1, x1 + c + 0.03},
                                                  {x0, x0 + c + 0.03}}));
  }
  return operands;
}

void BatchSubtractLocalClips(bool bars) {
  const std::vector<CrossSection> operands = LocalClipOperands(bars);
  ASSERT_EQ(operands[0].NumContour(), 2 * kLocalClipSide * kLocalClipSide);
  for (int i = 0; i < 8; ++i) {
    const CrossSection result =
        CrossSection::BatchBoolean(operands, OpType::Subtract);
    // Subtracting each circle cuts an annulus open, joining its outline and
    // hole into one contour, and the bars remove nothing.
    ASSERT_EQ(result.NumContour(), 2 * kLocalClipSide * kLocalClipSide - 16);
    ASSERT_EQ(result.NumVert(), 50208);
    if (i == 0) {
      EXPECT_NEAR(result.Area(), 1829.7672076964557, 1e-6);
    }
  }
}

}  // namespace

TEST(CrossSectionComplex, BatchSubtractLocalClips) {
  BatchSubtractLocalClips(false);
}

TEST(CrossSectionComplex, BatchSubtractLocalClipsAndBars) {
  BatchSubtractLocalClips(true);
}

namespace {

SimplePolygon RegularPolygon(vec2 center, double radius, int n, double phase,
                             bool ccw) {
  SimplePolygon loop(n);
  for (int i = 0; i < n; ++i) {
    const double degrees = phase + 360.0 * (ccw ? i : n - i) / n;
    loop[i] = center + radius * vec2(cosd(degrees), sind(degrees));
  }
  return loop;
}

}  // namespace

// Boolean2DOfRegularized gives the same contours as Boolean2D, in any order.
// The test compares vertices within eps rather than exactly because a crossing
// between arranged edges can round differently: the sweep tests two edges for
// a crossing only once they are adjacent, and in Boolean2D an edge of a skipped
// contour between them can delay that test.
TEST(CrossSectionComplex, SkipUnreachedMatchesBoolean2D) {
  std::mt19937_64 rng(7);
  auto unit = [&rng]() {
    return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
  };
  constexpr int side = 6;
  for (int trial = 0; trial < 256; ++trial) {
    Polygons raw;
    for (int y = 0; y < side; ++y) {
      for (int x = 0; x < side; ++x) {
        const vec2 c(4 * x, 4 * y);
        const double phase = 90 * unit();
        switch (rng() % 4) {
          case 0:
            raw.push_back(RegularPolygon(c, 1.5, 12, phase, true));
            break;
          case 1:
            raw.push_back(RegularPolygon(c, 1.5, 12, phase, true));
            raw.push_back(RegularPolygon(c, 0.8, 8, phase, false));
            break;
          case 2:
            raw.push_back(RegularPolygon(c, 1.6, 4, phase, true));
            raw.push_back(RegularPolygon(c, 1.0, 4, phase, false));
            raw.push_back(RegularPolygon(c, 0.4, 4, phase, true));
            break;
          default:
            break;
        }
      }
    }
    CrossSection subject = CrossSection(raw).Rotate(37.0 * trial);
    if (trial % 2) subject = subject.Mirror({1, 0});
    const Polygons a = subject.ToPolygons();
    Polygons b;
    const int numClips = static_cast<int>(rng() % 5);
    for (int k = 0; k < numClips; ++k) {
      const vec2 p(4 * side * unit() - 2, 4 * side * unit() - 2);
      switch (rng() % 4) {
        case 0:  // small, either orientation
          b.push_back(
              RegularPolygon(p, 0.2 + unit(), 6, 90 * unit(), rng() % 4 != 0));
          break;
        case 1: {  // long thin bar
          const vec2 q(4 * side * unit() - 2, 4 * side * unit() - 2);
          const vec2 n = 0.02 * la::normalize(vec2(p.y - q.y, q.x - p.x));
          b.push_back({p - n, q - n, q + n, p + n});
          break;
        }
        case 2: {  // enclosing a block of cells
          const vec2 q = p + vec2(4 + 8 * unit(), 4 + 8 * unit());
          b.push_back({p, {q.x, p.y}, q, {p.x, q.y}});
          break;
        }
        default:  // around one cell, inside its hole, or around its island
          b.push_back(
              RegularPolygon(vec2(4 * (rng() % side), 4 * (rng() % side)),
                             (rng() % 2) ? 1.9 : 0.6, 4, 45, true));
          break;
      }
    }
    const double eps = InferEps(a, b);
    // Under Intersect, Boolean2D treats an area that two contours of `b` both
    // cover as covered by both operands, unless the operands' bounds are
    // separated. A CrossSection intersection always has one regularized
    // section as its second operand, so this test uses one too.
    const Polygons bRegularized = CrossSection(b).ToPolygons();
    for (const OpType op : {OpType::Add, OpType::Subtract, OpType::Intersect}) {
      const Polygons& clip = op == OpType::Intersect ? bRegularized : b;
      const Polygons expected = SortedContours(Boolean2D(a, clip, op));
      const Polygons result =
          SortedContours(Boolean2DOfRegularized(a, clip, op));
      ASSERT_EQ(result.size(), expected.size())
          << "trial " << trial << " op " << static_cast<int>(op);
      for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(result[i].size(), expected[i].size())
            << "trial " << trial << " op " << static_cast<int>(op)
            << " contour " << i;
        for (size_t j = 0; j < expected[i].size(); ++j) {
          ASSERT_LE(la::length(result[i][j] - expected[i][j]), eps)
              << "trial " << trial << " op " << static_cast<int>(op)
              << " contour " << i << " vertex " << j;
        }
      }
    }
  }
}

// Contours that share a vertex: outlines touching at a corner, touching holes,
// and an island touching its hole. Boolean2D traces each such group as one
// walk, so the two functions can split a group into contours differently, but
// they must give exactly the same boundary edges. Integer coordinates and
// axis-aligned clips make every crossing exact.
TEST(CrossSectionComplex, SkipUnreachedPinchedContoursKeepEdges) {
  std::mt19937_64 rng(11);
  constexpr int side = 6;
  auto edges = [](const Polygons& polys) {
    std::vector<std::array<double, 4>> out;
    for (const auto& loop : polys)
      for (size_t i = 0; i < loop.size(); ++i) {
        const vec2 p = loop[i], q = loop[(i + 1) % loop.size()];
        out.push_back({p.x, p.y, q.x, q.y});
      }
    std::sort(out.begin(), out.end());
    return out;
  };
  for (int trial = 0; trial < 64; ++trial) {
    Polygons raw;
    auto square = [&](double x, double y, double s, bool ccw) {
      SimplePolygon loop = {{x, y}, {x + s, y}, {x + s, y + s}, {x, y + s}};
      if (!ccw) std::reverse(loop.begin(), loop.end());
      raw.push_back(loop);
    };
    for (int y = 0; y < side; ++y) {
      for (int x = 0; x < side; ++x) {
        const double cx = 8 * x, cy = 8 * y;
        switch (rng() % 4) {
          case 0:  // two squares touching at a corner
            square(cx, cy, 2, true);
            square(cx + 2, cy + 2, 2, true);
            break;
          case 1:  // two holes touching at a corner
            square(cx, cy, 6, true);
            square(cx + 1, cy + 1, 2, false);
            square(cx + 3, cy + 3, 2, false);
            break;
          case 2:  // an island touching its hole at a corner
            square(cx, cy, 6, true);
            square(cx + 1, cy + 1, 4, false);
            raw.push_back(
                {{cx + 1, cy + 1}, {cx + 3, cy + 2}, {cx + 2, cy + 3}});
            break;
          default:  // a lone square
            square(cx, cy, 3, true);
            break;
        }
      }
    }
    const Polygons a = CrossSection(raw).Translate({-1, 2}).ToPolygons();
    Polygons b;
    const int numClips = static_cast<int>(rng() % 4);
    for (int k = 0; k < numClips; ++k) {
      const double x = 0.5 * (rng() % (16 * side)) - 1;
      const double y = 0.5 * (rng() % (16 * side)) + 2;
      const double w = 0.5 * (1 + rng() % 12), h = 0.5 * (1 + rng() % 12);
      b.push_back({{x, y}, {x + w, y}, {x + w, y + h}, {x, y + h}});
    }
    for (const OpType op : {OpType::Add, OpType::Subtract, OpType::Intersect}) {
      const Polygons expected = Boolean2D(a, b, op);
      const Polygons result = Boolean2DOfRegularized(a, b, op);
      EXPECT_EQ(edges(result), edges(expected))
          << "trial " << trial << " op " << static_cast<int>(op);
    }
  }
}
