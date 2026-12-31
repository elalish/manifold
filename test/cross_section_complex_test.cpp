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
#include "polygon_corpus.h"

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
// output, deliberately not reusing the engine's own.
bool ValidVertId(int v, const std::vector<vec2>& verts) {
  return 0 <= v && v < static_cast<int>(verts.size());
}

int StrictSide(vec2 a, vec2 b, vec2 p, double tol) {
  const vec2 d = b - a;
  const double threshold = tol * la::length(d);
  const double area = la::cross(d, p - a);
  return (area > threshold) - (area < -threshold);
}

bool SegmentsHaveStrictCrossing(vec2 a0, vec2 a1, vec2 b0, vec2 b1,
                                double tol) {
  const int b0Side = StrictSide(a0, a1, b0, tol);
  const int b1Side = StrictSide(a0, a1, b1, tol);
  const int a0Side = StrictSide(b0, b1, a0, tol);
  const int a1Side = StrictSide(b0, b1, a1, tol);
  return b0Side * b1Side < 0 && a0Side * a1Side < 0;
}

// The number of grid points of a result. They are its first vertices.
int NumGridVerts(const OverlapResult& result) {
  const std::vector<int>& grid = result.inputVert2Grid;
  return grid.empty() ? 0 : 1 + *std::max_element(grid.begin(), grid.end());
}

// Whether p is on the segment from a to b and not at an end, with no
// tolerance. The products are compared with their rounding errors, so the
// answer is exact when the differences are, as for whole numbers.
bool PointInSegmentInterior(vec2 p, vec2 a, vec2 b) {
  const vec2 d = b - a, q = p - a;
  const double l = d.x * q.y, r = d.y * q.x;
  if (l != r || std::fma(d.x, q.y, -l) != std::fma(d.y, q.x, -r)) return false;
  return la::dot(q, d) > 0 && la::dot(p - b, d) < 0;
}

// Independent oracle for the edges Arrange2D retains. Checks: the vertices are
// finite and no two are equal; the edges are valid and none has equal ends;
// edge balance is conserved (the signed multiplicity at each input vertex
// matches the input's, and is zero at a crossing); no two edges without a
// common end cross by more than `tol`; no vertex of an edge is exactly inside
// another edge. Features closer than `tol` are otherwise valid: the
// arrangement keeps them.
::testing::AssertionResult CheckRetainedGraphValidity(
    const OverlapResult& result, const std::vector<EdgeM>& inputEdges,
    double tol) {
  const std::vector<int>& inputVert2Grid = result.inputVert2Grid;
  const int numGridVerts = NumGridVerts(result);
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

  for (int a = 0; a < static_cast<int>(result.verts.size()); ++a) {
    for (int b = a + 1; b < static_cast<int>(result.verts.size()); ++b) {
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
    if (edge.v0 == edge.v1) {
      std::ostringstream out;
      out << "retained edge " << i << " is degenerate: " << edge.v0 << " -> "
          << edge.v1;
      return fail(out.str());
    }
  }

  std::vector<EdgeM> remapped;
  remapped.reserve(inputEdges.size());
  for (const auto& edge : inputEdges) {
    if (edge.v0 < 0 || edge.v0 >= static_cast<int>(inputVert2Grid.size()) ||
        edge.v1 < 0 || edge.v1 >= static_cast<int>(inputVert2Grid.size())) {
      std::ostringstream out;
      out << "input edge has verts outside inputVert2Grid: " << edge.v0
          << " -> " << edge.v1;
      return fail(out.str());
    }
    const int a = inputVert2Grid[edge.v0];
    const int b = inputVert2Grid[edge.v1];
    if (a != b) remapped.push_back({a, b, edge.mult});
  }

  const auto expected = ComputeBalance(remapped);
  const auto actual = ComputeBalance(result.edges);
  for (int v = 0; v < static_cast<int>(result.verts.size()); ++v) {
    const int expectedBalance =
        expected.count(v) ? expected.find(v)->second : 0;
    const int actualBalance = actual.count(v) ? actual.find(v)->second : 0;
    const int target = (v < numGridVerts) ? expectedBalance : 0;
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
      if (SegmentsHaveStrictCrossing(result.verts[a.v0], result.verts[a.v1],
                                     result.verts[b.v0], result.verts[b.v1],
                                     tol)) {
        std::ostringstream out;
        out << "retained edges " << i << " and " << j
            << " still have a strict crossing";
        return fail(out.str());
      }
    }
  }

  for (int i = 0; i < static_cast<int>(result.edges.size()); ++i) {
    const auto& edge = result.edges[i];
    for (const auto& other : result.edges) {
      for (const int v : {other.v0, other.v1}) {
        if (v != edge.v0 && v != edge.v1 &&
            PointInSegmentInterior(result.verts[v], result.verts[edge.v0],
                                   result.verts[edge.v1])) {
          std::ostringstream out;
          out << "retained vertex " << v << " is inside retained edge " << i
              << " (" << edge.v0 << " -> " << edge.v1 << "), which is not split"
              << " there";
          return fail(out.str());
        }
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

OverlapResult CleanupPassLikeIterate(const OverlapResult& result) {
  return Arrange2D(result.verts, EdgesFromOverlapResult(result), WindRule::Add);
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
    std::sort(fp.begin(), fp.end());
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

// A length a little above the rounding of the coordinates, for the checks
// below that allow a tolerance. The arrangement itself uses none.
double Tol(const Polygons& a, const Polygons& b) {
  Rect box;
  for (const Polygons* polys : {&a, &b})
    for (const SimplePolygon& loop : *polys)
      for (const vec2& v : loop) box.Union(v);
  return EpsilonFromScale(box.Scale());
}

OverlapResult Arrange(const Polygons& input, WindRule rule) {
  const auto [verts, edges] = PolygonsToInput(input);
  return Arrange2D(verts, edges, rule);
}

// Directed segments as {x0, y0, x1, y1}, sorted, so that a test does not
// depend on the order of the output.
using Segments = std::vector<std::array<double, 4>>;

Segments Sorted(const std::vector<std::pair<vec2, vec2>>& segments) {
  Segments out;
  for (const auto& [a, b] : segments) out.push_back({a.x, a.y, b.x, b.y});
  std::sort(out.begin(), out.end());
  return out;
}

Segments SortedSegments(const OverlapResult& r) {
  std::vector<std::pair<vec2, vec2>> segments;
  for (const EdgeM& e : r.edges) {
    EXPECT_EQ(e.mult, 1);
    segments.push_back({r.verts[e.v0], r.verts[e.v1]});
  }
  return Sorted(segments);
}

}  // namespace

// Constructed verts may sit closer than eps only around a genuinely sub-eps
// crossing tangle. Inputs whose features are all far above eps must not
// silently acquire sub-eps output verts.
TEST(CrossSectionComplex, CleanInputsKeepEpsSeparatedVerts) {
  const Polygons a = {{{0., 0.}, {4., 0.}, {4., 4.}, {0., 4.}}};
  const Polygons b = {{{2., 2.}, {6., 2.}, {6., 6.}, {2., 6.}}};
  const double eps = Tol(a, b);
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
// Arrange2D does so through a boolean Add on a hard mixed-scale input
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

  // Run Arrange2D on the Boolean's output and check that the
  // per-vertex edge balance is preserved (sum of mult on outgoing
  // minus incoming) for surviving verts, zero for newly-introduced.
  const auto [verts, edges] = manifold::PolygonsToInput(resultPolys);
  if (verts.empty()) GTEST_SKIP() << "Boolean output collapsed to empty";
  const double eps = Tol(resultPolys, {});
  const auto overlapResult = Arrange2D(verts, edges, WindRule::Add);

  std::vector<manifold::EdgeM> remapped;
  for (const auto& edge : edges) {
    const int aIdx = overlapResult.inputVert2Grid[edge.v0];
    const int bIdx = overlapResult.inputVert2Grid[edge.v1];
    if (aIdx != bIdx) remapped.push_back({aIdx, bIdx, edge.mult});
  }
  const auto expected = ComputeBalance(remapped);
  const auto actual = ComputeBalance(overlapResult.edges);
  for (int v = 0; v < static_cast<int>(overlapResult.verts.size()); ++v) {
    const int expectedBalance =
        expected.count(v) ? expected.find(v)->second : 0;
    const int actualBalance = actual.count(v) ? actual.find(v)->second : 0;
    const int target = (v < NumGridVerts(overlapResult)) ? expectedBalance : 0;
    EXPECT_EQ(actualBalance, target)
        << "Vertex " << v
        << " edge-balance mismatch after Arrange2D on boolean "
        << "Add result: expected=" << target << " actual=" << actualBalance;
  }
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

TEST(CrossSectionComplex, ValidatorRejectsRetainedStrictCrossing) {
  const std::vector<vec2> verts = {{0.0, 0.0},  {10.0, 10.0}, {0.0, 10.0},
                                   {10.0, 0.0}, {-10.0, 5.0}, {20.0, 5.0}};
  const std::vector<EdgeM> edges = {{0, 1, 1}, {1, 4, 1}, {4, 0, 1},
                                    {2, 3, 1}, {3, 5, 1}, {5, 2, 1}};
  const OverlapResult result{verts, edges, {0, 1, 2, 3, 4, 5}};

  EXPECT_FALSE(CheckRetainedGraphValidity(result, edges, 0.01));
}

// A triangle with a second triangle that starts inside its bottom edge, which
// is not split there. Every other check of the oracle accepts this graph.
TEST(CrossSectionComplex, ValidatorRejectsUnsplitTJunction) {
  const std::vector<vec2> verts = {{0, 0}, {10, 0}, {5, 5},
                                   {5, 0}, {7, -3}, {3, -3}};
  const std::vector<EdgeM> edges = {{0, 1, 1}, {1, 2, 1}, {2, 0, 1},
                                    {3, 4, 1}, {4, 5, 1}, {5, 3, 1}};
  const OverlapResult result{verts, edges, {0, 1, 2, 3, 4, 5}};
  EXPECT_FALSE(CheckRetainedGraphValidity(result, edges, 0.01));
  // The same with the edge split is accepted.
  const std::vector<EdgeM> split = {{0, 3, 1}, {3, 1, 1}, {1, 2, 1}, {2, 0, 1},
                                    {3, 4, 1}, {4, 5, 1}, {5, 3, 1}};
  const OverlapResult good{verts, split, {0, 1, 2, 3, 4, 5}};
  EXPECT_TRUE(CheckRetainedGraphValidity(good, split, 0.01));
}

TEST(CrossSectionComplex, CleanupPassMatchesValidAddSinglePass) {
  Polygons polys{RandomTopologicalRing(8, 15)};
  const double eps = Tol(polys, {});
  const auto [verts, edges] = PolygonsToInput(polys);
  const auto pass1 = Arrange2D(verts, edges, WindRule::Add);
  EXPECT_TRUE(CheckRetainedGraphValidity(pass1, edges, eps));

  const auto pass2 = CleanupPassLikeIterate(pass1);
  const auto pass2Input = EdgesFromOverlapResult(pass1);
  EXPECT_TRUE(CheckRetainedGraphValidity(pass2, pass2Input, eps));
  ExpectSameFingerprint(pass1, pass2, eps);

  const auto pass3 = CleanupPassLikeIterate(pass2);
  const auto pass3Input = EdgesFromOverlapResult(pass2);
  EXPECT_TRUE(CheckRetainedGraphValidity(pass3, pass3Input, eps));
  ExpectSameFingerprint(pass2, pass3, eps);

  const auto pass1Polys = OutEdgesToPolygons(pass1.verts, pass1.edges);
  const auto pass2Polys = OutEdgesToPolygons(pass2.verts, pass2.edges);
  ASSERT_EQ(pass1Polys.size(), 2);
  ASSERT_EQ(pass2Polys.size(), 2);
  EXPECT_EQ(pass1Polys[0].size(), pass2Polys[0].size());
  EXPECT_EQ(pass1Polys[1].size(), pass2Polys[1].size());
  EXPECT_NEAR(TotalSignedArea(pass1Polys), TotalSignedArea(pass2Polys), 1e-12);
}

// Alternate fill rules only change which pieces are retained: `rule` is read
// when the pieces are filtered and nowhere else in the arrangement. So on the
// same self-intersecting input it must produce a graph the independent oracle
// still accepts, over the same grid points Add gets.
TEST(CrossSectionComplex, FillRulesRetainedGraphMatchAddArrangement) {
  Polygons polys{RandomTopologicalRing(8, 15)};
  const double eps = Tol(polys, {});
  const auto [verts, edges] = PolygonsToInput(polys);

  const auto add = Arrange2D(verts, edges, WindRule::Add);
  for (WindRule rule : {WindRule::EvenOdd, WindRule::NonZero}) {
    const auto filled = Arrange2D(verts, edges, rule);
    EXPECT_TRUE(CheckRetainedGraphValidity(filled, edges, eps));
    EXPECT_EQ(NumGridVerts(filled), NumGridVerts(add));
    EXPECT_EQ(filled.inputVert2Grid, add.inputVert2Grid);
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
  const double eps = Tol(a, b);
  const auto overlap = Arrange2D(verts, edges, WindRule::Add);
  EXPECT_TRUE(CheckRetainedGraphValidity(overlap, edges, eps));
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
  const double eps = Tol(a, b);
  const auto overlap = Arrange2D(verts, edges, WindRule::Add);
  EXPECT_TRUE(CheckRetainedGraphValidity(overlap, edges, eps));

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
  const std::vector<EdgeM> edges = {{0, 1}, {1, 2}, {2, 3}, {3, 0}};
  const auto polys = OutEdgesToPolygons(verts, edges);
  ASSERT_EQ(polys.size(), 1u);
  EXPECT_EQ(polys[0].size(), 4u);
}

namespace {

// Also timed by the weekly benchmark suite. Fixed repetitions make the
// optimized path measurable without machine-dependent timing assertions.
void ExpectLongLoopExtraction(int numVerts, int repetitions) {
  std::vector<vec2> verts;
  std::vector<EdgeM> edges;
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
  std::vector<EdgeM> edges;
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
  const std::vector<EdgeM> edges = {{0, 1}, {1, 2}, {2, 3},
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
  // and clear the position table before processing the final walk. At vertex
  // 1, the walk from vertex 0 continues to vertex 2, the smallest clockwise
  // turn, so it reaches vertices 1 and 4 twice each.
  const std::vector<vec2> verts = {{0, 0}, {1, 0}, {1, 1},  {2, 1},  {2, 0},
                                   {2, 1}, {3, 1}, {3, -1}, {1, -1}, {0, -1}};
  const std::vector<EdgeM> edges = {{0, 1}, {1, 2}, {2, 3}, {3, 1}, {1, 4},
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
  const std::vector<EdgeM> edges = {{0, 1}, {1, 2}, {2, 3},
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
  // The vertex at 1 + kDelta is fifty times the precision from the one at 1.
  constexpr double kDelta = 1e-10;
  const Polygons input = {
      {{0, 0}, {1, 0}, {1, -1}, {2, -1}, {1 + kDelta, 0}, {1, 1}}};
  const auto polys = Boolean2D(input, {}, OpType::Add);
  ASSERT_EQ(polys.size(), 1u);
  EXPECT_EQ(polys[0].size(), 6u);
  EXPECT_NEAR(TotalSignedArea(polys), 1.0 + kDelta, 1e-12);
}

// A near-corner crossing stays a distinct vertex unless a source edge is
// genuinely incident to the corner. When the transversal edge misses the
// corner, the crossing is a constructed vertex kept exactly distinct from it.
// When the edge passes through the corner, the corner is the crossing, so the
// two coincide. Mere proximity does not merge them.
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
    auto result = Arrange2D(verts, edges, WindRule::Add);
    EXPECT_EQ(countNear(result.verts, corner, 5 * eps), 2)
        << "non-incident near-corner crossing collapsed onto the corner";
    EXPECT_TRUE(CheckRetainedGraphValidity(result, edges, eps));
  }

  // Incident: b's left edge is the sloped line through corner (0, 0), running
  // from (-0.5, 0.5) down through (0, 0) to (0.5, -0.5). Its crossing with
  // a's bottom edge is the corner.
  {
    const Polygons b = {{{0.5, -0.5}, {2.0, -0.5}, {2.0, 0.5}, {-0.5, 0.5}}};
    auto [verts, edges] = CombinedInput(a, b, /*bMult=*/1);
    auto result = Arrange2D(verts, edges, WindRule::Add);
    EXPECT_EQ(countNear(result.verts, corner, 5 * eps), 1)
        << "genuinely incident crossing did not resolve to the corner";
    EXPECT_TRUE(CheckRetainedGraphValidity(result, edges, eps));
  }
}

TEST(CrossSectionComplex, RemoveOverlapsMergesExactDuplicateCoordinates) {
  const Polygons polys = {{{0, 0}, {1, 0}, {0, 1}}, {{0, 0}, {-1, 0}, {0, -1}}};
  const auto [verts, edges] = PolygonsToInput(polys);
  ASSERT_EQ(verts.size(), 6u);
  const double eps = Tol(polys, {});
  const auto overlap = Arrange2D(verts, edges, WindRule::Add);
  ASSERT_EQ(overlap.inputVert2Grid.size(), verts.size());
  ASSERT_GE(overlap.inputVert2Grid[0], 0);
  ASSERT_LT(overlap.inputVert2Grid[0], NumGridVerts(overlap));
  ASSERT_GE(overlap.inputVert2Grid[3], 0);
  ASSERT_LT(overlap.inputVert2Grid[3], NumGridVerts(overlap));
  EXPECT_EQ(overlap.inputVert2Grid[0], overlap.inputVert2Grid[3]);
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
  const double eps = Tol(a, b);
  const auto [verts, edges] = CombinedInput(a, b, /*bMult=*/-1);
  const auto result = Arrange2D(verts, edges, WindRule::Add);
  EXPECT_TRUE(CheckRetainedGraphValidity(result, edges, eps));
}

// A tall thin rectangle (area d*h = 2.6) with two wider rectangles added and
// then subtracted. They overlap its left and right sides, and their inner edges
// cross the short bottom edge 0.4e-6 apart. The added and subtracted copies
// cancel, which leaves the rectangle.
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
      Boolean2D({rect, left, right}, {left, right}, OpType::Subtract);
  ASSERT_EQ(out.size(), 1);
  EXPECT_EQ(out[0].size(), 4);
  EXPECT_DOUBLE_EQ(TotalSignedArea(out), d * h)
      << "subtracted rectangles did not cancel back to the rectangle";
}

// The Add/Intersect variant of the short-edge fusion above. Independent
// rectangle arithmetic: left/right are x-disjoint, each area 0.45h*1.11e-5 =
// 4.995; rect area d*h = 2.6; union = 12.59 - 0.275 - 0.22 = 12.095;
// union n (left u right) = left u right = 9.99. Those are the true areas; the
// cleanup fuses a gap below the precision and lands within a loose
// eps*length band of them (see the body).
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
  // The largest coordinate is h = 1 / eps, so the cleanup's length is eps. The
  // two probe edges sit 0.4 eps apart (x0 = 1.1 eps, x1 = 1.5 eps), so the
  // cleanup fuses them. The fused boundary shifts by <= 0.4 eps, which the
  // h = 1/eps edge levers into an O(0.4) area wobble, so the 5e-2 bound leaves
  // headroom. Intersect can return one contour, not two, by the same fusion.
  EXPECT_NEAR(std::fabs(TotalSignedArea(
                  Boolean2D({rect, left, right}, {left, right}, OpType::Add))),
              12.095, 5e-2 * 12.095)
      << "union area outside the eps*length floor";
  EXPECT_NEAR(std::fabs(TotalSignedArea(Boolean2D(
                  {rect, left, right}, {left, right}, OpType::Intersect))),
              9.99, 5e-2 * 9.99)
      << "intersection area outside the eps*length floor";
}

// Three triangles with a corner each on y = 0, 2.625 and 5.25 apart. A dropped
// crossing would leave the retained edges with an in/out imbalance (an open
// walk).
TEST(CrossSectionComplex, CornerClusterClosedWalks) {
  const std::vector<vec2> verts = {
      {100, 0},    {93.99241891, -2.888671352},  {99.58902672, -0.3730219929},
      {97.375, 0}, {93.6604499, -5.188383117},   {103.521365, 0.7557026304},
      {94.75, 0},  {103.9628746, -0.9388442207}, {102.2214598, -2.31277084}};
  std::vector<EdgeM> edges;
  for (int t = 0; t < 3; ++t)
    for (int i = 0; i < 3; ++i)
      edges.push_back({3 * t + i, 3 * t + (i + 1) % 3, 1});
  const auto r = Arrange2D(verts, edges, WindRule::Add);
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
    EXPECT_EQ(SortedSegments(Arrange(input, rules[r])), Sorted(expected[r]));
  }
}

TEST(CrossSectionComplex, SweepOppositeOverlappingRemainders) {
  // The clockwise inner triangle shares part of the outer triangle's base.
  // The two cancel from (-1, 0) to (2, 0), and the rectangle's right side
  // crosses that part at (1, 0). The output may keep a vertex there, on a
  // straight edge, so compare after Simplify.
  const Polygons input = {{{-2, 0}, {2, 0}, {0, 2}},
                          {{-1, 0}, {0, 1}, {2, 0}},
                          {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}};
  const SimplePolygon expected = {{-2, 0}, {-1, 0}, {-1, -1}, {1, -1}, {1, 0.5},
                                  {2, 0},  {1, 1},  {0, 2},   {-1, 1}};
  const OverlapResult result = Arrange(input, WindRule::Add);
  const CrossSection cs(OutEdgesToPolygons(result.verts, result.edges));
  EXPECT_EQ(cs.NumContour(), 1);
  EXPECT_DOUBLE_EQ(cs.Area(), CrossSection(expected).Area());
  // The rectangle's corners (1, 1) and (-1, 1) are on straight edges too.
  EXPECT_EQ(cs.Simplify().NumVert(), expected.size() - 2);
}

TEST(CrossSectionComplex, SweepPreservesExtremeScaleResults) {
  // A triangle of multiplicity 2, from subnormal to huge coordinates.
  for (int exponent : {-1070, -1020, -500, 0, 500, 900}) {
    SCOPED_TRACE(exponent);
    const double scale = std::ldexp(1.0, exponent);
    for (WindRule rule :
         {WindRule::Add, WindRule::Intersect, WindRule::EvenOdd}) {
      const std::vector<vec2> verts = {
          {0, 0}, {4 * scale, 0}, {2 * scale, 4 * scale}};
      const std::vector<EdgeM> edges = {{0, 1, 2}, {1, 2, 2}, {2, 0, 2}};
      const OverlapResult result = Arrange2D(verts, edges, rule);
      if (rule == WindRule::EvenOdd) {
        EXPECT_TRUE(result.edges.empty());
      } else {
        EXPECT_EQ(SortedSegments(result), Sorted({{verts[0], verts[1]},
                                                  {verts[1], verts[2]},
                                                  {verts[2], verts[0]}}));
      }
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
      const OverlapResult result = Arrange(wedges, rule);
      if (rule == WindRule::Intersect) {
        EXPECT_TRUE(result.edges.empty());
        continue;
      }
      std::vector<std::pair<vec2, vec2>> expected;
      for (const SimplePolygon& wedge : wedges)
        for (int i = 0; i < 3; ++i)
          expected.push_back({wedge[i], wedge[(i + 1) % 3]});
      EXPECT_EQ(SortedSegments(result), Sorted(expected));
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
    EXPECT_EQ(SortedSegments(Arrange(bands, rules[r])), Sorted(expected[r]));
  }
}

TEST(CrossSectionComplex, SweepGivesEqualPointsOneIndex) {
  // Vertex 4 equals vertex 0 under ==, but has -0 where vertex 0 has +0. The
  // two are one point of the output, so the square closes.
  const std::vector<vec2> verts = {
      {0.0, 0.0}, {1, 0}, {1, 1}, {0, 1}, {-0.0, -0.0}};
  const std::vector<EdgeM> edges = {{0, 1}, {1, 2}, {2, 3}, {3, 4}};
  const OverlapResult out = Arrange2D(verts, edges, WindRule::Add);
  EXPECT_EQ(out.verts.size(), 4);
  EXPECT_EQ(out.inputVert2Grid[4], out.inputVert2Grid[0]);
  EXPECT_EQ(SortedSegments(out), Sorted({{verts[0], verts[1]},
                                         {verts[1], verts[2]},
                                         {verts[2], verts[3]},
                                         {verts[3], verts[0]}}));
}

TEST(CrossSectionComplex, OrderIndependentBits) {
  // The same contours in another order, each from another start vertex, and
  // with the other sign on each zero. The output has the same bits. Of +0 and
  // -0 at one point, the output has +0.
  const Polygons input = {{{0, -2}, {1, -2}, {0, 2}},
                          {{1, 2}, {-1, 1}, {-0.0, 0}},
                          {{-1, -1}, {2, -2}, {-1, 1}}};
  auto bits = [](const Polygons& polys) {
    std::vector<uint64_t> out;
    for (const SimplePolygon& loop : polys) {
      out.push_back(loop.size());
      for (const vec2& v : loop) {
        for (int axis = 0; axis < 2; ++axis) {
          uint64_t b;
          std::memcpy(&b, &v[axis], sizeof(b));
          out.push_back(b);
        }
      }
    }
    return out;
  };
  const Polygons expected = CrossSection(input).ToPolygons();
  ASSERT_EQ(expected.size(), 1);
  EXPECT_EQ(expected[0].size(), 13);
  for (const vec2& v : expected[0]) {
    EXPECT_FALSE(v.x == 0 && std::signbit(v.x));
    EXPECT_FALSE(v.y == 0 && std::signbit(v.y));
  }
  for (int variant = 1; variant < 6; ++variant) {
    Polygons other;
    for (int i = 0; i < 3; ++i) {
      SimplePolygon loop = input[(i + variant) % 3];
      std::rotate(loop.begin(), loop.begin() + variant % 3, loop.end());
      if (variant & 1) {
        // Go around the triangle a second time with its zeros negated, which
        // leaves both signs of zero at one point.
        for (int k = 0; k < 3; ++k) {
          vec2 v = loop[k];
          if (v.x == 0) v.x = -v.x;
          if (v.y == 0) v.y = -v.y;
          loop.push_back(v);
        }
      }
      other.push_back(loop);
    }
    EXPECT_EQ(bits(CrossSection(other).ToPolygons()), bits(expected))
        << "variant " << variant;
  }
}

TEST(CrossSectionComplex, CrossingsAnUlpApart) {
  // In these inputs several crossings land within an ulp of each other or of
  // an input vertex. Each `expected` is a valid output with ulp-scale features
  // of its own, such as the near-duplicate vertices at (2, 8/3). The
  // arrangement may keep other ulp-scale features, so compare the contours,
  // the area, and the vertices that Simplify keeps.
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
        {{1, 2}, {2, 0x1.5555555555555p1}, {2, 3}},
        {{2, 4}, {2, 3}, {0x1.4p1, 3}}}},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    const CrossSection actual(c.input);
    const CrossSection expected(c.expected);
    EXPECT_EQ(actual.NumContour(), c.expected.size());
    EXPECT_NEAR(actual.Area(), expected.Area(), 1e-14);
    EXPECT_EQ(actual.Simplify().NumVert(), expected.Simplify().NumVert());
  }
}

namespace {

// Fixed repetitions provide a timing signal for the weekly benchmark suite.
void ExpectRepeatedArrangement(const Polygons& input, int repetitions,
                               size_t expectedEdges, size_t expectedContours,
                               double expectedArea) {
  const auto [verts, edges] = PolygonsToInput(input);
  for (int i = 0; i < repetitions; ++i) {
    const OverlapResult result = Arrange2D(verts, edges, WindRule::Add);
    ASSERT_EQ(result.edges.size(), expectedEdges);
    if (i == 0) {
      const auto polys = OutEdgesToPolygons(result.verts, result.edges);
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
  ExpectRepeatedArrangement(rectangles, 32, 4 * 512, 512, 100.0 * 512);
}

TEST(CrossSectionComplex, SweepManySeparatedContoursRotated90) {
  Polygons rectangles;
  for (int i = 0; i < 512; ++i) {
    const double y = 4 * i;
    rectangles.push_back({{-y, 0}, {-y, 100}, {-y - 1, 100}, {-y - 1, 0}});
  }
  ExpectRepeatedArrangement(rectangles, 32, 4 * 512, 512, 100.0 * 512);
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
  ExpectRepeatedArrangement(bands, 8, 4 * 64 + 4 * 32 * 32, 1 + 31 * 31,
                            128.0 * 64 - 0.5 * 32 * 32);
}

TEST(CrossSectionComplex, SweepCrossingMeetsStaticEvent) {
  // Two diagonals cross at (2, 2), where triangle c has a vertex, and c's edge
  // from there to (4, 4) lies on a's. Dropping either contribution makes
  // Intersect return empty instead of area 4.
  const SimplePolygon a = {{0, 0}, {4, 4}, {0, 4}};
  const SimplePolygon b = {{0, 4}, {4, 0}, {4, 4}};
  const SimplePolygon c = {{2, 2}, {4, 4}, {2, 4}};

  const OverlapResult out = Arrange({a, b, c}, WindRule::Intersect);
  const auto polys = OutEdgesToPolygons(out.verts, out.edges);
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
  ExpectRepeatedArrangement(input, 16, 4 * uncrossed + kNumBars * edgesPerBar,
                            uncrossed + kNumBars,
                            uncrossed + kNumBars * barArea);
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

#ifndef MANIFOLD_NO_IOSTREAM
namespace {

// The Zebra drawing from the polygon test corpus: 177 contours and 62,271
// vertices, spanning x 0.05 to 6.72 and y 10.55 to 15.05.
Polygons ZebraPolygons() {
#ifdef __EMSCRIPTEN__
  const std::string path = "/polygons/zebra.txt";
#else
  const std::string file = __FILE__;
  const auto end = std::min(file.rfind('\\'), file.rfind('/'));
  const std::string path = file.substr(0, end) + "/polygons/zebra.txt";
#endif
  for (const auto& entry : ReadPolygonCorpus(path))
    if (entry.name == "Zebra") return entry.polys;
  return {};
}

SimplePolygon Ellipse(vec2 center, vec2 radii, int segments) {
  SimplePolygon ellipse;
  for (int k = 0; k < segments; ++k) {
    const double a = 2 * kPi * k / segments;
    ellipse.push_back(center + radii * vec2(std::cos(a), std::sin(a)));
  }
  return ellipse;
}

SimplePolygon Reversed(SimplePolygon polygon) {
  std::reverse(polygon.begin(), polygon.end());
  return polygon;
}

template <typename F>
CrossSection RepeatBoolean(F op) {
  CrossSection result;
  for (int i = 0; i < 16; ++i) result = op();
  return result;
}

}  // namespace

// Timed: the Zebra drawing unioned with a copy shifted 7 to the right. The
// copies' bounding boxes don't overlap.
TEST(CrossSectionComplex, ZebraUnionZebraBeside) {
  const Polygons zebra = ZebraPolygons();
  ASSERT_FALSE(zebra.empty());
  Polygons moved = zebra;
  for (auto& contour : moved)
    for (vec2& v : contour) v.x += 7;
  const CrossSection left(zebra), right(moved);
  const auto result = RepeatBoolean([&] { return left + right; });
  EXPECT_EQ(result.NumContour(), 2 * left.NumContour());
  EXPECT_EQ(result.NumVert(), 2 * left.NumVert());
  EXPECT_NEAR(result.Area(), 2 * left.Area(), 1e-9 * left.Area());
}

// Timed: the Zebra drawing unioned with a small shape on its back, a disk with
// three holes and two small squares. The shape lies inside the drawing's
// bounding box.
TEST(CrossSectionComplex, ZebraUnionSmallShape) {
  const Polygons zebra = ZebraPolygons();
  ASSERT_FALSE(zebra.empty());
  const vec2 c(1.2, 14.5);
  const CrossSection drawing(zebra);
  const CrossSection shape(
      Polygons{Ellipse(c, vec2(0.12), 64),
               Reversed(Ellipse(c + vec2(-0.04, 0), vec2(0.025), 24)),
               Reversed(Ellipse(c + vec2(0.04, 0), vec2(0.025), 24)),
               Reversed(Ellipse(c + vec2(0, 0.06), vec2(0.018), 16)),
               CrossSection::Square({0.03, 0.03})
                   .Translate(c + vec2(-0.13, -0.15))
                   .ToPolygons()[0],
               CrossSection::Square({0.03, 0.03})
                   .Translate(c + vec2(0.1, -0.15))
                   .ToPolygons()[0]});
  const auto result = RepeatBoolean([&] { return drawing + shape; });
  EXPECT_EQ(result.NumContour(), 239);
  EXPECT_EQ(result.NumVert(), 62236);
  EXPECT_NEAR(result.Area(), 8.9417467506938255, 1e-9);
}

// Timed: 128 small dots, scattered over a 0.8 x 0.8 patch of the zebra's body,
// subtracted in one batch.
TEST(CrossSectionComplex, ZebraSubtractDots) {
  const Polygons zebra = ZebraPolygons();
  ASSERT_FALSE(zebra.empty());
  std::vector<CrossSection> operands = {CrossSection(zebra)};
  // A fixed generator, because the output of <random>'s distributions can
  // differ between standard libraries.
  uint64_t seed = 3;
  auto random = [&] {
    seed = seed * 16807 % 2147483647;
    return seed / 2147483647.0;
  };
  for (int k = 0; k < 128; ++k) {
    const double x = 3.0 + (random() - 0.5) * 0.8;
    const double y = 12.5 + (random() - 0.5) * 0.8;
    const double r = 0.008 + 0.01 * random();
    operands.push_back(CrossSection(Ellipse({x, y}, vec2(r), 16)));
  }
  const auto result = RepeatBoolean(
      [&] { return CrossSection::BatchBoolean(operands, OpType::Subtract); });
  EXPECT_EQ(result.NumContour(), 245);
  EXPECT_EQ(result.NumVert(), 62593);
  EXPECT_NEAR(result.Area(), 8.912991650584754, 1e-9);
}

// Timed: the Zebra drawing cropped to an ellipse over its middle. The ellipse
// crosses some contours, contains others and misses the rest.
TEST(CrossSectionComplex, ZebraIntersectEllipse) {
  const Polygons zebra = ZebraPolygons();
  ASSERT_FALSE(zebra.empty());
  const CrossSection drawing(zebra);
  const CrossSection ellipse(Ellipse({3.385, 12.8}, {2.2, 1.6}, 256));
  const auto result = RepeatBoolean([&] { return drawing ^ ellipse; });
  EXPECT_EQ(result.NumContour(), 74);
  EXPECT_EQ(result.NumVert(), 19473);
  EXPECT_NEAR(result.Area(), 3.7239699763037515, 1e-9);
}

// Timed: the Zebra drawing unioned with a rectangular frame 0.2 outside its
// bounds and 0.05 wide. The frame surrounds the drawing without touching it.
TEST(CrossSectionComplex, ZebraUnionFrame) {
  const Polygons zebra = ZebraPolygons();
  ASSERT_FALSE(zebra.empty());
  const CrossSection drawing(zebra);
  const Rect bounds = drawing.Bounds();
  const vec2 lo = bounds.min - vec2(0.2), hi = bounds.max + vec2(0.2);
  const vec2 width(0.05);
  const SimplePolygon outer = {lo, {hi.x, lo.y}, hi, {lo.x, hi.y}};
  const SimplePolygon inner = {lo + width,
                               {lo.x + width.x, hi.y - width.y},
                               hi - width,
                               {hi.x - width.x, lo.y + width.y}};
  const CrossSection frame(Polygons{outer, inner});
  const auto result = RepeatBoolean([&] { return drawing + frame; });
  EXPECT_EQ(result.NumContour(), drawing.NumContour() + 2);
  EXPECT_EQ(result.NumVert(), drawing.NumVert() + 8);
  EXPECT_NEAR(result.Area(), drawing.Area() + frame.Area(), 1e-9);
}
#endif
