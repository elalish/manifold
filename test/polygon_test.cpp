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
#include <array>
#include <atomic>
#include <cmath>
#ifndef MANIFOLD_NO_IOSTREAM
#include <fstream>
#endif
#include <limits>
#include <map>
#include <random>
#include <thread>
#include <utility>

#include "../src/polygon_internal.h"
#include "gtest/gtest.h"
#include "polygon_corpus.h"
#include "test.h"

namespace {

using namespace manifold;

Polygons Turn180(Polygons polys) {
  for (SimplePolygon& poly : polys) {
    for (vec2& vert : poly) {
      vert *= -1.0;
    }
  }
  return polys;
}

Polygons Duplicate(Polygons polys) {
  double xMin = std::numeric_limits<double>::infinity();
  double xMax = -std::numeric_limits<double>::infinity();
  for (SimplePolygon& poly : polys) {
    for (vec2& vert : poly) {
      xMin = std::min(xMin, vert.x);
      xMax = std::max(xMax, vert.x);
    }
  }
  const double shift = xMax - xMin;

  const int nPolys = polys.size();
  for (int i = 0; i < nPolys; ++i) {
    SimplePolygon poly = polys[i];
    for (vec2& vert : poly) {
      vert.x += shift;
    }
    polys.push_back(poly);
  }
  return polys;
}

Polygons StarPolygon(int numVert, double outerRadius = 2.0) {
  Polygons polys(1);
  polys[0].reserve(numVert);
  for (int i = 0; i < numVert; ++i) {
    const double angle = kTwoPi * i / numVert;
    const double radius = i % 2 == 0 ? outerRadius : 1.0;
    polys[0].push_back({radius * std::cos(angle), radius * std::sin(angle)});
  }
  return polys;
}

// A comb with rectangular teeth along its top edge.
Polygons CombPolygon(int teeth) {
  Polygons polys{{{0, 0},
                  {static_cast<double>(teeth), 0},
                  {static_cast<double>(teeth), 3}}};
  polys[0].reserve(3 + 5 * teeth);
  for (int i = teeth - 1; i >= 0; --i) {
    for (const vec2 p : {vec2(i + 0.75, 3), vec2(i + 0.75, 1),
                         vec2(i + 0.25, 1), vec2(i + 0.25, 3), vec2(i, 3)}) {
      polys[0].push_back(p);
    }
  }
  return polys;
}

// A horizontal strip with wavy long edges, about 1 high and aspect long.
Polygons HighAspectStrip(int numVert, double aspect) {
  const int half = numVert / 2;
  SimplePolygon poly;
  poly.reserve(2 * half);
  for (int i = 0; i < half; ++i) {
    const double x = aspect * i / half;
    poly.push_back({x, 0.2 * std::sin(i * 0.37)});
  }
  for (int i = half - 1; i >= 0; --i) {
    const double x = aspect * i / half;
    poly.push_back({x, 1.0 + 0.2 * std::cos(i * 0.41)});
  }
  return {std::move(poly)};
}

PolygonsIdx IndexPolygons(const Polygons& polys) {
  PolygonsIdx indexed;
  int idx = 0;
  for (const SimplePolygon& poly : polys) {
    SimplePolygonIdx simple;
    simple.reserve(poly.size());
    for (const vec2& pos : poly) simple.push_back({pos, idx++});
    indexed.push_back(std::move(simple));
  }
  return indexed;
}

void TestPoly(const Polygons& polys, int expectedNumTri,
              double epsilon = -1.0) {
  std::vector<ivec3> triangles;
  EXPECT_NO_THROW(triangles = Triangulate(polys, epsilon));
  EXPECT_EQ(triangles.size(), expectedNumTri) << "Basic";

  EXPECT_NO_THROW(triangles = Triangulate(Turn180(polys), epsilon));
  EXPECT_EQ(triangles.size(), expectedNumTri) << "Turn 180";

  EXPECT_NO_THROW(triangles = Triangulate(Duplicate(polys), epsilon));
  EXPECT_EQ(triangles.size(), 2 * expectedNumTri) << "Duplicate";
}

class PolygonTestFixture : public testing::Test {
 public:
  Polygons polys;
  double epsilon;
  int expectedNumTri;
  explicit PolygonTestFixture(Polygons polys, double epsilon,
                              int expectedNumTri)
      : polys(polys), epsilon(epsilon), expectedNumTri(expectedNumTri) {}
  void TestBody() { TestPoly(polys, expectedNumTri, epsilon); }
};

struct EdgeStats {
  // The most triangles that share one vertex.
  int maxDegree;
  // Total length of the edges inside the polygon, divided by its perimeter.
  double interiorPerPerimeter;
};

EdgeStats MeasureEdges(const SimplePolygon& poly,
                       const std::vector<ivec3>& triangles) {
  const int numVert = poly.size();
  std::vector<int> degree(numVert, 0);
  double edgeLength = 0;
  for (const ivec3& tri : triangles) {
    for (int i : {0, 1, 2}) {
      ++degree[tri[i]];
      edgeLength += la::length(poly[tri[i]] - poly[tri[(i + 1) % 3]]);
    }
  }
  double perimeter = 0;
  for (int i = 0; i < numVert; ++i) {
    perimeter += la::length(poly[i] - poly[(i + 1) % numVert]);
  }
  // Boundary edges appear in one triangle, interior edges in two.
  const double interiorLength = (edgeLength - perimeter) / 2;
  return {*std::max_element(degree.begin(), degree.end()),
          interiorLength / perimeter};
}

// The vertices of polys in Triangulate's index order.
SimplePolygon Vertices(const Polygons& polys) {
  SimplePolygon vertices;
  for (const SimplePolygon& poly : polys)
    vertices.insert(vertices.end(), poly.begin(), poly.end());
  return vertices;
}

// Checks triangle count, winding, and total area.
void ExpectValidTriangulation(const Polygons& polys,
                              const std::vector<ivec3>& triangles,
                              double epsilon = -1) {
  const SimplePolygon vertices = Vertices(polys);
  double scale = 0;
  for (const vec2& v : vertices)
    scale = std::max({scale, std::abs(v.x), std::abs(v.y)});
  const bool isExact = epsilon < 0;
  if (isExact) epsilon = scale * kMinRelativePrecision;

  int expectedNumTri = vertices.size();
  double polyArea = 0;
  for (const SimplePolygon& poly : polys) {
    double area = 0;
    for (size_t i = 0; i < poly.size(); ++i)
      area += la::cross(poly[i], poly[(i + 1) % poly.size()]) / 2;
    expectedNumTri += area < 0 ? 2 : -2;
    polyArea += area;
  }
  if (isExact) {
    ASSERT_EQ(triangles.size(), expectedNumTri);
  } else {
    // An edge that is bent through a vertex near it can need more.
    ASSERT_GE(triangles.size(), expectedNumTri);
  }

  double area = 0;
  for (const ivec3& tri : triangles) {
    const vec2 a = vertices[tri.x];
    const vec2 b = vertices[tri.y];
    const vec2 c = vertices[tri.z];
    const double triArea = la::cross(b - a, c - a) / 2;
    const double longest =
        std::max({la::length(b - a), la::length(c - b), la::length(a - c)});
    EXPECT_GE(triArea, -epsilon * longest);
    area += triArea;
  }
  EXPECT_NEAR(area, polyArea, 1e-9 * std::abs(polyArea) + epsilon * scale);
}

// Checks that the edges of the triangles and the contours cancel out.
void ExpectClosed(const Polygons& polys, const std::vector<ivec3>& triangles) {
  std::map<std::pair<int, int>, int> count;
  const auto add = [&count](int a, int b) {
    ++count[{a, b}];
    --count[{b, a}];
  };
  int first = 0;
  for (const SimplePolygon& poly : polys) {
    const int n = poly.size();
    for (int i = 0; i < n; ++i) add(first + (i + 1) % n, first + i);
    first += n;
  }
  for (const ivec3& tri : triangles) {
    for (const int i : {0, 1, 2}) add(tri[i], tri[(i + 1) % 3]);
  }
  for (const auto& [edge, num] : count)
    ASSERT_EQ(num, 0) << "edge " << edge.first << " to " << edge.second;
}

// Checks every pair of triangle edges for a proper crossing.
void ExpectNoCrossings(const Polygons& polys,
                       const std::vector<ivec3>& triangles) {
  const SimplePolygon vertices = Vertices(polys);
  std::vector<std::pair<vec2, vec2>> edges;
  for (const ivec3& tri : triangles) {
    for (const int i : {0, 1, 2})
      edges.emplace_back(vertices[tri[i]], vertices[tri[(i + 1) % 3]]);
  }
  for (size_t i = 0; i < edges.size(); ++i) {
    const auto [a, b] = edges[i];
    for (size_t j = i + 1; j < edges.size(); ++j) {
      const auto [c, d] = edges[j];
      const bool crossing =
          la::cross(b - a, c - a) * la::cross(b - a, d - a) < 0 &&
          la::cross(d - c, a - c) * la::cross(d - c, b - c) < 0;
      ASSERT_FALSE(crossing) << "edges " << i << " and " << j;
    }
  }
}

// An axis-aligned rectangle, counterclockwise, or clockwise for a hole.
SimplePolygon Rectangle(vec2 min, vec2 max, bool hole) {
  SimplePolygon rect = {min, {max.x, min.y}, max, {min.x, max.y}};
  if (hole) std::reverse(rect.begin(), rect.end());
  return rect;
}

// A regular polygon, counterclockwise, or clockwise for a hole.
SimplePolygon RegularPolygon(vec2 center, double radius, int numVert,
                             double phase, bool hole) {
  SimplePolygon poly;
  for (int i = 0; i < numVert; ++i) {
    const double angle = phase + kTwoPi * i / numVert;
    poly.push_back(center + radius * vec2(std::cos(angle), std::sin(angle)));
  }
  if (hole) std::reverse(poly.begin(), poly.end());
  return poly;
}

// An n x n square of unit cells, each with a centered square hole half its
// width.
Polygons GridOfSquareHoles(int n) {
  Polygons polys = {Rectangle({0, 0}, vec2(static_cast<double>(n)), false)};
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      polys.push_back(
          Rectangle({i + 0.25, j + 0.25}, {i + 0.75, j + 0.75}, true));
  return polys;
}

// An n x n square of unit cells, each with a round hole of random size, offset
// and vertex count, listed in random order.
Polygons ScatteredRoundHoles(int n, uint64_t seed) {
  // Raw engine output and integer arithmetic, which are portable, unlike
  // <random>'s distributions and std::shuffle.
  std::mt19937_64 rng(seed);
  auto unit = [&rng]() {
    return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
  };
  Polygons holes;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const double radius = 0.1 + 0.25 * unit();
      const vec2 center(i + 0.5 + (0.4 - radius) * (2 * unit() - 1),
                        j + 0.5 + (0.4 - radius) * (2 * unit() - 1));
      const int numVert = 6 + static_cast<int>(rng() % 26);
      holes.push_back(
          RegularPolygon(center, radius, numVert, kTwoPi * unit(), true));
    }
  }
  for (int i = holes.size() - 1; i > 0; --i) {
    const int j = static_cast<int>(rng() % static_cast<uint64_t>(i + 1));
    std::swap(holes[i], holes[j]);
  }
  Polygons polys = {Rectangle({0, 0}, vec2(static_cast<double>(n)), false)};
  polys.insert(polys.end(), holes.begin(), holes.end());
  return polys;
}

// An n x n grid of separate squares, each with a centered square hole half its
// width.
Polygons IslandsWithHoles(int n) {
  Polygons polys;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      polys.push_back(Rectangle({i + 0.1, j + 0.1}, {i + 0.9, j + 0.9}, false));
      polys.push_back(Rectangle({i + 0.3, j + 0.3}, {i + 0.7, j + 0.7}, true));
    }
  }
  return polys;
}

// Contours along the edges of an n x n grid of squares, each cut into two
// triangles that are filled at random. Many of them touch in a vertex, or a
// vertex touches the inside of an edge, but they never cross.
Polygons RandomTriangles(int n, std::mt19937_64& rng) {
  auto coin = [&rng]() { return (rng() >> 32) % 2 == 0; };
  auto table = [&](int size) {
    std::vector<bool> bits(size);
    for (int i = 0; i < size; ++i) bits[i] = coin();
    return bits;
  };
  const int row = n + 1;
  const std::vector<bool> isRising = table(row * row);
  const std::vector<bool> isFilled = table(2 * row * row);
  // What to do where contours touch or go straight on.
  const std::vector<bool> isLoose = table(row * row);
  const std::vector<bool> isDropped = table(8 * row * row);

  // Directions are counterclockwise, in steps of 45 degrees. Slice d is between
  // directions d and d + 1.
  const ivec2 dirs[] = {{1, 0},  {1, 1},   {0, 1},  {-1, 1},
                        {-1, 0}, {-1, -1}, {0, -1}, {1, -1}};
  auto filled = [&](ivec2 v, int slice) {
    slice &= 7;
    const int quadrant = slice / 2;
    const ivec2 cell = v - ivec2(quadrant == 1 || quadrant == 2 ? 1 : 0,
                                 quadrant >= 2 ? 1 : 0);
    if (cell.x < 0 || cell.y < 0 || cell.x >= n || cell.y >= n) return false;
    const int i = cell.y * row + cell.x;
    // The diagonal ends at this vertex or passes it.
    const bool isUpper =
        isRising[i] == (quadrant % 2 == 0)
            ? slice == 1 || slice == 2 || slice == 4 || slice == 7
            : quadrant >= 2;
    return static_cast<bool>(isFilled[2 * i + (isUpper ? 1 : 0)]);
  };
  // The contour follows direction d away from v, or towards it.
  auto isOut = [&](ivec2 v, int d) {
    return filled(v, d) && !filled(v, d - 1);
  };

  Polygons polys;
  std::vector<bool> isDone(8 * row * row, false);
  for (int first = 0; first < 8 * row * row; ++first) {
    ivec2 v(first / 8 % row, first / 8 / row);
    int d = first % 8;
    if (isDone[first] || !isOut(v, d)) continue;
    SimplePolygon poly;
    for (int edge = first; !isDone[edge]; edge = 8 * (v.y * row + v.x) + d) {
      isDone[edge] = true;
      v += dirs[d];
      const int last = d;
      const int turn = isLoose[v.y * row + v.x] ? 1 : -1;
      for (d = (d + 4 + turn) & 7; !isOut(v, d);) d = (d + turn) & 7;
      if (d != last || !isDropped[edge]) poly.push_back(vec2(v));
    }
    polys.push_back(poly);
  }
  return polys;
}

// A rectangle with rounded corners and two staggered rows of round holes.
Polygons PlateWithHoles(int numHoles, int holeVerts, int cornerSegments) {
  const vec2 size(numHoles + 1, 4);
  const double cornerRadius = 0.5;
  Polygons polys(1);
  for (const int corner : {0, 1, 2, 3}) {
    const vec2 center(
        corner == 0 || corner == 3 ? size.x - cornerRadius : cornerRadius,
        corner < 2 ? size.y - cornerRadius : cornerRadius);
    for (int i = 0; i <= cornerSegments; ++i) {
      const double angle =
          kHalfPi * (corner + static_cast<double>(i) / cornerSegments);
      polys[0].push_back(center +
                         cornerRadius * vec2(std::cos(angle), std::sin(angle)));
    }
  }
  for (int i = 0; i < numHoles; ++i) {
    polys.push_back(RegularPolygon({i + 1.0, i % 2 == 0 ? 1.0 : 3.0}, 0.4,
                                   holeVerts, 0, true));
  }
  return polys;
}

#ifndef MANIFOLD_NO_IOSTREAM
void RegisterPolygonTestsFile(const std::string& filename) {
  const std::vector<PolygonCorpusEntry> corpus = ReadPolygonCorpus(filename);
  // The corpus files are committed, so an empty read means a missing or
  // unreadable file; fail loudly rather than silently registering no tests.
  EXPECT_FALSE(corpus.empty()) << "no polygon corpus read from " << filename;
  for (const auto& entry : corpus) {
    testing::RegisterTest(
        "Polygon", entry.name.c_str(), nullptr, nullptr, __FILE__, __LINE__,
        [polys = entry.polys, epsilon = entry.epsilon,
         expectedNumTri = entry.expectedNumTri]() -> PolygonTestFixture* {
          return new PolygonTestFixture(polys, epsilon, expectedNumTri);
        });
  }
}
#endif
}  // namespace

TEST(TriangulatorReuse, ClearsState) {
  const Polygons large = StarPolygon(64);
  const Polygons withHole = SquareHole();
  const PolygonsIdx largeIndexed = IndexPolygons(large);
  const PolygonsIdx holeIndexed = IndexPolygons(withHole);
  PolygonTriangulatorStore triangulators;

  const auto largeTriangles = Triangulate(large, -1, false);
  const auto holeTriangles = Triangulate(withHole, -1, false);

  EXPECT_EQ(largeTriangles.size(), 62);
  EXPECT_EQ(holeTriangles.size(), 8);
  EXPECT_EQ(
      TriangulateIdxHalfedges(largeIndexed, -1, false, triangulators.local())
          .Triangles(),
      largeTriangles);
  EXPECT_EQ(
      TriangulateIdxHalfedges(holeIndexed, -1, false, triangulators.local())
          .Triangles(),
      holeTriangles);
  EXPECT_EQ(
      TriangulateIdxHalfedges(largeIndexed, -1, false, triangulators.local())
          .Triangles(),
      largeTriangles);
}

TEST(TriangulatorReuse, RepeatedCoordinatesWithHole) {
  // The comb supplies many tied X/Y coordinates, and the hole introduces
  // duplicated bridge vertices. Enough ears are clipped to rebuild the
  // vertex collider several times before finishing the triangulation.
  constexpr int teeth = 512;
  Polygons polys = CombPolygon(teeth);
  polys.push_back({{8, 0.25}, {8, 0.75}, {56, 0.75}, {56, 0.25}});

  const int expectedTriangles = polys[0].size() + polys[1].size();
  TestPoly(polys, expectedTriangles);
  const std::vector<ivec3> triangles = Triangulate(polys);
  for (int repeat = 0; repeat < 4; ++repeat) {
    EXPECT_EQ(Triangulate(polys), triangles);
  }

  const SimplePolygon vertices = Vertices(polys);
  double area = 0;
  for (const ivec3& tri : triangles) {
    const vec2 a = vertices[tri.x];
    const vec2 b = vertices[tri.y];
    const vec2 c = vertices[tri.z];
    const double triArea = la::cross(b - a, c - a) / 2;
    EXPECT_GE(triArea, 0);
    area += triArea;
  }
  EXPECT_DOUBLE_EQ(area, 2 * teeth - 24);

  ExpectNoCrossings(polys, triangles);
}

// Benchmark: Face2Tri reuses a triangulator across faces on each thread.
TEST(TriangulatorReuse, SmallFacesAfterLargeFace) {
  const Polygons largeFace = {RegularPolygon(vec2(0.0), 10, 50000, 0, false),
                              Rectangle({-1, -1}, {1, 1}, true)};
  const Polygons smallFace = {Rectangle({0, 0}, {4, 4}, false),
                              Rectangle({1, 1}, {3, 3}, true)};
  const PolygonsIdx largeIndexed = IndexPolygons(largeFace);
  const PolygonsIdx smallIndexed = IndexPolygons(smallFace);
  PolygonTriangulatorStore triangulators;
  PolygonTriangulator& triangulator = triangulators.local();

  EXPECT_EQ(TriangulateIdxHalfedges(largeIndexed, -1, false, triangulator)
                .Triangles()
                .size(),
            50004);
  for (int i = 0; i < 10000; ++i) {
    ASSERT_EQ(TriangulateIdxHalfedges(smallIndexed, -1, false, triangulator)
                  .Triangles()
                  .size(),
              8);
  }
}

// Benchmark: 30 different faces with 44 to 148 vertices. With only a few faces,
// the CPU would predict their branches better than it does for varied input.
TEST(TriangulatorReuse, PlatesWithHoles) {
  std::vector<std::pair<PolygonsIdx, size_t>> faces;
  for (int numHoles = 3; numHoles <= 8; ++numHoles) {
    for (int holeVerts = 8; holeVerts <= 16; holeVerts += 2) {
      const Polygons plate = PlateWithHoles(numHoles, holeVerts, 4);
      const std::vector<ivec3> triangles = Triangulate(plate);
      ExpectValidTriangulation(plate, triangles);
      ExpectNoCrossings(plate, triangles);
      faces.push_back({IndexPolygons(plate), triangles.size()});
    }
  }
  PolygonTriangulatorStore triangulators;
  PolygonTriangulator& triangulator = triangulators.local();

  for (int rep = 0; rep < 60; ++rep) {
    for (const auto& [indexed, expectedNumTri] : faces) {
      ASSERT_EQ(TriangulateIdxHalfedges(indexed, -1, false, triangulator)
                    .Triangles()
                    .size(),
                expectedNumTri);
    }
  }
}

#if MANIFOLD_PAR == 1 && !defined(__EMSCRIPTEN__)
TEST(TriangulatorReuse, IsThreadLocal) {
  const Polygons large = StarPolygon(64);
  const Polygons withHole = SquareHole();
  const PolygonsIdx largeIndexed = IndexPolygons(large);
  const PolygonsIdx holeIndexed = IndexPolygons(withHole);
  const auto largeTriangles = Triangulate(large, -1, false);
  const auto holeTriangles = Triangulate(withHole, -1, false);
  PolygonTriangulatorStore triangulators;

  std::atomic<bool> success = true;
  std::array<std::thread, 8> threads;
  for (std::thread& thread : threads) {
    thread = std::thread([&] {
      PolygonTriangulator& triangulator = triangulators.local();
      for (int i = 0; i < 10; ++i) {
        if (TriangulateIdxHalfedges(largeIndexed, -1, false, triangulator)
                    .Triangles() != largeTriangles ||
            TriangulateIdxHalfedges(holeIndexed, -1, false, triangulator)
                    .Triangles() != holeTriangles) {
          success = false;
          return;
        }
      }
    });
  }
  for (std::thread& thread : threads) thread.join();

  EXPECT_TRUE(success);
}
#endif

TEST(Triangulation, ShortContours) {
  const SimplePolygon square = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
  EXPECT_TRUE(Triangulate({{}}).empty());
  EXPECT_TRUE(Triangulate({{{0, 0}}}).empty());
  EXPECT_TRUE(Triangulate({{{0, 0}, {1, 0}}}).empty());
  EXPECT_EQ(Triangulate({{}, square}).size(), 2);
  EXPECT_EQ(Triangulate({square, {{2, 2}}}).size(), 2);
}

// Benchmark: triangulate one large, smooth, non-convex contour, like a finely
// sampled curve. Triangulation time should grow nearly linearly with the
// vertex count.
TEST(Triangulation, LargeSmoothContour) {
  const int numVert = 20000;
  const Polygons polys = SmoothBlob(numVert);
  std::vector<ivec3> triangles;
  EXPECT_NO_THROW(triangles = Triangulate(polys));
  EXPECT_EQ(triangles.size(), numVert - 2);
}

// Benchmark: triangulate one large regular polygon. It is convex, so the
// triangulator takes its convex path, which should run in linear time.
TEST(Triangulation, LargeConvexContour) {
  const int numVert = 100000;
  Polygons polys(1);
  for (int i = 0; i < numVert; ++i) {
    const double angle = kTwoPi * i / numVert;
    polys[0].push_back({10 * std::cos(angle), 10 * std::sin(angle)});
  }
  std::vector<ivec3> triangles;
  EXPECT_NO_THROW(triangles = Triangulate(polys));
  EXPECT_EQ(triangles.size(), numVert - 2);
}

TEST(Triangulation, GridOfSquareHoles) {
  const Polygons polys = GridOfSquareHoles(64);
  std::vector<ivec3> triangles;
  EXPECT_NO_THROW(triangles = Triangulate(polys));
  ExpectValidTriangulation(polys, triangles);
}

TEST(Triangulation, ScatteredRoundHoles) {
  const Polygons polys = ScatteredRoundHoles(48, 2278);
  std::vector<ivec3> triangles;
  EXPECT_NO_THROW(triangles = Triangulate(polys));
  ExpectValidTriangulation(polys, triangles);
}

// Benchmark: the rightmost vertices of all contours have the same
// y-coordinate.
TEST(Triangulation, ConcentricRings) {
  const int numHoles = 1024;
  Polygons polys;
  for (int radius = 2 * numHoles; radius > 0; --radius)
    polys.push_back(RegularPolygon(vec2(0.0), radius, 16, 0, radius % 2 == 1));
  std::vector<ivec3> triangles;
  EXPECT_NO_THROW(triangles = Triangulate(polys));
  ExpectValidTriangulation(polys, triangles);
}

// Benchmark: every hole has its own outer polygon.
TEST(Triangulation, IslandsWithHoles) {
  const Polygons polys = IslandsWithHoles(64);
  std::vector<ivec3> triangles;
  EXPECT_NO_THROW(triangles = Triangulate(polys));
  ExpectValidTriangulation(polys, triangles);
}

// Benchmark: a contour about 1000 times as long as it is high.
TEST(Triangulation, HighAspectStrip) {
  const Polygons polys = HighAspectStrip(20000, 1000.0);
  std::vector<ivec3> triangles;
  EXPECT_NO_THROW(triangles = Triangulate(polys));
  ExpectValidTriangulation(polys, triangles);
}

TEST(Triangulation, SmallAndSkewedContours) {
  for (int numVert = 6; numVert <= 34; numVert += 2) {
    SCOPED_TRACE(numVert);
    const Polygons star = StarPolygon(numVert, 4.0);
    const std::vector<ivec3> triangles = Triangulate(star);
    ExpectValidTriangulation(star, triangles);
    ExpectNoCrossings(star, triangles);
  }
  for (const auto& [name, polys] :
       {std::make_pair("high-aspect", HighAspectStrip(64, 1000.0)),
        std::make_pair("deep-starburst", StarPolygon(64, 100.0))}) {
    SCOPED_TRACE(name);
    const std::vector<ivec3> triangles = Triangulate(polys);
    ExpectValidTriangulation(polys, triangles);
    ExpectNoCrossings(polys, triangles);
  }
  for (const int teeth : {2, 4, 16, 64}) {
    SCOPED_TRACE(teeth);
    Polygons polys = CombPolygon(teeth);
    polys.push_back(Rectangle({0.25, 0.25}, {teeth - 0.25, 0.75}, true));
    const std::vector<ivec3> triangles = Triangulate(polys);
    ExpectValidTriangulation(polys, triangles);
    ExpectNoCrossings(polys, triangles);
  }
}

// The search must keep the edge on the right when the endpoint of the sloping
// edge is at the height of the hole's start.
TEST(Triangulation, BridgeToNearestEdge) {
  const double eps = 1e-3;
  const vec2 corner(-1.5 * eps, 0.9 * eps);
  Polygons polys = {{corner,
                     {-1000, 5},
                     {-1000, -100},
                     {0.05, -100},
                     {0.05, 100},
                     {corner.x, 100}},
                    {{0, 0}, {-1, -10}, {-500, -10}, {-500, 1}, {-10, -1}}};
  const int farVert = 1;
  const int start = 6;
  // Enough holes for the triangulator to build its edge collider.
  for (int i = 0; i < 32; ++i)
    polys.push_back(
        Rectangle({-900.0 + 10 * i, -60}, {-895.0 + 10 * i, -50}, true));

  const std::vector<ivec3> triangles = Triangulate(polys, eps);
  ExpectValidTriangulation(polys, triangles, eps);
  for (const ivec3& tri : triangles) {
    EXPECT_FALSE((tri.x == farVert || tri.y == farVert || tri.z == farVert) &&
                 (tri.x == start || tri.y == start || tri.z == start));
  }
}

// Places vertices of many holes within a few epsilon of the same height.
TEST(Triangulation, HolesWithinEpsilonOfTies) {
  const double eps = 1e-3;
  for (uint64_t seed = 1; seed <= 32; ++seed) {
    SCOPED_TRACE(seed);
    std::mt19937_64 rng(seed);
    auto offset = [&rng](double size) {
      return size * (static_cast<double>(rng() >> 11) / 4503599627370496.0 - 1);
    };

    // Round holes in a row, with centers almost level.
    Polygons row = {Rectangle({0, -1}, {24, 1}, false)};
    for (int i = 0; i < 24; ++i) {
      const double y = offset(2 * eps);
      row.push_back(
          RegularPolygon({i + 0.5, y}, 0.35 + offset(0.1), 8, 0, true));
    }
    ExpectValidTriangulation(row, Triangulate(row, eps), eps);

    // A grid of small holes.
    const double cell = 50 * eps;
    Polygons grid = {Rectangle({0, 0}, vec2(5 * cell), false)};
    for (int i = 0; i < 5; ++i) {
      for (int j = 0; j < 5; ++j) {
        grid.push_back(Rectangle({(i + 0.2) * cell, (j + 0.2) * cell},
                                 {(i + 0.8) * cell, (j + 0.8) * cell}, true));
        for (vec2& v : grid.back()) v += vec2(offset(2 * eps), offset(2 * eps));
      }
    }
    ExpectValidTriangulation(grid, Triangulate(grid, eps), eps);
  }
}

// These layouts are small enough to check every pair of triangle edges.
TEST(Triangulation, NoCrossingEdgesWithHoles) {
  std::vector<std::pair<std::string, Polygons>> layouts;
  layouts.push_back({"grid", GridOfSquareHoles(6)});
  for (const uint64_t seed : {1, 2, 3, 4}) {
    layouts.push_back(
        {"scattered " + std::to_string(seed), ScatteredRoundHoles(6, seed)});
  }

  // Each cell holds concentric squares: a hole, an island in it, a hole in
  // that, and an island in that.
  Polygons nested = {Rectangle({0, 0}, {4, 4}, false)};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      for (int k = 0; k < 4; ++k) {
        const double margin = 0.05 + 0.1 * k;
        nested.push_back(Rectangle({i + margin, j + margin},
                                   {i + 1 - margin, j + 1 - margin},
                                   k % 2 == 0));
      }
    }
  }
  layouts.push_back({"nested", nested});

  layouts.push_back({"islands", IslandsWithHoles(6)});

  // Square holes in a checkerboard, touching at their corners.
  Polygons checkerboard = {Rectangle({-1, -1}, {7, 7}, false)};
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      if ((i + j) % 2 == 0)
        checkerboard.push_back(
            Rectangle({i + 0.0, j + 0.0}, {i + 1.0, j + 1.0}, true));
    }
  }
  layouts.push_back({"checkerboard", checkerboard});

  // A comb with a column of holes in each tooth. The edges along the teeth
  // span nearly the whole height.
  const int teeth = 6;
  SimplePolygon comb = {{0, 0}, {teeth, 0}};
  for (int i = teeth - 1; i >= 0; --i) {
    comb.push_back({i + 0.8, 4});
    comb.push_back({i + 0.2, 4});
    if (i > 0) comb.push_back({i + 0.0, 0.5});
  }
  Polygons combWithHoles = {comb};
  for (int i = 0; i < teeth; ++i) {
    for (int j = 1; j < 4; ++j)
      combWithHoles.push_back(
          Rectangle({i + 0.4, j + 0.0}, {i + 0.6, j + 0.4}, true));
  }
  layouts.push_back({"comb", combWithHoles});

  for (const auto& [name, polys] : layouts) {
    SCOPED_TRACE(name);
    const std::vector<ivec3> triangles = Triangulate(polys);
    ExpectValidTriangulation(polys, triangles);
    ExpectNoCrossings(polys, triangles);
  }
}

// Any input gives a closed result, also if contours cross each other, share
// their vertices, fold back or have no area, or use an index in two places.
TEST(Triangulation, AnyInputIsClosed) {
  ManifoldParamGuard guard;
  const bool hasChecks = ManifoldParams().intermediateChecks;
  PolygonTriangulator triangulator;
  const double bad[] = {std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::max(),
                        std::numeric_limits<double>::denorm_min()};
  const auto expectClosed = [&](const PolygonsIdx& polys, double epsilon,
                                bool allowConvex) {
    const std::vector<Halfedge> halfedges =
        TriangulateIdxHalfedges(polys, epsilon, allowConvex, triangulator,
                                /*checkCCW=*/false)
            .halfedges;
    for (int edge = 0; edge < static_cast<int>(halfedges.size()); ++edge) {
      const Halfedge& halfedge = halfedges[edge];
      ASSERT_GE(halfedge.pairedHalfedge, 0);
      ASSERT_LT(halfedge.pairedHalfedge, static_cast<int>(halfedges.size()));
      const Halfedge& pair = halfedges[halfedge.pairedHalfedge];
      EXPECT_EQ(pair.pairedHalfedge, edge);
      EXPECT_EQ(pair.startVert, halfedge.endVert);
      EXPECT_EQ(pair.endVert, halfedge.startVert);
    }
  };

  // A triangle can have an index twice if that has several positions, which
  // the checks don't allow.
  ManifoldParams().intermediateChecks = false;
  expectClosed({{{{2, 0}, 0},
                 {{2, 1}, 2},
                 {{1, 3}, 3},
                 {{1, 1}, 7},
                 {{0, 2}, 8},
                 {{3, 1}, 9},
                 {{3, 0}, 1},
                 {{0, 0}, 17},
                 {{1, 1}, 32},
                 {{2, 1}, 32}}},
               1e-9, true);

  std::mt19937_64 rng(1);
  auto random = [&rng](int end) {
    return static_cast<int>((rng() >> 32) % end);
  };
  for (int i = 0; i < 20000; ++i) {
    SCOPED_TRACE(i);
    const int size = 2 + random(5);
    const bool isBad = random(4) == 0;
    const bool isShared = random(2) == 0;
    const bool isReused = random(4) == 0;
    ManifoldParams().intermediateChecks = hasChecks && !isReused;
    PolygonsIdx polys(1 + random(5));
    int numVert = 0;
    for (SimplePolygonIdx& poly : polys) {
      const int length = random(12);
      while (static_cast<int>(poly.size()) < length) {
        const ivec2 v(random(size), random(size));
        // An edge from a vertex to itself has no pair.
        const int idx = isReused && random(4) == 0 ? random(size * size)
                        : isShared                 ? v.y * size + v.x
                                                   : numVert++;
        if (!poly.empty() && (poly.back().idx == idx || poly[0].idx == idx))
          continue;
        poly.push_back({vec2(v), idx});
        // The last one counts as zero, where the index can have another vertex.
        if (isBad && random(20) == 0)
          poly.back().pos.x = bad[random(isShared && !isReused ? 3 : 4)];
      }
    }
    const double eps = std::array<double, 4>{-1, 0, 1e-3, 1}[random(4)];
    expectClosed(polys, eps, random(2) == 0);
  }
}

// Where contours touch, only one of the corners there is open to the hole.
TEST(Triangulation, BridgeToOpenCorner) {
  const std::vector<std::pair<std::string, Polygons>> layouts = {
      // The hole is level with the vertex that two outer contours share.
      {"two outer contours",
       {{{2, 2}, {5, 3}, {1, 5}},
        {{3, 2}, {4, 2}, {5, 3}},
        {{2, 4}, {3, 3}, {3, 2.5}}}},
      // The same for one outer contour that touches itself.
      {"one outer contour",
       {{{0, 3}, {0, 2}, {4, 0}, {5, 1}, {4, 2}, {4, 0}, {3, 1}, {4, 2}},
        {{0, 3}, {2, 2}, {2, 1}}}},
      // Both holes start in the same place.
      {"two holes",
       {{{8.2, 1.4}, {7, 9}, {2, 2}},
        {{7, 2}, {6.8, 2.1}, {6.8, 2.2}},
        {{6, 5.6}, {6, 6}, {7, 2}}}},
      // The hole passes its start three times.
      {"one hole",
       {{{2, 6}, {2, 1}, {8, 1}, {7, 8}},
        {{8, 1},
         {2, 6},
         {4, 6},
         {5, 5},
         {8, 1},
         {4, 3},
         {3, 4},
         {8, 1},
         {4, 6},
         {5, 4}}}}};
  for (const auto& [name, polys] : layouts) {
    SCOPED_TRACE(name);
    ExpectValidTriangulation(polys, Triangulate(polys));
    const Polygons turned = Turn180(polys);
    ExpectValidTriangulation(turned, Triangulate(turned));
  }
}

// The hole starts a bit outside of the edge that it touches. The edge points to
// another vertex far away, which is not a closer one to connect to.
TEST(Triangulation, HoleStartsAtEdge) {
  const double eps = 1e-3;
  const double move = 0.3 * eps;
  Polygons polys = {
      {{2, 5}, {4 - move, 7 + move}, {7, 7}, {6, 9}, {5, 9}, {5, 7}, {1, 8}},
      {{2, 7}, {3, 7}, {3 + move, 6 - move}}};
  ExpectValidTriangulation(polys, Triangulate(polys, eps), eps);
  polys = Turn180(polys);
  ExpectValidTriangulation(polys, Triangulate(polys, eps), eps);
}

// The case of #2083, by zmerlynn. Two vertices of the hole are next to a corner
// of the outer contour, and one of them is just outside of it.
TEST(Triangulation, HoleNearOuterCorner) {
  const double eps = 2.5e-7;
  const Polygons polys = {
      {{-1.1, -0.4}, {0, 0}, {-0.779, 0.9}},
      {{-0.42, -0.1}, {-0.32, 0.35}, {-5e-7, 7e-7}, {-3.03e-7, 2.8e-7}}};
  ExpectValidTriangulation(polys, Triangulate(polys, eps), eps);
}

// The case of #2461, by zmerlynn. With one hole less, the old triangulator did
// not use its tree of edges, and got it right.
TEST(Triangulation, SixteenHoles) {
  Polygons polys = {{{-9, 3}, {-132, -326}, {796, 609}},
                    {{-45, -110}, {-2, -1}, {0, -0.1}},
                    {{-2, 3}, {-1.1, 2}, {-1.4, 1}},
                    {{-2, -0.3}, {-2, 0.2}, {-1, 0}},
                    {{-1, 1}, {-1, 2}, {-0.8, 1}},
                    {{-1, 4.2}, {-1, 5}, {0, 4.3}},
                    {{-1, 4}, {-1, 4.16}, {0, 4.2}},
                    {{-0.4, 3}, {-1, 3.7}, {-0.1, 4}},
                    {{0, 4}, {0.01, 2}, {0, 2}},
                    {{1, 5}, {0, 4.33}, {4, 12}},
                    {{1, 3.8}, {0, 4.21}, {1, 4}},
                    {{0, 0.1}, {0, 0.2}, {0.1, 0.1}},
                    {{0, 1}, {1, 2}, {1, 1}},
                    {{1, 3}, {3, 1}, {2, 1}},
                    {{1, 0}, {2, 0.2}, {2, -0.3}},
                    {{2, 4}, {7, 3}, {4, 2}},
                    {{2, 0.5}, {4, 1}, {10, -4}}};
  ExpectValidTriangulation(polys, Triangulate(polys));
  polys = Turn180(polys);
  ExpectValidTriangulation(polys, Triangulate(polys));
}

// The case of #2467, by zmerlynn. A vertex of the hole is level with one of the
// small triangle, which is not a part of the outline around the hole.
TEST(Triangulation, HoleLevelWithOtherPart) {
  Polygons polys = {{{0, 0}, {600, -200}, {-1000, 1020}},
                    {{0, 0}, {0, 100}, {1, -9.99e-07}},
                    {{-0.01, -9.976e-07}, {0, -0.002}, {0, -9.98e-07}}};
  ExpectValidTriangulation(polys, Triangulate(polys));
  polys = Turn180(polys);
  ExpectValidTriangulation(polys, Triangulate(polys));
}

// A vertex that touches an ear blocks it only if its contour goes inside. The
// last vertex is moved away a bit from the one in the same place.
TEST(Triangulation, EarTouchedByVertex) {
  const double eps = 1e-3;
  Polygons polys = {{{3, 1},
                     {3, 3},
                     {0, 2},
                     {1, 2},
                     {3, 3},
                     {2, 2},
                     {0, 0},
                     {2, 0},
                     {2 - 0.4 * eps, 2 + 0.1 * eps}}};
  ExpectValidTriangulation(polys, Triangulate(polys, eps), eps);
  polys = Turn180(polys);
  ExpectValidTriangulation(polys, Triangulate(polys, eps), eps);
}

TEST(Triangulation, TouchingContours) {
  std::mt19937_64 rng(1);
  auto unit = [&rng]() {
    return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
  };
  for (int i = 0; i < 4000; ++i) {
    SCOPED_TRACE(i);
    Polygons polys = RandomTriangles(3 + i % 3, rng);
    if (polys.empty()) continue;
    ExpectValidTriangulation(polys, Triangulate(polys));

    // Turned, and with each vertex moved by less than epsilon.
    const double eps = std::pow(10.0, -3 - 8 * unit());
    const double angle = kTwoPi * unit();
    const mat2 rotation({std::cos(angle), std::sin(angle)},
                        {-std::sin(angle), std::cos(angle)});
    for (SimplePolygon& poly : polys) {
      for (vec2& v : poly) {
        const double phase = kTwoPi * unit();
        v = rotation * v +
            0.99 * eps * unit() * vec2(std::cos(phase), std::sin(phase));
      }
    }
    ExpectValidTriangulation(polys, Triangulate(polys, eps), eps);
  }
}

// The triangulator must not build fans on smooth contours. Each clipped ear
// adds a triangle at the fan's center vertex, the fan's edges reach across the
// polygon, and its long sliver triangles slow both the ear search and later
// booleans.
TEST(Triangulation, NoFansOnSmoothContour) {
  // With sharpest-ear-first ordering, the max vertex degree reached about
  // numVert / 3.5 and the interior edge length about numVert / 5 perimeters.
  // With shortest-ear-first ordering, both stay 1.3-2x below the limits
  // checked here.
  for (const int numVert : {1000, 20000}) {
    const Polygons polys = SmoothBlob(numVert);
    const std::vector<ivec3> triangles = Triangulate(polys);
    ASSERT_EQ(triangles.size(), numVert - 2);
    const EdgeStats stats = MeasureEdges(polys[0], triangles);
    EXPECT_LE(stats.maxDegree, numVert / 25) << numVert << " verts";
    EXPECT_LE(stats.interiorPerPerimeter, numVert / 40.0)
        << numVert << " verts";
  }
}

// The convex path must not split a finely sampled convex contour into long
// slivers either. A zigzag strip, its earlier layout, has about numVert / 5
// perimeters of interior edge length. Halving the ring stays far below that.
TEST(Triangulation, ShortEdgesOnConvexContour) {
  for (const int numVert : {1000, 20000}) {
    Polygons polys(1);
    for (int i = 0; i < numVert; ++i) {
      const double angle = kTwoPi * i / numVert;
      polys[0].push_back({10 * std::cos(angle), 10 * std::sin(angle)});
    }
    const std::vector<ivec3> triangles = Triangulate(polys);
    ASSERT_EQ(triangles.size(), numVert - 2);
    const EdgeStats stats = MeasureEdges(polys[0], triangles);
    EXPECT_LE(stats.maxDegree, numVert / 25) << numVert << " verts";
    EXPECT_LE(stats.interiorPerPerimeter, numVert / 40.0)
        << numVert << " verts";
  }
}

// Thinner than epsilon, and with an edge shorter than that where the contour
// turns back.
TEST(Triangulation, FoldedContour) {
  const double epsilon = 1.6932613705579676e-11;
  const Polygons polys = {{{-4.2485811310207735, 2.1779453392613357},
                           {8.863136057969415, -6.759832228678594},
                           {8.863136057969417, -6.759832228678592},
                           {-3.3807252356066995, 0.46248271417326065},
                           {-3.3807252356067, 0.46248271417326065},
                           {6.7666166321633785, -5.523153438065178},
                           {8.863136057969417, -6.759832228678594},
                           {-4.248581131020773, 2.1779453392613353}}};
  const std::vector<ivec3> triangles = Triangulate(polys, epsilon);
  ExpectValidTriangulation(polys, triangles, 2 * epsilon);
  ExpectClosed(polys, triangles);
}

// This turns left at every vert, but goes around four times.
TEST(Triangulation, Pinwheel) {
  const Polygons polys = {{{2, 2},
                           {1, 2},
                           {1, 1},
                           {2, 0},
                           {2, 1},
                           {1, 1},
                           {0, 0},
                           {1, 0},
                           {1, 1},
                           {0, 2},
                           {0, 1},
                           {1, 1}}};
  const std::vector<ivec3> triangles = Triangulate(polys);
  ExpectValidTriangulation(polys, triangles);
  ExpectClosed(polys, triangles);
}

// Contours that touch themselves and each other, with each corner moved by up
// to epsilon.
TEST(Triangulation, MovedContours) {
  const std::vector<Polygons> cases = {
      // An outer contour that touches itself where it touches its hole.
      {{{0, 3}, {0, 2}, {2, 0}, {4, 1}, {4, 4}, {2, 0}},
       {{4, 3}, {3, 1}, {2, 0}}},
      // Holes that touch each other and the outer contour.
      {{{10, 6}, {0, 13}, {3, 9}, {0, 5}, {0, 0}},
       {{3, 8}, {3, 9}, {4, 8}},
       {{3, 9}, {3, 10}, {5, 8}}},
      // Half of the first contour is a hole in the second one.
      {{{1, 0}, {0, 1}, {1, 1}, {2, 1}, {2, 2}, {1, 1}},
       {{2, 0}, {1, 1}, {1, 2}, {0, 2}, {0, 0}, {1, 0}}},
      // The hole ends in an edge that goes down to (0, 0) and back.
      {{{0, 2},
        {0, 0},
        {0, 2},
        {0, 8},
        {5, 2},
        {0, 2},
        {5, 0},
        {5, 8},
        {0, 8}}},
      // The parts between equal corners overlap.
      {{{0, 3}, {0, 2}, {1, 2}, {1, 3}, {2, 2}, {3, 2}, {2, 1}, {1, 1},
        {0, 2}, {0, 1}, {1, 1}, {2, 0}, {3, 0}, {2, 1}, {3, 1}, {3, 3},
        {2, 2}, {1, 2}, {1, 1}, {2, 2}, {2, 3}, {1, 3}}}};
  std::mt19937 rng(1);
  const auto random = [&rng]() { return rng() / 2147483648.0 - 1; };
  const double epsilon = 1e-7;
  for (const Polygons& polys : cases) {
    for (int i = 0; i < 1000; ++i) {
      Polygons moved = polys;
      for (SimplePolygon& poly : moved) {
        for (vec2& v : poly)
          v += std::sqrt(0.5) * epsilon * vec2(random(), random());
      }
      const std::vector<ivec3> triangles = Triangulate(moved, epsilon);
      ExpectClosed(moved, triangles);
      const SimplePolygon vertices = Vertices(moved);
      for (const ivec3& tri : triangles) {
        const vec2 a = vertices[tri.x], b = vertices[tri.y],
                   c = vertices[tri.z];
        const double longest =
            std::max({la::length(b - a), la::length(c - b), la::length(a - c)});
        ASSERT_GE(la::cross(b - a, c - a), -2 * epsilon * longest);
      }
    }
  }
}

// Edges that go there and back have nothing between them, so they can cross
// others.
TEST(Triangulation, OppositeEdgesCross) {
  const std::vector<Polygons> cases = {
      // A spike from the top goes out through the bottom.
      {{{1, -1}, {1, 2}, {0, 2}, {0, 0}, {2, 0}, {2, 2}, {1, 2}}},
      // Two halves of a square have a hole in the middle.
      {{{0, 0}, {4, 4}, {0, 4}},
       {{4, 4}, {0, 0}, {4, 0}},
       {{1, 2}, {2, 3}, {3, 2}, {2, 1}}},
      // Nothing is left of these.
      {{{0, 0}, {4, 4}, {0, 4}},
       {{4, 4}, {0, 0}, {0, 4}},
       {{0, 3}, {4, 3}, {2, 5}},
       {{4, 3}, {0, 3}, {2, 5}}}};
  for (const Polygons& polys : cases) {
    const std::vector<ivec3> triangles = Triangulate(polys);
    // A hole in two pieces makes them one, which takes more triangles.
    ExpectValidTriangulation(polys, triangles, 0);
    ExpectClosed(polys, triangles);
  }
}

// This goes around twice, and returns to its second vert up to rounding.
TEST(Triangulation, CoveredTwice) {
  const Polygons polys = {{{-617.08161763745181, 0.00099979352671653032},
                           {-616.72917111615186, 0.00099979352671653032},
                           {-616.88454111149861, 0.7821340890984686},
                           {-616.95145238162638, 0.014889668979216097},
                           {-616.95266672977857, 0.00099979352671653032},
                           {-616.72917111615197, 0.00099979352671653032},
                           {-616.88571100682475, 0.78801582552676275}}};
  const std::vector<ivec3> triangles = Triangulate(polys);
  ExpectValidTriangulation(polys, triangles);
  ExpectClosed(polys, triangles);
}

// Nothing is inside, so no triangle may have an area.
TEST(Triangulation, HoleCoversContour) {
  const Polygons polys = {{{0, 0}, {1, 0}, {0.5, 0.1}, {0, 1}},
                          {{0, 0}, {0, 1}, {0.5 + 1e-13, 0.1}, {1, 0}}};
  const std::vector<ivec3> triangles = Triangulate(polys);
  ExpectClosed(polys, triangles);
  const SimplePolygon vertices = Vertices(polys);
  for (const ivec3& tri : triangles) {
    const vec2 a = vertices[tri.x];
    EXPECT_NEAR(la::cross(vertices[tri.y] - a, vertices[tri.z] - a), 0, 1e-12);
  }
}

#ifndef MANIFOLD_NO_IOSTREAM
void RegisterPolygonTests() {
  std::string files[] = {"polygon_corpus.txt", "sponge.txt", "zebra.txt",
                         "zebra3.txt"};

#ifdef __EMSCRIPTEN__
  for (auto f : files) RegisterPolygonTestsFile("/polygons/" + f);
#else
  std::string file = __FILE__;
  auto end = std::min(file.rfind('\\'), file.rfind('/'));
  std::string dir = file.substr(0, end);
  for (auto f : files) RegisterPolygonTestsFile(dir + "/polygons/" + f);
#endif
}
#else
// Stub when MANIFOLD_NO_IOSTREAM is set: polygon corpus tests need
// std::ifstream to load fixtures, so they're skipped. test_main.cpp
// still calls RegisterPolygonTests(); this stub keeps the link clean.
void RegisterPolygonTests() {}
#endif
