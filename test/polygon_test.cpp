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

Polygons StarPolygon(int numVert) {
  Polygons polys(1);
  polys[0].reserve(numVert);
  for (int i = 0; i < numVert; ++i) {
    const double angle = kTwoPi * i / numVert;
    const double radius = i % 2 == 0 ? 2.0 : 1.0;
    polys[0].push_back({radius * std::cos(angle), radius * std::sin(angle)});
  }
  return polys;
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
                              const std::vector<ivec3>& triangles) {
  const SimplePolygon vertices = Vertices(polys);
  double scale = 0;
  for (const vec2& v : vertices)
    scale = std::max({scale, std::abs(v.x), std::abs(v.y)});
  const double epsilon = scale * kMinRelativePrecision;

  int expectedNumTri = vertices.size();
  double polyArea = 0;
  for (const SimplePolygon& poly : polys) {
    double area = 0;
    for (size_t i = 0; i < poly.size(); ++i)
      area += la::cross(poly[i], poly[(i + 1) % poly.size()]) / 2;
    expectedNumTri += area < 0 ? 2 : -2;
    polyArea += area;
  }
  ASSERT_EQ(triangles.size(), expectedNumTri);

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
  EXPECT_NEAR(area, polyArea, 1e-9 * std::abs(polyArea));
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
// width: the top face of a block with a grid of pockets cut into it.
Polygons GridOfSquareHoles(int n) {
  Polygons polys = {Rectangle({0, 0}, vec2(static_cast<double>(n)), false)};
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      polys.push_back(
          Rectangle({i + 0.25, j + 0.25}, {i + 0.75, j + 0.75}, true));
  return polys;
}

// An n x n square of unit cells, each with a round hole of random size, offset
// and vertex count, listed in random order, like a halftone pattern.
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
  Polygons polys{{{0, 0}, {teeth, 0}, {teeth, 3}}};
  for (int i = teeth - 1; i >= 0; --i) {
    for (const vec2 p : {vec2(i + 0.75, 3), vec2(i + 0.75, 1),
                         vec2(i + 0.25, 1), vec2(i + 0.25, 3), vec2(i, 3)}) {
      polys[0].push_back(p);
    }
  }
  polys.push_back({{8, 0.25}, {8, 0.75}, {56, 0.75}, {56, 0.25}});

  const int expectedTriangles = polys[0].size() + polys[1].size();
  TestPoly(polys, expectedTriangles);
  const std::vector<ivec3> triangles = Triangulate(polys);
  for (int repeat = 0; repeat < 4; ++repeat) {
    EXPECT_EQ(Triangulate(polys), triangles);
  }

  SimplePolygon vertices = polys[0];
  vertices.insert(vertices.end(), polys[1].begin(), polys[1].end());
  double area = 0;
  std::vector<std::pair<vec2, vec2>> edges;
  for (const ivec3& tri : triangles) {
    const vec2 a = vertices[tri.x];
    const vec2 b = vertices[tri.y];
    const vec2 c = vertices[tri.z];
    const double triArea = la::cross(b - a, c - a) / 2;
    EXPECT_GE(triArea, 0);
    area += triArea;
    edges.emplace_back(a, b);
    edges.emplace_back(b, c);
    edges.emplace_back(c, a);
  }
  EXPECT_DOUBLE_EQ(area, 2 * teeth - 24);

  // Shared edges and endpoint contacts are allowed; transverse crossings
  // would indicate that an active vertex was lost when rebuilding the tree.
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
