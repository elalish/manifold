// Copyright 2026 The Manifold Authors.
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

#include <random>

#include "gtest/gtest.h"
#include "manifold/manifold.h"
#include "samples.h"
#include "test.h"

using namespace manifold;

namespace {
double TotalVolume(const std::vector<Manifold>& pieces) {
  double volume = 0;
  for (const Manifold& piece : pieces) volume += piece.Volume();
  return volume;
}

// Each piece must be a valid manifold that fills its own convex hull.
void CheckPieces(const std::vector<Manifold>& pieces) {
  for (const Manifold& piece : pieces) {
    ASSERT_EQ(piece.Status(), Manifold::Error::NoError);
    EXPECT_FALSE(piece.IsEmpty());
    EXPECT_EQ(piece.NumProp(), 0);
    EXPECT_GE(piece.OriginalID(), 0);
    EXPECT_NEAR(piece.Hull().Volume(), piece.Volume(),
                1e-6 * piece.SurfaceArea() * piece.BoundingBox().Scale());
  }
}

// Unlike CheckPieces, this does not rely on Hull().
void CheckConvex(const std::vector<Manifold>& pieces) {
  for (const Manifold& piece : pieces) {
    const MeshGL64 mesh = piece.GetMeshGL64();
    const double epsilon = 1e-7 * piece.BoundingBox().Scale();
    vec3 center(0.0);
    for (size_t vert = 0; vert < mesh.NumVert(); ++vert)
      center += mesh.GetVertPos(vert) / static_cast<double>(mesh.NumVert());
    // This is not defined if the piece is about as thin as epsilon.
    if (piece.NearestPoint({center})[0].distance > 2 * piece.GetEpsilon()) {
      EXPECT_EQ(piece.WindingNumber({center})[0], 1);
    }
    for (size_t tri = 0; tri < mesh.NumTri(); ++tri) {
      const ivec3 verts(mesh.GetTriVerts(tri));
      const vec3 pos = mesh.GetVertPos(verts[0]);
      const vec3 edge1 = mesh.GetVertPos(verts[1]) - pos;
      const vec3 edge2 = mesh.GetVertPos(verts[2]) - pos;
      const vec3 cross = la::cross(edge1, edge2);
      const double area = la::length(cross);
      const double base = std::max(la::length(edge1), la::length(edge2));
      // The plane of a sliver is meaningless.
      if (area <= 1e3 * epsilon * base) continue;
      for (size_t vert = 0; vert < mesh.NumVert(); ++vert) {
        ASSERT_LE(la::dot(cross / area, mesh.GetVertPos(vert) - pos),
                  1e-3 * piece.BoundingBox().Scale());
      }
    }
  }
}

// The pieces must fill the input exactly once. This does not apply to input
// that overlaps itself.
std::vector<Manifold> CheckExact(const Manifold& input) {
  const std::vector<Manifold> pieces = input.ConvexDecomposition();
  CheckPieces(pieces);
  const double tolerance =
      1e-6 * input.SurfaceArea() * input.BoundingBox().Scale();
  EXPECT_NEAR(TotalVolume(pieces), input.Volume(), tolerance);
  const Manifold all = Manifold::BatchBoolean(pieces, OpType::Add);
  EXPECT_NEAR((all - input).Volume(), 0, tolerance);
  EXPECT_NEAR((input - all).Volume(), 0, tolerance);
  return pieces;
}

vec3 RandomPoint(const Box& box, std::mt19937& gen) {
  std::uniform_real_distribution<double> uniform(0, 1);
  const vec3 t(uniform(gen), uniform(gen), uniform(gen));
  return box.min + t * box.Size();
}

// The pieces must cover the input and stay within the tolerance of it.
std::vector<Manifold> CheckTolerance(const Manifold& input, double tolerance) {
  const std::vector<Manifold> pieces = input.ConvexDecomposition(tolerance);
  CheckPieces(pieces);

  std::mt19937 gen(1);
  std::uniform_real_distribution<double> uniform(0, 1);
  std::vector<vec3> points;
  for (const Manifold& piece : pieces) {
    const MeshGL64 mesh = piece.GetMeshGL64();
    const auto vert = [&]() { return mesh.GetVertPos(gen() % mesh.NumVert()); };
    for (int i = 0; i < 100; ++i) {
      points.push_back(la::lerp(la::lerp(vert(), vert(), uniform(gen)), vert(),
                                uniform(gen)));
    }
  }
  std::vector<int> winding = input.WindingNumber(points);
  std::vector<RayHit> nearest = input.NearestPoint(points);
  for (size_t i = 0; i < points.size(); ++i) {
    if (winding[i] > 0) continue;
    EXPECT_LE(nearest[i].distance, tolerance * (1 + 1e-6));
  }

  points.clear();
  for (int i = 0; i < 2000; ++i)
    points.push_back(RandomPoint(input.BoundingBox(), gen));
  winding = input.WindingNumber(points);
  std::vector<int> covered(points.size(), 0);
  for (const Manifold& piece : pieces) {
    const std::vector<int> inside = piece.WindingNumber(points);
    for (size_t i = 0; i < points.size(); ++i) covered[i] += inside[i];
  }
  for (size_t i = 0; i < points.size(); ++i) {
    if (winding[i] > 0) {
      EXPECT_GT(covered[i], 0);
    }
  }
  return pieces;
}

Manifold LShape() {
  return Manifold::Cube({2, 2, 1}) -
         Manifold::Cube({2, 2, 2}).Translate({1, 1, -0.5});
}

Manifold Torus(int circleSegments, int ringSegments) {
  Polygons circle(1);
  for (int i = 0; i < circleSegments; ++i) {
    const double angle = i * 360.0 / circleSegments;
    circle[0].push_back({2 + cosd(angle), sind(angle)});
  }
  return Manifold::Revolve(circle, {ringSegments});
}
}  // namespace

TEST(ConvexDecomposition, Convex) {
  EXPECT_EQ(CheckExact(Manifold::Cube()).size(), 1);
  EXPECT_EQ(CheckExact(Manifold::Tetrahedron()).size(), 1);
  EXPECT_EQ(CheckExact(Manifold::Sphere(1, {64})).size(), 1);
}

TEST(ConvexDecomposition, LShape) {
  EXPECT_EQ(CheckExact(LShape()).size(), 2);
  EXPECT_EQ(CheckExact(LShape().Rotate(12, 34, 56)).size(), 2);
}

TEST(ConvexDecomposition, FarFromOrigin) {
  EXPECT_EQ(CheckExact(LShape().Translate({1000, 2000, -3000})).size(), 2);
}

TEST(ConvexDecomposition, Components) {
  const Manifold input = LShape() + Manifold::Cube().Translate({5, 0, 0}) +
                         Manifold::Sphere(1, {32}).Translate({0, 5, 0});
  EXPECT_EQ(CheckExact(input).size(), 4);
}

// The reflex edges are all in one plane.
TEST(ConvexDecomposition, TwoSpheres) {
  const Manifold sphere = Manifold::Sphere(1, {32});
  EXPECT_EQ(CheckExact(sphere + sphere.Translate({1, 0, 0})).size(), 2);
}

TEST(ConvexDecomposition, CrossingCylinders) {
  const Manifold cylinder = Manifold::Cylinder(4, 1, 1, {32}, true);
  EXPECT_LE(CheckExact(cylinder + cylinder.Rotate(90)).size(), 10);
}

TEST(ConvexDecomposition, CurvedNotch) {
  const Manifold input = Manifold::Cube(vec3(2)) - Manifold::Sphere(1, {16});
  EXPECT_LE(CheckExact(input).size(), 100);
}

TEST(ConvexDecomposition, Void) {
  const Manifold input =
      Manifold::Cube(vec3(3), true) - Manifold::Sphere(1, {16});
  EXPECT_EQ(input.Decompose().size(), 1);
  EXPECT_LE(CheckExact(input).size(), 200);
}

// The spheres are cut where they meet. A void that ends within epsilon of that
// plane is not cut, so it must stay with the part around it.
TEST(ConvexDecomposition, VoidTouchingCut) {
  const Manifold sphere = Manifold::Sphere(2, {32});
  const Manifold both = sphere + sphere.Translate({2, 0, 0});
  for (const double past : {-1.5, -0.5, 0.0, 0.5, 0.9, 1.5}) {
    SCOPED_TRACE(past);
    const Manifold hole = Manifold::Sphere(0.5, {4}).Translate(
        {0.5 + past * both.GetEpsilon(), 0, 0});
    CheckExact(both - hole);
    CheckExact((both - hole).Rotate(12, 34, 56));
  }
}

TEST(ConvexDecomposition, Torus) {
  EXPECT_LE(CheckExact(Torus(32, 64)).size(), 64);
}

// The number of pieces should not depend on the orientation.
TEST(ConvexDecomposition, Sponge) {
  const Manifold sponge = MengerSponge(2);
  const size_t numPieces = CheckExact(sponge).size();
  EXPECT_LE(numPieces, 180);
  EXPECT_NEAR(CheckExact(sponge.Rotate(12, 34, 56)).size(), numPieces, 20);
}

TEST(ConvexDecomposition, Deterministic) {
  const Manifold input = MengerSponge(2).Rotate(12, 34, 56);
  const std::vector<Manifold> a = input.ConvexDecomposition();
  const std::vector<Manifold> b = input.ConvexDecomposition();
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].GetMeshGL64().vertProperties,
              b[i].GetMeshGL64().vertProperties);
    EXPECT_EQ(a[i].GetMeshGL64().triVerts, b[i].GetMeshGL64().triVerts);
  }
}

TEST(ConvexDecomposition, Empty) {
  EXPECT_TRUE(Manifold().ConvexDecomposition().empty());
  EXPECT_TRUE(Manifold().ConvexDecomposition(1).empty());
}

TEST(ConvexDecomposition, InvalidInput) {
  const Manifold invalid = LShape().Translate({NAN, 0, 0});
  ASSERT_NE(invalid.Status(), Manifold::Error::NoError);
  const std::vector<Manifold> pieces = invalid.ConvexDecomposition();
  ASSERT_EQ(pieces.size(), 1);
  EXPECT_EQ(pieces[0].Status(), invalid.Status());
}

TEST(ConvexDecomposition, Cancelled) {
  const Manifold input = LShape();
  ASSERT_EQ(input.Status(), Manifold::Error::NoError);
  ExecutionContext ctx;
  ctx.Cancel();
  const std::vector<Manifold> pieces =
      input.WithContext(ctx).ConvexDecomposition();
  ASSERT_EQ(pieces.size(), 1);
  EXPECT_EQ(pieces[0].Status(), Manifold::Error::Cancelled);
}

TEST(ConvexDecomposition, Precision) {
  const double precision = 1e-9;
  for (const Manifold& piece :
       LShape().WithPrecision(precision).ConvexDecomposition())
    EXPECT_EQ(piece.GetPrecision(), precision);
}

TEST(ConvexDecomposition, ToleranceIsExactByDefault) {
  const size_t numPieces = LShape().ConvexDecomposition().size();
  EXPECT_EQ(LShape().ConvexDecomposition(-1).size(), numPieces);
  EXPECT_EQ(LShape().ConvexDecomposition(NAN).size(), numPieces);
}

TEST(ConvexDecomposition, InfiniteToleranceIsHull) {
  const std::vector<Manifold> pieces = LShape().ConvexDecomposition(INFINITY);
  ASSERT_EQ(pieces.size(), 1);
  EXPECT_NEAR(pieces[0].Volume(), LShape().Hull().Volume(), 1e-6);
}

TEST(ConvexDecomposition, ToleranceTorus) {
  const Manifold torus = Torus(48, 96);
  EXPECT_LE(CheckTolerance(torus, 0.05).size(), 24);
  EXPECT_LE(CheckTolerance(torus, 0.2).size(), 12);
}

TEST(ConvexDecomposition, ToleranceKeepsLargeVoid) {
  const Manifold input =
      Manifold::Cube(vec3(20), true) - Manifold::Sphere(1, {16});
  EXPECT_GT(CheckTolerance(input, 0.5).size(), 1);
  EXPECT_EQ(CheckTolerance(input, 2.5).size(), 1);
}

#ifndef MANIFOLD_NO_FILESYSTEM
// The walls are thinner than the tolerance, but the spaces between them are
// not.
TEST(ConvexDecomposition, ToleranceThinWalls) {
  const Manifold input = ReadTestOBJ("Offset1.obj");
  CheckTolerance(input, 4);
  CheckTolerance(input, 20);
}

// Input that is degenerate or overlaps itself must still give valid pieces.
// Here, noise about the size of epsilon leaves slivers.
TEST(ConvexDecomposition, NoisyFaces) {
  ManifoldParamGuard guard;
  ManifoldParams().processOverlaps = true;
  for (const double noise : {1e-12, 2e-12, 5e-12, 2e-11}) {
    for (const double frequency : {200, 400}) {
      const auto wave = [=](double x, double y, double z) {
        return noise * std::sin(frequency * (x + 2 * y + 3 * z));
      };
      const Manifold input =
          Manifold::Cube()
              .WithPrecision(1e-12)
              .Refine(5)
              .Warp([&](vec3& v) {
                v += vec3(wave(v.x, v.y, v.z), wave(v.z, v.x, v.y),
                          wave(v.y, v.z, v.x));
              })
              .Rotate(17, 31, 47);
      const std::vector<Manifold> pieces = input.ConvexDecomposition();
      for (const Manifold& piece : pieces)
        EXPECT_EQ(piece.Status(), Manifold::Error::NoError);
      EXPECT_NEAR(TotalVolume(pieces), 1, 1e-9);
    }
  }
}

TEST(ConvexDecomposition, DegenerateInput) {
  ManifoldParamGuard guard;
  ManifoldParams().processOverlaps = true;
  for (const char* name :
       {"degenerate_split_quad_shared_a.obj", "degenerate_swap_cycle_first.obj",
        "degenerate_swap_loop_b.obj", "dedupe_stale_duplicate.obj",
        "Generic_Twin_7863.1.t0_right.obj", "hull-mask.obj", "r2.obj"}) {
    SCOPED_TRACE(name);
    const Manifold input = ReadTestOBJ(name);
    const std::vector<Manifold> pieces = input.ConvexDecomposition();
    CheckPieces(pieces);
    CheckConvex(pieces);
    EXPECT_NEAR(TotalVolume(pieces), input.Volume(), 1e-5 * input.Volume());
  }
}

TEST(ConvexDecomposition, SelfIntersecting) {
  ManifoldParamGuard guard;
  ManifoldParams().processOverlaps = true;
  const Manifold input = ReadTestOBJ("self_intersectA.obj");
  const std::vector<Manifold> pieces = input.ConvexDecomposition();
  CheckConvex(pieces);
  EXPECT_NEAR(TotalVolume(pieces), input.Volume(), 1e-5 * input.Volume());

  // This one has regions that are filled up to three times.
  const Manifold crash = ReadTestOBJ("openscad-nonmanifold-crash.obj");
  const std::vector<Manifold> crashPieces = crash.ConvexDecomposition();
  CheckPieces(crashPieces);
  CheckConvex(crashPieces);
  EXPECT_NEAR(TotalVolume(crashPieces), crash.Volume(), 0.05 * crash.Volume());
}

// These thin walls need hundreds of cuts in a row. Some are at such a shallow
// angle to a face that the outline of the cut overlaps by more than epsilon.
TEST(ConvexDecomposition, DeepCuts) {
  ManifoldParamGuard guard;
  ManifoldParams().processOverlaps = true;
  const Manifold input = ReadTestOBJ("Generic_Twin_7081.1.t0_left.obj");
  const std::vector<Manifold> pieces = input.ConvexDecomposition();
  EXPECT_LE(pieces.size(), 16000);
  CheckConvex(pieces);
  EXPECT_NEAR(TotalVolume(pieces), input.Volume(), 1e-5 * input.Volume());
}
#endif
