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

#include <algorithm>
#include <map>
#include <random>

#include "gtest/gtest.h"
#include "manifold/manifold.h"
#include "test.h"

using namespace manifold;

namespace {
const SimplePolygon kSquare = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
const Manifold::Error kNoError = Manifold::Error::NoError;
const Manifold::Error kInvalid = Manifold::Error::InvalidConstruction;

SimplePolygon Circle(int n, double radius, vec2 center = vec2(0.0)) {
  SimplePolygon out;
  for (int i = 0; i < n; ++i) {
    const double degrees = 360.0 * i / n;
    out.push_back(center + radius * vec2(cosd(degrees), sind(degrees)));
  }
  return out;
}

SimplePolygon Scaled(const SimplePolygon& in, double scale,
                     vec2 move = vec2(0.0)) {
  SimplePolygon out;
  for (const vec2& p : in) out.push_back(scale * p + move);
  return out;
}

SimplePolygon Reversed(SimplePolygon in) {
  std::reverse(in.begin(), in.end());
  return in;
}

SimplePolygon Bar(vec2 min, vec2 max) {
  return {min, {max.x, min.y}, max, {min.x, max.y}};
}

// Letters in a square from 0 to 5
const SimplePolygon kF = {{0, 0}, {1, 0}, {1, 2}, {4, 2}, {4, 3},
                          {1, 3}, {1, 4}, {5, 4}, {5, 5}, {0, 5}};
const SimplePolygon kH = {{0, 0}, {1, 0}, {1, 2}, {4, 2}, {4, 0}, {5, 0},
                          {5, 5}, {4, 5}, {4, 3}, {1, 3}, {1, 5}, {0, 5}};
const SimplePolygon kI = {{2, 0}, {3, 0}, {3, 5}, {2, 5}};
const SimplePolygon kM = {{0, 0}, {1, 0}, {1, 3}, {2.5, 1}, {4, 3}, {4, 0},
                          {5, 0}, {5, 5}, {4, 5}, {2.5, 3}, {1, 5}, {0, 5}};
const SimplePolygon kS = {{0, 0}, {5, 0}, {5, 3}, {1, 3}, {1, 4}, {5, 4},
                          {5, 5}, {0, 5}, {0, 2}, {4, 2}, {4, 1}, {0, 1}};
const SimplePolygon kT = {{2, 0}, {3, 0}, {3, 4}, {5, 4},
                          {5, 5}, {0, 5}, {0, 4}, {2, 4}};
const SimplePolygon kU = {{0, 0}, {5, 0}, {5, 5}, {4, 5},
                          {4, 1}, {1, 1}, {1, 5}, {0, 5}};
const SimplePolygon kZ = {{0, 0}, {5, 0}, {5, 1}, {1.5, 1}, {5, 4},
                          {5, 5}, {0, 5}, {0, 4}, {3.5, 4}, {0, 1}};
const Polygons kO = {{{0, 0}, {5, 0}, {5, 5}, {0, 5}},
                     {{1, 1}, {1, 4}, {4, 4}, {4, 1}}};

mat3x4 Up(double z, double scale = 1) {
  return {{scale, 0, 0}, {0, scale, 0}, {0, 0, scale}, {0, 0, z}};
}

// Around the Y axis at this radius, with the X axis of the profile outward
mat3x4 Around(double degrees, double radius) {
  const double c = cosd(degrees);
  const double s = sind(degrees);
  return {{c, 0, s}, {0, 1, 0}, {-s, 0, c}, {radius * c, 0, radius * s}};
}

mat3x4 Twisted(double z, double degrees) {
  const double c = cosd(degrees);
  const double s = sind(degrees);
  return {{c, s, 0}, {-s, c, 0}, {0, 0, 1}, {0, 0, z}};
}

double Area(const Polygons& polys) {
  double area = 0;
  for (const SimplePolygon& poly : polys) area += RawSignedArea(poly);
  return area;
}

// The area of all faces in the plane of a pose
double AreaInPlane(const Manifold& solid, const mat3x4& pose) {
  const MeshGL64 mesh = solid.GetMeshGL64();
  const vec3 normal = la::normalize(la::cross(pose[0], pose[1]));
  double area = 0;
  for (size_t tri = 0; tri < mesh.NumTri(); ++tri) {
    const ivec3 verts(mesh.GetTriVerts(tri));
    vec3 pos[3];
    bool isInPlane = true;
    for (const int i : {0, 1, 2}) {
      pos[i] = mesh.GetVertPos(verts[i]);
      isInPlane &= std::abs(la::dot(normal, pos[i] - pose[3])) < 1e-6;
    }
    if (isInPlane)
      area += la::length(la::cross(pos[1] - pos[0], pos[2] - pos[0])) / 2;
  }
  return area;
}

// A step between two profiles is valid, has them at its ends, and doesn't
// overlap itself: then the union with itself would have another volume.
Manifold CheckStep(const Polygons& a, const Polygons& b, const mat3x4& poseA,
                   const mat3x4& poseB) {
  const Manifold loft = Manifold::Loft({a, b}, {poseA, poseB});
  EXPECT_EQ(loft.Status(), kNoError);
  EXPECT_GE(loft.OriginalID(), 0);
  EXPECT_GT(loft.Volume(), 0);
  EXPECT_NEAR((loft + loft).Volume(), loft.Volume(), 1e-5 * loft.Volume());
  const auto area = [](const Polygons& polys, const mat3x4& pose) {
    return Area(polys) * la::length(la::cross(pose[0], pose[1]));
  };
  EXPECT_NEAR(AreaInPlane(loft, poseA), area(a, poseA), 1e-5);
  EXPECT_NEAR(AreaInPlane(loft, poseB), area(b, poseB), 1e-5);
  return loft;
}
}  // namespace

TEST(Loft, SameProfile) {
  const Polygons polys = SquareHole();
  const Manifold loft = Manifold::Loft({polys, polys}, {Up(0), Up(3)});
  const Manifold extrusion = Manifold::Extrude(polys, 3);
  EXPECT_NEAR(loft.Volume(), extrusion.Volume(), 1e-9);
  EXPECT_NEAR(loft.SurfaceArea(), extrusion.SurfaceArea(), 1e-9);
  EXPECT_EQ(loft.NumTri(), extrusion.NumTri());
  EXPECT_EQ(loft.Genus(), 1);
}

TEST(Loft, Twist) {
  const Polygons polys = SquareHole();
  const auto twist = [&](double degrees) {
    std::vector<mat3x4> poses;
    for (int i = 0; i <= 10; ++i)
      poses.push_back(Twisted(0.3 * i, degrees * i / 10));
    return Manifold::Loft(std::vector<Polygons>(11, polys), poses);
  };
  const Manifold left = twist(180);
  EXPECT_EQ(left.Genus(), 1);
  EXPECT_EQ(left.NumTri(), Manifold::Extrude(polys, 3, 9, 180).NumTri());
  EXPECT_NEAR(left.Volume(), 36, 4);
  EXPECT_NEAR(left.Volume(), twist(-180).Volume(), 1e-9);
}

TEST(Loft, OtherStart) {
  // It doesn't matter with which point an outline starts.
  const double scale = 0.5;
  for (const SimplePolygon& a : {kF, kS, Circle(100, 3)}) {
    SimplePolygon b = Scaled(a, scale, {3, 1});
    std::rotate(b.begin(), b.begin() + 7, b.end());
    const Manifold loft = CheckStep({a}, {b}, Up(0), Up(2));
    EXPECT_EQ(loft.NumVert(), 2 * a.size());
    EXPECT_NEAR(loft.Volume(), 2 * Area({a}) * (1 + scale + scale * scale) / 3,
                1e-9);
  }
}

TEST(Loft, Tips) {
  const Polygons square = {kSquare};
  const Polygons point = {{{0, 0}}};
  const Polygons line = {{{-1, 0}, {1, 0}}};
  const auto volume = [](const Polygons& a, const Polygons& b,
                         const mat3x4& pose) {
    const Manifold loft = Manifold::Loft({a, b}, {Up(0), pose});
    EXPECT_EQ(loft.Status(), kNoError);
    return loft.Volume();
  };
  EXPECT_NEAR(volume(square, {Scaled(kSquare, 0.5)}, Up(3)), 7, 1e-9);
  EXPECT_NEAR(volume(square, point, Up(3)), 4, 1e-9);
  EXPECT_NEAR(volume(point, square, Up(3)), 4, 1e-9);
  EXPECT_NEAR(volume(square, square, Up(3, 0)), 4, 1e-9);
  // A wedge with two triangles
  EXPECT_NEAR(volume(square, line, Up(3)), 6, 1e-9);
  // Two flat triangles between two halves of cones, which is convex
  const Manifold chisel = CheckStep({Circle(300, 1)}, line, Up(0), Up(3));
  EXPECT_NEAR(chisel.Volume(), chisel.Hull().Volume(), 1e-9);
  // One tip for all contours
  const Polygons ring = {kSquare, Reversed(Scaled(kSquare, 0.5))};
  EXPECT_NEAR(volume(ring, point, Up(3)), 3, 1e-9);
  EXPECT_NEAR(volume(ring, square, Up(3, 0)), 3, 1e-9);
}

TEST(Loft, OtherNumberOfVerts) {
  const Polygons circle = {Circle(32, 1)};
  const Manifold loft = CheckStep(circle, {kSquare}, Up(0), Up(1));
  // A triangle on each edge of both outlines, and the faces at the ends
  EXPECT_EQ(loft.NumTri(), 32 + 4 + 30 + 2);
  // Simpson's rule is exact for these.
  EXPECT_NEAR(loft.Volume(),
              (Area(circle) + 4 * Area(loft.Slice(0.5)) + Area({kSquare})) / 6,
              1e-9);
  // Only the corners of the square have an edge at the sides that isn't smooth.
  const MeshGL64 mesh = loft.GetMeshGL64();
  std::map<std::pair<int, int>, vec3> normals;
  for (size_t tri = 0; tri < mesh.NumTri(); ++tri) {
    const ivec3 v(mesh.GetTriVerts(tri));
    const vec3 p = mesh.GetVertPos(v[0]);
    const vec3 normal = la::normalize(
        la::cross(mesh.GetVertPos(v[1]) - p, mesh.GetVertPos(v[2]) - p));
    for (const int i : {0, 1, 2}) normals[{v[i], v[(i + 1) % 3]}] = normal;
  }
  for (const auto& edge : normals) {
    const auto pair = normals.find({edge.first.second, edge.first.first});
    ASSERT_NE(pair, normals.end());
    if (std::abs(edge.second.z) > 0.99 || std::abs(pair->second.z) > 0.99)
      continue;
    EXPECT_GT(la::dot(edge.second, pair->second), cosd(15));
  }
  EXPECT_EQ(loft.Slice(0.5).size(), 1);
  EXPECT_NEAR(loft.BoundingBox().Size().x, 2, 1e-9);
}

TEST(Loft, PairsContours) {
  // The same rods in another order, and larger ones that move apart
  Polygons rods, other;
  for (int i = 0; i < 12; ++i) {
    const vec2 dir(cosd(30.0 * i), sind(30.0 * i));
    rods.push_back(Scaled(kSquare, 0.1, 2.0 * dir));
    other.push_back(Scaled(kSquare, 0.2, 3.0 * dir));
  }
  std::shuffle(other.begin(), other.end(), std::mt19937(1));
  const Manifold loft = Manifold::Loft({rods, other}, {Up(0), Up(3)});
  EXPECT_EQ(loft.Decompose().size(), 12);
  EXPECT_NEAR(loft.Volume(), 12 * 3 * (0.04 + 0.08 + 0.16) / 3, 1e-9);
}

TEST(Loft, OtherNumberOfContours) {
  // A hole that ends goes up to a tip at three quarters of the height.
  const Polygons ring = {kSquare, Reversed(Scaled(kSquare, 0.5))};
  const Manifold blind = CheckStep(ring, {kSquare}, Up(0), Up(1));
  EXPECT_EQ(blind.Genus(), 0);
  EXPECT_NEAR(blind.Volume(), 4 - 0.75 / 3, 1e-9);

  const Polygons legs = {Circle(24, 0.4, {-0.6, 0}), Circle(16, 0.4, {0.6, 0})};
  const Manifold pants = CheckStep({Circle(40, 1)}, legs, Up(0), Up(2));
  EXPECT_EQ(pants.Genus(), 0);
  EXPECT_EQ(pants.Decompose().size(), 1);
  // It also works if the planes aren't parallel.
  mat3x4 tilted = Twisted(2, 20);
  tilted[0].z = 0.5;
  EXPECT_EQ(CheckStep({Circle(40, 1)}, legs, Up(0), tilted).Genus(), 0);
}

TEST(Loft, BranchesEvenly) {
  // A disc becomes four legs that are alike, also for each angle in between.
  const auto legs = [](double degrees) {
    Polygons out;
    for (int i = 0; i < 4; ++i) {
      const double at = degrees + 90 * i;
      out.push_back(Circle(32, 0.35, 0.7 * vec2(cosd(at), sind(at))));
    }
    return out;
  };
  const Polygons disc = {Circle(64, 1)};
  for (const double degrees : {0.0, 7.0, 22.5, 45.0, 61.0}) {
    const Manifold loft = CheckStep(disc, legs(degrees), Up(0), Up(2));
    EXPECT_EQ(loft.Genus(), 0);
    EXPECT_EQ(loft.Slice(1).size(), 1);
    const Polygons slice = loft.Slice(1.8);
    EXPECT_EQ(slice.size(), 4);
    for (const SimplePolygon& leg : slice)
      EXPECT_NEAR(RawSignedArea(leg), Area(slice) / 4, 0.01 * Area(slice));
    // A small change of a profile is a small change of the solid.
    const Manifold next =
        Manifold::Loft({disc, legs(degrees + 0.1)}, {Up(0), Up(2)});
    EXPECT_LT((loft - next).Volume(), 0.01 * loft.Volume());
  }

  // Many parts, in both directions
  Polygons discs;
  for (int x = -3; x <= 3; ++x)
    for (int y = -3; y <= 3; ++y)
      if (x * x + y * y <= 10)
        discs.push_back(Circle(12, 0.1, vec2(x, y) * 0.27));
  for (const Manifold& loft : {CheckStep(disc, discs, Up(0), Up(2)),
                               CheckStep(discs, disc, Up(2), Up(0))}) {
    EXPECT_EQ(loft.Genus(), 0);
    EXPECT_EQ(loft.Slice(1.99).size(), discs.size());
  }
}

TEST(Loft, PipesBranch) {
  const auto pipes = [](int num, double radius, bool isRow) {
    Polygons out;
    for (int i = 0; i < num; ++i) {
      const double degrees = 10 + 360.0 * i / num;
      const vec2 center = isRow ? vec2(1.6 * (i - (num - 1) / 2.0), 0)
                                : 1.2 * vec2(cosd(degrees), sind(degrees));
      out.push_back(Circle(32, radius, center));
      out.push_back(Reversed(Circle(32, 0.85 * radius, center)));
    }
    return out;
  };
  mat3x4 tilted = Up(2);
  tilted[0].z = 0.3;
  const auto check = [&](const Polygons& few, const Polygons& many) {
    for (const mat3x4& pose : {Up(2), tilted}) {
      for (const Manifold& loft : {CheckStep(few, many, Up(0), pose),
                                   CheckStep(many, few, pose, Up(0))}) {
        EXPECT_EQ(loft.Decompose().size(), 1);
        // No side has a gap: there are only the ways from pipe to pipe.
        EXPECT_EQ(loft.Genus(), (few.size() + many.size()) / 2 - 1);
      }
    }
  };
  for (const int num : {2, 3, 5})
    check(pipes(1, 1, true), pipes(num, 0.5, false));
  // The one in the middle connects both.
  check(pipes(2, 0.6, true), pipes(3, 0.6, true));
}

TEST(Loft, PartsThatTouch) {
  // Two parts share the corner at (1, 2), and one has an edge from there. A
  // connection between them can't go along that edge.
  const Polygons touching = {
      {{0, 2}, {1, 2}, {1, 3}, {0, 3}},
      {{1, 1}, {2, 1}, {2, 0}, {3, 0}, {3, 3}, {2, 3}, {2, 2}, {1, 2}}};
  const Polygons triangle = {{{0, 0}, {1, 0}, {2, 3}}};
  for (const Manifold& loft : {CheckStep(touching, triangle, Up(0), Up(3)),
                               CheckStep(triangle, touching, Up(0), Up(3))}) {
    EXPECT_EQ(loft.Genus(), 0);
    EXPECT_EQ(loft.Decompose().size(), 1);
  }

  // Where one part starts in the corner of another one that is divided, it's
  // not inside of that, so it stays.
  const auto check = [](const Polygons& a, const Polygons& b) {
    CheckStep(a, b, Up(0), Up(3));
    CheckStep(b, a, Up(0), Up(3));
  };
  check({{{0, 0}, {4, 0}, {2, 2}}, {{2, 3}, {2, 2}, {3, 2}}},
        {{{0, 0.5}, {1, 0.5}, {1, 1.5}},
         {{0, 2.5}, {1, 2.5}, {1, 3.5}},
         {{2, 2.5}, {3, 2.5}, {3, 3.5}},
         {{3, 0.5}, {4, 0.5}, {4, 2.5}}});
  check(
      {{{1.5, 3.5}, {2.5, 3.5}, {2.5, 4}}, {{1.5, 3.5}, {0.5, 4}, {1.5, 2.5}}},
      {{{4, 3.5}, {3.5, 0}, {4, 3}},
       {{3.5, 0}, {4, 4}, {3, 4}},
       {{1.5, 3.5}, {1.5, 1}, {2, 2}}});

  // The gap next to the shared corner stays open at the end, without a wall
  // that has no volume.
  check({{{1.5, 3.5}, {3, 2}, {2.5, 3}}, {{1.5, 3.5}, {2.5, 3.5}, {2.5, 4}}},
        {{{3.5, 0}, {2.5, 4}, {1.5, 3.5}}, {{3.5, 0}, {3, 4}, {2.5, 4}}});

  // A hole that starts in the corner where it touches the outline stays open.
  check({{{0, 0}, {4, 0}, {4, 4}, {0, 4}}, {{4, 4}, {3, 2}, {2, 3}}},
        {{{0, 0}, {1, 0}, {1, 1}}, {{3, 3}, {4, 3}, {4, 4}}});
}

TEST(Loft, NarrowConnections) {
  // The profiles overlap in several small places, with gaps between them that
  // must not become tunnels.
  const auto check = [](const Polygons& a, const Polygons& b, int genus) {
    const Manifold loft = CheckStep(a, b, Up(0), Up(2));
    EXPECT_EQ(loft.Genus(), genus);
    EXPECT_EQ(loft.Decompose().size(), 1);
    // It isn't thinner than the smaller profile.
    for (int i = 1; i < 20; ++i)
      EXPECT_GE(Area(loft.Slice(0.1 * i)), 0.99 * std::min(Area(a), Area(b)));
  };
  check({kT}, {kH}, 0);
  check({kH}, {kT}, 0);

  // The gap between two brackets has a part of the first profile inside.
  const SimplePolygon left = {{0, 0}, {3, 0}, {3, 1}, {1, 1},
                              {1, 4}, {3, 4}, {3, 5}, {0, 5}};
  SimplePolygon right;
  for (const vec2& p : left) right.push_back(vec2(5.5, 5) - p);
  check({left, Scaled(kSquare, 0.25, {2.75, 2.5})}, {right}, 0);

  // A hole with a bar over it
  const Polygons ring = {kSquare, Reversed(Scaled(kSquare, 0.5))};
  check(ring, {{{-2, -0.2}, {2, -0.2}, {2, 0.2}, {-2, 0.2}}}, 0);
}

TEST(Loft, KeepsSymmetry) {
  const auto check = [](const Polygons& a, const Polygons& b,
                        const mat3x4& image) {
    const Manifold loft = CheckStep(a, b, Up(0), Up(2));
    EXPECT_EQ(loft.Decompose().size(), 1);
    // Up to the tolerance of the mesh
    EXPECT_NEAR((loft + loft.Transform(image)).Volume(), loft.Volume(),
                5e-3 * loft.Volume());
  };
  const mat3x4 leftRight = {{-1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {5, 0, 0}};
  const mat3x4 halfTurn = {{-1, 0, 0}, {0, -1, 0}, {0, 0, 1}, {5, 5, 0}};
  check({kT}, {kH}, leftRight);
  check({kM}, {kI}, leftRight);
  check(kO, {kU}, leftRight);
  check({kS}, {kI}, halfTurn);
  check({kZ}, {kH}, halfTurn);
}

TEST(Loft, BothDirections) {
  const auto check = [](const Polygons& a, const Polygons& b) {
    const Manifold up = CheckStep(a, b, Up(0), Up(2));
    const Manifold down = CheckStep(b, a, Up(2), Up(0));
    EXPECT_EQ(up.NumTri(), down.NumTri());
    EXPECT_NEAR(up.Volume(), down.Volume(), 1e-9);
    EXPECT_NEAR((up + down).Volume(), up.Volume(), 1e-5 * up.Volume());
  };
  check({kF}, {kS});
  check({kM}, {kT});
  check(kO, {kH});
}

TEST(Loft, OppositeSides) {
  // A letter on the back that can be read from there, turned around the Y or
  // the X axis. This is the same as its mirror image, seen from the front.
  const mat3x4 back[2] = {{{-1, 0, 0}, {0, 1, 0}, {0, 0, -1}, {5, 0, 2}},
                          {{1, 0, 0}, {0, -1, 0}, {0, 0, -1}, {0, 5, 2}}};
  const auto check = [&](const Polygons& a, const Polygons& b) {
    for (const int axis : {0, 1}) {
      Polygons mirrored;
      for (SimplePolygon c : b) {
        for (vec2& p : c) p[axis] = 5 - p[axis];
        mirrored.push_back(Reversed(c));
      }
      const Manifold loft = CheckStep(a, b, Up(0), back[axis]);
      const Manifold same = CheckStep(a, mirrored, Up(0), Up(2));
      EXPECT_EQ(loft.Genus(), same.Genus());
      EXPECT_NEAR(loft.Volume(), same.Volume(), 5e-3 * same.Volume());
      EXPECT_NEAR((loft + same).Volume(), same.Volume(), 5e-3 * same.Volume());
    }
  };
  check({kF}, {kF});
  check({kH}, {kF});
  check({kF}, {kS});
  check({kT}, {kI});
  check(kO, {kU});
}

TEST(Loft, HoleOpens) {
  // The hole of the O leads to the gap of the U, and starts to open behind the
  // first profile.
  const Manifold loft = CheckStep(kO, {kU}, Up(0), Up(2));
  EXPECT_EQ(loft.Genus(), 1);
  EXPECT_EQ(loft.Decompose().size(), 1);
  EXPECT_EQ(loft.Slice(0.1).size(), 2);
  EXPECT_EQ(loft.Slice(0.3).size(), 1);
}

TEST(Loft, ManyHoles) {
  // They all end at three quarters of the height.
  const int n = 12;
  Polygons plate = {kSquare};
  for (int i = 0; i < n * n; ++i)
    plate.push_back(Reversed(
        Circle(16, 0.5 / n,
               vec2(2 * (i % n) + 1 - n, 2 * (i / n) + 1 - n) / double(n))));
  const Manifold loft = CheckStep(plate, {kSquare}, Up(0), Up(1));
  EXPECT_EQ(loft.Genus(), 0);
  EXPECT_NEAR(loft.Volume(), 4 - 0.75 * (4 - Area(plate)) / 3, 1e-5);
}

TEST(Loft, LastResort) {
  // All ways to pair up a square in a ring with 25 squares cross themselves.
  // The overlay that's left goes straight up where both profiles are.
  const int n = 5;
  Polygons squares;
  for (int i = 0; i < n * n; ++i)
    squares.push_back(
        Scaled(kSquare, 0.7 / n,
               vec2(2 * (i % n) + 1 - n, 2 * (i / n) + 1 - n) / double(n)));
  const Polygons ring = {kSquare, Reversed(Scaled(kSquare, 0.6)),
                         Scaled(kSquare, 0.3)};
  const Manifold both =
      Manifold::Extrude(ring, 1) ^ Manifold::Extrude(squares, 1);
  for (const Manifold& loft : {CheckStep(ring, squares, Up(0), Up(1)),
                               CheckStep(squares, ring, Up(0), Up(1))})
    EXPECT_NEAR((loft ^ both).Volume(), both.Volume(), 1e-5);
}

TEST(Loft, SeveralProfiles) {
  // Letters on an arc
  const std::vector<Polygons> letters = {{kF}, {kS}, kO, {kU}, {kH}, {kT}};
  std::vector<mat3x4> poses;
  for (size_t i = 0; i < letters.size(); ++i)
    poses.push_back(Around(30.0 * i, 10));
  const Manifold all = Manifold::Loft(letters, poses);
  EXPECT_EQ(all.Status(), kNoError);
  EXPECT_EQ(all.Decompose().size(), 1);
  EXPECT_NEAR((all + all).Volume(), all.Volume(), 1e-5 * all.Volume());
  double sum = 0;
  for (size_t i = 0; i + 1 < letters.size(); ++i)
    sum +=
        CheckStep(letters[i], letters[i + 1], poses[i], poses[i + 1]).Volume();
  EXPECT_NEAR(all.Volume(), sum, 1e-5 * sum);
  // The profiles between the steps leave no faces.
  for (size_t i = 1; i + 1 < letters.size(); ++i)
    EXPECT_NEAR(AreaInPlane(all, poses[i]), 0, 1e-5);
}

TEST(Loft, ManyCloseProfiles) {
  // A blade that gets thinner. The same points are close, so they are pairs.
  const int n = 30;
  std::vector<Polygons> profiles;
  std::vector<mat3x4> poses;
  double volume = 0;
  for (int i = 0; i <= n; ++i) {
    profiles.push_back({Circle(20, 1)});
    for (vec2& p : profiles[i][0]) p.y *= 1 - 0.8 * i / n;
    poses.push_back(Up(0.1 * i));
    if (i > 0) volume += 0.05 * (Area(profiles[i - 1]) + Area(profiles[i]));
  }
  const Manifold blade = Manifold::Loft(profiles, poses);
  EXPECT_EQ(blade.Status(), kNoError);
  EXPECT_EQ(blade.NumVert(), 20 * (n + 1));
  EXPECT_NEAR(blade.Volume(), volume, 1e-3 * volume);

  // Here the tip of the triangle would go through a corner of the square.
  const auto profile = [](vec2 tip) {
    return Polygons{Bar({0, 0}, {1, 1}), {{-1, -1}, {-0.9, -1}, tip}};
  };
  const Manifold loft =
      CheckStep(profile({-0.01, 0.02}), profile({0.02, -0.01}), Up(0), Up(1));
  EXPECT_EQ(loft.Decompose().size(), 2);
}

TEST(Loft, SidesThatWouldCross) {
  // Three arms to the right, and three arms up
  const SimplePolygon comb = {{0, 0}, {5, 0}, {5, 1}, {1, 1}, {1, 2}, {5, 2},
                              {5, 3}, {1, 3}, {1, 4}, {5, 4}, {5, 5}, {0, 5}};
  SimplePolygon turned;
  for (const vec2& p : comb) turned.push_back({5 - p.y, p.x});
  const Manifold loft = CheckStep({comb}, {turned}, Up(0), Up(2));
  EXPECT_EQ(loft.Decompose().size(), 1);
}

TEST(Loft, SidesAreNotFolded) {
  // Many edges have the same direction here, and the area where one side lay
  // flat on the next one was once 0.8.
  const Manifold loft = CheckStep({Bar({0, 0}, {2, 3}), Bar({3, 3}, {6, 5})},
                                  {Bar({2, 0}, {4, 3})}, Up(0), Up(0.7));
  const MeshGL64 mesh = loft.GetMeshGL64();
  std::map<std::pair<int, int>, vec3> normals;
  for (size_t tri = 0; tri < mesh.NumTri(); ++tri) {
    const ivec3 verts(mesh.GetTriVerts(tri));
    const vec3 start = mesh.GetVertPos(verts[0]);
    const vec3 normal =
        la::normalize(la::cross(vec3(mesh.GetVertPos(verts[1])) - start,
                                vec3(mesh.GetVertPos(verts[2])) - start));
    for (const int i : {0, 1, 2})
      normals[{verts[i], verts[(i + 1) % 3]}] = normal;
  }
  for (const auto& [edge, normal] : normals)
    EXPECT_GT(la::dot(normal, normals.at({edge.second, edge.first})),
              -0.999999);
}

TEST(Loft, RandomPolygons) {
  std::mt19937 rng(1);
  const auto uniform = [&]() { return rng() / 4294967296.0; };
  const auto star = [&]() {
    SimplePolygon out;
    const int n = 3 + rng() % 20;
    for (int i = 0; i < n; ++i) {
      const double degrees = 360.0 * i / n;
      out.push_back((0.2 + uniform()) * vec2(cosd(degrees), sind(degrees)));
    }
    return out;
  };
  for (int i = 0; i < 50; ++i) {
    SCOPED_TRACE(i);
    Polygons a = {star()};
    Polygons b = {star()};
    if (i % 3 == 0) b.push_back(Scaled(star(), 0.5, {3, 0}));
    if (i % 4 == 0) a.push_back(Reversed(Circle(5, 0.1)));
    CheckStep(a, b, Up(0), Up(0.1 + uniform()));
  }
}

TEST(Loft, ClosedLoop) {
  const int n = 24;
  std::vector<mat3x4> poses;
  for (int i = 0; i <= n; ++i) poses.push_back(Around(360.0 * i / n, 4));
  const std::vector<Polygons> profiles(n + 1, {kSquare});
  const Manifold ring = Manifold::Loft(profiles, poses);
  EXPECT_EQ(ring.Genus(), 1);
  EXPECT_NEAR(ring.Volume(), 4 * 4 * n * sind(360.0 / n), 1e-9);
  // The other way around
  std::reverse(poses.begin(), poses.end());
  EXPECT_NEAR(Manifold::Loft(profiles, poses).Volume(), ring.Volume(), 1e-9);
  // The last pose fits to the first one after a quarter turn.
  std::reverse(poses.begin(), poses.end());
  for (int i = 0; i <= n; ++i)
    poses[i] =
        mat3x4(mat3(poses[i]) * mat3(Twisted(0, 90.0 * i / n)), poses[i][3]);
  EXPECT_EQ(Manifold::Loft(profiles, poses).Genus(), 1);
}

TEST(Loft, CrossesItself) {
  const Polygons square = {kSquare};
  // Up, and halfway down again
  EXPECT_NEAR(
      Manifold::Loft({square, square, square}, {Up(0), Up(2), Up(1)}).Volume(),
      8, 1e-9);
  // Two turns with a different profile in the same place
  std::vector<mat3x4> poses;
  std::vector<Polygons> profiles;
  for (int i = 0; i <= 48; ++i) {
    poses.push_back(Around(15.0 * i, 4));
    profiles.push_back({Scaled(kSquare, i <= 24 ? 1 : 0.5)});
  }
  const Manifold ring = Manifold::Loft(profiles, poses);
  EXPECT_EQ(ring.Genus(), 1);
  EXPECT_NEAR(ring.Volume(), 4 * 4 * 24 * sind(15), 1e-5);
}

TEST(Loft, StepInPlane) {
  const Polygons square = {kSquare};
  const Polygons ring = {kSquare, Reversed(Scaled(kSquare, 0.5))};
  const Manifold ledge = Manifold::Loft({square, square, ring, ring},
                                        {Up(0), Up(1), Up(1), Up(2)});
  EXPECT_EQ(ledge.Decompose().size(), 1);
  EXPECT_NEAR(ledge.Volume(), 4 + 3, 1e-9);
}

TEST(Loft, OutlineDirection) {
  const Polygons square = {kSquare};
  const Polygons clockwise = {Reversed(kSquare)};
  EXPECT_NEAR(Manifold::Loft({clockwise, square}, {Up(0), Up(3)}).Volume(), 12,
              1e-9);
  // Poses that mirror
  mat3x4 mirror0 = Up(0);
  mat3x4 mirror1 = Up(3);
  mirror0[0].x = mirror1[0].x = -1;
  EXPECT_NEAR(Manifold::Loft({square, square}, {mirror0, mirror1}).Volume(), 12,
              1e-9);
  EXPECT_NEAR(Manifold::Loft({square, square}, {Up(0), mirror1}).Volume(), 12,
              1e-9);
}

TEST(Loft, Invalid) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const Polygons square = {kSquare};
  EXPECT_EQ(Manifold::Loft({}, {}).Status(), kInvalid);
  EXPECT_EQ(Manifold::Loft({square}, {Up(0)}).Status(), kInvalid);
  EXPECT_EQ(Manifold::Loft({square, square}, {Up(0)}).Status(), kInvalid);
  EXPECT_EQ(Manifold::Loft({square, square}, {Up(0), Up(nan)}).Status(),
            kInvalid);
  EXPECT_EQ(
      Manifold::Loft({square, {{{0, 0}, {nan, 0}, {0, 1}}}}, {Up(0), Up(1)})
          .Status(),
      kInvalid);
  // The planes meet inside of the profiles.
  EXPECT_EQ(
      Manifold::Loft({square, square}, {Around(0, 0), Around(40, 0)}).Status(),
      kInvalid);
}

TEST(Loft, Degenerate) {
  const Polygons square = {kSquare};
  const Polygons point = {{{0, 0}}};
  for (const Manifold& empty :
       {Manifold::Loft({{}, {}}, {Up(0), Up(1)}),
        Manifold::Loft({point, point}, {Up(0), Up(1)}),
        Manifold::Loft({square, square}, {Up(1), Up(1)}),
        Manifold::Loft({square, square}, {Up(0, 0), Up(1, 0)})}) {
    EXPECT_EQ(empty.Status(), kNoError);
    EXPECT_TRUE(empty.IsEmpty());
  }
  // Contours without points, and points that repeat or are in a line
  const Polygons repeated = {
      {}, {{-1, -1}, {-1, -1}, {0, -1}, {1, -1}, {1, 1}, {-1, 1}, {-1, -1}}};
  EXPECT_NEAR(Manifold::Loft({repeated, square}, {Up(0), Up(3)}).Volume(), 12,
              1e-9);
  // Contours that are only a point
  EXPECT_NEAR(
      Manifold::Loft({{kSquare, {{5, 5}}}, {kSquare, {{6, 5}}}}, {Up(0), Up(3)})
          .Volume(),
      12, 1e-9);
  // A part that has only points to go to
  const Polygons points = {{{-0.5, 0}}, {{0.5, 0}}};
  for (const Manifold& tips : {CheckStep(square, points, Up(0), Up(3)),
                               CheckStep(points, square, Up(0), Up(3))})
    EXPECT_GT(tips.Volume(), 0);
  // Two squares that overlap are taken as their union.
  const Polygons overlap = {kSquare, Scaled(kSquare, 1, {1, 1})};
  EXPECT_NEAR(Manifold::Loft({overlap, overlap}, {Up(0), Up(1)}).Volume(), 7,
              1e-5);
}

TEST(Loft, LargeContours) {
  SimplePolygon wave;
  const int n = 5000;
  for (int i = 0; i < n; ++i) {
    const double degrees = 360.0 * i / n;
    wave.push_back((1 + 0.2 * sind(5 * degrees)) *
                   vec2(cosd(degrees), sind(degrees)));
  }
  const Manifold loft = CheckStep({wave}, {Circle(3000, 1)}, Up(0), Up(1));
  EXPECT_LT(loft.NumTri(), 5 * (5000 + 3000));
}
