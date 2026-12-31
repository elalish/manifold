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

// The examples in the C++ docs, see docs/doxygen/examples.dox. The docs show
// what is between the two marks of each one, and the rest makes it run as a
// test. So no example gets outdated.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <numeric>

#include "manifold/cross_section.h"
#include "manifold/manifold.h"
#include "manifold/polygon.h"
#include "samples.h"
#include "test.h"

using namespace manifold;

namespace {

// Always the same numbers from 0 to 1
double Random(int i, int k) {
  const double x = 1e4 * std::sin(127.1 * i + 311.7 * k + 1);
  return x - std::floor(x);
}

double Volume(const std::vector<Manifold>& parts) {
  return std::accumulate(
      parts.begin(), parts.end(), 0.0,
      [](double sum, const Manifold& part) { return sum + part.Volume(); });
}

void ExpectSolid(const Manifold& solid, int genus = 0) {
  EXPECT_EQ(solid.Status(), Manifold::Error::NoError);
  EXPECT_FALSE(solid.IsEmpty());
  EXPECT_EQ(solid.Genus(), genus);
}

SimplePolygon Star(int tips, double outer, double inner) {
  SimplePolygon star;
  for (int i = 0; i < 2 * tips; ++i) {
    const double r = i % 2 == 0 ? outer : inner;
    star.push_back({r * cosd(180.0 * i / tips), r * sind(180.0 * i / tips)});
  }
  return star;
}

Manifold Duck() {
  return Manifold::Sphere(10, {32}).Scale({1.3, 1, 0.8}) +
         Manifold::Sphere(6, {32}).Translate({8, 0, 10}) +
         Manifold::Cylinder(5, 2, 0.5, {16})
             .Rotate(0, 90)
             .Translate({13, 0, 9});
}
}  // namespace

// ------------------------------------------------------------- Constructors

TEST(Docs, Train) {
  //! [Train]
  Manifold cab = Manifold::Cube({15, 17, 19}, true).Translate({-14, 0, 19});
  Manifold boiler = Manifold::Cylinder(30, 7.6, 7.6, {24}, true)
                        .Rotate(0, 90)
                        .Translate({8, 0, 18});
  // The two ends of a cylinder can be different.
  Manifold chimney =
      Manifold::Cylinder(10, 2.4, 4.4, {24}).Translate({17, 0, 24});
  Manifold nose = Manifold::Sphere(7.6, {24}).Translate({23, 0, 18});
  Manifold load =
      Manifold::Tetrahedron().Scale(vec3(6)).Rotate(0, 0, 45).Translate(
          {-40, 0, 16});
  //! [Train]
  ExpectSolid(cab + boiler + chimney + nose);
  ExpectSolid(load);
}

TEST(Docs, Football) {
  const double open = 0.3;
  Manifold ball = Manifold::Sphere(20, {64}) - Manifold::Sphere(16, {64});
  for (vec3 turn : {vec3(0.0), vec3(90, 0, 0), vec3(0, 90, 0)})
    ball -= Manifold::Cube({50, 50, 1}, true).Rotate(turn.x, turn.y, turn.z);
  const double volume = ball.Volume();
  //! [Football]
  // ball is hollow, and has thin cuts along its seams. So far, this is one
  // solid. Now each part is one for itself.
  std::vector<Manifold> parts = ball.Decompose();

  for (Manifold& part : parts) part = part.Translate(open * part.Centroid());
  //! [Football]
  EXPECT_EQ(parts.size(), 8);
  EXPECT_NEAR(Volume(parts), volume, 1e-3);
}

// ---------------------------------------------------------- Input and output

TEST(Docs, Mountain) {
  const int n = 20;
  const double step = 5;
  std::vector<double> heights;
  for (int i = 0; i < n * n; ++i)
    heights.push_back(5 + 40 * std::exp(-0.02 * (std::pow(i % n - 9, 2) +
                                                 std::pow(i / n - 9, 2))));
  //! [Mountain]
  // heights has n x n numbers, row by row. Each one becomes a vert at its
  // height, and one below it on the ground.
  MeshGL64 mesh;
  mesh.numProp = 3;
  for (bool isGround : {false, true}) {
    for (int i = 0; i < n * n; ++i) {
      for (double x :
           {step * (i % n), step * (i / n), isGround ? 0 : heights[i]})
        mesh.vertProperties.push_back(x);
    }
  }
  // Two triangles for each square, with corners counter-clockwise from outside
  const auto square = [&mesh](int a, int b, int c, int d) {
    for (int vert : {a, b, c, a, c, d}) mesh.triVerts.push_back(vert);
  };
  const auto top = [=](int column, int row) { return row * n + column; };
  const auto bottom = [=](int column, int row) {
    return n * n + top(column, row);
  };
  const int last = n - 1;
  for (int i = 0; i < last; ++i) {
    for (int k = 0; k < last; ++k) {
      square(top(i, k), top(i + 1, k), top(i + 1, k + 1), top(i, k + 1));
      square(bottom(i, k), bottom(i, k + 1), bottom(i + 1, k + 1),
             bottom(i + 1, k));
    }
    // The four walls
    square(bottom(i, 0), bottom(i + 1, 0), top(i + 1, 0), top(i, 0));
    square(bottom(last, i), bottom(last, i + 1), top(last, i + 1),
           top(last, i));
    square(bottom(i + 1, last), bottom(i, last), top(i, last),
           top(i + 1, last));
    square(bottom(0, i + 1), bottom(0, i), top(0, i), top(0, i + 1));
  }

  Manifold mountain(mesh);
  if (mountain.Status() != Manifold::Error::NoError) {
    // The mesh isn't closed, or something else is wrong with it.
  }
  //! [Mountain]
  ExpectSolid(mountain);
  EXPECT_GT(mountain.Volume(), 0);
}

TEST(Docs, Lantern) {
  const double thickness = 0.5;
  const Manifold solid = Manifold::Sphere(10, {8});
  //! [Lantern]
  // Each edge of a solid becomes a bar with round ends.
  MeshGL mesh = solid.GetMeshGL();
  std::vector<Manifold> bars;
  for (size_t tri = 0; tri < mesh.NumTri(); ++tri) {
    const auto verts = mesh.GetTriVerts(tri);
    for (int i : {0, 1, 2}) {
      const vec3 a(mesh.GetVertPos(verts[i]));
      const vec3 b(mesh.GetVertPos(verts[(i + 1) % 3]));
      // Two triangles share each edge, but one bar is enough.
      if (b < a) continue;
      const Manifold ball = Manifold::Sphere(thickness, {10});
      bars.push_back(Manifold::Hull({ball.Translate(a), ball.Translate(b)}));
    }
  }
  Manifold lantern = Manifold::BatchBoolean(bars, OpType::Add);
  //! [Lantern]
  EXPECT_EQ(bars.size(), solid.NumEdge());
  EXPECT_EQ(lantern.Genus(), solid.NumTri() - 1);
}

TEST(Docs, Bird) {
  std::vector<float> corners;
  const MeshGL solid = Duck().GetMeshGL();
  for (const uint32_t vert : solid.triVerts)
    for (const int i : {0, 1, 2})
      corners.push_back(solid.vertProperties[solid.numProp * vert + i]);
  //! [Bird]
  // Each triangle has three verts of its own, so nothing is connected.
  MeshGL loose;
  loose.numProp = 3;
  loose.vertProperties = corners;
  for (uint32_t i = 0; i < corners.size() / 3; ++i) loose.triVerts.push_back(i);
  // Manifold(loose) would have an error now: it isn't closed.

  Manifold bird(loose.Merge());  // connects verts at the same place
  //! [Bird]
  ExpectSolid(bird);
  EXPECT_LT(bird.NumVert(), loose.NumVert());
}

// ---------------------------------------------------------------- Polygons

TEST(Docs, Vases) {
  const CrossSection flower({Star(8, 12, 9)});
  const double height = 40, twist = 90;
  //! [Vases]
  // A flower with a hole of the same shape
  Polygons ring = (flower - flower.Offset(-1.6)).ToPolygons();

  Manifold straight = Manifold::Extrude(ring, height);
  // The top is smaller than the bottom.
  Manifold tapered = Manifold::Extrude(ring, height, 0, 0, vec2(0.45));
  // More steps make the twist smoother.
  Manifold twisted = Manifold::Extrude(ring, height, 60, twist, vec2(1.25));
  //! [Vases]
  EXPECT_NEAR(straight.Volume(), height * CrossSection(ring).Area(), 1e-6);
  EXPECT_LT(tapered.Volume(), straight.Volume());
  EXPECT_GT(twisted.Volume(), straight.Volume());
  for (const Manifold& vase : {straight, tapered, twisted})
    ExpectSolid(vase, 1);
}

TEST(Docs, Gears) {
  const double thickness = 10;
  //! [Gears]
  // The teeth lean one way below and the other way above, like an arrow. So the
  // gears can't slide out of each other. outline is the gear as a flat shape.
  const auto gear = [=](const Polygons& outline, int numTeeth) {
    const double lean = 360.0 / numTeeth;  // by one tooth
    Manifold half = Manifold::Extrude(outline, thickness / 2, 12, lean);
    return half + half.Mirror({0, 0, 1});
  };
  //! [Gears]
  const Manifold solid = gear({Star(12, 12, 9)}, 12);
  ExpectSolid(solid);
  EXPECT_NEAR(solid.BoundingBox().Size().z, thickness, 1e-9);
}

TEST(Docs, Chess) {
  const double degrees = 270;
  const SimplePolygon profile = {{0, 0},  {9, 0},    {9, 3},
                                 {4, 10}, {3.5, 24}, {0, 24}};
  //! [Chess]
  // Rounds the corners of a profile, and turns it around the y-axis, which
  // becomes the z-axis. Only the part with x > 0 counts.
  CrossSection rounded = CrossSection(profile).Offset(0.5).Offset(-0.5);
  Manifold body = Manifold::Revolve(rounded.ToPolygons(), {96});
  Manifold pawn = body + Manifold::Sphere(5.6, {64}).Translate({0, 0, 27.5});

  // Less than a full turn makes a slice.
  Manifold part =
      Manifold::Revolve({{{0, 0}, {20, 0}, {20, 99}, {0, 99}}}, {96}, degrees);
  //! [Chess]
  ExpectSolid(pawn);
  EXPECT_NEAR((pawn ^ part).Volume(), 0.75 * pawn.Volume(), 1);
}

TEST(Docs, Coaster) {
  const int steps = 200;
  const Polygons profile = {{{-3, -1}, {3, -1}, {3, 1}, {-3, 1}}};
  const auto place = [](double t) {
    return vec3(60 * std::cos(kTwoPi * t), 40 * std::sin(kTwoPi * t),
                10 * std::sin(2 * kTwoPi * t));
  };
  //! [Coaster]
  // The pose of the cross-section: its x-axis goes across the track, its y-axis
  // up, and it moves along its z-axis.
  const auto pose = [&](double t) {
    const vec3 ahead = la::normalize(place(t + 0.001) - place(t - 0.001));
    const vec3 right = la::normalize(la::cross(ahead, vec3(0, 0, 1)));
    return mat3x4(right, la::cross(right, ahead), ahead, place(t));
  };

  std::vector<mat3x4> poses;
  for (int i = 0; i <= steps; ++i)
    poses.push_back(pose(static_cast<double>(i) / steps));
  Manifold track = Manifold::Sweep(profile, poses);
  //! [Coaster]
  EXPECT_EQ(track.Status(), Manifold::Error::NoError);
  EXPECT_GT(track.Volume(), 12 * 300);
}

TEST(Docs, Loops) {
  const Polygons molding = {{{-2, -2}, {2, -2}, {2, 0}, {-2, 2}}};
  //! [Loops]
  // A picture frame: one pose at each corner, and the first one again
  std::vector<mat3x4> corners;
  for (vec2 c :
       {vec2(1, -1), vec2(1, 1), vec2(-1, 1), vec2(-1, -1), vec2(1, -1)})
    corners.push_back({{c.x, c.y, 0}, {0, 0, 1}, {}, {21 * c.x, 15 * c.y, 0}});
  Manifold frame = Manifold::Sweep(molding, corners);

  // A band that turns by 180 degrees on its way
  std::vector<mat3x4> turns;
  for (int i = 0; i <= 192; ++i) {
    const double a = 360.0 * i / 192, b = a / 2;
    const vec3 out(cosd(a), sind(a), 0), up(0, 0, 1);
    turns.push_back({out * cosd(b) + up * sind(b),
                     up * cosd(b) - out * sind(b),
                     {},
                     21.0 * out});
  }
  Manifold band = Manifold::Sweep(
      CrossSection::Square({14.4, 2.8}, true).ToPolygons(), turns);
  //! [Loops]
  ExpectSolid(frame, 1);
  ExpectSolid(band, 1);
}

TEST(Docs, Duct) {
  //! [Duct]
  // A bend that is square at one end and round at the other one
  const int sides = 64, steps = 32;
  std::vector<Polygons> sections;
  std::vector<mat3x4> path;
  for (int i = 0; i <= steps; ++i) {
    const double t = static_cast<double>(i) / steps;
    SimplePolygon outside, inside;
    for (int j = 0; j < sides; ++j) {
      const vec2 round(cosd(360.0 * j / sides), sind(360.0 * j / sides));
      const vec2 square = round / la::maxelem(la::abs(round));
      outside.push_back(10.0 * la::lerp(square, round, t));
      inside.push_back(0.9 * outside.back());
    }
    std::reverse(inside.begin(), inside.end());  // it's a hole
    sections.push_back({outside, inside});
    const vec3 out(cosd(90 * t), 0, sind(90 * t));
    path.push_back({out, {0, 1, 0}, {}, 25.0 * out});
  }
  Manifold duct = Manifold::Sweep(sections, path);
  //! [Duct]
  ExpectSolid(duct, 1);
}

TEST(Docs, Fork) {
  //! [Fork]
  // Two halves of a square move apart. The first two poses have the same
  // cross-section, so the halves are connected there.
  const auto halves = [](double gap) {
    return Polygons{{{-gap - 5, -5}, {-gap, -5}, {-gap, 5}, {-gap - 5, 5}},
                    {{gap, -5}, {gap + 5, -5}, {gap + 5, 5}, {gap, 5}}};
  };
  const auto at = [](double height) {
    return mat3x4({1, 0, 0}, {0, 1, 0}, {}, {0, 0, height});
  };
  Manifold fork = Manifold::Sweep({halves(0), halves(0), halves(8)},
                                  {at(0), at(10), at(30)});
  //! [Fork]
  ExpectSolid(fork);
  EXPECT_NEAR(fork.Volume(), 100 * 30, 1e-9);
}

TEST(Docs, Printer) {
  const double layer = 2, width = 0.8;
  const Manifold solid = Manifold::Sphere(15, {48}).Translate({0, 0, 15});
  //! [Printer]
  std::vector<Manifold> layers;
  for (int i = 0; (i + 1) * layer <= solid.BoundingBox().max.z; ++i) {
    CrossSection shape = solid.Slice((i + 0.5) * layer);
    CrossSection walls = shape - shape.Offset(-2 * width);
    layers.push_back(Manifold::Extrude(walls.ToPolygons(), layer)
                         .Translate({0, 0, i * layer}));
  }
  Manifold print = Manifold::BatchBoolean(layers, OpType::Add);
  //! [Printer]
  EXPECT_EQ(layers.size(), 15);
  EXPECT_LT(print.Volume(), 0.5 * solid.Volume());
}

TEST(Docs, Peg) {
  const double gap = 0.2;
  //! [Peg]
  // Round from above, a square from the front, a triangle from the side
  Manifold round = Manifold::Cylinder(20, 10, 10, {128}, true);
  Manifold wedge = Manifold::Extrude({{{-10, -10}, {10, -10}, {0, 10}}}, 40)
                       .Translate({0, 0, -20})
                       .Rotate(90);
  Manifold peg = round ^ wedge;

  // The shadow of the peg on the floor makes a hole that it fits through.
  CrossSection shadow = CrossSection(peg.Project()).Offset(gap);
  Manifold hole =
      Manifold::Extrude(shadow.ToPolygons(), 20).Translate({0, 0, -10});
  Manifold plate = Manifold::Cube({30, 30, 5}, true) - hole;
  //! [Peg]
  ExpectSolid(peg);
  ExpectSolid(plate, 1);
  EXPECT_TRUE((plate ^ peg).IsEmpty());
}

// --------------------------------------------------------------- Functions

TEST(Docs, Lamp) {
  const double width = 60, height = 40, thickness = 1.5, bend = 0.95;
  CrossSection pattern = CrossSection::Square({width, height});
  for (int i = 0; i < 5; ++i)
    pattern -= CrossSection::Circle(4, {6}).Translate({12.0 * i + 6, 20});
  //! [Lamp]
  // pattern is a flat strip with holes. A warp only moves verts, so the surface
  // can only bend where there are some. Cut the strip into narrow ones first.
  std::vector<Manifold> cuts;
  for (double x = 0; x < width; ++x) {
    CrossSection narrow = CrossSection::Square({1, height}).Translate({x, 0});
    cuts.push_back(
        Manifold::Extrude((pattern ^ narrow).ToPolygons(), thickness));
  }
  Manifold flat = Manifold::BatchBoolean(cuts, OpType::Add);

  // bend goes from 0 for flat to 1 for a full circle.
  Manifold shade = flat.Warp([=](vec3& v) {
    const double angle = kTwoPi * bend * (v.x / width - 0.5);
    const double radius = width / (kTwoPi * bend) + v.z;
    v.x = radius * std::sin(angle);
    v.z = radius * std::cos(angle);
  });
  //! [Lamp]
  ExpectSolid(flat, 5);
  ExpectSolid(shade, 5);
  EXPECT_LT(shade.BoundingBox().Size().x, 0.5 * width);
}

TEST(Docs, Rope) {
  const double twists = 12;
  const auto way = [](double t) {
    const double a = kTwoPi * t;
    return vec3(20 * (std::sin(a) + 2 * std::sin(2 * a)),
                20 * (std::cos(a) - 2 * std::cos(2 * a)),
                -20 * std::sin(3 * a));
  };
  //! [Rope]
  // Start with a straight closed ring, and move each vert to its place. way(t)
  // is a place on the knot, for t from 0 to 1.
  const auto strand = [&](double turn) {
    CrossSection section = CrossSection::Circle(2.6, {24}).Translate({100, 0});
    return Manifold::Revolve(section.ToPolygons(), {720}).Warp([&](vec3& v) {
      const double t = std::atan2(v.y, v.x) / kTwoPi;
      // Three strands turn around the middle of the rope.
      const double x = la::length(v.xy()) - 100 + 3, y = v.z;
      const double a = 360 * twists * t + turn;
      const vec3 ahead = la::normalize(way(t + 1e-4) - way(t - 1e-4));
      const vec3 side = la::normalize(la::cross(ahead, vec3(0, 0, 1)));
      v = way(t) + (x * cosd(a) - y * sind(a)) * side +
          (x * sind(a) + y * cosd(a)) * la::cross(side, ahead);
    });
  };
  std::vector<Manifold> strands = {strand(0), strand(120), strand(240)};
  //! [Rope]
  for (const Manifold& s : strands) {
    ExpectSolid(s, 1);
    EXPECT_GT(s.Volume(), 0);
  }
}

TEST(Docs, Rosette) {
  const Manifold plate =
      Manifold::Cylinder(8, 50, 50, {128}).Translate({0, 0, -8});
  //! [Rosette]
  Manifold bit = Manifold::Cylinder(12, 0, 7, {24});  // stands on its tip

  // Where the tip is for t from 0 to 1. The curve is closed after five turns.
  const auto tip = [](double t) {
    const double a = kTwoPi * t;
    const double r = 27 + 14 * std::cos(12 * a);
    const double depth = 1.5 + 0.9 * std::cos(24 * a);
    return vec3(r * std::cos(5 * a), r * std::sin(5 * a), -depth);
  };

  std::vector<mat3x4> path;
  for (int i = 0; i <= 600; ++i)
    path.push_back({{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, tip(i / 600.0)});
  Manifold engraved = plate - bit.Sweep(path);
  //! [Rosette]
  ExpectSolid(engraved);
  EXPECT_LT(engraved.Volume(), plate.Volume());
}

TEST(Docs, RingCube) {
  const double clearance = 0.2;
  const auto pose = [](double degrees) {
    return mat3x4({cosd(degrees), 0, -sind(degrees)}, {0, 1, 0},
                  {sind(degrees), 0, cosd(degrees)},
                  {0, 0, 0.3 * std::abs(degrees)});
  };
  const Manifold body = Manifold::Cube({30, 20, 20}, true);
  const Manifold finger = Manifold::Cube({4, 4, 20}, true);
  //! [RingCube]
  // The hole for a finger that moves and turns on its way out: all the space
  // that a slightly larger finger needs. pose(degrees) is where it is.
  Manifold larger =
      finger.MinkowskiSum(Manifold::Cube(vec3(2 * clearance), true));
  std::vector<mat3x4> path;
  for (int degrees = 0; degrees <= 90; degrees += 3)
    path.push_back(pose(degrees));
  Manifold room = larger.Sweep(path).Simplify(0.02);
  Manifold piece = body - room;
  //! [RingCube]
  EXPECT_LT(piece.Volume(), body.Volume());
  for (const int degrees : {0, 10, 45, 90})
    EXPECT_TRUE((piece ^ finger.Transform(pose(degrees))).IsEmpty());
}

TEST(Docs, Fish) {
  const Manifold fish = Manifold::Sphere(10, {32}).Scale({2.7, 0.4, 0.8});
  //! [Fish]
  // Moves a vert of the fish to its place, for a time from 0 to 1.
  const auto swim = [](vec3& v, double time) {
    const double s = (27 - v.x) / 54;      // 0 at the head, 1 at the tail
    const double swing = 0.8 + 6 * s * s;  // the tail swings most
    v.x += 104 * (time - 0.5);
    v.y += swing * std::sin(kTwoPi * (s - 2.5 * time));
  };

  Manifold tunnel = fish.Sweep(120, swim);
  Manifold jelly = Manifold::Cube({88, 34, 32}, true) - tunnel;
  //! [Fish]
  ExpectSolid(jelly, 1);
}

TEST(Docs, Clip) {
  const double length = 40, degrees = 15;
  const Manifold arm = Manifold::Cube({44, 10, 3}, false)
                           .Translate({-4, -5, -1.5})
                           .RefineToLength(2);
  //! [Clip]
  // Bends the arm of a clip. amount goes from 0 to 1.
  const auto bend = [=](vec3& v, double amount) {
    if (v.x <= 0) return;  // the arm is fixed there
    const double t = v.x / length;
    const double angle = -degrees * amount * t * (2 - t);
    v.x -= v.z * sind(angle);
    v.z = v.z * cosd(angle) -
          length * amount * sind(degrees) * t * t * (3 - t) / 3;
  };

  // The housing leaves just enough room for the arm on its whole way.
  Manifold space = arm.Sweep(24, bend);
  Manifold housing =
      Manifold::Cube({67, 18, 40}).Translate({-15, -9, -28}) - space;
  //! [Clip]
  EXPECT_EQ(housing.Status(), Manifold::Error::NoError);
  for (const double amount : {0.0, 0.5, 1.0}) {
    const Manifold bent = arm.Warp([&](vec3& v) { bend(v, amount); });
    EXPECT_LT((housing ^ bent).Volume(), 0.01 * bent.Volume());
  }
}

TEST(Docs, Lava) {
  //! [Lava]
  // The center and the radius of each blob
  const std::vector<vec4> blobs = {
      {-6, 0, 20, 8}, {5, 3, 32, 7}, {0, -4, 48, 9}, {2, 2, 70, 6}};

  // Positive inside of the lava. A blob is felt less further away from it, and
  // where all blobs together are felt enough, there is lava.
  const auto lava = [&blobs](vec3 p) {
    double sum = std::exp((3 - p.z) / 3);  // the pool at the bottom
    for (const vec4& blob : blobs) {
      const vec3 d = p - blob.xyz();
      sum += std::exp(1.6 - 1.6 * la::dot(d, d) / (blob.w * blob.w));
    }
    return sum - 1;
  };
  Manifold liquid =
      Manifold::LevelSet(lava, {{-24, -24, -1}, {24, 24, 96}}, 1.4);
  //! [Lava]
  EXPECT_EQ(liquid.Status(), Manifold::Error::NoError);
  EXPECT_GT(liquid.Volume(), 4 / 3.0 * kPi * std::pow(9, 3));
}

TEST(Docs, Gyroid) {
  //! [Gyroid]
  // A wall along a surface that repeats every 13 units, thicker at the top
  const auto gyroid = [](vec3 p) {
    const vec3 s = la::sin(p * (kTwoPi / 13)), c = la::cos(p * (kTwoPi / 13));
    const double thickness = 0.6 + 0.01 * p.z;
    return thickness - std::abs(s.x * c.y + s.y * c.z + s.z * c.x);
  };
  Manifold walls = Manifold::LevelSet(gyroid, {vec3(-24), vec3(24)}, 0.9);
  Manifold ball = walls ^ Manifold::Sphere(23, {96});
  //! [Gyroid]
  EXPECT_EQ(ball.Status(), Manifold::Error::NoError);
  EXPECT_GT(ball.Genus(), 20);
}

TEST(Docs, Julia) {
  const vec4 c(-0.2, 0.6, 0.2, 0.2);
  //! [Julia]
  // Squares a quaternion again and again and adds c. The points that never get
  // far away are in the set. The result is about how far a point is from it.
  const auto julia = [c](vec3 p) {
    vec4 q(p, 0);
    double slope = 1;
    for (int i = 0; i < 9 && la::dot(q, q) < 16; ++i) {
      slope *= 2 * la::length(q);
      q = vec4(2 * q.x * q.x - la::dot(q, q), 2 * q.x * q.y, 2 * q.x * q.z,
               2 * q.x * q.w) +
          c;
    }
    const double r = la::length(q);
    return 0.012 - 0.5 * r * std::log(r) / slope;
  };
  Manifold set = Manifold::LevelSet(julia, {vec3(-1.6), vec3(1.6)}, 0.05);
  //! [Julia]
  EXPECT_EQ(set.Status(), Manifold::Error::NoError);
  EXPECT_GT(set.Volume(), 0.1);
}

TEST(Docs, Morph) {
  const double t = 0.5;
  //! [Morph]
  // How deep a point is inside of each shape. Outside, it's negative.
  const auto cube = [](vec3 p) { return 13 - la::maxelem(la::abs(p)); };
  const auto ring = [](vec3 p) {
    return 6 - la::length(vec2(la::length(p.xy()) - 15, p.z));
  };

  // t goes from 0 for the cube to 1 for the ring.
  Manifold blend = Manifold::LevelSet(
      [&](vec3 p) { return (1 - t) * cube(p) + t * ring(p); },
      {vec3(-24), vec3(24)}, 1);
  //! [Morph]
  EXPECT_EQ(blend.Status(), Manifold::Error::NoError);
  EXPECT_FALSE(blend.IsEmpty());
}

// --------------------------------------------------------- Transformations

TEST(Docs, Duck) {
  const Manifold duck = Duck();
  //! [Duck]
  Manifold moved = duck.Translate({10, 0, 12});
  Manifold turned = duck.Rotate(0, 0, 45);  // in degrees
  Manifold larger = duck.Scale({1, 1, 1.6});
  Manifold mirrored = duck.Mirror({1, 0, 0});
  // Any matrix, column by column. This one makes the duck lean over.
  Manifold leaning =
      duck.Transform({{1, 0, 0}, {0, 1, 0}, {0.55, 0, 1}, {0, 0, 0}});
  //! [Duck]
  for (const Manifold& other : {moved, turned, mirrored, leaning})
    EXPECT_NEAR(other.Volume(), duck.Volume(), 1e-6 * duck.Volume());
  EXPECT_NEAR(larger.Volume(), 1.6 * duck.Volume(), 1e-6 * duck.Volume());
}

TEST(Docs, Rabbit) {
  const Manifold rabbit = Manifold::LevelSet(
      [](vec3 p) { return 20 - la::length(p); }, {vec3(-24), vec3(24)}, 1.4);
  //! [Rabbit]
  // rabbit has many small triangles. No vert of the result is further than 0.5
  // from its surface.
  Manifold simple = rabbit.Simplify(0.5);
  //! [Rabbit]
  EXPECT_LT(simple.NumTri(), 0.3 * rabbit.NumTri());
  EXPECT_NEAR(simple.Volume(), rabbit.Volume(), 0.05 * rabbit.Volume());
}

TEST(Docs, Pyramid) {
  std::vector<Manifold> blocks;
  for (double z = 0; z < 4; ++z)
    for (double x = z; x < 8 - z; ++x)
      for (double y = z; y < 8 - z; ++y)
        blocks.push_back(Manifold::Cube(vec3(1.0)).Translate({x, y, z}));
  //! [Pyramid]
  Manifold pyramid = Manifold::BatchBoolean(blocks, OpType::Add);

  // As long as each face knows which block it is from, the edges between them
  // stay. AsOriginal() forgets that. Then the flat faces become one.
  Manifold simple = pyramid.AsOriginal().RemoveDegenerates();
  //! [Pyramid]
  EXPECT_LE(simple.NumTri(), pyramid.NumTri());
  EXPECT_NEAR(simple.Volume(), blocks.size(), 1e-9);
}

// ---------------------------------------------------------------- Booleans

TEST(Docs, Dice) {
  std::vector<Manifold> pips;
  for (const int i : {-1, 0, 1})
    pips.push_back(Manifold::Sphere(3, {48}).Translate({5.0 * i, 5.0 * i, 12}));
  //! [Dice]
  Manifold cube = Manifold::Cube({20, 20, 20}, true);
  Manifold ball = Manifold::Sphere(13.6, {160});
  // pips are small balls, one for each hollow.
  Manifold hollows = Manifold::BatchBoolean(pips, OpType::Add);
  Manifold die = (cube ^ ball) - hollows;
  //! [Dice]
  ExpectSolid(die);
  EXPECT_LT(die.Volume(), cube.Volume());
}

TEST(Docs, Bubbles) {
  const std::vector<vec3> palette = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  //! [Bubbles]
  // Each ball is an original with a number of its own, which leads to a color.
  std::map<uint32_t, vec3> colors;
  std::vector<Manifold> balls;
  for (int i = 0; i < 20; ++i) {
    const vec3 place(110 * Random(i, 1) - 55, 44 * Random(i, 2) - 22,
                     48 * Random(i, 3) - 24);
    balls.push_back(Manifold::Sphere(9, {40}).Translate(place).AsOriginal());
    colors[balls.back().OriginalID()] = palette[i % palette.size()];
  }
  Manifold block = Manifold::Cube({110, 44, 48}, true);
  Manifold cheese = block - Manifold::BatchBoolean(balls, OpType::Add);

  // The triangles of the result are sorted by the solid they come from. So the
  // surface of each hollow can have the color of its ball.
  MeshGL mesh = cheese.GetMeshGL();
  std::vector<vec3> triColor(mesh.NumTri(), vec3(1, 0.8, 0.3));
  for (size_t run = 0; run < mesh.runOriginalID.size(); ++run) {
    const auto color = colors.find(mesh.runOriginalID[run]);
    if (color == colors.end()) continue;  // from the block
    for (uint32_t i = mesh.runIndex[run]; i < mesh.runIndex[run + 1]; i += 3)
      triColor[i / 3] = color->second;
  }
  //! [Bubbles]
  for (const vec3& color : palette)
    EXPECT_GT(std::count(triColor.begin(), triColor.end(), color), 0);
}

TEST(Docs, Jigsaw) {
  const Manifold heart = Manifold::Cylinder(8, 30, 30, {64}, true);
  //! [Jigsaw]
  // The space to one side of a seam: half of the plane, with a knob
  CrossSection side =
      CrossSection::Square({200, 400}, true).Translate({-100, 0}) +
      CrossSection::Circle(5, {48}).Translate({4, 0});
  Manifold cutter =
      Manifold::Extrude(side.ToPolygons(), 200).Translate({0, 0, -100});

  // What is in the cutter, and the rest
  std::pair<Manifold, Manifold> pieces = heart.Split(cutter);
  //! [Jigsaw]
  ExpectSolid(pieces.first);
  ExpectSolid(pieces.second);
  EXPECT_NEAR(pieces.first.Volume() + pieces.second.Volume(), heart.Volume(),
              1e-6 * heart.Volume());
}

TEST(Docs, Sponge) {
  const double height = 10;
  //! [Sponge]
  Manifold sponge = Manifold::Cube(vec3(100), true);
  for (vec3 size :
       {vec3(33.3, 33.3, 101), vec3(33.3, 101, 33.3), vec3(101, 33.3, 33.3)})
    sponge -= Manifold::Cube(size, true);

  // Keeps what is on the side of the plane that its normal points to.
  Manifold cut = sponge.TrimByPlane({-1, -1, -1}, -height);
  //! [Sponge]
  ExpectSolid(sponge, 5);
  EXPECT_LT(cut.Volume(), sponge.Volume());
  EXPECT_GT(cut.Volume(), 0.5 * sponge.Volume());
}

TEST(Docs, Shatter) {
  const Manifold vase =
      Manifold::Cylinder(70, 15, 23, {48}) -
      Manifold::Cylinder(70, 12, 20, {48}).Translate({0, 0, 4});
  std::vector<vec3> points;
  for (int i = 0; i < 20; ++i)
    points.push_back(
        {46 * Random(i, 1) - 23, 46 * Random(i, 2) - 23, 70 * Random(i, 3)});
  //! [Shatter]
  // Each shard is what is closer to its own point than to all other points.
  std::vector<Manifold> shards;
  for (const vec3& p : points) {
    Manifold shard = vase;
    for (const vec3& q : points) {
      if (p == q) continue;
      // The plane in the middle between both points
      const vec3 normal = la::normalize(p - q);
      shard = shard.TrimByPlane(normal, la::dot(normal, (p + q) / 2.0));
    }
    if (!shard.IsEmpty()) shards.push_back(shard);
  }
  //! [Shatter]
  EXPECT_NEAR(Volume(shards), vase.Volume(), 1e-6 * vase.Volume());
}

TEST(Docs, Melon) {
  const Manifold melon = Manifold::Sphere(20, {64}).Scale({1.5, 1, 1});
  const double thickness = 7;
  //! [Melon]
  // Cuts from the left to the right. Each cut gives a slice, and the rest.
  std::vector<Manifold> slices;
  Manifold rest = melon;
  for (int i = -3; i <= 3; ++i) {
    auto [right, left] = rest.SplitByPlane({1, 0, 0}, i * thickness);
    slices.push_back(left);
    rest = right;
  }
  slices.push_back(rest);
  //! [Melon]
  EXPECT_EQ(slices.size(), 8);
  EXPECT_NEAR(Volume(slices), melon.Volume(), 1e-6 * melon.Volume());
}

TEST(Docs, Hedgehog) {
  std::vector<Manifold> parts = {Manifold::Sphere(10, {32})};
  for (int i = 0; i < 20; ++i)
    parts.push_back(Manifold::Cylinder(8, 1.5, 0, {8})
                        .Translate({0, 0, 8})
                        .Rotate(150 * Random(i, 1), 0, 360 * Random(i, 2)));
  const Manifold expected = Manifold::BatchBoolean(parts, OpType::Add);
  //! [Hedgehog]
  // Puts all parts into one mesh, without a Boolean.
  MeshGL64 mesh;
  mesh.numProp = 3;
  for (const Manifold& part : parts) {
    const MeshGL64 other = part.GetMeshGL64();
    const uint64_t first = mesh.NumVert();
    mesh.vertProperties.insert(mesh.vertProperties.end(),
                               other.vertProperties.begin(),
                               other.vertProperties.end());
    for (uint64_t vert : other.triVerts) mesh.triVerts.push_back(first + vert);
  }

  // The spikes have walls inside of the body until the overlaps are removed.
  Manifold hedgehog = Manifold(mesh).RemoveOverlaps();
  //! [Hedgehog]
  ExpectSolid(hedgehog, expected.Genus());
  EXPECT_NEAR(hedgehog.Volume(), expected.Volume(), 1e-6 * expected.Volume());
}

TEST(Docs, Pretzel) {
  const double thickness = 6;
  const auto way = [](double t) {
    const double a = 1.6 * kPi * (t - 0.5);
    return vec3(20 * std::sin(a) - 24 * std::sin(a / 2), 14 * std::cos(a),
                2 * std::cos(3 * a));
  };
  //! [Pretzel]
  // A roll of dough along a curve. way(t) is a place on it, for t from 0 to 1.
  // Where the curve crosses itself, the dough runs into itself.
  Manifold roll =
      Manifold::Extrude(CrossSection::Circle(1, {40}).ToPolygons(), 1, 300);
  Manifold dough = roll.Warp([&](vec3& v) {
    const double t = v.z;
    const vec3 ahead = la::normalize(way(t + 1e-4) - way(t - 1e-4));
    const vec3 side = la::normalize(la::cross(ahead, vec3(0, 0, 1)));
    v = way(t) + thickness * (v.x * side + v.y * la::cross(ahead, side));
  });
  Manifold pretzel = dough.RemoveOverlaps();
  //! [Pretzel]
  EXPECT_EQ(pretzel.Status(), Manifold::Error::NoError);
  EXPECT_GT(pretzel.Volume(), 0);
  EXPECT_LT(pretzel.Volume(), dough.Volume());
}

TEST(Docs, Waves) {
  const double height = 8;
  //! [Waves]
  Manifold block = Manifold::Cube({160, 40, 24}).RefineToLength(2);
  // Each vert moves in a circle, as water does. High waves fold over.
  Manifold waves = block.Warp([=](vec3& v) {
    const double ends = std::min({1.0, v.x / 18, (160 - v.x) / 18});
    const double size = height * ends * v.z / 24;
    const double a = kTwoPi * v.x / 40 + 0.35 * std::sin(v.y / 15);
    v.x -= size * std::sin(a);
    v.z += size * std::cos(a);
  });
  Manifold sea = waves.RemoveOverlaps();
  //! [Waves]
  EXPECT_EQ(sea.Status(), Manifold::Error::NoError);
  EXPECT_GT(sea.Volume(), waves.Volume());
}

// ---------------------------------------------------------- Minkowski sums

TEST(Docs, TurningTool) {
  //! [TurningTool]
  Manifold tool = Manifold::Extrude({Star(5, 5, 2)}, 2.6).Rotate(68, 22);
  Manifold part = Manifold::Cube({60, 40, 7}, true) +
                  Manifold::Cube({60, 7, 40}, true).Translate({0, 16.5, 16.5}) -
                  Manifold::Cylinder(20, 4, 4, {24}, true);

  // All places that the tool can reach while its origin is in the part
  Manifold sum = part.MinkowskiSum(tool);
  //! [TurningTool]
  EXPECT_EQ(sum.Status(), Manifold::Error::NoError);
  EXPECT_GT(sum.Volume(), part.Volume() + tool.Volume());
}

TEST(Docs, StarToRing) {
  const double t = 0.5;
  const Manifold star = Manifold::Extrude({Star(5, 20, 8)}, 10);
  const Manifold ring = Manifold::Revolve(
      CrossSection::Circle(6, {16}).Translate({22, 0}).ToPolygons(), {24});
  //! [StarToRing]
  // A blend of two solids: scale both down first. t goes from 0 for the star to
  // 1 for the ring.
  Manifold blend = star.Scale(vec3(1 - t)).MinkowskiSum(ring.Scale(vec3(t)));
  //! [StarToRing]
  EXPECT_EQ(blend.Status(), Manifold::Error::NoError);
  const vec3 size =
      (1 - t) * star.BoundingBox().Size() + t * ring.BoundingBox().Size();
  EXPECT_NEAR(la::distance(blend.BoundingBox().Size(), size), 0, 1e-6);
}

TEST(Docs, Bezier) {
  //! [Bezier]
  Manifold cube = Manifold::Cube(vec3(16), true).Translate({-60, 0, 0});
  Manifold ball = Manifold::Sphere(18, {32}).Translate({0, 0, 70});
  Manifold slab = Manifold::Cube({6, 40, 24}, true).Translate({60, 0, 0});

  // The curve starts at the cube and ends at the slab. In between, each solid
  // is the Minkowski sum of all three, scaled by their Bezier weights.
  const int steps = 12;
  std::vector<Manifold> blends = {cube};
  for (int i = 1; i < steps; ++i) {
    const double t = static_cast<double>(i) / steps, s = 1 - t;
    blends.push_back(cube.Scale(vec3(s * s))
                         .MinkowskiSum(ball.Scale(vec3(2 * s * t)))
                         .MinkowskiSum(slab.Scale(vec3(t * t))));
  }
  blends.push_back(slab);

  // Fill the space between neighbors
  std::vector<Manifold> hulls;
  for (int i = 0; i < steps; ++i)
    hulls.push_back(Manifold::Hull({blends[i], blends[i + 1]}));
  Manifold curve = Manifold::BatchBoolean(hulls, OpType::Add);
  //! [Bezier]
  ExpectSolid(curve);
}

TEST(Docs, Rounding) {
  const double radius = 3;
  //! [Rounding]
  Manifold bar = Manifold::Cube({60, 18, 18}, true);
  Manifold jack = bar + bar.Rotate(0, 0, 90) + bar.Rotate(0, 90);
  Manifold ball = Manifold::Sphere(radius, {16});

  // Smaller and larger again: only the outer edges become round.
  Manifold outer = jack.MinkowskiDifference(ball).MinkowskiSum(ball);
  // Larger and smaller again: only the inner edges are filled.
  Manifold inner = jack.MinkowskiSum(ball).MinkowskiDifference(ball);
  //! [Rounding]
  ExpectSolid(outer);
  ExpectSolid(inner);
  EXPECT_LT(outer.Volume(), jack.Volume());
  EXPECT_GT(inner.Volume(), jack.Volume());
}

TEST(Docs, Machining) {
  const double radius = 4;
  const Manifold part = Manifold::Cube({40, 30, 6}, true) +
                        Manifold::Cube({8, 30, 20}, true).Translate({0, 0, 8});
  //! [Machining]
  // A milling tool with a round end. Its tip is at the origin.
  Manifold tool = (Manifold::Sphere(radius, {16}) +
                   Manifold::Cylinder(40, radius, radius, {16}))
                      .Translate({0, 0, radius});

  // The tip can't go into the sum of the part and the flipped tool.
  Manifold blocked = part.MinkowskiSum(tool.Scale(vec3(-1)));
  // The tool cuts away all that it touches while its tip stays outside of that.
  Manifold cut = blocked.MinkowskiDifference(tool);
  //! [Machining]
  EXPECT_EQ(cut.Status(), Manifold::Error::NoError);
  EXPECT_LT((part - cut).Volume(), 1e-3 * part.Volume());
}

// ------------------------------------------------------------ Convex hulls

TEST(Docs, Tree) {
  //! [Tree]
  // Grows a branch from a place, and then others from its end. Each one is the
  // hull of two balls, so it has round ends.
  std::vector<Manifold> wood;
  std::function<void(vec3, vec3, double, double, int)> grow =
      [&](vec3 place, vec3 direction, double length, double width, int level) {
        const vec3 end = place + length * direction;
        wood.push_back(Manifold::Hull(
            {Manifold::Sphere(width, {16}).Translate(place),
             Manifold::Sphere(0.72 * width, {16}).Translate(end)}));
        if (level == 0) return;
        for (int i : {0, 1, 2}) {
          const double a = 120 * i + 75 * level;  // to another side each time
          const vec3 lean(0.6 * cosd(a), 0.6 * sind(a), 0.12);
          grow(end, la::normalize(direction + lean), 0.8 * length, 0.7 * width,
               level - 1);
        }
      };
  grow({0, 0, 0}, {0, 0, 1}, 17, 3.2, 3);
  Manifold tree = Manifold::BatchBoolean(wood, OpType::Add);
  //! [Tree]
  EXPECT_EQ(wood.size(), 1 + 3 + 9 + 27);
  EXPECT_EQ(tree.Status(), Manifold::Error::NoError);
  EXPECT_EQ(tree.Decompose().size(), 1);
}

TEST(Docs, Castle) {
  const double apart = 0.5;
  const Manifold castle =
      Manifold::Cube({30, 30, 10}, true) - Manifold::Cube(vec3(20), true);
  //! [Castle]
  std::vector<Manifold> pieces = castle.ConvexDecomposition();

  // Moves each piece away from the middle of the castle.
  for (Manifold& piece : pieces)
    piece = piece.Translate(apart * (piece.Centroid() - castle.Centroid()));
  //! [Castle]
  EXPECT_GE(pieces.size(), 4);
  EXPECT_NEAR(Volume(pieces), castle.Volume(), 1e-6 * castle.Volume());
}

TEST(Docs, Lines) {
  //! [Lines]
  // All straight lines between two rings. For convex solids that is just their
  // hull. So split both into convex parts, and make the hull of each pair.
  Manifold ring = Manifold::Cylinder(3, 20, 20, {24}) -
                  Manifold::Cylinder(9, 14, 14, {24}, true);
  Manifold upper = ring.Rotate(20).Translate({0, 0, 40});

  std::vector<Manifold> hulls;
  for (const Manifold& a : ring.ConvexDecomposition())
    for (const Manifold& b : upper.ConvexDecomposition())
      hulls.push_back(Manifold::Hull({a, b}));
  Manifold lines = Manifold::BatchBoolean(hulls, OpType::Add);
  //! [Lines]
  EXPECT_EQ(lines.Status(), Manifold::Error::NoError);
  EXPECT_LT((ring + upper - lines).Volume(), 1e-6);
}

// --------------------------------------------------------------- Smoothing

TEST(Docs, SmoothGyroid) {
  //! [SmoothGyroid]
  // Positive inside of the walls. Outside of a ball, it quickly gets negative.
  const auto gyroid = [](vec3 p) {
    const vec3 s = la::sin(p), c = la::cos(p);
    const double out = std::max(0.0, la::length(p) - 5);
    return c.x * s.y + c.y * s.z + c.z * s.x - out * out / 2;
  };
  Manifold rough = Manifold::LevelSet(gyroid, {vec3(-7), vec3(7)}, 1, 0, 1e-5);

  // The normal of each vert points to where the formula falls the fastest.
  const auto setNormal = [gyroid](double* normal, vec3 p, const double*) {
    vec3 slope;
    for (int i : {0, 1, 2}) {
      vec3 step(0.0);
      step[i] = 1e-4;
      slope[i] = gyroid(p - step) - gyroid(p + step);
    }
    slope = la::normalize(slope);
    for (int i : {0, 1, 2}) normal[i] = slope[i];
  };
  Manifold smooth =
      rough.SetProperties(3, setNormal).SmoothByNormals().RefineToLength(0.4);
  //! [SmoothGyroid]
  EXPECT_EQ(smooth.Status(), Manifold::Error::NoError);
  EXPECT_EQ(smooth.Genus(), rough.Genus());
  EXPECT_GT(smooth.NumTri(), 4 * rough.NumTri());
}

TEST(Docs, Scallop) {
  //! [Scallop]
  Manifold coarse = Scallop();          // a few triangles with tangents
  Manifold smooth = coarse.Refine(40);  // 40 x 40 triangles for each of them
  //! [Scallop]
  EXPECT_EQ(smooth.NumTri(), 40 * 40 * coarse.NumTri());
}

TEST(Docs, Tolerance) {
  //! [Tolerance]
  // A ring with only a few verts
  CrossSection profile =
      CrossSection::Square({16, 24}, true).Translate({26, 0});
  Manifold ring = Manifold::Revolve(profile.ToPolygons(), {8});
  Manifold smooth = ring.CalculateNormals(100)  // even right angles get round
                        .SmoothByNormals()
                        .RefineToTolerance(0.05);
  //! [Tolerance]
  ExpectSolid(smooth, 1);
  EXPECT_GT(smooth.NumTri(), 50 * ring.NumTri());
}

// -------------------------------------------------------------- Properties

TEST(Docs, Pond) {
  const Manifold water =
      Manifold::Cube({100, 64, 14}, true).RefineToLength(5).Warp([](vec3& v) {
        v.z += 2 * std::sin(la::length(v.xy()) / 4) * (v.z + 7) / 14;
      });
  //! [Pond]
  // A color for each vert, by its height
  Manifold painted =
      water.SetProperties(3, [](double* color, vec3 p, const double*) {
        const double t = la::clamp((p.z - 4) / 6, 0.0, 1.0);
        color[0] = 0.02 + 0.6 * t * t;
        color[1] = 0.14 + 0.62 * t;
        color[2] = 0.4 + 0.5 * t;
      });
  //! [Pond]
  EXPECT_EQ(painted.NumProp(), 3);
  EXPECT_EQ(painted.NumTri(), water.NumTri());
}

TEST(Docs, SpinningTop) {
  const double angle = 50;
  //! [SpinningTop]
  const SimplePolygon profile = {{0, 0},  {15, 15}, {15, 19}, {3, 23},
                                 {3, 34}, {5, 36},  {5, 39},  {0, 40}};
  Manifold rough = Manifold::Revolve({profile}, {8});

  // Edges with a larger angle stay sharp.
  Manifold smooth =
      rough.CalculateNormals(angle).SmoothByNormals().RefineToLength(0.7);
  //! [SpinningTop]
  ExpectSolid(smooth);
  EXPECT_GT(smooth.Volume(), rough.Volume());
}

TEST(Docs, Bear) {
  const double age = 0.8;
  const Manifold bear = Duck();
  //! [Bear]
  const vec3 brown(0.2, 0.1, 0.045), gold(0.9, 0.55, 0.2);
  const vec3 green(0.16, 0.5, 0.38);

  // The mean curvature of each vert goes into its first property: above zero on
  // ridges, below in hollows. Then it becomes a color.
  Manifold old = bear.CalculateCurvature(-1, 0).SetProperties(
      3, [=](double* color, vec3, const double* curvature) {
        const vec3 other = curvature[0] > 0 ? gold : green;
        const double t = age * std::min(1.0, std::abs(curvature[0]));
        const vec3 mixed = la::lerp(brown, other, t);
        for (int i : {0, 1, 2}) color[i] = mixed[i];
      });
  //! [Bear]
  EXPECT_EQ(old.NumProp(), 3);
  EXPECT_EQ(old.NumTri(), bear.NumTri());
}

TEST(Docs, Tools) {
  //! [Tools]
  // AsOriginal() gives each solid a number of its own.
  Manifold block = Manifold::Cube({60, 40, 30}, true).AsOriginal();
  Manifold saw =
      Manifold::Cube({50, 41, 26}, true).Translate({13, 0, 10}).AsOriginal();
  Manifold drill = Manifold::Cylinder(99, 3, 3, {32}, true).AsOriginal();
  const std::map<uint32_t, std::string> names = {{block.OriginalID(), "block"},
                                                 {saw.OriginalID(), "saw"},
                                                 {drill.OriginalID(), "drill"}};
  Manifold part = block - saw - drill;

  // The triangles of the result are sorted by these numbers.
  MeshGL mesh = part.GetMeshGL();
  std::map<std::string, int> numTri;
  for (size_t run = 0; run < mesh.runOriginalID.size(); ++run)
    numTri[names.at(mesh.runOriginalID[run])] +=
        (mesh.runIndex[run + 1] - mesh.runIndex[run]) / 3;
  //! [Tools]
  EXPECT_EQ(numTri.size(), 3);
  EXPECT_EQ(numTri["block"] + numTri["saw"] + numTri["drill"], part.NumTri());
}

// ------------------------------------------------------------- Measurement

TEST(Docs, Bottle) {
  const Manifold inside = Manifold::Cylinder(18, 3, 2, {96});
  const double amount = 200;
  //! [Bottle]
  // inside is the space in the bottle, in cm, so 1 ml has the volume 1. Try
  // heights until the water below has the right volume.
  double low = 0, high = 18;
  for (int i = 0; i < 25; ++i) {
    const double middle = (low + high) / 2;
    Manifold water = inside.TrimByPlane({0, 0, -1}, -middle);
    if (water.Volume() < amount)
      low = middle;
    else
      high = middle;
  }
  //! [Bottle]
  EXPECT_NEAR(inside.TrimByPlane({0, 0, -1}, -low).Volume(), amount, 1e-3);
}

TEST(Docs, Plane) {
  const Manifold plane = Manifold::Cube({30, 4, 4}, true).Rotate(0, 0, 30) +
                         Manifold::Cube({4, 20, 1}, true).Rotate(0, 0, 30);
  //! [Plane]
  // Turns the plane in steps of one degree, and keeps the smallest box.
  double leastSpace = std::numeric_limits<double>::infinity();
  int best = 0;
  for (int angle = 0; angle < 180; ++angle) {
    const vec3 size = plane.Rotate(0, 0, angle).BoundingBox().Size();
    const double space = size.x * size.y * size.z;
    if (space < leastSpace) {
      leastSpace = space;
      best = angle;
    }
  }

  const double paint = plane.SurfaceArea();
  //! [Plane]
  EXPECT_LT(leastSpace, 30 * 20 * 4);
  const vec3 size = plane.Rotate(0, 0, best).BoundingBox().Size();
  EXPECT_NEAR(leastSpace, size.x * size.y * size.z, 1e-6);
  EXPECT_GT(paint, 0);
}

TEST(Docs, Mobile) {
  const double thickness = 2;
  const CrossSection whale({Star(3, 20, 8)});
  //! [Mobile]
  // The string of a flat plate goes to its centroid, so that it's in balance.
  Manifold plate = Manifold::Extrude(whale.ToPolygons(), thickness);
  const vec3 center = plate.Centroid();
  Manifold hanging = plate.Translate({-center.x, -center.y, -8});
  //! [Mobile]
  EXPECT_NEAR(hanging.Centroid().x, 0, 1e-9);
  EXPECT_NEAR(hanging.Centroid().y, 0, 1e-9);
}

TEST(Docs, Geneva) {
  const Manifold crank = Manifold::Cylinder(5, 10, 10, {64});
  const Manifold wheel =
      Manifold::Cylinder(5, 10, 10, {64}).Translate({20.5, 0, 0});
  //! [Geneva]
  // How close the two parts get in a whole turn of the crank. Gaps of more than
  // 5 don't matter, which keeps the search fast.
  double smallest = 5;
  for (int degrees = 0; degrees < 360; degrees += 5) {
    Manifold turned = crank.Rotate(0, 0, degrees);
    smallest = std::min(smallest, turned.MinGap(wheel, 5));
  }
  //! [Geneva]
  EXPECT_NEAR(smallest, 0.5, 0.05);
}

TEST(Docs, Laser) {
  const Manifold mirrors =
      Manifold::Cube({100, 80, 10}, true) - Manifold::Cube({90, 70, 20}, true);
  const double angle = 30;
  //! [Laser]
  // A ray of light between mirrors
  vec3 place(0.0), direction(cosd(angle), sind(angle), 0);
  std::vector<vec3> path = {place};
  for (int i = 0; i < 10; ++i) {
    const auto hits = mirrors.RayCast(place, place + 300.0 * direction);
    if (hits.empty()) break;
    const RayHit& hit = hits[0];  // the first one is the nearest
    direction -= 2.0 * la::dot(direction, hit.normal) * hit.normal;
    // Start again just in front of the mirror.
    place = hit.position + 1e-4 * hit.normal;
    path.push_back(place);
  }
  //! [Laser]
  EXPECT_EQ(path.size(), 11);
  for (const vec3& p : path) {
    EXPECT_LE(std::abs(p.x), 45);
    EXPECT_LE(std::abs(p.y), 35);
  }
}

TEST(Docs, Fireflies) {
  const Manifold shell = Manifold::Sphere(20, {64});
  std::vector<vec3> flies;
  for (int i = 0; i < 30; ++i)
    flies.push_back({60 * Random(i, 1) - 30, 60 * Random(i, 2) - 30, 25});
  //! [Fireflies]
  // For each fly the closest place on the shell. A thread leads there.
  std::vector<RayHit> hits = shell.NearestPoint(flies);
  std::vector<Manifold> threads;
  for (size_t i = 0; i < flies.size(); ++i) {
    const Manifold end = Manifold::Sphere(0.12, {6});
    threads.push_back(Manifold::Hull(
        {end.Translate(flies[i]), end.Translate(hits[i].position)}));
  }
  //! [Fireflies]
  EXPECT_EQ(threads.size(), flies.size());
  for (size_t i = 0; i < flies.size(); ++i) {
    EXPECT_NEAR(hits[i].distance, la::length(flies[i]) - 20, 0.1);
    EXPECT_NEAR(hits[i].distance, la::distance(flies[i], hits[i].position),
                1e-9);
  }
}

TEST(Docs, Blocks) {
  const Manifold cat = Duck();
  const double size = 1.5;
  //! [Blocks]
  // The middle of each block that could be needed
  const Box box = cat.BoundingBox();
  std::vector<vec3> places;
  for (double z = box.min.z + size / 2; z < box.max.z; z += size)
    for (double y = box.min.y + size / 2; y < box.max.y; y += size)
      for (double x = box.min.x + size / 2; x < box.max.x; x += size)
        places.push_back({x, y, z});

  // How often the surface goes around each place: 1 is inside, and 0 is
  // outside.
  const std::vector<int> winding = cat.WindingNumber(places);
  std::vector<Manifold> blocks;
  for (size_t i = 0; i < places.size(); ++i)
    if (winding[i] > 0)
      blocks.push_back(Manifold::Cube(vec3(size), true).Translate(places[i]));
  //! [Blocks]
  EXPECT_NEAR(Volume(blocks), cat.Volume(), 0.05 * cat.Volume());
}

TEST(Docs, Holes) {
  //! [Holes]
  Manifold bowl = Manifold::Sphere(10, {32}) - Manifold::Sphere(9, {32}) -
                  Manifold::Cube(vec3(20)).Translate({-10, -10, 0});
  Manifold ring = Manifold::Cylinder(4, 10, 10, {32}, true) -
                  Manifold::Cylinder(5, 6, 6, {32}, true);

  int none = bowl.Genus();  // 0, since a hollow is no hole
  int one = ring.Genus();   // 1
  //! [Holes]
  EXPECT_EQ(none, 0);
  EXPECT_EQ(one, 1);
}

// --------------------------------------------------------------- 2D shapes

TEST(Docs, Owl) {
  //! [Owl]
  CrossSection eye = CrossSection::Circle(9.5).Translate({-9, 9});
  CrossSection body = CrossSection::Square({37, 46}, true).Translate({0, -2});
  // Any other outline: its corners, counter-clockwise
  CrossSection beak({{-3.6, 5}, {0, -4}, {3.6, 5}});
  //! [Owl]
  EXPECT_NEAR(eye.Area(), kPi * 9.5 * 9.5, 5);
  EXPECT_NEAR(body.Area(), 37 * 46, 1e-9);
  EXPECT_NEAR(beak.Area(), 7.2 * 9 / 2, 1e-9);
}

TEST(Docs, Rules) {
  //! [Rules]
  // The line goes around the middle three times, and in and out seven times.
  SimplePolygon line;
  for (int i = 0; i < 300; ++i) {
    const double a = 3 * 360 * i / 300.0;
    const double r = 17 + 12 * cosd(7 * a / 3);
    line.push_back({r * cosd(a), r * sind(a)});
  }
  // Inside is where it goes around an odd number of times.
  CrossSection odd = CrossSection::EvenOdd(line);
  // Inside is wherever it goes around at all. CrossSection(line) does the same
  // for a line that goes around counter-clockwise.
  CrossSection all = CrossSection::NonZero(line);
  //! [Rules]
  EXPECT_LT(odd.Area(), all.Area());
  EXPECT_EQ(all.NumContour(), 1);
  EXPECT_GT(odd.NumContour(), 7);
}

TEST(Docs, Cookies) {
  const CrossSection flower({Star(8, 20, 15)});
  const CrossSection star = CrossSection({Star(5, 12, 5)}).Translate({12, 0});
  //! [Cookies]
  CrossSection joined = flower + star;
  CrossSection without = flower - star;
  CrossSection shared = flower ^ star;
  //! [Cookies]
  EXPECT_NEAR(joined.Area() + shared.Area(), flower.Area() + star.Area(), 1e-6);
  EXPECT_NEAR(without.Area() + shared.Area(), flower.Area(), 1e-6);
}

TEST(Docs, FlatDuck) {
  const CrossSection duck = Duck().Rotate(90).Project();
  //! [FlatDuck]
  CrossSection moved = duck.Translate({12, 6});
  CrossSection turned = duck.Rotate(45);  // in degrees
  CrossSection larger = duck.Scale({0.55, 1.4});
  CrossSection mirrored = duck.Mirror({1, 0});
  // Any matrix, column by column. This one makes the duck lean over.
  CrossSection leaning = duck.Transform({{1, 0}, {0.8, 1}, {0, 0}});
  // Any function, for each point of the outline
  CrossSection wavy =
      duck.Warp([](vec2& p) { p.y += 2 * std::sin(p.x / 3.4); });
  //! [FlatDuck]
  for (const CrossSection& other : {moved, turned, mirrored, leaning})
    EXPECT_NEAR(other.Area(), duck.Area(), 1e-6 * duck.Area());
  EXPECT_NEAR(larger.Area(), 0.77 * duck.Area(), 1e-6 * duck.Area());
  EXPECT_NEAR(wavy.Area(), duck.Area(), 0.05 * duck.Area());
}

TEST(Docs, Snow) {
  //! [Snow]
  // A bar with pointed ends
  const auto bar = [](double length, double width) {
    CrossSection end = CrossSection::Circle(width / 2, {6});
    return CrossSection::Hull({end, end.Translate({length, 0})});
  };

  // An arm with two branches, and then six of them
  CrossSection arm = bar(52, 3.4);
  for (double side : {-60, 60})
    arm += bar(18, 2.4).Rotate(side).Translate({28, 0});
  std::vector<CrossSection> arms;
  for (int i = 0; i < 6; ++i) arms.push_back(arm.Rotate(60 * i));
  CrossSection crystal = CrossSection::BatchBoolean(arms, OpType::Add);
  //! [Snow]
  EXPECT_EQ(crystal.NumContour(), 1);
  EXPECT_NEAR(crystal.Centroid().x, 0, 1e-6);
}

TEST(Docs, Terraces) {
  const CrossSection star({Star(5, 20, 9)});
  const double step = 1.5;
  //! [Terraces]
  // Each layer of the stack is a bit smaller. The type is for corners that
  // point away from the way of the outline: Round, Miter, Bevel or Square.
  std::vector<Manifold> stack;
  for (int i = 0; i < 5; ++i) {
    CrossSection outline = star.Offset(-step * i, JoinType::Round);
    stack.push_back(
        Manifold::Extrude(outline.ToPolygons(), 2).Translate({0, 0, 2.0 * i}));
  }
  Manifold terraces = Manifold::BatchBoolean(stack, OpType::Add);
  //! [Terraces]
  EXPECT_EQ(terraces.Status(), Manifold::Error::NoError);
  EXPECT_NEAR(terraces.Volume(), Volume(stack), 1e-6);
}

TEST(Docs, Triangles) {
  const SimplePolygon outline = {{0, 0}, {20, 0}, {30, 10}, {20, 20}, {0, 20}};
  const SimplePolygon eye = {{18, 8}, {18, 12}, {22, 12}, {22, 8}};
  //! [Triangles]
  // The outline goes around counter-clockwise, and holes go the other way.
  std::vector<ivec3> triangles = Triangulate({outline, eye});

  // The numbers count the points of all contours.
  SimplePolygon points = outline;
  points.insert(points.end(), eye.begin(), eye.end());
  double area = 0;
  for (const ivec3& tri : triangles) {
    const vec2 a = points[tri[0]], b = points[tri[1]], c = points[tri[2]];
    area += la::cross(b - a, c - a) / 2;
  }
  //! [Triangles]
  EXPECT_EQ(triangles.size(), 9);
  EXPECT_NEAR(area, 500 - 16, 1e-9);
}

TEST(Docs, Islands) {
  const Manifold land =
      Manifold::Cylinder(20, 15, 5, {32}) +
      Manifold::Cylinder(12, 9, 3, {32}).Translate({30, 0, 0}) +
      Manifold::Cube({80, 40, 4}, true);
  const double sea = 8;
  //! [Islands]
  // The outline of the land at the height of the sea, as one CrossSection
  CrossSection coast = land.Slice(sea);

  // Each island for itself
  std::vector<CrossSection> islands = coast.Decompose();
  //! [Islands]
  EXPECT_EQ(islands.size(), 2);
}

TEST(Docs, Coast) {
  SimplePolygon coast;
  for (int i = 0; i < 500; ++i) {
    const double r = 40 + 5 * sind(5 * 0.72 * i) + Random(i, 1);
    coast.push_back({r * cosd(0.72 * i), r * sind(0.72 * i)});
  }
  //! [Coast]
  CrossSection island(coast);
  // The outline moves by 1 at most.
  CrossSection simple = island.Simplify(1);
  //! [Coast]
  EXPECT_LT(simple.NumVert(), 0.3 * island.NumVert());
  EXPECT_NEAR(simple.Area(), island.Area(), 0.05 * island.Area());
}

TEST(Docs, Key) {
  const CrossSection shape = CrossSection::Circle(10, {48}) +
                             CrossSection::Square({30, 6}).Translate({5, -3});
  //! [Key]
  const double area = shape.Area();
  const vec2 center = shape.Centroid();  // where it is in balance
  const Rect box = shape.Bounds();       // the smallest upright box around it

  // How often the outline goes around each of these points: 0 is outside.
  std::vector<vec2> grid;
  for (double x = -32; x <= 32; x += 4)
    for (double y = -32; y <= 32; y += 4) grid.push_back({x, y});
  const std::vector<int> winding = shape.WindingNumber(grid);
  //! [Key]
  EXPECT_LT(area, box.Area());
  EXPECT_TRUE(box.Contains(center));
  EXPECT_NEAR(16 * std::count(winding.begin(), winding.end(), 1), area, 100);
}
