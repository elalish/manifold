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

// Overlap removal by the arrangement: one mesh that crosses itself goes in, and
// the solid where its winding number is 1 or more comes out. There is no entry
// point yet, so these tests call the sweep of one pose without its outward
// move.

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "../src/impl.h"
#include "gtest/gtest.h"
#include "manifold/manifold.h"
#include "test.h"

using namespace manifold;

namespace {

struct Tet {
  vec3 a, b, c, apex;
};

// Each tetrahedron is a closed shell with its own verts. Its base a, b, c faces
// away from the apex when the apex is on the side that a, c, b turns left
// around. Otherwise it is inside out.
MeshGL64 Tets(const std::vector<Tet>& tets) {
  MeshGL64 mesh;
  mesh.numProp = 3;
  for (const Tet& t : tets) {
    const uint64_t v = mesh.NumVert();
    for (const vec3& p : {t.a, t.b, t.c, t.apex})
      mesh.vertProperties.insert(mesh.vertProperties.end(), {p.x, p.y, p.z});
    for (const uint64_t i : {0, 1, 2, 1, 0, 3, 2, 1, 3, 0, 2, 3})
      mesh.triVerts.push_back(v + i);
  }
  return mesh;
}

Tet Moved(Tet t, vec3 by) {
  for (vec3* p : {&t.a, &t.b, &t.c, &t.apex}) *p += by;
  return t;
}

MeshGL64 RemoveOverlaps(const MeshGL64& mesh, double relPrecision = 1e-12) {
  Manifold::Impl in(mesh);
  EXPECT_EQ(in.status_, Manifold::Error::NoError);
  in.relPrecision_ = relPrecision;
  in.epsilon_ = in.relPrecision_ * in.bBox_.Scale();
  const Manifold::Impl out = in.Sweep({la::identity}, nullptr, false);
  EXPECT_TRUE(out.IsManifold());
  return Manifold::FromImpl(std::make_shared<Manifold::Impl>(out))
      .GetMeshGL64();
}

double Volume(const MeshGL64& mesh) { return Manifold(mesh).Volume(); }

// The body stands on the plane z = 0 and the fold hangs below it, inside out.
// Both have their base there, and both bases face down.
const Tet kBody = {{0, 0, 0}, {0, 4, 0}, {4, 0, 0}, {0, 0, 4}};
const Tet kFold = {{0, 0, 0}, {0, 4, 0}, {4, 0, 0}, {0, 0, -4}};
const Tet kSmallFold = {
    {1, 0, 0}, {1, 0.0625, 0}, {1.0625, 0, 0}, {1, 0, -0.0625}};
const double kBodyVolume = 32.0 / 3;

// The body and the fold as one connected shell.
MeshGL64 OneShell(double s, vec3 apex) {
  enum : uint64_t { A, B, C, D, C2, E, M, M2 };
  MeshGL64 mesh;
  mesh.numProp = 3;
  mesh.vertProperties = {0, 0, 0, s, 0, 0,  0,     s, 0, apex.x, apex.y, apex.z,
                         0, s, 0, 0, 0, -s, s / 2, 0, 0, s / 2,  0,      0};
  mesh.triVerts = {A, C, M, M, C, B, A, M2, D,  M2, B,  D,
                   B, C, D, C, A, D, A, C2, M2, M2, C2, B,
                   A, M, E, M, B, E, B, C2, E,  C2, A,  E};
  return mesh;
}

}  // namespace

TEST(Overlap, TwoCubesInOneMesh) {
  const Manifold a = Manifold::Cube(vec3(2.0));
  const Manifold b = a.Translate({1, 1, 1});
  MeshGL64 mesh = a.GetMeshGL64();
  const MeshGL64 second = b.GetMeshGL64();
  const uint64_t offset = mesh.NumVert();
  mesh.vertProperties.insert(mesh.vertProperties.end(),
                             second.vertProperties.begin(),
                             second.vertProperties.end());
  for (const uint64_t v : second.triVerts) mesh.triVerts.push_back(v + offset);
  mesh.runIndex.clear();
  mesh.runOriginalID.clear();
  mesh.runTransform.clear();
  mesh.faceID.clear();
  mesh.mergeFromVert.clear();
  mesh.mergeToVert.clear();

  const Manifold out(RemoveOverlaps(mesh));
  EXPECT_NEAR(out.Volume(), 15, 1e-9);
  EXPECT_EQ(out.Genus(), 0);
  EXPECT_NEAR((out ^ (a + b)).Volume(), 15, 1e-9);
}

// A fold that is inside out has winding -1. It goes, and the body stays.
TEST(Overlap, FoldBesideTheBody) {
  EXPECT_NEAR(Volume(RemoveOverlaps(Tets({kBody, Moved(kFold, {8, 0, 0})}))),
              kBodyVolume, 1e-9);
  EXPECT_NEAR(Volume(RemoveOverlaps(Tets({kBody, Moved(kFold, {0, 0, -1})}))),
              kBodyVolume, 1e-9);
}

TEST(Overlap, BodyTwice) {
  EXPECT_NEAR(Volume(RemoveOverlaps(Tets({kBody, kBody}))), kBodyVolume, 1e-9);
  EXPECT_NEAR(Volume(RemoveOverlaps(Tets({kBody, kBody, kBody}))), kBodyVolume,
              1e-9);
}

// The base of the body and that of the fold are one polygon facing the same
// way. In front of it the winding is -1, behind it 1.
TEST(Overlap, DoubledWallOnAFold) {
  EXPECT_NEAR(Volume(RemoveOverlaps(Tets({kBody, kFold}))), kBodyVolume, 1e-9);
  EXPECT_NEAR(Volume(RemoveOverlaps(OneShell(4, {0, 0, 4}))), kBodyVolume,
              1e-9);
}

TEST(Overlap, DoubledWallInPart) {
  EXPECT_NEAR(Volume(RemoveOverlaps(Tets({kBody, Moved(kFold, {1, 1, 0})}))),
              kBodyVolume, 1e-9);
  EXPECT_NEAR(Volume(RemoveOverlaps(Tets({kBody, kSmallFold}))), kBodyVolume,
              1e-9);
  EXPECT_NEAR(
      Volume(RemoveOverlaps(Tets({kBody, Moved(kSmallFold, {0, 1, 0})}))),
      kBodyVolume, 1e-9);
}

// No wall of the body is doubled. It only shares an edge with two folds that
// have a wall in common. Around that edge the winding goes 1, 0, -2, -1, 0, 1.
TEST(Overlap, BodyMeetsDoubledFoldAtAnEdge) {
  const vec3 a(0, 0, 0), b(4, 0, 0), wall(0, -4, 0);
  EXPECT_NEAR(
      Volume(RemoveOverlaps(
          Tets({kBody, {a, b, wall, {0, 0, -4}}, {a, b, wall, {0, -4, -4}}}))),
      kBodyVolume, 1e-9);
}

// Three same-facing copies of the base, with winding -1 in front and 2 behind.
TEST(Overlap, DoubledWallWithThreeLevels) {
  EXPECT_NEAR(Volume(RemoveOverlaps(Tets({kBody, kBody, kFold}))), kBodyVolume,
              1e-9);
}

// The doubled wall is too small to hold a point that tells the winding in front
// of it, while the body reaches far away.
TEST(Overlap, DoubledWallWithoutRoom) {
  const double h = std::ldexp(1.0, 40);
  const MeshGL64 out = RemoveOverlaps(OneShell(8, {h, h, h}));
  EXPECT_NEAR(Volume(out) / std::ldexp(32.0 / 3, 40), 1, 1e-9);
}

// The order of the triangles and the corner each one starts from change
// nothing: neither a position nor the numbering.
TEST(Overlap, InputOrder) {
  const MeshGL64 mesh = ReadTestOBJ("self_intersectA.obj").GetMeshGL64();
  MeshGL64 other = mesh;
  const size_t numTri = mesh.NumTri();
  for (size_t tri = 0; tri < numTri; ++tri) {
    const size_t from = numTri - 1 - tri;
    for (const int i : {0, 1, 2})
      other.triVerts[3 * tri + i] = mesh.triVerts[3 * from + (i + tri) % 3];
  }
  const MeshGL64 a = RemoveOverlaps(mesh);
  const MeshGL64 b = RemoveOverlaps(other);
  EXPECT_EQ(a.vertProperties, b.vertProperties);
  EXPECT_EQ(a.triVerts, b.triVerts);
}

// One shell that crosses itself 338 times.
TEST(Overlap, SelfIntersect) {
  for (const char* name : {"self_intersectA.obj", "self_intersectB.obj"}) {
    const MeshGL64 mesh = ReadTestOBJ(name).GetMeshGL64();
    const Manifold out(RemoveOverlaps(mesh));
    EXPECT_EQ(out.Status(), Manifold::Error::NoError) << name;
    EXPECT_EQ(out.Genus(), 1) << name;
    EXPECT_NEAR(out.Volume(), 0.14266, 1e-5) << name;
    EXPECT_LT(out.Volume(), Volume(mesh)) << name;
  }
}

// These offsets cross themselves only far below their precision, or not at
// all. They come back with their own volume.
TEST(Overlap, Offsets) {
  for (const char* name :
       {"Offset1.obj", "Offset2.obj", "Offset3.obj", "Offset4.obj"}) {
    const MeshGL64 mesh = ReadTestOBJ(name).GetMeshGL64();
    const Manifold in(mesh);
    const Manifold out(RemoveOverlaps(mesh));
    EXPECT_EQ(out.Status(), Manifold::Error::NoError) << name;
    EXPECT_NEAR(out.Volume() / in.Volume(), 1, 1e-9) << name;
  }
}
