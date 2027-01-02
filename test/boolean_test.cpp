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

#include <atomic>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <thread>

#if MANIFOLD_PAR == 1
#include <tbb/global_control.h>
#include <tbb/task_arena.h>
#endif

#include "../src/shared.h"
#include "../src/utils.h"
#include "gtest/gtest.h"
#include "manifold/common.h"
#include "manifold/manifold.h"
#include "samples.h"
#include "test.h"

using namespace manifold;

#if MANIFOLD_PAR == 1
namespace {
// Sense-reversing spin barrier (std::barrier is C++20). Lazy CSG-node
// realization is one-shot, so all workers must first-touch a shared node
// together to race deterministically under ThreadSanitizer. Used by the
// concurrent-shared-node tests below.
struct SpinBarrier {
  const int n;
  std::atomic<int> arrived{0};
  std::atomic<int> generation{0};
  explicit SpinBarrier(int n) : n(n) {}
  void Sync() {
    const int gen = generation.load(std::memory_order_acquire);
    if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
      arrived.store(0, std::memory_order_release);
      generation.fetch_add(1, std::memory_order_acq_rel);
    } else {
      while (generation.load(std::memory_order_acquire) == gen)
        std::this_thread::yield();
    }
  }
};
}  // namespace
#endif

/**
 * The very simplest Boolean operation test.
 */
TEST(Boolean, Tetra) {
  Manifold tetra = WithPositionColors(Manifold::Tetrahedron().AsOriginal());
  MeshGL tetraGL = tetra.GetMeshGL();
  EXPECT_TRUE(!tetra.IsEmpty());

  Manifold tetra2 = tetra.Translate(vec3(0.5));
  Manifold result = tetra2 - tetra;

  ExpectMeshes(result, {{8, 12, 3, 11}});

  RelatedGL(result, {tetraGL});
}

TEST(Boolean, MeshGLRoundTrip) {
  Manifold cube = Manifold::Cube(vec3(2));
  ASSERT_EQ(cube.OriginalID(), 0);
  cube = cube.AsOriginal();
  ASSERT_GT(cube.OriginalID(), 0);
  const MeshGL original = cube.GetMeshGL();

  Manifold result = cube + cube.Translate({1, 1, 0});

  ASSERT_LT(result.OriginalID(), 0);
  ExpectMeshes(result, {{18, 32}});
  RelatedGL(result, {original});

  MeshGL inGL = result.TriID2FaceID().GetMeshGL();
  ASSERT_EQ(inGL.runOriginalID.size(), 2);
  const Manifold result2(inGL);

  ASSERT_LT(result2.OriginalID(), 0);
  ExpectMeshes(result2, {{18, 32}});
  RelatedGL(result2, {original});

  const MeshGL outGL = result2.GetMeshGL();
  ASSERT_EQ(outGL.runOriginalID.size(), 2);
}

TEST(Boolean, Normals) {
  const MeshGL cubeGL = CubeSTL().Merge();
  const Manifold cube(cubeGL);
  const Manifold sphere = Manifold::Sphere(60).CalculateNormals().AsOriginal();
  const MeshGL sphereGL = sphere.GetMeshGL();

  Manifold result =
      cube.Scale(vec3(100)) -
      (sphere.Rotate(180) -
       sphere.Scale(vec3(0.5)).Rotate(90).Translate({40, 40, 40}));

  RelatedGL(result, {cubeGL, sphereGL}, true, true);

  MeshGL output = result.TriID2FaceID().GetMeshGL();

  if (options.exportModels) WriteTestOBJ("normals.obj", result);

  output.mergeFromVert.clear();
  output.mergeToVert.clear();
  Manifold roundTrip(output.Merge());

  RelatedGL(roundTrip, {cubeGL, sphereGL}, true, true);
}

TEST(Boolean, MissingNormals) {
  const Manifold noNormals = Manifold::Cube(vec3(1), true);
  const Manifold hasNormals =
      Manifold::Cube(vec3(2), true).Translate({0, 0, -1}).CalculateNormals();
  const MeshGL combo = (noNormals + hasNormals).GetMeshGL();
  Manifold result(combo);
  EXPECT_FALSE(result.IsEmpty());
}

TEST(Boolean, EmptyOriginal) {
  const Manifold cube = Manifold::Cube().AsOriginal();
  const Manifold tet = Manifold::Tetrahedron().AsOriginal();
  const Manifold result = tet - cube.Translate({3, 4, 5});
  const MeshGL mesh = result.GetMeshGL();
  ASSERT_EQ(mesh.runIndex.size(), 3);
  EXPECT_EQ(mesh.runIndex[0], 0);
  EXPECT_EQ(mesh.runIndex[1], mesh.triVerts.size());
  EXPECT_EQ(mesh.runIndex[2], mesh.triVerts.size());
  ASSERT_EQ(mesh.runOriginalID.size(), 2);
  EXPECT_EQ(mesh.runOriginalID[0], tet.OriginalID());
  EXPECT_EQ(mesh.runOriginalID[1], cube.OriginalID());
  ASSERT_EQ(mesh.runTransform.size(), 24);
  EXPECT_EQ(mesh.runTransform[9], 0);
  EXPECT_EQ(mesh.runTransform[10], 0);
  EXPECT_EQ(mesh.runTransform[11], 0);
  EXPECT_EQ(mesh.runTransform[12 + 9], 3);
  EXPECT_EQ(mesh.runTransform[12 + 10], 4);
  EXPECT_EQ(mesh.runTransform[12 + 11], 5);
}

TEST(Boolean, Mirrored) {
  Manifold cube = Manifold::Cube(vec3(1)).Scale({1, -1, 1});
  EXPECT_TRUE(cube.MatchesTriNormals());

  Manifold cube2 = Manifold::Cube(vec3(1)).Scale({0.5, -1, 0.5});
  Manifold result = cube - cube2;

  ExpectMeshes(result, {{12, 20}});

  EXPECT_FLOAT_EQ(result.Volume(), 0.75);
  EXPECT_FLOAT_EQ(result.SurfaceArea(), 5.5);
}

TEST(Boolean, Cubes) {
  Manifold result = Manifold::Cube({1.2, 1, 1}, true).Translate({0, -0.5, 0.5});
  result += Manifold::Cube({1, 0.8, 0.5}).Translate({-0.5, 0, 0.5});
  result += Manifold::Cube({1.2, 0.1, 0.5}).Translate({-0.6, -0.1, 0});

  EXPECT_TRUE(result.MatchesTriNormals());
  EXPECT_NEAR(result.Volume(), 1.6, 0.001);
  EXPECT_NEAR(result.SurfaceArea(), 9.2, 0.01);

  if (options.exportModels) WriteTestOBJ("cubes.obj", result);
}

TEST(Boolean, Cubes2) {
  Manifold cube = Manifold::Cube();

  Manifold result = cube + cube.Rotate(0, 0, 45);

  ExpectMeshes(result, {{12, 20}});

  if (options.exportModels) WriteTestOBJ("cubes2.obj", result);
}

TEST(Boolean, DeterminismSimpleSubtract) {
  const Manifold a = Manifold::Cube({1, 1, 1}, true);
  const Manifold b = Manifold::Cube({1, 1, 1}, true).Translate({0.5, 0, 0});
  const Manifold out = a - b;

  EXPECT_EQ(out.Status(), Manifold::Error::NoError);
  EXPECT_FALSE(out.IsEmpty());
  EXPECT_TRUE(out.MatchesTriNormals());
  EXPECT_NEAR(out.Volume(), 0.5, 1e-6);

  if (options.exportModels) WriteTestOBJ("det_simple_subtract.obj", out);
}

TEST(Boolean, DeterminismSimpleUnion) {
  const Manifold a = Manifold::Cube({1, 1, 1}, true);
  const Manifold b = Manifold::Cube({1, 1, 1}, true).Translate({0.5, 0, 0});
  const Manifold out = a + b;

  EXPECT_EQ(out.Status(), Manifold::Error::NoError);
  EXPECT_FALSE(out.IsEmpty());
  EXPECT_TRUE(out.MatchesTriNormals());
  EXPECT_NEAR(out.Volume(), 1.5, 1e-6);

  if (options.exportModels) WriteTestOBJ("det_simple_union.obj", out);
}

TEST(Boolean, DeterminismSimpleIntersect) {
  const Manifold a = Manifold::Cube({1, 1, 1}, true);
  const Manifold b = Manifold::Cube({1, 1, 1}, true).Translate({0.5, 0, 0});
  const Manifold out = a ^ b;

  EXPECT_EQ(out.Status(), Manifold::Error::NoError);
  EXPECT_FALSE(out.IsEmpty());
  EXPECT_TRUE(out.MatchesTriNormals());
  EXPECT_NEAR(out.Volume(), 0.5, 1e-6);

  if (options.exportModels) WriteTestOBJ("det_simple_intersect.obj", out);
}

TEST(Boolean, CubeUnion) {
  Manifold cube = Manifold::Cube();
  Manifold result = cube + cube.Translate({0.5, 0.5, 0});
  EXPECT_EQ(result.NumVert(), 16);
  if (options.exportModels) WriteTestOBJ("cubeUnion.obj", result);
}

TEST(Boolean, CubeUnionProp) {
  Manifold cube = WithPositionColors(Manifold::Cube());
  Manifold result = cube + cube.Translate({0.5, 0.5, 0});
  EXPECT_EQ(result.NumVert(), 18);
  if (options.exportModels) WriteTestOBJ("cubeUnionProp.obj", result);
}

TEST(Boolean, Simplify) {
  const int n = 10;
  MeshGL cubeGL = Manifold::Cube().Refine(n).GetMeshGL();
  // Give unique face IDs to stop edge removal
  cubeGL.faceID.resize(cubeGL.NumTri());
  std::iota(cubeGL.faceID.begin(), cubeGL.faceID.end(), 0);
  Manifold cube(cubeGL);

  const int nStarting = 20 * n * n;
  Manifold result = cube + cube.Translate({1, 0, 0});
  EXPECT_EQ(result.NumTri(), nStarting);
  EXPECT_EQ(result.RemoveDegenerates().NumTri(), nStarting);
  EXPECT_EQ(result.Simplify().NumTri(), nStarting);

  MeshGL resultGL = result.GetMeshGL();
  resultGL.faceID.clear();
  Manifold result2 = Manifold(resultGL).WithPrecision(1e-12);
  EXPECT_EQ(result2.NumTri(), nStarting);
  EXPECT_EQ(result2.RemoveDegenerates().NumTri(), 34);
  EXPECT_EQ(result2.Simplify().NumTri(), 12);
}

TEST(Boolean, SimplifyCracks) {
  Manifold cylinder =
      WithPositionColors(Manifold::Cylinder(2, 50, 50, {180}))
          .Rotate(
              -89.999999999999)  // Rotating by -90 makes the result too perfect
          .Translate(vec3(50, 0, 50));
  Manifold cube = WithPositionColors(Manifold::Cube(vec3(100, 2, 50)));
  Manifold refined = (cylinder + cube).RefineToLength(1);
  Manifold deformed =
      refined.Warp([](vec3& p) { p.y += p.x - (p.x * p.x) / 100.0; });
  Manifold simplified = deformed.Simplify(0.005);

  // If Simplify adds cracks, volume decreases and surface area increases
  EXPECT_EQ(deformed.Genus(), 0);
  EXPECT_EQ(simplified.Genus(), 0);
  EXPECT_NEAR(simplified.Volume(), deformed.Volume(), 10);
  EXPECT_NEAR(simplified.SurfaceArea(), deformed.SurfaceArea(), 1);

  if (options.exportModels) WriteTestOBJ("cracks.obj", simplified);
}

TEST(Boolean, SimplifyShards) {
  Manifold a = Manifold::Sphere(40, {10});
  Manifold b = a.Translate({0, 0, 40}) ^ a;
  Manifold result = a - b;
  Box bounds = result.BoundingBox();
  EXPECT_FLOAT_EQ(bounds.max.z, 20);
}

#ifndef MANIFOLD_NO_FILESYSTEM
// Regression test for #1857: coincident meshes with different triangulations
// made RemoveDegenerates cycle edge swaps for ~3e8 iterations.
TEST(Boolean, DegenerateSwapCycle) {
  ManifoldParamGuard guard;
  ManifoldParams().intermediateChecks = false;
  Manifold first = ReadTestOBJ("degenerate_swap_cycle_first.obj");
  Manifold second = ReadTestOBJ("degenerate_swap_cycle_second.obj");
  Manifold result = first + second;
  EXPECT_EQ(result.Status(), Manifold::Error::NoError);
  EXPECT_GT(result.NumTri(), 0u);
  EXPECT_GT(result.Volume(), 0);
}

// Since #1869, SwapDegenerateEdges leaves a broken vertex orbit on these
// coincident meshes, and a later orbit walk in RemoveDegenerates never ends.
TEST(Boolean, DegenerateSwapLoop) {
  ManifoldParamGuard guard;
  ManifoldParams().intermediateChecks = false;
  Manifold a = ReadTestOBJ("degenerate_swap_loop_a.obj");
  Manifold b = ReadTestOBJ("degenerate_swap_loop_b.obj");
  Manifold c = ReadTestOBJ("degenerate_swap_loop_c.obj");
  Manifold result = (a + b) - c;
  EXPECT_EQ(result.Status(), Manifold::Error::NoError);
  EXPECT_GT(result.NumTri(), 0u);
  EXPECT_GT(result.Volume(), 0);
}

// Regression test: SplitQuad clamped its new vert onto an end of the edge,
// which only added a zero-length edge, so SwapDegenerateEdges split the same
// quad again and again, growing the mesh until it crashed.
TEST(Boolean, DegenerateSplitQuadAtEnd) {
  Manifold first = ReadTestOBJ("degenerate_split_quad_first.obj");
  Manifold second = ReadTestOBJ("degenerate_split_quad_second.obj");
  Manifold result = first + second;
  EXPECT_EQ(result.Status(), Manifold::Error::NoError);
  EXPECT_NEAR(result.Volume(), 1.480266544, 1e-6);
}

// Regression test: SplitQuad rewrote a triangle that shares an outer edge of
// the quad with the triangle across the split edge, leaving stale pairs, and a
// later vertex orbit in RemoveDegenerates never ended.
TEST(Boolean, DegenerateSplitQuadSharedEdge) {
  ManifoldParamGuard guard;
  ManifoldParams().intermediateChecks = false;
  Manifold a = ReadTestOBJ("degenerate_split_quad_shared_a.obj");
  Manifold b = ReadTestOBJ("degenerate_split_quad_shared_b.obj");
  Manifold c = ReadTestOBJ("degenerate_split_quad_shared_c.obj");
  Manifold result = a + b + c;
  EXPECT_EQ(result.Status(), Manifold::Error::NoError);
  EXPECT_GT(result.NumTri(), 0u);
  EXPECT_GT(result.Volume(), 0);
}

#endif

// Regression test (#1888): SplitQuad gave its new triangles the normal of a
// degenerate triangle from another face, so a later colinear collapse moved a
// vert across a crease and silently lost volume. Checking Status() after each
// union evaluates them in order.
TEST(Boolean, DegenerateSplitQuadNormal) {
  const vec3 box[5][2] = {
      {{0x1.221316fef9f3dp-39, 0x1.ef4c7fd7b0a8cp+1, -0x1.adc3adc62749fp-39},
       {0x1.4a32ffe520f54p+0, 0x1.4a32ffe521441p+2, 0x1.4a32ffe5217c6p+0}},
      {{0x1.ef4c7fd7b2e94p+1, 0x1.4a32ffe520be5p+0, 0x1.4a32ffe52091ap+1},
       {0x1.4a32ffe52129fp+2, 0x1.4a32ffe522beep+1, 0x1.ef4c7fd7b1676p+1}},
      {{0x1.ef4c7fd7b1355p+1, 0x1.d135653670f1bp-39, 0x1.ef4c7fd7b1c8fp+1},
       {0x1.4a32ffe521557p+2, 0x1.4a32ffe51f24p+0, 0x1.4a32ffe522335p+2}},
      {{0x1.ef4c7fd7b275p+1, -0x1.1c7eeb46978ccp-39, 0x1.4a32ffe51fc5p+1},
       {0x1.4a32ffe520d5cp+2, 0x1.4a32ffe52316ep+0, 0x1.ef4c7fd7b2a3dp+1}},
      {{0x1.ef4c7fd7b1cep+1, 0x1.4a32ffe52103fp+1, 0x1.4a32ffe51e564p+0},
       {0x1.4a32ffe5218c8p+2, 0x1.ef4c7fd7b01f7p+1, 0x1.4a32ffe520692p+1}}};
  Manifold result;
  double volume = 0;
  for (const auto& b : box) {
    Manifold m = Manifold::Cube(b[1] - b[0])
                     .Translate(b[0])
                     .Rotate(0x1.5d0d5d1c7af0fp+7, 0x1.5f161b5de68e7p+5,
                             0x1.db765cb1701dp+7);
    m = Manifold(m.GetMeshGL64());
    volume += m.Volume();
    result = result + m;
    EXPECT_EQ(result.Status(), Manifold::Error::NoError);
  }
  EXPECT_NEAR(result.Volume(), volume, 1e-6);
}

TEST(Boolean, NoRetainedVerts) {
  Manifold cube = Manifold::Cube(vec3(1), true);
  Manifold oct = Manifold::Sphere(1, {4});
  EXPECT_NEAR(cube.Volume(), 1, 0.001);
  EXPECT_NEAR(oct.Volume(), 1.333, 0.001);
  EXPECT_NEAR((cube ^ oct).Volume(), 0.833, 0.001);
}

TEST(Boolean, PropertiesNoIntersection) {
  MeshGL cubeUV = CubeUV();
  Manifold m0(cubeUV);
  Manifold m1 = m0.Translate(vec3(1.5));
  Manifold result = m0 + m1;
  EXPECT_EQ(result.NumProp(), 2);
  RelatedGL(result, {cubeUV});
}

TEST(Boolean, MixedProperties) {
  MeshGL cubeUV = CubeUV();
  Manifold m0(cubeUV);
  Manifold m1 = Manifold::Cube().AsOriginal();
  Manifold result = m0 + m1.Translate(vec3(0.5));
  EXPECT_EQ(result.NumProp(), 2);
  RelatedGL(result, {cubeUV, m1.GetMeshGL()});
}

TEST(Boolean, MixedNumProp) {
  MeshGL cubeUV = CubeUV();
  Manifold m0(cubeUV);
  Manifold m1 = Manifold::Cube().AsOriginal();
  Manifold result =
      m0 + m1.SetProperties(1, [](double* prop, vec3 p, const double* n) {
               prop[0] = 1;
             }).Translate(vec3(0.5));
  EXPECT_EQ(result.NumProp(), 2);
  RelatedGL(result, {cubeUV, m1.GetMeshGL()});
}

TEST(Boolean, PropsMismatch) {
  Manifold ma = Manifold::Cylinder(1, 1);
  Manifold mb =
      Manifold::Cube()
          .Translate({50, 0, 0})
          .SetProperties(1, [](double* newProp, vec3 pos, const double* _) {
            newProp[0] = pos.x;
          });

  Manifold result = ma + mb;
  EXPECT_EQ(result.Status(), Manifold::Error::NoError);
}

TEST(Boolean, UnionDifference) {
  Manifold block = Manifold::Cube({1, 1, 1}, true) - Manifold::Cylinder(1, 0.5);
  Manifold result = block + block.Translate({0, 0, 1});
  double resultsize = result.Volume();
  double blocksize = block.Volume();
  EXPECT_NEAR(resultsize, blocksize * 2, 0.0001);
}

TEST(Boolean, TreeTransforms) {
  auto a = (Manifold::Cube({1, 1, 1}) + Manifold::Cube({1, 1, 1}))
               .Translate({1, 0, 0});
  auto b = (Manifold::Cube({1, 1, 1}) + Manifold::Cube({1, 1, 1}));
  auto c = a + b;

  EXPECT_FLOAT_EQ(c.Volume(), 2);
  EXPECT_FLOAT_EQ(a.Volume(), 1);
  EXPECT_FLOAT_EQ(b.Volume(), 1);
}

// Neighboring triangles have the same value at some of the verts they share and
// different ones at others. The value has to stay linear on each of them.
TEST(Boolean, PropertySeams) {
  const MeshGL64 cube = Manifold::Cube({2, 2, 1}).GetMeshGL64();
  MeshGL64 in;
  in.numProp = 4;
  in.runOriginalID = {Manifold::ReserveIDs(1)};
  in.runIndex = {0, cube.triVerts.size()};
  const auto& vert = cube.triVerts;
  for (size_t i = 0; i < vert.size(); ++i) {
    const vec3 pos = cube.GetVertPos(vert[i]);
    in.vertProperties.insert(in.vertProperties.end(), {pos.x, pos.y, pos.z, 0});
    in.triVerts.push_back(i);
    in.mergeFromVert.push_back(i);
    in.mergeToVert.push_back(std::find(vert.begin(), vert.end(), vert[i]) -
                             vert.begin());
    if (i % 3 == 0) in.faceID.push_back(i / 3);
  }

  std::mt19937 random(1);
  for (int pattern = 0; pattern < 10; ++pattern) {
    for (size_t i = 0; i < vert.size(); ++i)
      in.vertProperties[4 * i + 3] = random() % 2;
    const Manifold slab(in);
    ASSERT_EQ(slab.Status(), Manifold::Error::NoError);
    for (const vec3 size : {vec3(1, 2, 1), vec3(2, 1, 1), vec3(1, 1, 1)})
      for (const double x : {-0.5, 0.0, 0.5, 1.0}) {
        const Manifold box = Manifold::Cube(size).Translate({x, 0, 0.5});
        const MeshGL64 out = (slab + box).GetMeshGL64();
        ASSERT_EQ(out.numProp, 4u);
        for (size_t run = 0; run < out.runOriginalID.size(); ++run) {
          if (out.runOriginalID[run] != in.runOriginalID[0]) continue;
          for (size_t i = out.runIndex[run]; i < out.runIndex[run + 1]; ++i) {
            const int first = 3 * out.faceID[i / 3];
            const int v = out.triVerts[i];
            const mat3 corner(in.GetVertPos(first), in.GetVertPos(first + 1),
                              in.GetVertPos(first + 2));
            const vec3 weights =
                GetBarycentric(out.GetVertPos(v), corner, 1e-9);
            double value = 0;
            for (int j : {0, 1, 2})
              value += weights[j] * in.vertProperties[4 * (first + j) + 3];
            EXPECT_NEAR(out.vertProperties[4 * v + 3], value, 1e-5);
          }
        }
      }
  }
}

// The boxes share planes, but one is turned by a tiny angle, which leaves
// needles between them. Each face has its own verts, with its normal and the
// position.
TEST(Boolean, PropertiesAtNeedles) {
  const struct {
    vec3 size0, size1, offset, turn, turnBoth;
  } cases[] = {{{2, 1, 2}, {2, 1, 1}, {0, 0, 1}, {-1e-5, 0, 0}, {20, 0, 50}},
               {{1, 1, 1}, {1, 2, 1}, {0, 0, 1}, {0, 1e-5, 0}, {0, 0, 0}},
               {{1, 1, 1}, {1, 2, 1}, {0, 0, 0}, {0, 1e-5, 0}, {0, 0, 0}},
               {{1, 1, 3}, {3, 1, 1}, {0, 0, 1}, {1e-5, 0, 0}, {0, 0, 50}}};
  for (const auto& c : cases) {
    const auto withFaces = [&c](const Manifold& box) {
      return box.Rotate(c.turnBoth.x, c.turnBoth.y, c.turnBoth.z)
          .CalculateNormals(0)
          .SetProperties(6, [](double* prop, vec3 pos, const double* normal) {
            for (const int i : {0, 1, 2}) {
              prop[i] = normal[i];
              prop[i + 3] = pos[i];
            }
          });
    };
    const Manifold a = withFaces(Manifold::Cube(c.size0));
    const Manifold b =
        withFaces(Manifold::Cube(c.size1).Translate(c.offset).Rotate(
            c.turn.x, c.turn.y, c.turn.z));
    for (const Manifold& result : {a + b, a - b, a ^ b}) {
      const MeshGL64 mesh = result.GetMeshGL64();
      for (size_t tri = 0; tri < mesh.NumTri(); ++tri) {
        mat3 pos, normal, original;
        for (const int i : {0, 1, 2}) {
          const double* v =
              &mesh.vertProperties[9 * mesh.triVerts[3 * tri + i]];
          pos[i] = {v[0], v[1], v[2]};
          normal[i] = {v[3], v[4], v[5]};
          original[i] = {v[6], v[7], v[8]};
        }
        const vec3 area = la::cross(pos[1] - pos[0], pos[2] - pos[0]);
        const bool isNeedle = la::length(area) < 1e-4;
        for (const int i : {0, 1, 2}) {
          EXPECT_LT(la::length(original[i] - pos[i]), 1e-5);
          const double cosine = la::dot(la::normalize(area), normal[i]);
          EXPECT_TRUE(isNeedle || la::abs(cosine) > 0.999);
        }
      }
    }
  }
}

TEST(Boolean, CreatePropertiesSlow) {
  Manifold a =
      Manifold::Sphere(10, {1024})
          .SetProperties(3, [](double* newprop, vec3 pos, const double* old) {
            for (int i = 0; i < 3; i++) newprop[i] = 0;
          });
  Manifold b = Manifold::Sphere(10, {1024}).Translate({5, 0, 0});
  Manifold result = a + b;
  EXPECT_EQ(result.NumProp(), 3);
}

TEST(Boolean, SimpleProperties) {
  Manifold cube = Manifold::Cube(vec3(2), true).CalculateNormals(180);
  EXPECT_TRUE(cube.HasSimpleProps());
  Manifold flange =
      Manifold::Extrude(cube.Slice(), 2, 0, 0, vec2(2)).AsOriginal();
  EXPECT_TRUE(flange.HasSimpleProps());
  Manifold result = cube + flange;
  EXPECT_EQ(result.NumProp(), 3);
  EXPECT_NEAR(result.Volume(), 22.6666, 0.0001);
  EXPECT_EQ(result.NumVert(), 12);
  EXPECT_TRUE(result.HasSimpleProps());
}

/**
 * These tests check Boolean operations on coplanar faces.
 */
TEST(Boolean, SelfSubtract) {
  Manifold cube = Manifold::Cube();
  Manifold empty = cube - cube;
  EXPECT_TRUE(empty.IsEmpty());

  EXPECT_FLOAT_EQ(empty.Volume(), 0.0);
  EXPECT_FLOAT_EQ(empty.SurfaceArea(), 0.0);
}

TEST(Boolean, Perturb) {
  MeshGL tmp;
  tmp.vertProperties = {
      0.0, 0.0, 0.0,  //
      0.0, 1.0, 0.0,  //
      1.0, 0.0, 0.0,  //
      0.0, 0.0, 1.0   //
  };
  tmp.triVerts = {
      2, 0, 1,  //
      0, 3, 1,  //
      2, 3, 0,  //
      3, 2, 1   //
  };
  Manifold corner(tmp);
  Manifold empty = corner - corner;
  EXPECT_TRUE(empty.IsEmpty());

  EXPECT_FLOAT_EQ(empty.Volume(), 0.0);
  EXPECT_FLOAT_EQ(empty.SurfaceArea(), 0.0);
}

TEST(Boolean, Perturb1) {
  const Manifold big = Manifold::Extrude(
      {{{0, 2}, {2, 0}, {4, 2}, {2, 4}}, {{1, 2}, {2, 3}, {3, 2}, {2, 1}}},
      1.0);
  const Manifold little =
      Manifold::Extrude({{{2, 1}, {3, 2}, {2, 3}, {1, 2}}}, 1.0)
          .Translate({0, 0, 1});
  const Manifold punchHole =
      Manifold::Extrude({{{1, 2}, {2, 2}, {2, 3}}}, 1.0).Translate({0, 0, 1});
  const Manifold result = (big + little) - punchHole;

  EXPECT_EQ(result.NumVert(), 24);
  EXPECT_FLOAT_EQ(result.Volume(), 7.5);
  EXPECT_NEAR(result.SurfaceArea(), 38.2, 0.1);

  if (options.exportModels) WriteTestOBJ("perturb1.obj", result);
}

TEST(Boolean, Perturb2) {
  Manifold cube = Manifold::Cube(vec3(2), true);
  MeshGL cubeGL = cube.GetMeshGL();

  // Rotate so that nothing is axis-aligned
  Manifold result = cube.Rotate(5, 10, 15);

  for (size_t tri = 0; tri < cubeGL.NumTri(); ++tri) {
    MeshGL prism;
    prism.numProp = 3;
    prism.triVerts = {4, 2, 0, 1, 3, 5};
    for (const int v0 : {0, 1, 2}) {
      const int v1 = (v0 + 1) % 3;
      const int vIn0 = cubeGL.triVerts[3 * tri + v0];
      const int vIn1 = cubeGL.triVerts[3 * tri + v1];
      if (vIn1 > vIn0) {
        prism.triVerts.push_back(2 * v0);
        prism.triVerts.push_back(2 * v1);
        prism.triVerts.push_back(2 * v1 + 1);
        prism.triVerts.push_back(2 * v0);
        prism.triVerts.push_back(2 * v1 + 1);
        prism.triVerts.push_back(2 * v0 + 1);
      } else {
        prism.triVerts.push_back(2 * v0);
        prism.triVerts.push_back(2 * v1);
        prism.triVerts.push_back(2 * v0 + 1);
        prism.triVerts.push_back(2 * v1);
        prism.triVerts.push_back(2 * v1 + 1);
        prism.triVerts.push_back(2 * v0 + 1);
      }
      for (const int j : {0, 1, 2}) {
        prism.vertProperties.push_back(cubeGL.vertProperties[3 * vIn0 + j]);
      }
      for (const int j : {0, 1, 2}) {
        prism.vertProperties.push_back(2 * cubeGL.vertProperties[3 * vIn0 + j]);
      }
    }
    // All verts should be floating-point identical to one of 16 positions: the
    // 8 starting result cube verts, or exactly double these coordinates.
    result += Manifold(prism).Rotate(5, 10, 15);
  }
  // The result should be a double-sized cube, 4 units to a side.
  // If symbolic perturbation fails, the number of verts and the surface area
  // will increase, indicating cracks and internal geometry.
  EXPECT_EQ(result.NumVert(), 8);
  EXPECT_FLOAT_EQ(result.Volume(), 64.0);
  EXPECT_FLOAT_EQ(result.SurfaceArea(), 96.0);
}

TEST(Boolean, Perturb3) {
  // Create a nasty gear pattern with many rotated cubes that creates
  // antiparallel slivers (triangles with normals ~180 degrees apart)
  // https://github.com/BrunoLevy/thingiCSG/blob/main/DATABASE/Basic/nasty_gear_1.scad

  const int N = 16;  // Number of rotations for the gear pattern
  const double alpha = 90.0 / N;

  // First decomposition step: a single union operation from the same setup.
  const Manifold cube = Manifold::Cube({1, 1, 1}, true);
  const Manifold pairUnion = cube + cube.Rotate(0, 0, alpha);
  if (options.exportModels) WriteTestOBJ("perturb3_pair_union.obj", pairUnion);

  // Create outer gear - many rotated cubes unioned together
  std::vector<Manifold> outerCubes;
  for (int i = 0; i < N; i++) {
    outerCubes.push_back(cube.Rotate(0, 0, alpha * i));
  }

  // Binary-tree probes for the first 4 shapes.
  Manifold pair01 = outerCubes[0] + outerCubes[1];
  Manifold pair23 = outerCubes[2] + outerCubes[3];
  Manifold gear4BalancedSeq = pair01 + pair23;
  if (options.exportModels) {
    WriteTestOBJ("perturb3_pair01.obj", pair01);
    WriteTestOBJ("perturb3_pair23.obj", pair23);
    WriteTestOBJ("perturb3_gear4_balanced_seq.obj", gear4BalancedSeq);
  }

  // small prefixes before the full 16-shape reduction.
  Manifold gear3Seq = outerCubes[0] + outerCubes[1];
  gear3Seq = gear3Seq + outerCubes[2];
  Manifold gear3Batch = Manifold::BatchBoolean(
      {outerCubes[0], outerCubes[1], outerCubes[2]}, OpType::Add);
  if (options.exportModels) {
    WriteTestOBJ("perturb3_gear3_seq.obj", gear3Seq);
    WriteTestOBJ("perturb3_gear3_batch.obj", gear3Batch);
  }

  Manifold gear4Seq = gear3Seq + outerCubes[3];
  Manifold gear4Batch = Manifold::BatchBoolean(
      {outerCubes[0], outerCubes[1], outerCubes[2], outerCubes[3]},
      OpType::Add);
  if (options.exportModels) {
    WriteTestOBJ("perturb3_gear4_seq.obj", gear4Seq);
    WriteTestOBJ("perturb3_gear4_batch.obj", gear4Batch);
  }

  Manifold gear = Manifold::BatchBoolean(outerCubes, OpType::Add);
  if (options.exportModels) WriteTestOBJ("perturb3_gear.obj", gear);
  Manifold outerGear = gear.Scale({2, 2, 1});
  if (options.exportModels) WriteTestOBJ("perturb3_outerGear.obj", outerGear);

  // Subtract inner from outer to create the nasty gear with slivers
  Manifold nastyGear = outerGear - gear;

  // const float topArea = CrossSection(gear.Project()).Area();
  // const float sideArea = gear.SurfaceArea() - 2 * topArea;
  const float expectedArea = 26.972;  // 3 * sideArea + 6 * topArea;
  const float expectedVolume = outerGear.Volume() - gear.Volume();

  // The gear should be valid and manifold
  EXPECT_EQ(nastyGear.Status(), Manifold::Error::NoError);
  EXPECT_FALSE(nastyGear.IsEmpty());
  EXPECT_EQ(nastyGear.Genus(), 1);
  EXPECT_NEAR(nastyGear.Volume(), expectedVolume, 1e-5);
  EXPECT_NEAR(nastyGear.SurfaceArea(), expectedArea, 1e-4);

  if (options.exportModels) {
    WriteTestOBJ("perturb3_nastyGear.obj", nastyGear);
  }
}

// Benchmark: intersect two solids with large faces triangulated from finely
// sampled contours. Each extrusion's caps are single smooth polygons, and each
// solid's caps cut through the other's walls, so the broadphase work depends
// on how the triangulator splits the caps.
TEST(Boolean, SmoothExtrusionCrossing) {
  const int numVert = 5000;
  const Polygons blob = SmoothBlob(numVert);
  const Manifold slab = Manifold::Extrude(blob, 2).Translate({0, 0, -1});
  const Manifold crossed = slab.Rotate(90, 0, 0);
  const Manifold result = slab ^ crossed;

  EXPECT_EQ(result.Status(), Manifold::Error::NoError);
  EXPECT_EQ(result.Genus(), 0);
  // The intersection is close to a 2 x 2 bar spanning the blob along x.
  const double width = blob[0][0].x - blob[0][numVert / 2].x;
  EXPECT_NEAR(result.Volume(), 4 * width, 0.05 * width);
}

// Benchmark: the same crossing as SmoothExtrusionCrossing, with cylinders.
// Their caps are convex, so the triangulator's convex path splits them.
TEST(Boolean, ConvexExtrusionCrossing) {
  const Manifold slab =
      Manifold::Cylinder(2, 10, 10, {20000}).Translate({0, 0, -1});
  const Manifold crossed = slab.Rotate(90, 0, 0);
  const Manifold result = slab ^ crossed;

  EXPECT_EQ(result.Status(), Manifold::Error::NoError);
  EXPECT_EQ(result.Genus(), 0);
  // The intersection is close to a 2 x 2 bar across the 20-wide cylinder.
  EXPECT_NEAR(result.Volume(), 80, 1);
}

// Benchmark: subtract a rotated, shifted copy of a smooth extrusion from the
// original. All walls are vertical, but the triangulated caps have long
// chords, and each chord's bounding box overlaps many wall faces of the other
// solid, so Kernel12 tests many (edge, face) pairs.
TEST(Boolean, OverlappingZExtrusions) {
  const int numVert = 20000;
  const Polygons blob = SmoothBlob(numVert);
  const Manifold base = Manifold::Extrude(blob, 2.0);
  const Manifold cutter = base.Rotate(0, 0, 15).Translate({1.5, 1.0, 0.5});
  const Manifold result = base - cutter;

  EXPECT_EQ(result.Status(), Manifold::Error::NoError);
  EXPECT_EQ(result.Genus(), 0);
  EXPECT_GT(result.Volume(), 0.2 * base.Volume());
  EXPECT_LT(result.Volume(), 0.6 * base.Volume());
}

// Benchmark: union two perpendicular sets of 60 parallel V-grooves. The 3,600
// crossings cut tens of thousands of edges and leave many polygonal faces, so
// edge assembly in Boolean3::Result and loop assembly in Face2Tri take a large
// share of the time.
TEST(Boolean, IntersectingVGrooves) {
  const int numGrooves = 60;
  const int divisions = 80;
  const double span = 18.0;
  const double spacing = span / numGrooves;
  const double halfWidth = 0.35 * spacing;
  const double depth = 0.8;
  const Polygons vProfile = {
      {{-halfWidth, depth}, {0.0, 0.0}, {halfWidth, depth}}};
  // Run the groove along X with its tip down at z = 0.
  const Manifold groove = Manifold::Extrude(vProfile, span, divisions)
                              .Translate({0, 0, -span / 2})
                              .Rotate(90, 0, 90);
  std::vector<Manifold> groovesX;
  groovesX.reserve(numGrooves);
  for (int i = 0; i < numGrooves; ++i) {
    const double y = -span / 2 + (i + 0.5) * spacing;
    groovesX.push_back(groove.Translate({0, y, 0.0}));
  }
  const Manifold passX = Manifold::BatchBoolean(groovesX, OpType::Add);
  const Manifold passY = passX.Rotate(0, 0, 90).Translate({0, 0, -0.05});
  const Manifold result = passX + passY;

  EXPECT_EQ(result.Status(), Manifold::Error::NoError);
  EXPECT_EQ(result.Genus(), (numGrooves - 1) * (numGrooves - 1));
  EXPECT_GT(result.Volume(), 1.2 * passX.Volume());
  EXPECT_LT(result.Volume(), 2.0 * passX.Volume());
}

TEST(Boolean, GyroidDifference) {
  const Manifold a = GyroidModule(20, 48);
  const Manifold b = a.Translate({3.0, 2.0, 1.5});
  const Manifold result = a - b;

  EXPECT_EQ(result.Status(), Manifold::Error::NoError);
  EXPECT_EQ(result.NumDegenerateTris(), 0);
  EXPECT_GT(result.NumTri(), 180000);
  EXPECT_GT(result.Volume(), 0.5 * a.Volume());
  EXPECT_LT(result.Volume(), a.Volume());
}

// Benchmark: the plane cuts through 576 round holes, so one face of the result
// has 9,220 vertices.
TEST(Boolean, TrimByPlaneWithHoles) {
  const int grid = 24;
  const int holeSides = 16;
  const double radius = 0.25;
  Polygons plate = {{{0, 0}, {grid, 0}, {grid, grid}, {0, grid}}};
  plate.reserve(1 + grid * grid);
  for (int i = 0; i < grid; ++i) {
    for (int j = 0; j < grid; ++j) {
      SimplePolygon hole;
      hole.reserve(holeSides);
      const vec2 center(i + 0.5, j + 0.5);
      for (int k = holeSides - 1; k >= 0; --k) {
        const double angle = kTwoPi * k / holeSides;
        hole.push_back(center +
                       radius * vec2(std::cos(angle), std::sin(angle)));
      }
      plate.push_back(std::move(hole));
    }
  }
  const Manifold slab = Manifold::Extrude(plate, 2.0);
  const Manifold trimmed = slab.TrimByPlane({0.0, 0.0, 1.0}, 1.0);

  EXPECT_EQ(trimmed.Status(), Manifold::Error::NoError);
  EXPECT_EQ(trimmed.Genus(), grid * grid);
  EXPECT_NEAR(trimmed.Volume(), 0.5 * slab.Volume(), 1e-6 * slab.Volume());
}

TEST(Boolean, Coplanar) {
  Manifold cylinder =
      WithPositionColors(Manifold::Cylinder(1.0, 1.0).AsOriginal());
  MeshGL cylinderGL = cylinder.GetMeshGL();

  Manifold cylinder2 = cylinder.Scale({0.8, 0.8, 1.0}).Rotate(0, 0, 185);
  Manifold out = cylinder - cylinder2;
  ExpectMeshes(out, {{32, 64, 3, 48}});
  EXPECT_EQ(out.Genus(), 1);

  if (options.exportModels) WriteTestOBJ("coplanar.obj", out);

  RelatedGL(out, {cylinderGL});
}

TEST(Boolean, MultiCoplanar) {
  Manifold cube = Manifold::Cube();
  Manifold first = cube - cube.Translate({0.3, 0.3, 0.0});
  cube = cube.Translate({-0.3, -0.3, 0.0});
  Manifold out = first - cube;
  EXPECT_TRUE(out.MatchesTriNormals());
  EXPECT_EQ(out.Genus(), -1);
  EXPECT_NEAR(out.Volume(), 0.18, 1e-5);
  EXPECT_NEAR(out.SurfaceArea(), 2.76, 1e-5);

  if (options.exportModels) WriteTestOBJ("det_multi_coplanar.obj", out);
}

TEST(Boolean, AlmostCoplanar) {
  Manifold tet = Manifold::Tetrahedron();
  Manifold result =
      tet + tet.Rotate(0.001, -0.08472872823860228, 0.055910459615905288) + tet;
  ExpectMeshes(result, {{20, 36}});
  if (options.exportModels) WriteTestOBJ("det_nearly_coplanar.obj", result);
}

TEST(Boolean, FaceUnion) {
  Manifold cubes = Manifold::Cube().AsOriginal();
  cubes += cubes.Translate({1, 0, 0});
  EXPECT_EQ(cubes.Genus(), 0);
  ExpectMeshes(cubes, {{12, 20}});
  EXPECT_NEAR(cubes.Volume(), 2, 1e-5);
  EXPECT_NEAR(cubes.SurfaceArea(), 10, 1e-5);

  if (options.exportModels) WriteTestOBJ("faceUnion.obj", cubes);
}

TEST(Boolean, EdgeUnion) {
  Manifold cubes = Manifold::Cube();
  cubes += cubes.Translate({1, 1, 0});
  ExpectMeshes(cubes, {{8, 12}, {8, 12}});
}

TEST(Boolean, EdgeUnion2) {
  Manifold tets = Manifold::Tetrahedron();
  Manifold cube2 = tets;
  tets = tets.Translate({0, 0, -1});
  tets += cube2.Translate({0, 0, 1}).Rotate(0, 0, 90);
  ExpectMeshes(tets, {{4, 4}, {4, 4}});
}

TEST(Boolean, CornerUnion) {
  Manifold cubes = Manifold::Cube();
  cubes += cubes.Translate({1, 1, 1});
  ExpectMeshes(cubes, {{8, 12}, {8, 12}});
}

/**
 * These tests verify that the spliting helper functions return meshes with
 * volumes that make sense.
 */
TEST(Boolean, Split) {
  Manifold cube = Manifold::Cube(vec3(2.0), true);
  Manifold oct = Manifold::Sphere(1, {4}).Translate(vec3(0.0, 0.0, 1.0));
  std::pair<Manifold, Manifold> splits = cube.Split(oct);
  EXPECT_TRUE(splits.first.MatchesTriNormals());
  EXPECT_TRUE(splits.second.MatchesTriNormals());
  EXPECT_FLOAT_EQ(splits.first.Volume() + splits.second.Volume(),
                  cube.Volume());
}

TEST(Boolean, SplitByPlaneEmpty) {
  Manifold empty;
  EXPECT_TRUE(empty.IsEmpty());
  EXPECT_EQ(empty.Status(), Manifold::Error::NoError);

  std::pair<Manifold, Manifold> split =
      empty.SplitByPlane({1.0, 0.0, 0.0}, 0.0);

  EXPECT_EQ(split.first.Status(), Manifold::Error::NoError);
  EXPECT_EQ(split.second.Status(), Manifold::Error::NoError);
  EXPECT_TRUE(split.first.IsEmpty());
  EXPECT_TRUE(split.second.IsEmpty());
}

TEST(Boolean, TrimByPlaneEmpty) {
  for (const Manifold& empty :
       {Manifold(), Manifold().WithPrecision(1e-3),
        Manifold::Cube().Translate({5, 0, 0}) ^ Manifold::Cube()}) {
    for (vec3 normal : {vec3(1, 0, 0), vec3(0, 0, -1), vec3(1, 2, 3)}) {
      for (double offset : {0.0, -10.0, 10.0}) {
        const Manifold trimmed = empty.TrimByPlane(normal, offset);
        EXPECT_EQ(trimmed.Status(), Manifold::Error::NoError);
        EXPECT_TRUE(trimmed.IsEmpty());
        EXPECT_EQ(trimmed.GetPrecision(), empty.GetPrecision());
      }
    }
  }
}

TEST(Boolean, SplitByPlane) {
  Manifold cube = Manifold::Cube(vec3(2.0), true);
  cube = cube.Translate({0.0, 1.0, 0.0});
  cube = cube.Rotate(90.0, 0.0, 0.0);
  std::pair<Manifold, Manifold> splits =
      cube.SplitByPlane({0.0, 0.0, 1.0}, 1.0);
  EXPECT_TRUE(splits.first.MatchesTriNormals());
  EXPECT_TRUE(splits.second.MatchesTriNormals());
  EXPECT_NEAR(splits.first.Volume(), splits.second.Volume(), 1e-5);

  Manifold first = cube.TrimByPlane({0.0, 0.0, 1.0}, 1.0);
  // Verify trim returns the same result as the first split by checking that
  // their bounding boxes contain each other, thus they are equal.
  EXPECT_TRUE(splits.first.BoundingBox().Contains(first.BoundingBox()));
  EXPECT_TRUE(first.BoundingBox().Contains(splits.first.BoundingBox()));
}

TEST(Boolean, SplitByPlane60) {
  Manifold cube = Manifold::Cube(vec3(2.0), true);
  cube = cube.Translate({0.0, 1.0, 0.0});
  cube = cube.Rotate(0.0, 0.0, -60.0);
  cube = cube.Translate({2.0, 0.0, 0.0});
  double phi = 30.0;
  std::pair<Manifold, Manifold> splits =
      cube.SplitByPlane({sind(phi), -cosd(phi), 0.0}, 1.0);
  EXPECT_TRUE(splits.first.MatchesTriNormals());
  EXPECT_TRUE(splits.second.MatchesTriNormals());
  EXPECT_NEAR(splits.first.Volume(), splits.second.Volume(), 1e-5);
}

TEST(Boolean, PlaneOutsideBoundsPreservesGeometry) {
  const Manifold original = Manifold::Cube(vec3(2.0), true)
                                .WithPrecision(1e-9)
                                .AsOriginal()
                                .CalculateNormals(180)
                                .SmoothByNormals();
  ASSERT_GT(original.OriginalID(), 0);
  for (const Manifold& source :
       {original, original.Rotate(20, 30, 40).Translate({3, -2, 1})}) {
    const MeshGL64 input = source.GetMeshGL64();
    ASSERT_FALSE(input.halfedgeTangent.empty());
    ASSERT_FALSE(input.runFlags.empty());
    // Originals omit the identity run transform; products spell it out.
    std::vector<double> runTransform = input.runTransform;
    if (runTransform.empty()) {
      for (size_t run = 0; run < input.NumRun(); ++run) {
        runTransform.insert(runTransform.end(),
                            {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0});
      }
    }
    for (const vec3 normal :
         {vec3(1, 0, 0), vec3(-3, 0, 0), vec3(0, 0, -2), vec3(1, 2, -3)}) {
      for (const double offset : {-1e200, -100.0, 100.0, 1e200}) {
        SCOPED_TRACE(offset);
        const auto split = source.SplitByPlane(normal, offset);
        const Manifold trim = source.TrimByPlane(normal, offset);
        const bool keep = offset < 0;
        for (const auto& [result, full] : {std::make_pair(split.first, keep),
                                           std::make_pair(split.second, !keep),
                                           std::make_pair(trim, keep)}) {
          ASSERT_EQ(result.Status(), Manifold::Error::NoError);
          EXPECT_EQ(result.OriginalID(), -1);
          EXPECT_EQ(result.IsEmpty(), !full);
          EXPECT_DOUBLE_EQ(result.GetPrecision(), source.GetPrecision());
          EXPECT_NEAR(result.Volume(), full ? 8.0 : 0.0, 1e-12);
          if (!full) continue;
          EXPECT_EQ(result.BoundingBox().min, source.BoundingBox().min);
          EXPECT_EQ(result.BoundingBox().max, source.BoundingBox().max);
          EXPECT_DOUBLE_EQ(result.GetEpsilon(), source.GetEpsilon());
          const MeshGL64 output = result.GetMeshGL64();
          EXPECT_EQ(output.vertProperties, input.vertProperties);
          EXPECT_EQ(output.triVerts, input.triVerts);
          EXPECT_EQ(output.mergeFromVert, input.mergeFromVert);
          EXPECT_EQ(output.mergeToVert, input.mergeToVert);
          EXPECT_EQ(output.runOriginalID, input.runOriginalID);
          EXPECT_EQ(output.runIndex, input.runIndex);
          EXPECT_EQ(output.runTransform, runTransform);
          EXPECT_EQ(output.runFlags, input.runFlags);
          EXPECT_EQ(output.faceID, input.faceID);
          EXPECT_EQ(output.halfedgeTangent, input.halfedgeTangent);
          for (const double property : output.vertProperties) {
            EXPECT_TRUE(std::isfinite(property));
          }
        }
      }
    }
    EXPECT_EQ(source.GetMeshGL64().vertProperties, input.vertProperties);
  }
  EXPECT_GT(original.OriginalID(), 0);
}

TEST(Boolean, PlaneAtOrInsideBounds) {
  const Manifold cube = Manifold::Cube(vec3(2.0), true);
  for (const vec3 normal :
       {vec3(1, 0, 0), vec3(-3, 0, 0), vec3(0, 0, 2), vec3(0, 0, -1)}) {
    for (const double offset : {-1.0, -0.25, 0.0, 0.25, 1.0}) {
      SCOPED_TRACE(offset);
      const auto split = cube.SplitByPlane(normal, offset);
      const Manifold trim = cube.TrimByPlane(normal, offset);
      for (const Manifold& result : {split.first, split.second, trim}) {
        EXPECT_EQ(result.Status(), Manifold::Error::NoError);
        EXPECT_TRUE(result.MatchesTriNormals());
        for (const double coordinate : result.GetMeshGL64().vertProperties) {
          EXPECT_TRUE(std::isfinite(coordinate));
        }
      }
      EXPECT_NEAR(split.first.Volume(), 4 * (1 - offset), 1e-12);
      EXPECT_NEAR(split.second.Volume(), 4 * (1 + offset), 1e-12);
      EXPECT_NEAR(trim.Volume(), split.first.Volume(), 1e-12);
    }
  }
}

TEST(Boolean, PlaneNormalNearZ) {
  // Translate along the plane so it still bisects the cube. The tilt matters
  // even though the normalized Z component rounds to 1.
  const vec3 normal(1e-8, 0, 1);
  const Manifold cube = Manifold::Cube(vec3(1), true)
                            .WithPrecision(1e-12)
                            .Translate({1000, 0, -1000 * normal.x});
  for (const vec3 n : {normal, -normal}) {
    const auto split = cube.SplitByPlane(n, 0);
    EXPECT_NEAR(split.first.Volume(), 0.5, 1e-9);
    EXPECT_NEAR(split.second.Volume(), 0.5, 1e-9);
    EXPECT_NEAR(cube.TrimByPlane(n, 0).Volume(), 0.5, 1e-9);
  }
}

// A normal's length does not matter, even when its square would overflow or
// underflow.
TEST(Boolean, PlaneExtremeNormals) {
  const Manifold cube = Manifold::Cube(vec3(2.0), true);
  for (const double scale :
       {std::numeric_limits<double>::denorm_min(), 1e-300, 3e-162, 1e-161,
        1e200, std::numeric_limits<double>::max()}) {
    SCOPED_TRACE(scale);
    const vec3 normal(0, scale, -scale);
    const auto split = cube.SplitByPlane(normal, 0.25);
    const Manifold trim = cube.TrimByPlane(normal, 0.25);
    const Manifold mirrored = cube.Translate({0, 1, 0}).Mirror(normal);
    for (const Manifold& result : {split.first, split.second, trim, mirrored}) {
      EXPECT_EQ(result.Status(), Manifold::Error::NoError);
    }
    const auto unitSplit = cube.SplitByPlane({0, 1, -1}, 0.25);
    EXPECT_NEAR(split.first.Volume(), unitSplit.first.Volume(), 1e-9);
    EXPECT_NEAR(split.second.Volume(), unitSplit.second.Volume(), 1e-9);
    EXPECT_NEAR(trim.Volume(), unitSplit.first.Volume(), 1e-9);
    const Box box = mirrored.BoundingBox();
    const Box unitBox =
        cube.Translate({0, 1, 0}).Mirror({0, 1, -1}).BoundingBox();
    for (int i : {0, 1, 2}) {
      EXPECT_NEAR(box.min[i], unitBox.min[i], 1e-9);
      EXPECT_NEAR(box.max[i], unitBox.max[i], 1e-9);
    }
  }
}

TEST(Boolean, PlaneInvalidArguments) {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  // Empty and lazy inputs check the plane too.
  for (const Manifold& source :
       {Manifold::Cube(),
        Manifold::Cube() + Manifold::Cube().Translate({2, 0, 0}), Manifold(),
        Manifold::Cube().Translate({5, 0, 0}) ^ Manifold::Cube()}) {
    for (const auto& [normal, offset] :
         {std::make_pair(vec3(0.0), -100.0), std::make_pair(vec3(0.0), 0.0),
          std::make_pair(vec3(nan, 0, 0), -100.0),
          std::make_pair(vec3(0, inf, 0), -100.0),
          std::make_pair(vec3(1, 0, 0), nan),
          std::make_pair(vec3(1, 0, 0), inf),
          std::make_pair(vec3(1, 0, 0), -inf)}) {
      const auto split = source.SplitByPlane(normal, offset);
      const Manifold trim = source.TrimByPlane(normal, offset);
      std::vector<Manifold> results = {split.first, split.second, trim};
      if (std::isfinite(offset)) results.push_back(source.Mirror(normal));
      for (const Manifold& result : results) {
        EXPECT_EQ(result.Status(), Manifold::Error::InvalidConstruction);
        EXPECT_TRUE(result.IsEmpty());
      }
    }
  }
}

TEST(Boolean, ConvexConvexMinkowski) {
  double r = 0.1;
  double w = 2.0;
  Manifold sphere = Manifold::Sphere(r, {20});
  Manifold cube = Manifold::Cube({w, w, w});
  Manifold sum = cube.MinkowskiSum(sphere);
  // Analytical volume of rounded cuboid: cube + 6 slabs + 12 quarter-cylinders
  // + 8 sphere octants = w³ + 6w²r + 3πwr² + (4/3)πr³
  double analyticalVolume = w * w * w + 6 * w * w * r + 3 * kPi * w * r * r +
                            (4.0 / 3) * kPi * r * r * r;
  // Analytical surface area: 6 faces + 12 quarter-cylinders + 8 octants
  // = 6w² + 6πwr + 4πr²
  double analyticalArea = 6 * w * w + 6 * kPi * w * r + 4 * kPi * r * r;
  // Discrete sphere approximation differs from analytical by ~1%
  EXPECT_NEAR(sum.Volume(), analyticalVolume, 0.15);
  EXPECT_NEAR(sum.SurfaceArea(), analyticalArea, 0.5);
  EXPECT_EQ(sum.Genus(), 0);

  if (options.exportModels) WriteTestOBJ("minkowski-convex-convex.obj", sum);
}

TEST(Boolean, ConvexConvexMinkowskiDifference) {
  ManifoldParamGuard guard;
  ManifoldParams().processOverlaps = true;

  double r = 0.1;
  double w = 2.0;
  Manifold sphere = Manifold::Sphere(r, {20});
  Manifold cube = Manifold::Cube({w, w, w});
  Manifold difference = cube.MinkowskiDifference(sphere);
  // Analytical volume of eroded cube: (w-2r)³
  double analyticalVolume = (w - 2 * r) * (w - 2 * r) * (w - 2 * r);
  EXPECT_NEAR(difference.Volume(), analyticalVolume, 0.1);
  // Analytical surface area: 6*(w-2r)²
  double analyticalArea = 6 * (w - 2 * r) * (w - 2 * r);
  EXPECT_NEAR(difference.SurfaceArea(), analyticalArea, 0.1);
  EXPECT_EQ(difference.Genus(), 0);

  if (options.exportModels)
    WriteTestOBJ("minkowski-convex-convex-difference.obj", difference);
}

TEST(Boolean, NonConvexConvexMinkowskiSum) {
  ManifoldParamGuard guard;
  ManifoldParams().processOverlaps = true;

  Manifold sphere = Manifold::Sphere(1.2, {20});
  Manifold cube = Manifold::Cube({2.0, 2.0, 2.0}, true);
  Manifold nonConvex = cube - sphere;
  Manifold sum = nonConvex.MinkowskiSum(Manifold::Sphere(0.1, {20}));
  EXPECT_NEAR(sum.Volume(), 4.841, 1e-3);
  EXPECT_NEAR(sum.SurfaceArea(), 34.06, 1e-2);
  EXPECT_EQ(sum.Genus(), 5);

  if (options.exportModels)
    WriteTestOBJ("minkowski-nonconvex-convex-sum.obj", sum);
}

TEST(Boolean, NonConvexConvexMinkowskiDifference) {
  ManifoldParamGuard guard;
  ManifoldParams().processOverlaps = true;

  Manifold sphere = Manifold::Sphere(1.2, {20});
  Manifold cube = Manifold::Cube({2.0, 2.0, 2.0}, true);
  Manifold nonConvex = cube - sphere;
  Manifold difference =
      nonConvex.MinkowskiDifference(Manifold::Sphere(0.05, {20}));
  EXPECT_NEAR(difference.Volume(), 0.778, 1e-3);
  EXPECT_NEAR(difference.SurfaceArea(), 16.70, 1e-2);
  EXPECT_EQ(difference.Genus(), 5);

  if (options.exportModels)
    WriteTestOBJ("minkowski-nonconvex-convex-difference.obj", difference);
}

TEST(Boolean, NonConvexNonConvexMinkowskiSum) {
  Manifold tet = Manifold::Tetrahedron();
  Manifold nonConvex = tet - tet.Rotate(0, 0, 90).Translate(vec3(1));

  Manifold sum = nonConvex.MinkowskiSum(nonConvex.Scale(vec3(0.5)));
  EXPECT_NEAR(sum.Volume(), 8.65625, 1e-5);
  EXPECT_NEAR(sum.SurfaceArea(), 31.17691, 1e-5);
  EXPECT_EQ(sum.Genus(), 0);

  if (options.exportModels)
    WriteTestOBJ("minkowski-nonconvex-nonconvex-sum.obj", sum);
}

TEST(Boolean, NonConvexNonConvexMinkowskiDifference) {
  Manifold tet = Manifold::Tetrahedron();
  Manifold nonConvex = tet - tet.Rotate(0, 0, 90).Translate(vec3(1));

  Manifold difference =
      nonConvex.MinkowskiDifference(nonConvex.Scale(vec3(0.1)));
  EXPECT_NEAR(difference.Volume(), 0.815542, 1e-5);
  EXPECT_NEAR(difference.SurfaceArea(), 6.95045, 1e-5);
  EXPECT_EQ(difference.Genus(), 0);

  if (options.exportModels)
    WriteTestOBJ("minkowski-nonconvex-nonconvex-diff.obj", difference);
}

TEST(Boolean, ConvexNonConvexMinkowskiDifference) {
  const Manifold cube = Manifold::Cube(vec3(10.0), true);
  // For an axis-aligned box, erosion by this symmetric cross has an exact
  // box result determined by the cross's extrema in each coordinate.
  const Manifold cross =
      Manifold::Cube({4, 1, 1}, true) + Manifold::Cube({1, 2, 1}, true);
  for (const double rotation : {0.0, 90.0}) {
    const Manifold cutter = cross.Rotate(0, 0, rotation);
    const vec3 size = rotation == 0.0 ? vec3(6, 8, 9) : vec3(8, 6, 9);
    for (const vec3 offset : {vec3(0.0), vec3(12, -7, 3)}) {
      SCOPED_TRACE(::testing::Message()
                   << "rotation " << rotation << " offset " << offset.x);
      const Manifold input = cube.Translate(offset);
      const Manifold expected = Manifold::Cube(size, true).Translate(offset);
      const Manifold result = input.MinkowskiDifference(cutter);
      ASSERT_EQ(result.Status(), Manifold::Error::NoError);
      EXPECT_NEAR(result.Volume(), expected.Volume(), 1e-8);
      const Manifold missing = expected - result;
      const Manifold excess = result - expected;
      ASSERT_EQ(missing.Status(), Manifold::Error::NoError);
      ASSERT_EQ(excess.Status(), Manifold::Error::NoError);
      EXPECT_TRUE(missing.IsEmpty());
      EXPECT_TRUE(excess.IsEmpty());
      EXPECT_DOUBLE_EQ(input.Volume(), 1000.0);
      EXPECT_DOUBLE_EQ(cutter.Volume(), 5.0);
    }
    // Swapping these operands is not an equivalent operation.
    EXPECT_TRUE(cutter.MinkowskiDifference(cube).IsEmpty());
    // A cutter whose boundary surrounds A must still remove all of A.
    for (const vec3 offset : {vec3(0.0), vec3(-7, 4, 2)}) {
      const Manifold smallCube =
          Manifold::Cube(vec3(1.0), true).Translate(offset);
      const Manifold removed =
          smallCube.MinkowskiDifference(cutter.Scale(vec3(3.0)));
      ASSERT_EQ(removed.Status(), Manifold::Error::NoError);
      EXPECT_TRUE(removed.IsEmpty());
    }
  }

  // The hull equivalence also holds for a convex base with non-axis-aligned
  // faces.
  const Manifold tetrahedron = Manifold::Tetrahedron()
                                   .Scale(vec3(5.0))
                                   .Rotate(17, 23, 11)
                                   .Translate({-7, 3, 2});
  const Manifold cutter = cross.Scale(vec3(0.2));
  const Manifold expected = tetrahedron.MinkowskiDifference(cutter.Hull());
  const Manifold result = tetrahedron.MinkowskiDifference(cutter);
  ASSERT_EQ(expected.Status(), Manifold::Error::NoError);
  ASSERT_EQ(result.Status(), Manifold::Error::NoError);
  EXPECT_FALSE(expected.IsEmpty());
  EXPECT_TRUE((expected - result).IsEmpty());
  EXPECT_TRUE((result - expected).IsEmpty());
}

TEST(Boolean, MinkowskiSumTranslatedComponents) {
  std::vector<std::vector<Box>> inputs = {
      {{{0, 0, 0}, {1, 1, 1}}},
      {{{0, 0, 0}, {2, 1, 1}}, {{0, 0, 0}, {1, 2, 1}}},
      {{{0, 0, 0}, {1, 1, 1}}, {{20, 0, 0}, {21, 1, 1}}},
      {{{10, 0, 0}, {15, 5, 5}}, {{40, 0, 0}, {45, 5, 5}}},
      {{{0, 0, 0}, {3, 1, 1}},
       {{0, 2, 0}, {3, 3, 1}},
       {{0, 1, 0}, {1, 2, 1}},
       {{2, 1, 0}, {3, 2, 1}}},
      {{{0, 0, 0}, {5, 5, 1}},
       {{0, 0, 4}, {5, 5, 5}},
       {{0, 0, 1}, {5, 1, 4}},
       {{0, 4, 1}, {5, 5, 4}},
       {{0, 1, 1}, {1, 4, 4}},
       {{4, 1, 1}, {5, 4, 4}}}};
  // A separate solid nested inside the cavity adds a third surface component.
  inputs.push_back(inputs.back());
  inputs.back().push_back({{2, 2, 2}, {3, 3, 3}});
  const auto makeSolid = [](const std::vector<Box>& boxes) {
    std::vector<Manifold> parts;
    for (const Box& box : boxes)
      parts.push_back(Manifold::Cube(box.Size()).Translate(box.min));
    return Manifold::BatchBoolean(parts, OpType::Add);
  };
  const auto expectSameSolid = [](const Manifold& actual,
                                  const Manifold& expected) {
    ASSERT_EQ(actual.Status(), Manifold::Error::NoError);
    ASSERT_EQ(expected.Status(), Manifold::Error::NoError);
    EXPECT_NEAR(actual.Volume(), expected.Volume(), 1e-8);
    const Manifold excess = actual - expected;
    const Manifold missing = expected - actual;
    ASSERT_EQ(excess.Status(), Manifold::Error::NoError);
    ASSERT_EQ(missing.Status(), Manifold::Error::NoError);
    EXPECT_TRUE(excess.IsEmpty());
    EXPECT_TRUE(missing.IsEmpty());
  };
  // Each pair is also checked in reverse order below.
  for (const ivec2 pair : {ivec2(0, 0), ivec2(1, 0), ivec2(1, 1), ivec2(2, 3),
                           ivec2(4, 1), ivec2(2, 5), ivec2(2, 6)}) {
    SCOPED_TRACE(::testing::Message()
                 << "operands " << pair.x << ", " << pair.y);
    for (const vec3 offset : {vec3(0.0), vec3(10, -7, 3)}) {
      SCOPED_TRACE(::testing::Message() << "offset " << offset.x << ", "
                                        << offset.y << ", " << offset.z);
      const vec3 firstOffset = vec3(2, -3, 1);
      const Manifold first = makeSolid(inputs[pair.x]).Translate(firstOffset);
      const Manifold second = makeSolid(inputs[pair.y]).Translate(offset);
      const Manifold sum = first.MinkowskiSum(second);
      std::vector<Box> sumBoxes;
      for (const Box& a : inputs[pair.x])
        for (const Box& b : inputs[pair.y])
          sumBoxes.push_back({a.min + b.min, a.max + b.max});
      const Manifold expected =
          makeSolid(sumBoxes).Translate(firstOffset + offset);
      expectSameSolid(sum, expected);
      expectSameSolid(second.MinkowskiSum(first), expected);
      expectSameSolid(first, makeSolid(inputs[pair.x]).Translate(firstOffset));
      expectSameSolid(second, makeSolid(inputs[pair.y]).Translate(offset));
    }
  }
}

TEST(Boolean, MinkowskiSumThinParts) {
  // Parts thinner than epsilon become thick when they are swept.
  const auto fine = [](vec3 size) {
    return Manifold::Cube(size).WithPrecision(kMinRelativePrecision);
  };
  const Manifold cube = fine(vec3(1.0));
  const Manifold fin = fine({3, 1, 1e-8}).Translate({0, 0, 0.5});
  const Manifold finned = (cube + fin).WithPrecision(1e-6);
  ASSERT_NEAR(finned.BoundingBox().max.x, 3, 1e-12);
  // Joined on both sides, so all of its verts are on something thicker.
  const Manifold web =
      (cube + fin + cube.Translate({2, 0, 0})).WithPrecision(1e-6);

  const Manifold box = Manifold::Cube(vec3(0.5));
  const double cubeVolume = 1.5 * 1.5 * 1.5;
  for (const Manifold& sum :
       {finned.MinkowskiSum(box), box.MinkowskiSum(finned)})
    EXPECT_NEAR(sum.Volume(), cubeVolume + 2 * 1.5 * 0.5, 1e-6);
  EXPECT_NEAR(web.MinkowskiSum(box).Volume(), 2 * cubeVolume + 0.5 * 1.5 * 0.5,
              1e-6);
  // Two thin parts can have a thick sum too. All of these extend from y = 0 to
  // 2, so add up the areas that each pair of parts adds in the XZ plane.
  const Manifold post = (cube + fine({1e-8, 1, 3})).WithPrecision(1e-6);
  const double area = 2 * 2 + 2 * 1 + 1 * 2 + (1 * 0.5 + 2 * 1.5);
  EXPECT_NEAR(finned.MinkowskiSum(post).Volume(), 2 * area, 1e-6);
}

// The steps of the convolution run in parallel, which must not show.
TEST(Boolean, MinkowskiSumDeterministic) {
  const Manifold ball = Manifold::Sphere(1, {32});
  const Manifold bowl = ball - ball.Translate({0, 0, 0.5});
  const Manifold tool = bowl.Scale(vec3(0.3)).Rotate(20, 30, 40);
  const MeshGL64 first = bowl.MinkowskiSum(tool).GetMeshGL64();
  EXPECT_GT(first.NumTri(), 1000);
  for (int i = 0; i < 5; ++i) {
    const MeshGL64 again = bowl.MinkowskiSum(tool).GetMeshGL64();
    EXPECT_EQ(first.vertProperties, again.vertProperties);
    EXPECT_EQ(first.triVerts, again.triVerts);
  }
}

// Most facets of these are deep inside, where they meet thousands of others.
TEST(Boolean, MinkowskiSumDeepBowls) {
  const Manifold ball = Manifold::Sphere(1, {48});
  const Manifold bowl = ball - ball.Translate({0, 0, 0.5});
  for (const vec3 angle : {vec3(180, 0, 0), vec3(31, 47, 13)}) {
    const Manifold tool = bowl.Rotate(angle.x, angle.y, angle.z);
    const Manifold sum = bowl.MinkowskiSum(tool);
    EXPECT_EQ(sum.Genus(), 0);
    // A point is in the sum if the mirrored tool touches the part from there.
    const Manifold mirrored = tool.Scale(vec3(-1.0));
    std::vector<vec3> points;
    for (int i = 0; i < 64; ++i)
      points.push_back(vec3(i % 4, i / 4 % 4, i / 16) * 1.1 - 1.7);
    const std::vector<int> winding = sum.WindingNumber(points);
    for (size_t i = 0; i < points.size(); ++i)
      EXPECT_EQ(winding[i], !(bowl ^ mirrored.Translate(points[i])).IsEmpty());
  }
}

// Many facets are in the same plane as the surface, but not inside.
TEST(Boolean, MinkowskiSumFlatFaces) {
  const Manifold ball = Manifold::Sphere(0.4, {16});
  const Manifold part =
      (Manifold::Cube({2, 2, 1}, true) - ball.Translate({0.5, 0.5, 0.5}) -
       ball.Translate({-0.5, -0.5, 0.5}))
          .Refine(2);
  const Manifold tool = part.Rotate(180);
  EXPECT_NEAR(part.MinkowskiSum(tool).Volume(), 32, 1e-9);
  EXPECT_NEAR(tool.MinkowskiSum(part).Volume(), 32, 1e-9);
}

// Grows and shrinks random blocks by boxes that often just close a gap. When
// rounding pulls the two sides of one apart, that leaves two faces on top of
// each other, which only the area shows.
TEST(Boolean, MinkowskiClosesGaps) {
  constexpr int kSize = 36;
  using Grid = std::vector<char>;
  const auto at = [&](ivec3 p) { return p.x + kSize * (p.y + kSize * p.z); };
  const auto forEach = [&](auto f) {
    for (int z = 0; z < kSize; ++z)
      for (int y = 0; y < kSize; ++y)
        for (int x = 0; x < kSize; ++x) f(ivec3(x, y, z));
  };
  // Every cell also fills those from lo to hi of it.
  const auto grow = [&](Grid grid, ivec3 lo, ivec3 hi) {
    for (const int axis : {0, 1, 2}) {
      const Grid old = grid;
      forEach([&](ivec3 p) {
        if (!old[at(p)]) return;
        for (int i = lo[axis]; i <= hi[axis]; ++i) {
          ivec3 q = p;
          q[axis] += i;
          if (q[axis] >= 0 && q[axis] < kSize) grid[at(q)] = true;
        }
      });
    }
    return grid;
  };
  const auto invert = [](Grid grid) {
    for (char& isFull : grid) isFull = !isFull;
    return grid;
  };

  const auto scaled = [](Manifold m) { return m.Scale(vec3(0.1)); };
  const auto turned = [](Manifold m) { return m.Rotate(31, 47, 13); };
  const auto rounded = [](Manifold m) {
    return Manifold(m.Scale(vec3(0.1)).GetMeshGL());
  };
  const std::vector<std::pair<std::function<Manifold(Manifold)>, double>>
      frames = {{scaled, 0.1}, {turned, 1}, {rounded, 0.1}};

  std::mt19937 rng(1);
  const auto random = [&](int n) { return static_cast<int>(rng() % n); };
  for (int shape = 0; shape < 24; ++shape) {
    Grid grid(kSize * kSize * kSize, false);
    std::vector<Manifold> blocks;
    for (int i = 0; i < 27; ++i) {
      if (random(3) == 0) continue;
      const ivec3 corner = 4 * ivec3(i % 3, i / 3 % 3, i / 9) + 12;
      blocks.push_back(Manifold::Cube(vec3(4)).Translate(vec3(corner)));
      grid[at(corner)] = true;
    }
    grid = grow(grid, ivec3(0), ivec3(3));
    const Manifold start = Manifold::BatchBoolean(blocks, OpType::Add);
    std::vector<Manifold> parts;
    for (const auto& frame : frames) parts.push_back(frame.first(start));

    for (int step = 0; step < 3; ++step) {
      const ivec3 lo(-random(3), -random(3), -random(3));
      const ivec3 hi(1 + random(2), 1 + random(2), 1 + random(2));
      const bool isSum = random(2) == 0;
      grid = isSum ? grow(grid, lo, hi) : invert(grow(invert(grid), lo, hi));
      double volume = 0, area = 0;
      forEach([&](ivec3 p) {
        volume += grid[at(p)];
        for (const int axis : {0, 1, 2}) {
          ivec3 q = p;
          if (++q[axis] < kSize) area += grid[at(p)] != grid[at(q)];
        }
      });
      if (volume == 0) break;
      const Manifold tool = Manifold::Cube(vec3(hi - lo)).Translate(vec3(lo));
      for (size_t i = 0; i < frames.size(); ++i) {
        const Manifold frameTool = frames[i].first(tool);
        parts[i] = isSum ? parts[i].MinkowskiSum(frameTool)
                         : parts[i].MinkowskiDifference(frameTool);
        const double unit = frames[i].second;
        EXPECT_NEAR(parts[i].Volume() / std::pow(unit, 3), volume, 1e-3);
        EXPECT_NEAR(parts[i].SurfaceArea() / std::pow(unit, 2), area, 1e-3)
            << "shape " << shape << " step " << step << " frame " << i;
      }
    }
  }
}

// Where planes of the sum cross at a point that is also a corner of it,
// rounding must not leave two verts.
TEST(Boolean, MinkowskiSumMergesVerts) {
  using Points = std::vector<vec3>;
  const std::vector<std::pair<Points, Points>> parts = {
      {{{4, 2, 2}, {1, 0, 9}, {1, 4, 8}, {3, 9, 0}},
       {{1, 10, 9}, {7, 9, 1}, {7, 10, 6}, {9, 8, 5}}},
      {{{2, 4, 3}, {3, 0, 2}, {4, 4, 7}, {8, 6, 2}},
       {{1, 9, 5}, {3, 7, 7}, {9, 9, 1}, {8, 7, 8}}},
      {{{2, 3, 9}, {1, 9, 4}, {0, 8, 5}, {3, 6, 10}},
       {{1, 5, 4}, {7, 2, 0}, {9, 7, 10}, {7, 10, 6}}}};
  for (const auto& [first, second] : parts) {
    const MeshGL64 sum = (Manifold::Hull(first) + Manifold::Hull(second))
                             .MinkowskiSum(Manifold::Cube(vec3(2), true))
                             .GetMeshGL64();
    double shortest = std::numeric_limits<double>::infinity();
    for (size_t tri = 0; tri < sum.NumTri(); ++tri) {
      const auto v = sum.GetTriVerts(tri);
      for (const int i : {0, 1, 2})
        shortest = std::min(
            shortest,
            la::distance(sum.GetVertPos(v[i]), sum.GetVertPos(v[(i + 1) % 3])));
    }
    EXPECT_GT(shortest, 1e-3);
  }
}

// The test point next to an edge has to end up in the same cell, also at sharp
// edges and where edges of the tool come to lie right next to it. Otherwise the
// cavity gets lost.
TEST(Boolean, MinkowskiSumKeepsCavity) {
  const Manifold box = Manifold::Cube(vec3(16), true);
  // Both tools leave a cavity of half the size.
  const auto check = [&box](const Manifold& cavity, const Manifold& tool) {
    const Manifold sum = (box - cavity).MinkowskiSum(tool);
    EXPECT_EQ(sum.Genus(), -1);
    EXPECT_NEAR(sum.Volume(),
                box.MinkowskiSum(tool).Volume() - cavity.Volume() / 8, 1e-3);
  };
  const Manifold sharp = Manifold::Hull(
      std::vector<vec3>{{1, -4, -3}, {-2, 4, -2}, {-4, -4, 0}, {0, 2, 3}});
  check(sharp, sharp.Scale(vec3(-0.5)));

  const Manifold tet = Manifold::Hull(
      std::vector<vec3>{{-2, -4, -1}, {-1, 0, 3}, {3, -3, -1}, {-1, 4, 1}});
  const Manifold tool = tet.Scale(vec3(-0.5)) ^ Manifold::Cube(vec3(2), true);
  check(tet, tool);
}

// A tool larger than a hole touches the part all around it, so the convolution
// winds zero times around points that are in the sum.
TEST(Boolean, MinkowskiSumHoles) {
  const auto box = [](double size) { return Manifold::Cube(vec3(size), true); };
  const auto plate = [](int numX, int numY) {
    std::vector<Manifold> holes;
    for (int i = 0; i < numX; ++i)
      for (int j = 0; j < numY; ++j)
        holes.push_back(Manifold::Cube({1, 1, 3}, true)
                            .Translate({2 * i + 1.5, 2 * j + 1.5, 0.5}));
    return Manifold::Cube({2.0 * numX + 1, 2.0 * numY + 1, 1}) -
           Manifold::BatchBoolean(holes, OpType::Add);
  };
  const auto expectSum = [](const Manifold& a, const Manifold& b, double volume,
                            int genus) {
    for (const vec3 angle : {vec3(0.0), vec3(10, 20, 30)}) {
      const Manifold first = a.Rotate(angle.x, angle.y, angle.z);
      const Manifold second = b.Rotate(angle.x, angle.y, angle.z);
      for (const Manifold& sum :
           {first.MinkowskiSum(second), second.MinkowskiSum(first)}) {
        EXPECT_EQ(sum.Status(), Manifold::Error::NoError);
        EXPECT_NEAR(sum.Volume(), volume, 1e-10 * volume);
        EXPECT_EQ(sum.Genus(), genus);
        EXPECT_EQ(sum.Decompose().size(), 1u);
      }
    }
  };
  const Manifold ring = plate(1, 1);
  const Manifold holes = plate(3, 2);
  expectSum(ring, box(0.5), 1.5 * (3.5 * 3.5 - 0.25), 1);
  expectSum(ring, box(1), 2 * 4 * 4, 0);
  expectSum(ring, box(5), 6 * 8 * 8, 0);
  expectSum(holes, box(0.5), 1.5 * (7.5 * 5.5 - 6 * 0.25), 6);
  expectSum(holes, box(1.5), 2.5 * 8.5 * 6.5, 0);
  expectSum(holes, box(9), 10 * 16 * 14, 0);
  // Both have holes.
  expectSum(ring, ring, 2 * 6 * 6, 0);
  expectSum(holes, ring, 2 * 10 * 8, 0);
  expectSum(ring.Scale(vec3(4.0)), ring.Scale(vec3(0.5)),
            4.5 * (13.5 * 13.5 - 2.5 * 2.5), 1);

  // The same with a round hole.
  const Manifold torus =
      Manifold::Revolve({{{4, 0}, {3, 1}, {2, 0}, {3, -1}}}, {32});
  EXPECT_EQ(torus.MinkowskiSum(Manifold::Sphere(1.5, {24})).Genus(), 1);
  const Manifold filled = torus.MinkowskiSum(Manifold::Sphere(2.5, {24}));
  EXPECT_EQ(filled.Genus(), 0);
  EXPECT_EQ(filled.WindingNumber({vec3(0.0)})[0], 1);
}

// Each point of the result is a point of the first solid plus one of the other.
// It has the properties of the former, so if they are the position, what is
// left has to be on the other.
TEST(Boolean, MinkowskiKeepsProperties) {
  const Manifold box = Manifold::Cube(vec3(2.0), true);
  const Manifold hollow = box - Manifold::Cube(vec3(1.0), true);
  const auto setPos = [](double* prop, vec3 pos, const double*) {
    for (int i : {0, 1, 2}) prop[i] = pos[i];
    prop[3] = 0.3;
  };
  const Manifold tool = Manifold::Cube(vec3(0.2), true);
  const auto turn = [](const Manifold& m, double x) {
    const quat q = la::rotation_quat(la::normalize(vec3(1, 2, 3)), x);
    return m.Transform(mat3x4(la::qmat(q), vec3(0.0)));
  };
  for (const Manifold& shape : {box, hollow})
    for (const double angle : {0.0, 0.7}) {
      // The other's properties are dropped.
      const Manifold a = turn(shape.SetProperties(4, setPos), angle);
      const Manifold b = turn(tool.SetProperties(7, nullptr), angle);
      for (const bool isSum : {true, false}) {
        const auto run = [&](const Manifold& first) {
          return isSum ? first.MinkowskiSum(b) : first.MinkowskiDifference(b);
        };
        const Manifold result = run(a);
        EXPECT_NEAR(result.Volume(), run(turn(shape, angle)).Volume(), 1e-9);
        const MeshGL64 mesh = turn(result, -angle).GetMeshGL64();
        ASSERT_EQ(mesh.numProp, 7u);
        for (size_t tri = 0; tri < mesh.NumTri(); ++tri) {
          vec3 pos[4] = {}, prop[4] = {};
          for (int i : {0, 1, 2}) {
            const double* v =
                &mesh.vertProperties[mesh.triVerts[3 * tri + i] * 7];
            pos[i] = {v[0], v[1], v[2]};
            prop[i] = {v[3], v[4], v[5]};
            pos[3] += pos[i] / 3.0;
            prop[3] += prop[i] / 3.0;
            EXPECT_EQ(v[6], 0.3);
          }
          for (int i : {0, 1, 2, 3}) {
            const double size = la::maxelem(la::abs(prop[i]));
            EXPECT_NEAR(size, size < 0.75 ? 0.5 : 1, 1e-9);
            EXPECT_NEAR(la::maxelem(la::abs(pos[i] - prop[i])), 0.1, 1e-9);
          }
        }
      }
    }
}

// Rays through a vert of one part go exactly through edges of others.
TEST(Boolean, MinkowskiSumAlignedParts) {
  const Manifold box = Manifold::Cube(vec3(0.5));
  for (const vec3 angle :
       {vec3(0.0), vec3(90, 0, 0), vec3(180, 0, 0), vec3(0, 90, 0),
        vec3(0, 180, 0), vec3(0, 0, 90), vec3(0, 0, 180)}) {
    std::vector<Manifold> parts;
    for (int i = 0; i < 4; ++i)
      parts.push_back(
          Manifold::Cube({7.0 - 2 * i, 1, 1}).Translate({1.0 * i, 0, 2.0 * i}));
    const Manifold tower = Manifold::BatchBoolean(parts, OpType::Add)
                               .Rotate(angle.x, angle.y, angle.z);
    const Manifold sum = tower.MinkowskiSum(box);
    EXPECT_EQ(sum.Decompose().size(), 4u);
    double volume = 0;
    for (const Manifold& part : tower.Decompose()) {
      const vec3 size = part.BoundingBox().Size() + 0.5;
      volume += size.x * size.y * size.z;
    }
    EXPECT_NEAR(sum.Volume(), volume, 1e-9);
  }
}

// Three towers come out of a floor and touch in one point of it, so that a face
// of the floor gets there three times.
TEST(Boolean, MinkowskiSumTouchingTowers) {
  const Manifold tower =
      Manifold::Hull({{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {1, 1, 4}});
  const Manifold floor = Manifold::Cube({64, 64, 8}).Translate({-20, -40, -9});
  // At the height of the new floor each tower is a triangle of size 5.
  const std::vector<Manifold> parts = {
      floor, tower, tower.Translate({-5, 0, 0}), tower.Translate({0, -5, 0})};
  const Manifold sum =
      Manifold::BatchBoolean(parts, OpType::Add).MinkowskiSum(tower);
  std::vector<Manifold> sums;
  for (const Manifold& part : parts) sums.push_back(part.MinkowskiSum(tower));
  EXPECT_NEAR(sum.Volume(), Manifold::BatchBoolean(sums, OpType::Add).Volume(),
              1e-9);
  EXPECT_EQ(sum.Decompose().size(), 1u);
  EXPECT_EQ(sum.Genus(), 0);
}

// Verts that should be on an edge can be a bit off it once everything is
// turned, which makes thin triangles. Their normals still have to be right.
TEST(Boolean, MinkowskiSumTurned) {
  const auto check = [](const Manifold& sum, double volume) {
    EXPECT_EQ(sum.Status(), Manifold::Error::NoError);
    EXPECT_NEAR(sum.Volume(), volume, 1e-9);
    EXPECT_TRUE(sum.MatchesTriNormals());
  };
  // Both are convex.
  for (int i = 1; i <= 60; ++i) {
    SCOPED_TRACE(i);
    const auto turned = [i](vec3 size) {
      return Manifold::Cube(size).Rotate(10 * i, 20 * i, 30 * i);
    };
    check(turned({2, 1, 1}).MinkowskiSum(turned({1, 1, 1})), 3 * 2 * 2);
  }
  // The sums of the two boxes of the first solid touch each other.
  const struct {
    double degrees;
    vec3 size0, size1, position1, other;
    double volume;
  } cases[] = {
      {280, {1, 1, 3}, {1, 1, 1}, {2, 0, 2}, {1, 2, 1}, 24 + 12},
      {140, {2, 2, 1}, {1, 1, 2}, {3, 0, 2}, {1, 2, 1}, 24 + 18},
      {120, {2, 1, 1}, {1, 1, 1}, {2, 0, 2}, {1, 3, 1}, 24 + 16},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.degrees);
    const mat3x4 turn(la::qmat(la::rotation_quat(la::normalize(vec3(1, 2, 3)),
                                                 radians(c.degrees))),
                      vec3(0.0));
    const Manifold boxes = Manifold::Cube(c.size0) +
                           Manifold::Cube(c.size1).Translate(c.position1);
    check(boxes.Transform(turn).MinkowskiSum(
              Manifold::Cube(c.other).Transform(turn)),
          c.volume);
  }
}

TEST(Boolean, MinkowskiSumThinCavity) {
  const Manifold hollow =
      Manifold::Cube(vec3(3.0), true).WithPrecision(kMinRelativePrecision) -
      Manifold::Cube({1, 1, 0.5 + 1e-8}, true);
  const Manifold sum = hollow.MinkowskiSum(Manifold::Cube(vec3(0.5), true));
  EXPECT_EQ(sum.Decompose().size(), 1u);
  EXPECT_EQ(sum.Genus(), -1);
  EXPECT_NEAR(sum.Volume(), 3.5 * 3.5 * 3.5 - 0.25e-8, 1e-12);
}

TEST(Boolean, MinkowskiSumTinyTool) {
  // Even a tool below the precision must not lose a self-crossing part.
  const Manifold cube = Manifold::Cube(vec3(1.0));
  MeshGL64 mesh = cube.GetMeshGL64();
  const size_t numVert = mesh.NumVert();
  const std::vector<uint64_t> triVerts = mesh.triVerts;
  for (size_t v = 0; v < numVert; ++v)
    for (int i : {0, 1, 2})
      mesh.vertProperties.push_back(mesh.vertProperties[v * mesh.numProp + i] +
                                    0.5);
  for (const uint64_t v : triVerts) mesh.triVerts.push_back(v + numVert);
  mesh.runIndex.clear();
  mesh.runOriginalID.clear();
  mesh.runTransform.clear();
  mesh.faceID.clear();
  const Manifold crossing(mesh);
  ASSERT_EQ(crossing.Status(), Manifold::Error::NoError);
  for (const double size : {1e-9, 1e-15, 1e-20})
    EXPECT_NEAR(crossing.MinkowskiSum(cube.Scale(vec3(size))).Volume(), 1.875,
                1e-7);
}

// The faces of the tool are tilted by next to nothing against those of the
// part, so the result is full of facets that lie almost on top of each other.
TEST(Boolean, MinkowskiDifferenceAlmostCoplanar) {
  const auto block = [](vec3 size, vec3 corner) {
    return Manifold::Cube(size).Translate(corner);
  };
  const Manifold part =
      block({1.5, 0.5, 1.5}, {-1.5, 1, 0.5}) + block({1, 2, 1}, {-1, 1.5, 1});
  const Manifold tool = block({0.25, 0.5, 0.75}, {-0.75, 0, -0.25}) +
                        block({0.25, 0.25, 0.25}, {0.75, 0, 0}) +
                        block({0.25, 1, 0.5}, {-0.25, 0.75, -0.75});
  const double volume = part.MinkowskiDifference(tool).Volume();
  EXPECT_NEAR(volume, 0.328125, 1e-9);
  for (int i = 0; i < 100; ++i) {
    const vec3 angles(37 * i, 101 * i, 59 * i);
    const Manifold result =
        part.Rotate(angles.x, angles.y, angles.z)
            .MinkowskiDifference(tool.Rotate(angles.x, angles.y, angles.z)
                                     .Rotate(-9e-11, -4e-11));
    EXPECT_NEAR(result.Volume(), volume, 1e-6) << i;
  }
}

TEST(Boolean, MinkowskiDifferenceEnclosingNonConvexCutter) {
  const Manifold smallBase =
      Manifold::Cube(vec3(1.0), true) +
      Manifold::Cube(vec3(0.5)).Translate({0.25, 0.25, 0.25});
  const Manifold cutter =
      (Manifold::Cube({4, 1, 1}, true) + Manifold::Cube({1, 2, 1}, true))
          .Scale(vec3(3.0));
  // The cutter cannot fit in either component, although the disconnected
  // base's overall bounding box is larger than the cutter in every axis.
  const Manifold disconnected =
      smallBase.Translate(vec3(-10.0)) + smallBase.Translate(vec3(10.0));
  for (const Manifold& base : {smallBase, disconnected}) {
    for (const vec3 offset : {vec3(0.0), vec3(12, -7, 3)}) {
      const Manifold input = base.Translate(offset);
      const Manifold result = input.MinkowskiDifference(cutter);
      ASSERT_EQ(result.Status(), Manifold::Error::NoError);
      EXPECT_TRUE(result.IsEmpty());
      EXPECT_DOUBLE_EQ(result.Volume(), 0.0);
      EXPECT_NEAR(input.Volume(), base.Volume(), 1e-12);
    }
  }
}

TEST(Boolean, MinkowskiDifferenceDistributesOverCutterUnion) {
  const Manifold first = Manifold::Cube({1, 0.25, 0.25}, true);
  const Manifold second = Manifold::Cube({0.25, 0.5, 0.25}, true);
  const Manifold solid = Manifold::Cube(vec3(4.0), true) +
                         Manifold::Cube(vec3(2.0), true).Translate(vec3(2.0));
  const Manifold hollow =
      Manifold::Cube(vec3(6.0), true) - Manifold::Cube(vec3(2.0), true);
  for (const Manifold& shape : {solid, hollow}) {
    const Manifold base = shape.SetProperties(2, nullptr);
    for (const vec3 offset : {vec3(0.0), vec3(0.125, -0.0625, 0.03125)}) {
      const Manifold cutter =
          (first + second).Translate(offset).SetProperties(5, nullptr);
      // Sweeping a union of cutters is the union of their sweeps. Convex
      // cutter calls use the separate per-face/all-vertices hull path.
      const Manifold expected =
          base.MinkowskiDifference(first.Translate(offset)) ^
          base.MinkowskiDifference(second.Translate(offset));
      const Manifold actual = base.MinkowskiDifference(cutter);
      ASSERT_EQ(expected.Status(), Manifold::Error::NoError);
      ASSERT_EQ(actual.Status(), Manifold::Error::NoError);
      ASSERT_FALSE(expected.IsEmpty());
      EXPECT_NEAR(actual.Volume(), expected.Volume(), 1e-8);
      EXPECT_TRUE((actual - expected).IsEmpty());
      EXPECT_TRUE((expected - actual).IsEmpty());
      EXPECT_EQ(actual.NumProp(), expected.NumProp());
      EXPECT_EQ(actual.NumProp(), 2);
      EXPECT_EQ(cutter.NumProp(), 5);
    }
  }
}

TEST(Boolean, MinkowskiDifferenceEmptyBase) {
  const Manifold cube = Manifold::Cube();
  const Manifold cross =
      Manifold::Cube({4, 1, 1}, true) + Manifold::Cube({1, 2, 1}, true);
  const Manifold components = cube + cube.Translate({4, 0, 0});
  const std::vector<Manifold> bases = {
      Manifold(), cube - cube,
      (cube - cube).Translate({3, -2, 5}).Rotate(30, 45, 60),
      Manifold().SetProperties(2, nullptr).AsOriginal()};
  const std::vector<Manifold> cutters = {cube, cross, components, Manifold()};
  for (size_t i = 0; i < bases.size(); ++i) {
    ASSERT_TRUE(bases[i].IsEmpty());
    for (size_t j = 0; j < cutters.size(); ++j) {
      SCOPED_TRACE(::testing::Message() << "base " << i << ", cutter " << j);
      const Manifold result = bases[i].MinkowskiDifference(cutters[j]);
      EXPECT_EQ(result.Status(), Manifold::Error::NoError);
      EXPECT_TRUE(result.IsEmpty());
      EXPECT_EQ(result.NumVert(), 0);
      EXPECT_EQ(result.NumTri(), 0);
      EXPECT_EQ(result.Volume(), 0);
      EXPECT_EQ(result.NumProp(), bases[i].NumProp());
      EXPECT_EQ(result.OriginalID(), bases[i].OriginalID());
    }
  }
}

namespace {
mat3x4 Pose(double angle, double scale, vec3 position) {
  const double c = scale * std::cos(angle), s = scale * std::sin(angle);
  return {{c, s, 0}, {-s, c, 0}, {0, 0, scale}, position};
}
}  // namespace

TEST(Boolean, SweepLine) {
  // A U moves along its channel, and then across it.
  const Manifold tool = Manifold::Cube({3, 1, 2}) -
                        Manifold::Cube({1, 1, 1}).Translate({1, 0, 1});
  EXPECT_NEAR(
      tool.Sweep({Pose(0, 1, vec3(0.0)), Pose(0, 1, {0, 4, 0})}).Volume(),
      5 * 5, 1e-9);
  EXPECT_NEAR(
      tool.Sweep({Pose(0, 1, vec3(0.0)), Pose(0, 1, {4, 0, 0})}).Volume(),
      7 * 2, 1e-9);
  EXPECT_NEAR(tool.Sweep({Pose(0, 1, vec3(0.0))}).Volume(), 5, 1e-9);
  EXPECT_TRUE(tool.Sweep({}).IsEmpty());
}

TEST(Boolean, SweepTurn) {
  // A bar that turns around its center makes a disk, but less than a full turn
  // leaves two notches. All poses cross each other in one spot.
  const int n = 180;
  const Manifold bar = Manifold::Cube({2, 0.1, 0.5}, true);
  std::vector<mat3x4> path;
  for (int i = 0; i <= n; ++i) path.push_back(Pose(kPi * i / n, 1, vec3(0.0)));
  const Manifold disk = bar.Sweep(path);
  EXPECT_EQ(disk.Genus(), 0);
  EXPECT_NEAR(disk.Volume(), kPi * (1 + 0.05 * 0.05) * 0.5, 1e-3);
  path.resize(n / 2);
  EXPECT_LT(bar.Sweep(path).Volume(), 0.6 * disk.Volume());

  // Away from its center it makes a ring.
  path.clear();
  for (int i = 0; i <= n; ++i)
    path.push_back(Pose(
        2 * kPi * i / n, 1,
        {3 * std::cos(2 * kPi * i / n), 3 * std::sin(2 * kPi * i / n), 0}));
  const Manifold ring = bar.Sweep(path);
  EXPECT_EQ(ring.Genus(), 1);
  EXPECT_NEAR(ring.Volume(), kPi * (4 * 4 - 2 * 2) * 0.5, 0.1);
}

// There and back right beside its own track leaves no gap in between, however
// the coordinates are rounded.
TEST(Boolean, SweepClosesGaps) {
  for (int i = 0; i < 50; ++i) {
    const double length = 3 + 0.1 * i, width = 1 + 0.03 * i;
    const mat3 turn =
        la::qmat(la::rotation_quat(la::normalize(vec3(1, 2, 3)), 0.1 * i));
    const vec3 start = vec3(0.7, 0.3, 0.1) * static_cast<double>(i);
    std::vector<mat3x4> path;
    for (const vec3 to : {vec3(0.0), vec3(length, 0, 0), vec3(length, width, 0),
                          vec3(0, width, 0)})
      path.push_back(mat3x4(mat3(la::identity), start + turn * to));
    const Manifold sweep = Manifold::Cube({1, width, 1})
                               .Transform(mat3x4(turn, vec3(0.0)))
                               .Sweep(path);
    const double x = length + 1, y = 2 * width;
    EXPECT_NEAR(sweep.Volume(), x * y, 1e-9);
    EXPECT_NEAR(sweep.SurfaceArea(), 2 * (x * y + x + y), 1e-9);
  }
}

// All kinds of loops close if they end with their first pose. A cross-section
// has no thickness that could hide a gap from rounding.
TEST(Boolean, SweepClosesLoops) {
  const Polygons section = {
      {{-0.4, -0.3}, {0.4, -0.3}, {0.4, 0.3}, {-0.4, 0.3}},
      {{-0.2, -0.1}, {-0.2, 0.1}, {0.2, 0.1}, {0.2, -0.1}}};
  const Manifold solid = Manifold::Extrude(section, 0.1);
  for (int i = 0; i < 50; ++i) {
    SCOPED_TRACE(i);
    const mat3x4 turn(mat3(la::qmat(la::rotation_quat(
                          la::normalize(vec3(1, 2, 3)), 0.1 * i))),
                      vec3(0.7, 0.3, 0.1) * static_cast<double>(i));
    const int n = 6 + i;
    // The section also turns, half around if i is odd.
    const double twist = i % 2 == 0 ? 0 : kPi;
    std::vector<mat3x4> path;
    for (int j = 0; j <= n; ++j) {
      const double a = 2 * kPi * j / n, b = twist * j / n;
      const vec3 out(std::cos(a), std::sin(a), 0), up(0, 0, 1);
      const vec3 x = std::cos(b) * out + std::sin(b) * up;
      const vec3 y = std::cos(b) * up - std::sin(b) * out;
      path.push_back(turn * Mat4(mat3x4(x, y, la::cross(x, y), 2.0 * out)));
    }
    const Manifold ring = Manifold::Sweep(section, path);
    // It's a tube, so its surface is two rings.
    EXPECT_EQ(ring.Genus(), 1);
    EXPECT_EQ(solid.Sweep(path).Genus(), 1);
    if (twist == 0) {
      EXPECT_NEAR(ring.Volume(), n * std::sin(2 * kPi / n) * 2 * 0.4, 1e-9);
      EXPECT_EQ(ring.NumTri(), 16 * n);
    }
  }
}

// A circle that goes around in a circle
TEST(Boolean, SweepMatchesRevolve) {
  const int numSide = 32;
  const int numStep = 48;
  const double radius = 2;
  SimplePolygon circle, moved;
  for (int i = 0; i < numSide; ++i) {
    const double a = 360.0 * i / numSide;
    circle.push_back(0.7 * vec2(cosd(a), sind(a)));
    moved.push_back(circle.back() + vec2(radius, 0));
  }
  std::vector<mat3x4> path;
  for (int i = 0; i <= numStep; ++i) {
    const double a = 360.0 * i / numStep;
    const vec3 out(cosd(a), sind(a), 0), up(0, 0, 1);
    path.push_back({out, up, la::cross(out, up), radius * out});
  }
  const Manifold sweep = Manifold::Sweep({circle}, path);
  const Manifold torus = Manifold::Revolve({moved}, {numStep});
  EXPECT_EQ(sweep.Genus(), 1);
  EXPECT_EQ(sweep.NumTri(), torus.NumTri());
  EXPECT_NEAR(sweep.Volume(), torus.Volume(), 1e-12);
  EXPECT_NEAR(sweep.SurfaceArea(), torus.SurfaceArea(), 1e-12);
  const MeshGL64 a = sweep.GetMeshGL64();
  const MeshGL64 b = torus.GetMeshGL64();
  ASSERT_EQ(a.NumVert(), b.NumVert());
  for (size_t i = 0; i < a.NumVert(); ++i) {
    double least = std::numeric_limits<double>::infinity();
    for (size_t j = 0; j < b.NumVert(); ++j)
      least = std::min(least, la::length(a.GetVertPos(i) - b.GetVertPos(j)));
    EXPECT_LT(least, 1e-12);
  }
}

TEST(Boolean, SweepCrossSection) {
  const Polygons square = {{{0, 0}, {1, 0}, {1, 1}, {0, 1}}};
  const auto sweep = [&](const std::vector<vec3>& path) {
    std::vector<mat3x4> poses;
    for (const vec3& p : path) poses.push_back(mat3x4(mat3(la::identity), p));
    return Manifold::Sweep(square, poses);
  };
  const vec3 low(0.0), high(0, 0, 2);
  EXPECT_NEAR(sweep({low, high}).Volume(), 2, 1e-12);
  EXPECT_NEAR(sweep({high, low}).Volume(), 2, 1e-12);
  // Where it stays in its plane, there's nothing.
  EXPECT_TRUE(sweep({}).IsEmpty());
  EXPECT_TRUE(sweep({low}).IsEmpty());
  EXPECT_TRUE(sweep({low, {3, 1, 0}}).IsEmpty());
  const Manifold two = sweep({low, high, {3, 0, 2}, {3, 0, 0}});
  EXPECT_EQ(two.Decompose().size(), 2);
  EXPECT_NEAR(two.SurfaceArea(), 20, 1e-12);

  mat3x4 invalid(mat3(la::identity), low);
  invalid[1].x = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(Manifold::Sweep(square, {invalid}).Status(),
            Manifold::Error::InvalidConstruction);
}

// A disc that turns in place makes two quarters of a ball. No pose may stay
// inside of them as a cut.
TEST(Boolean, SweepCrossSectionInPlace) {
  SimplePolygon disc;
  for (int i = 0; i < 32; ++i)
    disc.push_back({cosd(360.0 * i / 32), sind(360.0 * i / 32)});
  std::vector<mat3x4> path;
  for (int i = 0; i <= 200; ++i) {
    const double a = 90.0 * i / 200;
    path.push_back({{cosd(a), 0, -sind(a)}, {0, 1, 0}, vec3(0.0), vec3(0.0)});
  }
  const Manifold ball = Manifold::Sweep({disc}, path);
  EXPECT_NEAR(ball.Volume(), Manifold::Revolve({disc}, {800}, 180).Volume(),
              1e-6);
  // Smooth, it would be 4 pi.
  EXPECT_LT(ball.SurfaceArea(), 4 * kPi);
  EXPECT_GT(ball.SurfaceArea(), 4 * kPi - 0.1);
}

// The bend is tighter than the cross-section, so many poses cross each other on
// its inside.
TEST(Boolean, SweepTightBend) {
  const auto box = [](vec2 low, vec2 high) {
    return SimplePolygon{low, {high.x, low.y}, high, {low.x, high.y}};
  };
  const SimplePolygon lShape = {{-1.5, -1.5}, {1.5, -1.5}, {1.5, -0.5},
                                {-0.5, -0.5}, {-0.5, 1.5}, {-1.5, 1.5}};
  std::vector<mat3x4> path;
  const auto add = [&](double degrees, vec3 at) {
    const double c = cosd(degrees), s = sind(degrees);
    path.push_back({{0, 1, 0}, {-s, 0, c}, {c, 0, s}, at});
  };
  add(0, {-8, 0, 0});
  for (int i = 0; i <= 32; ++i) {
    const double a = 90.0 * i / 32;
    add(a, {sind(a), 0, 1 - cosd(a)});
  }
  add(90, {1, 0, 9});
  const Manifold sweep = Manifold::Sweep({lShape}, path);
  const Manifold parts =
      Manifold::Sweep({box({-1.5, -1.5}, {1.5, -0.5})}, path) +
      Manifold::Sweep({box({-1.5, -1.5}, {-0.5, 1.5})}, path);
  EXPECT_NEAR(sweep.Volume(), parts.Volume(), 1e-9);
  EXPECT_NEAR(sweep.SurfaceArea(), parts.SurfaceArea(), 1e-4);
}

namespace {
mat3x4 AtHeight(double z) { return mat3x4(mat3(la::identity), {0, 0, z}); }

double Area(const Polygons& polys) {
  double area = 0;
  for (const SimplePolygon& poly : polys)
    for (size_t i = 0; i < poly.size(); ++i)
      area += la::cross(poly[i], poly[(i + 1) % poly.size()]) / 2;
  return area;
}

double Difference(const Manifold& a, const Manifold& b) {
  return (a - b).Volume() + (b - a).Volume();
}
}  // namespace

// From zmerlynn: a square is cut in two, and the halves move apart. They hold
// together where the cross-section is the same twice.
TEST(Boolean, SweepSectionsSplit) {
  const SimplePolygon left = {{-1, -1}, {0, -1}, {0, 1}, {-1, 1}};
  const SimplePolygon right = {{0, -1}, {1, -1}, {1, 1}, {0, 1}};
  const Polygons together = {left, right};
  Polygons apart = together;
  for (vec2& v : apart[0]) v.x -= 2;
  for (vec2& v : apart[1]) v.x += 2;
  for (const double up : {1, -1}) {
    const Manifold fork =
        Manifold::Sweep({together, together, apart},
                        {AtHeight(0), AtHeight(up), AtHeight(3 * up)});
    EXPECT_NEAR(fork.Volume(), 12, 1e-12);
    EXPECT_EQ(fork.Decompose().size(), 1);
    EXPECT_EQ(fork.Genus(), 0);
    const Manifold parts =
        Manifold::Sweep({together, apart}, {AtHeight(0), AtHeight(2 * up)});
    EXPECT_NEAR(parts.Volume(), 8, 1e-12);
    EXPECT_EQ(parts.Decompose().size(), 2);
  }
}

// An outline that goes around a ring, and touches itself where that opens.
TEST(Boolean, SweepSectionsOpenRing) {
  const int numSide = 32, numStep = 8;
  const auto ring = [&](double gap) {
    SimplePolygon outline;
    for (int i = 0; i <= 2 * numSide + 1; ++i) {
      const int side = i <= numSide ? i : 2 * numSide + 1 - i;
      const double a = gap / 2 + side * (360 - gap) / numSide;
      outline.push_back((i <= numSide ? 1.0 : 0.6) * vec2(cosd(a), sind(a)));
    }
    return outline;
  };
  std::vector<Polygons> sections = {{ring(0)}};
  std::vector<mat3x4> path = {AtHeight(0)};
  for (int i = 0; i <= numStep; ++i) {
    sections.push_back({ring(90.0 * i / numStep)});
    path.push_back(AtHeight(1 + i));
  }
  const Manifold sweep = Manifold::Sweep(sections, path);
  EXPECT_EQ(sweep.Decompose().size(), 1);
  EXPECT_EQ(sweep.Genus(), 1);
  EXPECT_TRUE(sweep.MatchesTriNormals());
  for (int i = 1; i <= numStep; ++i)
    EXPECT_NEAR(Area(sweep.Slice(i + 0.5)),
                (Area(sections[i]) + Area(sections[i + 1])) / 2, 0.01);
}

TEST(Boolean, SweepSectionsHole) {
  const SimplePolygon outside = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
  const SimplePolygon hole = {
      {-0.5, -0.5}, {-0.5, 0.5}, {0.5, 0.5}, {0.5, -0.5}};
  const SimplePolygon point(4, {0.2, 0.1});
  const std::vector<mat3x4> path = {AtHeight(0), AtHeight(1), AtHeight(2)};
  // A pyramid is missing at one end, or two of them inside.
  EXPECT_NEAR(Manifold::Sweep(
                  {{outside, point}, {outside, point}, {outside, hole}}, path)
                  .Volume(),
              8 - 1.0 / 3, 1e-12);
  EXPECT_NEAR(Manifold::Sweep(
                  {{outside, hole}, {outside, point}, {outside, point}}, path)
                  .Volume(),
              8 - 1.0 / 3, 1e-12);
  const Manifold hollow = Manifold::Sweep(
      {{outside, point}, {outside, hole}, {outside, point}}, path);
  EXPECT_NEAR(hollow.Volume(), 8 - 2.0 / 3, 1e-12);
  EXPECT_EQ(hollow.Genus(), -1);
}

// A hole moves so far that the triangles of one end would fold over at the
// other one. Nothing closes it there, also if it's there more than once.
TEST(Boolean, SweepSectionsMovingHole) {
  ManifoldParamGuard guard;
  ManifoldParams().processOverlaps = true;
  const SimplePolygon outside = {{-2, -2}, {2, -2}, {2, 2}, {-2, 2}};
  const auto hole = [](vec2 move) {
    SimplePolygon out = {{-0.5, -0.5}, {-0.5, 0.5}, {0.5, 0.5}, {0.5, -0.5}};
    for (vec2& v : out) v += move;
    return out;
  };
  for (const int copies : {1, 3}) {
    Polygons from = {outside}, to = {outside};
    for (int i = 0; i < copies; ++i) {
      from.push_back(hole({-1.2, -1}));
      to.push_back(hole({1.2, 1.1}));
    }
    for (const double degrees : {0, 37}) {
      const auto pose = [&](double height) {
        const mat3 turn = la::qmat(
            la::rotation_quat(la::normalize(vec3(1, 2, 3)), radians(degrees)));
        return mat3x4(turn, turn[2] * height);
      };
      const Manifold sweep =
          Manifold::Sweep({from, to, to}, {pose(0), pose(1), pose(3)});
      EXPECT_NEAR(sweep.Volume(), 15 * 3, 1e-9);
      EXPECT_EQ(sweep.Genus(), 1);
      EXPECT_EQ(sweep.Decompose().size(), 1);
      // There and back again
      EXPECT_EQ(Manifold::Sweep({from, to, from}, {pose(0), pose(3), pose(0)})
                    .Genus(),
                1);
    }
  }
}

// Twisted sides bend along the shorter diagonal, which makes this convex. So
// the wall of a pipe is as thick everywhere, with holes in any order of the
// verts.
TEST(Boolean, SweepSectionsTwisted) {
  const auto square = [](double size, double degrees) {
    SimplePolygon out;
    for (int i = 0; i < 4; ++i)
      out.push_back(size *
                    vec2(cosd(degrees + 90 * i), sind(degrees + 90 * i)));
    return out;
  };
  for (const double degrees : {30, -30}) {
    const Polygons from = {square(1, 0), square(-0.99, 0)};
    const Polygons to = {square(1, degrees), square(-0.99, degrees)};
    const auto reversed = [](Polygons polys) {
      std::reverse(polys[1].begin(), polys[1].end());
      return polys;
    };
    const Manifold pipe = Manifold::Sweep({reversed(from), reversed(to)},
                                          {AtHeight(0), AtHeight(1)});
    const double hull = pipe.Hull().Volume();
    EXPECT_EQ(pipe.Genus(), 1);
    EXPECT_NEAR(pipe.Volume(), hull * (1 - 0.99 * 0.99), 1e-12);
    // The same if the pose turns, and not the points
    const Polygons same = reversed(from);
    const double c = cosd(degrees), s = sind(degrees);
    const std::vector<mat3x4> turn = {AtHeight(0),
                                      {{c, s, 0}, {-s, c, 0}, {}, {0, 0, 1}}};
    for (const Manifold& turned :
         {Manifold::Sweep({same, same}, turn), Manifold::Sweep(same, turn)}) {
      EXPECT_EQ(turned.Genus(), 1);
      EXPECT_NEAR(turned.Volume(), pipe.Volume(), 1e-9);
    }
  }
}

// A pipe that is square at one end and round at the other one.
TEST(Boolean, SweepSectionsElbow) {
  const int numSide = 32, numStep = 16;
  std::vector<Polygons> sections;
  std::vector<mat3x4> path;
  for (int i = 0; i <= numStep; ++i) {
    const double t = static_cast<double>(i) / numStep;
    SimplePolygon outside, inside;
    for (int j = 0; j < numSide; ++j) {
      const vec2 round(cosd(360.0 * j / numSide), sind(360.0 * j / numSide));
      outside.push_back(
          la::lerp(round / la::maxelem(la::abs(round)), round, t));
      inside.push_back(0.8 * outside.back());
    }
    std::reverse(inside.begin(), inside.end());
    sections.push_back({outside, inside});
    const vec3 out(cosd(90 * t), 0, sind(90 * t));
    path.push_back({out, {0, 1, 0}, vec3(0.0), 3.0 * out});
  }
  const Manifold pipe = Manifold::Sweep(sections, path);
  EXPECT_EQ(pipe.Genus(), 1);
  EXPECT_EQ(pipe.NumTri(), 4 * numSide * numStep + 4 * numSide);
  EXPECT_NEAR(pipe.Volume(), 6, 0.05);
}

// The bend is tighter than the cross-section, and that also turns inside out on
// its way. All of the steps have to stay whole.
TEST(Boolean, SweepSectionsTightBend) {
  std::vector<Polygons> sections;
  std::vector<mat3x4> path;
  int i = 0;
  for (const double scale : {0.8, 1.0, -0.5, 1.1, 0.7, -0.6, 1.2}) {
    SimplePolygon star;
    for (int j = 0; j < 10; ++j)
      star.push_back(scale * (j % 2 == 0 ? 1.0 : 0.5) *
                     vec2(cosd(36 * j + 5), sind(36 * j + 5)));
    sections.push_back({star});
    const double a = 35 * i++;
    path.push_back({{cosd(a), 0, -sind(a)},
                    {0, 1, 0},
                    vec3(0.0),
                    {-0.3 * cosd(a), 0.1 * i, 0.3 * sind(a)}});
  }
  std::vector<Manifold> steps;
  for (size_t j = 0; j + 1 < path.size(); ++j)
    steps.push_back(Manifold::Sweep({sections[j], sections[j + 1]},
                                    {path[j], path[j + 1]}));
  const Manifold sweep = Manifold::Sweep(sections, path);
  EXPECT_LT(Difference(sweep, Manifold::BatchBoolean(steps, OpType::Add)),
            1e-9);
}

// If nothing changes, it's the same as with a single cross-section.
TEST(Boolean, SweepSectionsSame) {
  const Polygons lShape = {
      {{-1, -1}, {1, -1}, {1, 0}, {0, 0}, {0, 1}, {-1, 1}}};
  std::vector<mat3x4> path;
  for (int i = 0; i <= 6; ++i) {
    const double c = cosd(40 * i), s = sind(40 * i);
    path.push_back({{c, 0, -s}, {0, 1, 0}, vec3(0.0), {-0.4 * c, 0, 0.4 * s}});
  }
  const Manifold one = Manifold::Sweep(lShape, path);
  const Manifold all =
      Manifold::Sweep(std::vector<Polygons>(path.size(), lShape), path);
  EXPECT_EQ(all.NumTri(), one.NumTri());
  EXPECT_EQ(all.Volume(), one.Volume());
  EXPECT_EQ(Difference(all, one), 0);
}

TEST(Boolean, SweepSectionsLoop) {
  for (int i = 0; i < 20; ++i) {
    SCOPED_TRACE(i);
    const mat3x4 turn(mat3(la::qmat(la::rotation_quat(
                          la::normalize(vec3(1, 2, 3)), 0.1 * i))),
                      vec3(0.7, 0.3, 0.1) * static_cast<double>(i));
    const int n = 6 + i;
    std::vector<Polygons> sections;
    std::vector<mat3x4> path;
    for (int j = 0; j <= n; ++j) {
      const double a = 360.0 * (j % n) / n, x = 0.6 + 0.2 * cosd(2 * a),
                   y = 0.6 + 0.2 * sind(a);
      sections.push_back({{{-x, -y}, {x, -y}, {x, y}, {-x, y}},
                          {{-x / 2, -y / 2},
                           {-x / 2, y / 2},
                           {x / 2, y / 2},
                           {x / 2, -y / 2}}});
      const vec3 out(cosd(a), sind(a), 0);
      path.push_back(turn * Mat4(mat3x4(out, {0, 0, 1}, vec3(0.0), 2.0 * out)));
    }
    const Manifold ring = Manifold::Sweep(sections, path);
    // It's a tube, so its surface is two rings.
    EXPECT_EQ(ring.Genus(), 1);
    EXPECT_EQ(ring.NumTri(), 16 * n);
  }
}

// A loop whose last pose is the first one only up to rounding, also if it is
// turned by half there. No sliver may stay where it closes.
TEST(Boolean, SweepSectionsClosesLoops) {
  const Polygons pipe = {{{-0.4, -0.3}, {0.4, -0.3}, {0.4, 0.3}, {-0.4, 0.3}},
                         {{-0.2, -0.1}, {-0.2, 0.1}, {0.2, 0.1}, {0.2, -0.1}}};
  const mat3 tilt =
      la::qmat(la::rotation_quat(la::normalize(vec3(1, 2, 3)), 0.2));
  for (const bool isTwisted : {false, true}) {
    for (int n = 12; n < 28; ++n) {
      SCOPED_TRACE(n);
      std::vector<Polygons> sections;
      std::vector<mat3x4> path;
      for (int i = 0; i <= n; ++i) {
        const double a = 2 * kPi * i / n, b = isTwisted ? a / 2 : 0;
        const vec3 out(std::cos(a), std::sin(a), 0), up(0, 0, 1);
        const vec3 x = std::cos(b) * out + std::sin(b) * up;
        const vec3 y = std::cos(b) * up - std::sin(b) * out;
        path.push_back(tilt * mat3x4(x, y, la::cross(x, y), 2.0 * out));
        sections.push_back(pipe);
        for (SimplePolygon& poly : sections.back())
          for (vec2& v : poly) v *= 1 + 0.2 * std::cos(a);
      }
      for (const Manifold& loop :
           {Manifold::Sweep(sections, path), Manifold::Sweep(pipe, path)}) {
        EXPECT_EQ(loop.Genus(), 1);
        EXPECT_EQ(loop.NumTri(), 16 * n);
      }
    }
  }
}

// Only the X- and Y-axes and the positions count.
TEST(Boolean, SweepSectionsZAxis) {
  const Polygons one = {{{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}};
  const Polygons two = {{{-2, -2}, {2, -2}, {2, 2}, {-2, 2}}};
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const double z : {0.0, 1e200, inf, -inf, nan}) {
    SCOPED_TRACE(z);
    std::vector<mat3x4> path = {AtHeight(0), AtHeight(3)};
    for (mat3x4& pose : path) pose[2] = vec3(z);
    EXPECT_NEAR(Manifold::Sweep({one, two}, path).Volume(), 28, 1e-12);
    EXPECT_NEAR(Manifold::Sweep(one, path).Volume(), 12, 1e-12);
  }
}

// Outlines are not cleaned up before, only what they make.
TEST(Boolean, SweepSectionsOverlap) {
  ManifoldParamGuard guard;
  ManifoldParams().processOverlaps = true;
  const auto square = [](double x) {
    return SimplePolygon{{x, 0}, {x + 2, 0}, {x + 2, 2}, {x, 2}};
  };
  // Two squares pass through each other.
  const Manifold cross =
      Manifold::Sweep({{square(0), square(4)}, {square(4), square(0)}},
                      {AtHeight(0), AtHeight(4)});
  EXPECT_NEAR(cross.Volume(), 2 * 2 * 2 * 4 - 2 * 2, 1e-12);
  EXPECT_EQ(cross.Genus(), 0);
  // What is inside out all the time takes no space.
  SimplePolygon turned = square(0);
  std::reverse(turned.begin(), turned.end());
  EXPECT_TRUE(
      Manifold::Sweep({Polygons{turned}, {turned}}, {AtHeight(0), AtHeight(1)})
          .IsEmpty());
}

TEST(Boolean, SweepSectionsErrors) {
  const SimplePolygon square = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
  const SimplePolygon triangle = {{0, 0}, {1, 0}, {1, 1}};
  const std::vector<mat3x4> path = {AtHeight(0), AtHeight(1)};
  const auto status = [&](const std::vector<Polygons>& sections) {
    return Manifold::Sweep(sections, path).Status();
  };
  const auto invalid = Manifold::Error::InvalidConstruction;
  EXPECT_EQ(status({{square}, Polygons{square}}), Manifold::Error::NoError);
  EXPECT_EQ(status({Polygons{square}}), invalid);
  EXPECT_EQ(status({{square}, Polygons{triangle}}), invalid);
  EXPECT_EQ(status({{square}, {square, square}}), invalid);
  EXPECT_EQ(status({}), invalid);
  SimplePolygon broken = square;
  broken[1].y = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(status({{square}, Polygons{broken}}), invalid);
  mat3x4 pose = path[1];
  pose[3].x = std::numeric_limits<double>::infinity();
  EXPECT_EQ(
      Manifold::Sweep({{square}, Polygons{square}}, {path[0], pose}).Status(),
      invalid);

  // Lines are nothing, and so are cross-sections that stay in place.
  const SimplePolygon line = {{0, 0}, {1, 0}};
  EXPECT_NEAR(Manifold::Sweep({{square, line}, {square, line}}, path).Volume(),
              1, 1e-12);
  for (const Manifold& nothing :
       {Manifold::Sweep({{line}, Polygons{line}}, path),
        Manifold::Sweep(std::vector<Polygons>(), {}),
        Manifold::Sweep(std::vector<Polygons>{{square}}, {path[0]}),
        Manifold::Sweep({{square}, Polygons{square}}, {path[0], path[0]})}) {
    EXPECT_TRUE(nothing.IsEmpty());
    EXPECT_EQ(nothing.Status(), Manifold::Error::NoError);
  }
}

// From zmerlynn: a side of the L moves in its own plane and passes over itself.
// If the path is turned, rounding left a fold there, without a volume.
TEST(Boolean, SweepFold) {
  const Polygons lShape = {
      {{-1, -1}, {1, -1}, {1, 0}, {0, 0}, {0, 1}, {-1, 1}}};
  const auto sweep = [&](double degrees) {
    const double c = cosd(degrees), s = sind(degrees);
    const mat3 turn = mat3({c, s, 0}, {-s, c, 0}, {0, 0, 1}) *
                      mat3({1, 0, 0}, {0, c, s}, {0, -s, c});
    return Manifold::Sweep(
        lShape,
        {turn * mat3x4({0, 1, 0}, {0, 0, 1}, vec3(0.0), vec3(0.0)),
         turn * mat3x4({0, 1, 0}, {-1, 0, 0}, vec3(0.0), {0.25, 0, 0.25})});
  };
  const Manifold straight = sweep(0);
  for (const double degrees : {25, 40, 65}) {
    const Manifold turned = sweep(degrees);
    EXPECT_NEAR(turned.Volume(), straight.Volume(), 1e-9);
    EXPECT_NEAR(turned.SurfaceArea(), straight.SurfaceArea(), 1e-9);
  }
}

// Each side of the cube turns about a line inside of it, so one half moves out
// and the other half moves in. A few steps must be as good as many.
TEST(Boolean, SweepTurnsInPlace) {
  const Manifold cube = Manifold::Cube(vec3(10.0), true);
  const auto turn = [](int numStep, double degrees = 30) {
    std::vector<mat3x4> path;
    for (int i = 0; i <= numStep; ++i) {
      const double angle = degrees * i / numStep;
      const double c = cosd(angle), s = sind(angle);
      path.push_back({{c, s, 0}, {-s, c, 0}, {0, 0, 1}, {0, 0, 0}});
    }
    return path;
  };
  const Manifold coarse = cube.Sweep(turn(8)), fine = cube.Sweep(turn(128));
  EXPECT_NEAR(coarse.Volume(), 1255.4, 0.5);
  EXPECT_NEAR(fine.Volume(), 1255.6, 0.1);
  // The space around it moves in at the same places.
  const Manifold around = Manifold::Cube(vec3(20.0), true) - cube;
  EXPECT_NEAR((cube - around.Sweep(turn(8))).Volume(), 839.2, 0.1);

  // A plate that is much thinner than the wedge would have one at both sides.
  const auto extra = [&](double thick) {
    const Manifold plate = Manifold::Cube({2, thick, 2}, true);
    return plate.Sweep(turn(1, 10)).Volume() /
               plate.Sweep(turn(32, 10)).Volume() -
           1;
  };
  EXPECT_LT(extra(0.1), 0.001);
  EXPECT_LT(extra(0.01), 0.5);
}

// Folds can also reach past the next triangle, or be where the two halves of a
// longer path meet. Here the L turns around an axis in equal steps.
TEST(Boolean, SweepFoldTurns) {
  const Polygons lShape = {
      {{-1, -1}, {1, -1}, {1, 0}, {0, 0}, {0, 1}, {-1, 1}}};
  const Manifold solid =
      Manifold::Extrude(lShape, 0.5)
          .SetProperties(3, [](double* prop, vec3 pos, const double*) {
            for (int i : {0, 1, 2}) prop[i] = pos[i];
          });
  const auto turns = [](double tilt, double radius, int numStep, double step) {
    const double c = cosd(tilt), s = sind(tilt);
    const mat3 turn = mat3({c, s, 0}, {-s, c, 0}, {0, 0, 1}) *
                      mat3({1, 0, 0}, {0, c, s}, {0, -s, c});
    std::vector<mat3x4> path;
    for (int i = 0; i <= numStep; ++i) {
      const double x = cosd(i * step), z = sind(i * step);
      path.push_back(turn * mat3x4({0, 1, 0}, {-x, 0, z}, {z, 0, x},
                                   {radius * x, 0, -radius * z}));
    }
    return path;
  };
  const struct {
    double radius;
    int numStep;
    double step, area;
  } cases[] = {
      {0, 4, 45, 16.841257}, {0.5, 2, 60, 18.330127}, {0.5, 3, 45, 20.487703}};
  for (const auto& c : cases) {
    const double volume =
        Manifold::Sweep(lShape, turns(0, c.radius, c.numStep, c.step)).Volume();
    for (const double tilt : {0, 10, 20, 30, 50}) {
      SCOPED_TRACE(c.area + tilt);
      const auto path = turns(tilt, c.radius, c.numStep, c.step);
      const Manifold sweep = Manifold::Sweep(lShape, path);
      EXPECT_NEAR(sweep.Volume(), volume, 1e-9);
      EXPECT_NEAR(sweep.SurfaceArea(), c.area, 1e-6);
      // Folds must also go if there are properties.
      const Manifold withProps = solid.Sweep(path);
      Manifold steps;
      for (int i = 0; i < c.numStep; ++i)
        steps += solid.Sweep({path[i], path[i + 1]});
      EXPECT_NEAR(withProps.SurfaceArea(), steps.SurfaceArea(), 1e-6);
      // The properties of a face must not reach past its border.
      const MeshGL64 mesh = withProps.GetMeshGL64();
      ASSERT_EQ(mesh.numProp, 6u);
      for (size_t i = 0; i < mesh.vertProperties.size(); i += 6) {
        const double* prop = &mesh.vertProperties[i + 3];
        const vec3 past =
            la::abs(vec3(prop[0], prop[1], prop[2] - 0.25)) - vec3(1, 1, 0.25);
        EXPECT_LT(la::maxelem(past), 1e-6);
      }
    }
  }
}

// Here the T moves along its axis while it turns, so the first and the last
// face lie across each other, and only a new vert can end the fold.
TEST(Boolean, SweepFoldCrosses) {
  const Polygons tShape = {{{-1, -1},
                            {1, -1},
                            {1, 0},
                            {0.5, 0},
                            {0.5, 1},
                            {-0.5, 1},
                            {-0.5, 0},
                            {-1, 0}}};
  for (const double tilt : {0, 10, 20, 30, 50}) {
    SCOPED_TRACE(tilt);
    const double c = cosd(tilt), s = sind(tilt);
    const mat3 turn = mat3({c, s, 0}, {-s, c, 0}, {0, 0, 1}) *
                      mat3({1, 0, 0}, {0, c, s}, {0, -s, c});
    std::vector<mat3x4> path;
    for (int i = 0; i <= 3; ++i) {
      const double x = cosd(60 * i), z = sind(60 * i);
      path.push_back(
          turn * mat3x4({0, 1, 0}, {-x, 0, z}, {z, 0, x}, {0, -0.25 * i, 0}));
    }
    const Manifold sweep = Manifold::Sweep(tShape, path);
    EXPECT_NEAR(sweep.Volume(), 3.897114, 1e-6);
    EXPECT_NEAR(sweep.SurfaceArea(), 17.908327, 1e-6);
  }
}

// Like MinkowskiSumTurned, for sweeps.
TEST(Boolean, SweepTurned) {
  const struct {
    double degrees;
    vec3 size;
    std::vector<vec3> path;
  } cases[] = {
      {110, {1, 2, 1}, {{0, 0, 0}, {2, 3, 1}, {2, 3, 0}}},
      {150, {1, 2, 3}, {{0, 0, 0}, {0, 2, 0}, {1, 1, 2}}},
      {180, {3, 2, 2}, {{0, 0, 0}, {2, 2, 3}, {2, 2, 0}}},
      {310, {1, 1, 3}, {{0, 0, 0}, {3, 0, 3}, {2, 0, 0}}},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.degrees);
    const mat3 turn = la::qmat(
        la::rotation_quat(la::normalize(vec3(1, 2, 3)), radians(c.degrees)));
    const Manifold box = Manifold::Cube(c.size);
    std::vector<mat3x4> path;
    std::vector<Manifold> steps;
    for (size_t i = 0; i < c.path.size(); ++i) {
      path.push_back(mat3x4(mat3(la::identity), turn * c.path[i]));
      if (i > 0)
        steps.push_back(Manifold::Hull(
            {box.Translate(c.path[i - 1]), box.Translate(c.path[i])}));
    }
    const Manifold sweep = box.Transform(mat3x4(turn, vec3(0.0))).Sweep(path);
    EXPECT_NEAR(sweep.Volume(),
                Manifold::BatchBoolean(steps, OpType::Add).Volume(), 1e-9);
    EXPECT_TRUE(sweep.MatchesTriNormals());
  }
}

TEST(Boolean, SweepScale) {
  const Manifold cube = Manifold::Cube(vec3(1.0), true);
  // Down to a point: a pyramid on top of half of the cube.
  const Manifold spike =
      cube.Sweep({Pose(0, 1, vec3(0.0)), Pose(0, 0, {0, 0, 3.5})});
  EXPECT_NEAR(spike.Volume(), 1 + 3.0 / 3, 1e-9);
  // A mirrored pose has no way to it.
  EXPECT_EQ(
      cube.Sweep({Pose(0, 1, vec3(0.0)), Pose(0, -1, vec3(0.0))}).Status(),
      Manifold::Error::InvalidConstruction);
}

// In a flat pose the bottom and top are in one place. They cancel each other,
// but not what else is there.
TEST(Boolean, SweepFlat) {
  const auto pose = [](double height, double z) {
    return mat3x4({1, 0, 0}, {0, 1, 0}, {0, 0, height}, {0, 0, z});
  };
  const Manifold cube = Manifold::Cube();
  for (const int n : {1, 2, 3}) {
    std::vector<mat3x4> path(n, pose(0, 0));
    EXPECT_NEAR(cube.Sweep(path).Volume(), 0, 1e-9);
    path.push_back(pose(1, 1));
    EXPECT_NEAR(cube.Sweep(path).Volume(), 2, 1e-9);
    path.push_back(pose(0, 3));
    EXPECT_NEAR(cube.Sweep(path).Volume(), 3, 1e-9);
  }
  // Steps of different heights
  const Manifold stairs = cube + Manifold::Cube({1, 1, 2}).Translate({1, 0, 0});
  EXPECT_NEAR(stairs.Sweep({pose(0, 0), pose(0, 0), pose(1, 0)}).Volume(), 3,
              1e-9);
}

// Rounding can turn a flat pose inside out.
TEST(Boolean, SweepFlatTilted) {
  const Manifold cube = Manifold::Cube(vec3(1.0), true);
  for (int i = 0; i < 100; ++i) {
    // The axis goes from any direction to almost straight up.
    const vec3 axis = la::normalize(vec3(std::cos(i), std::sin(i), 1) *
                                    vec3(vec2(std::pow(0.8, i)), 1));
    const mat3 flat = mat3(la::identity) - la::outerprod(axis, axis);
    const mat3 turn = la::qmat(la::rotation_quat(vec3(0, 0, 1), axis));
    const Manifold tool = cube.Transform(mat3x4(turn, vec3(0.0)));
    const Manifold sweep =
        tool.Sweep({mat3x4(flat, vec3(0.0)), mat3x4(flat, 2.0 * axis)});
    EXPECT_EQ(sweep.Status(), Manifold::Error::NoError);
    EXPECT_NEAR(sweep.Volume(), 2, 1e-9);
  }
}

// Each point of the result was on the solid in some pose. It has the properties
// that the solid has there.
TEST(Boolean, SweepKeepsProperties) {
  const Manifold bar =
      Manifold::Cube({2, 0.1, 0.5}, true)
          .SetProperties(4, [](double* prop, vec3 pos, const double*) {
            for (int i : {0, 1, 2}) prop[i] = pos[i];
            prop[3] = 0.3;
          });
  std::vector<mat3x4> line, turn;
  for (int i = 0; i <= 5; ++i) line.push_back(Pose(0, 1, {0, 0.1 * i * i, 0}));
  for (int i = 0; i < 120; ++i)
    turn.push_back(Pose(kPi * i / 180, 1, vec3(0.0)));
  for (const bool isTurn : {false, true}) {
    const Manifold sweep = bar.Sweep(isTurn ? turn : line);
    // A cut must not mix up what is next to it.
    for (const Manifold& result :
         {sweep, sweep.TrimByPlane({0.1, 0.2, 1}, 0.03)}) {
      const MeshGL64 mesh = result.GetMeshGL64();
      ASSERT_EQ(mesh.numProp, 7u);
      for (size_t i = 0; i < mesh.vertProperties.size(); i += 7) {
        const double* v = &mesh.vertProperties[i];
        const vec3 pos(v[0], v[1], v[2]), prop(v[3], v[4], v[5]);
        if (v[6] == 0) continue;  // on the cut
        EXPECT_NEAR(v[6], 0.3, 1e-9);
        EXPECT_NEAR(la::maxelem(la::abs(prop) - vec3(1, 0.05, 0.25)), 0, 1e-6);
        EXPECT_NEAR(pos.z, prop.z, 1e-6);
        if (!isTurn) continue;
        // Between two poses, points move in a straight line.
        EXPECT_NEAR(la::length(vec2(pos)), la::length(vec2(prop)), 0.02);
      }
    }
  }
}

// Solids can overlap themselves a bit, and have tiny pieces inside out. They
// must not take the whole surface with them.
TEST(Boolean, SweepInsideOut) {
  const MeshGL64 mesh = Manifold::Cube(vec3(1.0)).GetMeshGL64();
  MeshGL64 in;
  in.numProp = 3;
  in.vertProperties = mesh.vertProperties;
  in.triVerts = mesh.triVerts;
  for (int i = 0; i < 8; ++i) {
    const MeshGL64 piece = Manifold::Tetrahedron()
                               .Rotate(20 * i, 50 * i)
                               .Scale(vec3(1e-5))
                               .Translate({1, 0.1 * i + 0.1, 0.4})
                               .GetMeshGL64();
    const size_t first = in.NumVert();
    for (const double x : piece.vertProperties) in.vertProperties.push_back(x);
    for (size_t tri = 0; tri < piece.NumTri(); ++tri)
      for (int j : {0, 2, 1})
        in.triVerts.push_back(first + piece.triVerts[3 * tri + j]);
  }
  const Manifold cube(in);
  ASSERT_EQ(cube.Status(), Manifold::Error::NoError);
  EXPECT_NEAR(cube.Sweep({Pose(0, 1, vec3(0.0))}).Volume(), 1, 1e-6);
  EXPECT_NEAR(
      cube.Sweep({Pose(0, 1, vec3(0.0)), Pose(0, 1, {0, 0, 2})}).Volume(), 3,
      1e-6);
}

// Each vert goes its own way.
TEST(Boolean, SweepWarp) {
  const Manifold cube = Manifold::Cube().SetProperties(
      3, [](double* prop, vec3 pos, const double*) {
        for (int i : {0, 1, 2}) prop[i] = pos[i];
      });
  // The top moves, but the bottom stays.
  const Manifold lean =
      cube.Sweep(2, [](vec3& v, double time) { v.x += 2 * v.z * time; });
  EXPECT_NEAR(lean.Volume(), 2, 1e-9);
  const MeshGL64 mesh = lean.GetMeshGL64();
  ASSERT_EQ(mesh.numProp, 6u);
  for (size_t i = 0; i < mesh.vertProperties.size(); i += 6)
    for (int j : {1, 2})
      EXPECT_NEAR(mesh.vertProperties[i + j], mesh.vertProperties[i + j + 3],
                  1e-9);

  // A ball grows into a cube, which moves on and becomes flat.
  const Manifold ball = Manifold::Sphere(1, CircularQuality{32});
  const auto grow = [](vec3& v, double time) {
    v *= la::lerp(1.0, 1 / la::maxelem(la::abs(v)), time);
  };
  const auto move = [&](vec3& v, double time) {
    grow(v, std::min(2 * time, 1.0));
    if (time <= 0.5) return;
    v.z = v.z * (2 - 2 * time) + 6 * time - 3;
  };
  const double volume = ball.Warp([&](vec3& v) { grow(v, 1); }).Volume();
  EXPECT_GT(volume, 7.5);
  EXPECT_NEAR(ball.Sweep(5, grow).Volume(), volume, 1e-9);
  const Manifold moved = ball.Sweep(20, move);
  EXPECT_NEAR(moved.BoundingBox().max.z, 3, 1e-9);
  EXPECT_NEAR(moved.Volume(), 4 * 4, 0.1);
}

// It makes no difference who moves the verts.
TEST(Boolean, SweepWarpPoses) {
  const Manifold tool = Manifold::Cube({3, 1, 2}) -
                        Manifold::Cube({1, 1, 1}).Translate({1, 0, 1});
  const auto pose = [](double time) {
    return Pose(time, 1 + time, {4 * time, time * time, 0});
  };
  std::vector<mat3x4> path;
  for (int i = 0; i <= 10; ++i) path.push_back(pose(i / 10.0));
  const Manifold sweep = tool.Sweep(path);
  const Manifold same = tool.Sweep(
      10, [&](vec3& v, double time) { v = pose(time) * vec4(v, 1); });
  EXPECT_NEAR(sweep.Volume(), same.Volume(), 1e-9);
  EXPECT_NEAR(sweep.SurfaceArea(), same.SurfaceArea(), 1e-9);
  int numCall = 0;
  const Manifold batch =
      tool.SweepBatch(10, [&](VecView<vec3> verts, double time) {
        ++numCall;
        for (vec3& v : verts) v = pose(time) * vec4(v, 1);
      });
  EXPECT_EQ(numCall, 11);
  EXPECT_EQ(batch.Volume(), same.Volume());
}

// Like SweepCrossSectionInPlace.
TEST(Boolean, SweepWarpFlatInPlace) {
  const Manifold ball =
      Manifold::Cylinder(1, 1, 1, {32}).Sweep(200, [](vec3& v, double time) {
        v = {cosd(90 * time) * v.x, v.y, -sind(90 * time) * v.x};
      });
  EXPECT_NEAR(ball.Volume(), 2 * kPi / 3, 0.02);
  EXPECT_LT(ball.SurfaceArea(), 4 * kPi);
  EXPECT_GT(ball.SurfaceArea(), 4 * kPi - 0.1);
}

// A plate bends until its inner side folds over itself. On the way back it
// passes the same space.
TEST(Boolean, SweepWarpFolds) {
  // The parts of a long sweep can touch along whole faces here.
  ManifoldParamGuard guard;
  ManifoldParams().processOverlaps = true;
  const Manifold plate =
      Manifold::Cube({0.7, 1, 0.5}, true).RefineToLength(0.15);
  const auto bend = [](vec3& v, double time) {
    if (time == 0) return;
    const double radius = 0.25 / time;
    const double angle = v.x / radius, r = radius - v.y;
    v.x = r * std::sin(angle);
    v.y = radius - r * std::cos(angle);
  };
  const Manifold there = plate.Sweep(20, bend);
  const Manifold back =
      plate.Sweep(20, [&](vec3& v, double time) { bend(v, 1 - time); });
  EXPECT_NEAR(there.Volume(), 0.5536, 1e-4);
  EXPECT_NEAR(back.Volume(), there.Volume(), 1e-6);
  EXPECT_NEAR(back.SurfaceArea(), there.SurfaceArea(), 1e-6);
  EXPECT_EQ(there.Genus(), 0);

  // Many parts of this ball are inside out for a while. They leave no cavities.
  const Manifold waves =
      Manifold::Sphere(1, CircularQuality{32})
          .Sweep(12, [](vec3& v, double time) {
            const vec3 phase = 5.0 * v + 3 * time;
            v += 0.4 * time *
                 vec3(std::sin(phase.y), std::sin(phase.z), std::sin(phase.x));
          });
  EXPECT_EQ(waves.Genus(), 0);
  EXPECT_NEAR(waves.Volume(), 6.1925, 1e-3);
}

TEST(Boolean, SweepWarpErrors) {
  const Manifold cube = Manifold::Cube();
  const auto stay = [](vec3&, double) {};
  EXPECT_EQ(cube.Sweep(0, stay).Status(), Manifold::Error::InvalidConstruction);
  EXPECT_NEAR(cube.Sweep(1, stay).Volume(), 1, 1e-9);
  EXPECT_TRUE(Manifold().Sweep(1, stay).IsEmpty());
  const auto mirror = [](vec3& v, double time) { v.x *= 1 - 2 * time; };
  EXPECT_EQ(cube.Sweep(1, mirror).Status(),
            Manifold::Error::InvalidConstruction);
  const auto divide = [](vec3& v, double time) { v.x /= 1 - time; };
  EXPECT_EQ(cube.Sweep(1, divide).Status(), Manifold::Error::NonFiniteVertex);
}

TEST(Boolean, SweepCancelled) {
  ExecutionContext ctx;
  ctx.Cancel();
  const Manifold cube = Manifold::Cube();
  for (const int n : {1, 100}) {
    std::vector<mat3x4> path;
    for (int i = 0; i < n; ++i) path.push_back(Pose(0.02 * i, 1, vec3(0.0)));
    EXPECT_EQ(cube.WithContext(ctx).Sweep(path).Status(),
              Manifold::Error::Cancelled);
    EXPECT_EQ(cube.WithContext(ctx).Sweep(n, [](vec3&, double) {}).Status(),
              Manifold::Error::Cancelled);
  }
}

TEST(Boolean, MinkowskiEmptyOperandControls) {
  const Manifold empty;
  const Manifold cube = Manifold::Cube();
  const Manifold cross =
      Manifold::Cube({4, 1, 1}, true) + Manifold::Cube({1, 2, 1}, true);
  const std::vector<Manifold> shapes = {
      cube, cross, cube + cube.Translate({4, 0, 0}), empty};
  for (size_t i = 0; i < shapes.size(); ++i) {
    SCOPED_TRACE(::testing::Message() << "shape " << i);
    const MeshGL expected = shapes[i].GetMeshGL();
    for (const Manifold& result :
         {shapes[i].MinkowskiDifference(empty), shapes[i].MinkowskiSum(empty),
          empty.MinkowskiSum(shapes[i])}) {
      EXPECT_EQ(result.Status(), Manifold::Error::NoError);
      EXPECT_EQ(result.IsEmpty(), shapes[i].IsEmpty());
      const MeshGL actual = result.GetMeshGL();
      EXPECT_EQ(actual.vertProperties, expected.vertProperties);
      EXPECT_EQ(actual.triVerts, expected.triVerts);
    }
  }
}

TEST(Boolean, MinkowskiEmptyBaseInputErrors) {
  MeshGL mesh = Manifold::Cube().GetMeshGL();
  mesh.vertProperties[0] = std::numeric_limits<float>::quiet_NaN();
  const Manifold errored(mesh);
  ASSERT_EQ(errored.Status(), Manifold::Error::NonFiniteVertex);
  const Manifold empty;
  EXPECT_EQ(empty.MinkowskiDifference(errored).Status(),
            Manifold::Error::NonFiniteVertex);
  EXPECT_EQ(errored.MinkowskiDifference(empty).Status(),
            Manifold::Error::NonFiniteVertex);
}

TEST(Boolean, MinkowskiDifferenceEmptyBaseCancelled) {
  ExecutionContext ctx;
  ctx.Cancel();
  const Manifold cube = Manifold::Cube();
  const std::vector<Manifold> bases = {Manifold(), cube - cube};
  const std::vector<Manifold> cutters = {cube, Manifold()};
  for (const Manifold& base : bases) {
    ASSERT_TRUE(base.IsEmpty());
    for (const Manifold& cutter : cutters) {
      const Manifold result = base.WithContext(ctx).MinkowskiDifference(cutter);
      EXPECT_EQ(result.Status(), Manifold::Error::Cancelled);
      EXPECT_TRUE(result.IsEmpty());
    }
  }
}

/**
 * This tests that non-intersecting geometry is properly retained.
 */
TEST(Boolean, Vug) {
  Manifold cube = Manifold::Cube(vec3(4.0), true);
  Manifold vug = cube - Manifold::Cube();

  EXPECT_EQ(vug.Genus(), -1);

  Manifold half = vug.SplitByPlane({0.0, 0.0, 1.0}, -1.0).first;
  EXPECT_TRUE(half.MatchesTriNormals());
  EXPECT_EQ(half.Genus(), -1);

  EXPECT_FLOAT_EQ(half.Volume(), 4.0 * 4.0 * 3.0 - 1.0);
  EXPECT_FLOAT_EQ(half.SurfaceArea(), 16.0 * 2 + 12.0 * 4 + 6.0);
}

TEST(Boolean, Empty) {
  Manifold cube = Manifold::Cube();
  double cubeVol = cube.Volume();
  Manifold empty;

  EXPECT_EQ((cube + empty).Volume(), cubeVol);
  EXPECT_EQ((cube - empty).Volume(), cubeVol);
  EXPECT_TRUE((empty - cube).IsEmpty());
  EXPECT_TRUE((cube ^ empty).IsEmpty());
}

TEST(Boolean, Winding) {
  std::vector<Manifold> cubes;
  cubes.emplace_back(Manifold::Cube(vec3(3.0), true));
  cubes.emplace_back(Manifold::Cube(vec3(2.0), true));
  Manifold doubled = Manifold::BatchBoolean(cubes, OpType::Add);

  Manifold cube = Manifold::Cube(vec3(1.0), true);
  EXPECT_FALSE((cube ^= doubled).IsEmpty());
}

TEST(Boolean, NonIntersecting) {
  Manifold cube1 = Manifold::Cube();
  double vol1 = cube1.Volume();
  Manifold cube2 = cube1.Scale(vec3(2)).Translate({3, 0, 0});
  double vol2 = cube2.Volume();

  Manifold unionOut = cube1 + cube2;
  EXPECT_EQ(unionOut.Volume(), vol1 + vol2);
  EXPECT_EQ((cube1 - cube2).Volume(), vol1);
  EXPECT_TRUE((cube1 ^ cube2).IsEmpty());
  if (options.exportModels) WriteTestOBJ("det_non_overlap.obj", unionOut);
}

TEST(Boolean, Precision) {
  Manifold cube = Manifold::Cube();
  Manifold cube2 = cube;
  Manifold cube3 = cube;
  double distance = 100;
  double scale = distance * cube.GetPrecision();
  cube2 = cube2.Scale(vec3(scale)).Translate({distance, 0, 0});

  cube += cube2;
  cube = cube.Simplify();
  ExpectMeshes(cube, {{8, 12}});

  cube3 = cube3.Scale(vec3(2 * scale)).Translate({distance, 0, 0});
  cube += cube3;
  cube = cube.Simplify();
  ExpectMeshes(cube, {{8, 12}, {8, 12}});
}

TEST(Boolean, Precision2) {
  double scale = 1000;
  Manifold cube = Manifold::Cube(vec3(scale));
  const double epsilon = scale * cube.GetPrecision();
  // An overlap within epsilon is a tie, resolved as no intersection.
  double distance = scale - epsilon / 2;
  EXPECT_TRUE((cube ^ cube.Translate(vec3(-distance))).IsEmpty());
  EXPECT_TRUE((cube ^ cube.Translate(vec3(distance))).IsEmpty());
  // An overlap beyond epsilon is an intersection.
  distance = scale - 4 * epsilon;
  EXPECT_FALSE((cube ^ cube.Translate(vec3(-distance))).IsEmpty());
  EXPECT_FALSE((cube ^ cube.Translate(vec3(distance))).IsEmpty());
}

TEST(Boolean, Precision3) {
  Manifold cube1 = Manifold::Cube().Rotate(45);
  Manifold cube2 = Manifold::Cube().Translate({0, 0.5, 0}).Rotate(45);
  Manifold result = cube1 + cube2;
  ExpectMeshes(result, {{8, 12}});
  // Double precision round-trips through MeshGL64
  Manifold result2 =
      Manifold(cube1.GetMeshGL64()) + Manifold(cube2.GetMeshGL64());
  EXPECT_EQ(result2.NumTri(), result.NumTri());
  // MeshGL rounds to single precision, so at double precision the results are
  // no longer coplanar.
  Manifold result3 = Manifold(cube1.GetMeshGL()).WithPrecision(1e-12) +
                     Manifold(cube2.GetMeshGL()).WithPrecision(1e-12);
  EXPECT_GT(result3.NumTri(), result.NumTri());
  // The default precision of MeshGL reflects this, so the faces are coplanar.
  Manifold result4 = Manifold(cube1.GetMeshGL()) + Manifold(cube2.GetMeshGL());
  EXPECT_EQ(result4.NumTri(), result.NumTri());
}

TEST(Boolean, SimpleCubeRegression) {
  ManifoldParamGuard guard;
  ManifoldParams().selfIntersectionChecks = true;
  Manifold result =
      Manifold::Cube().Rotate(-0.10000000000000001, 0.10000000000000001, -1.) +
      Manifold::Cube() -
      Manifold::Cube().Rotate(-0.10000000000000001, -0.10000000000066571, -1.);
  EXPECT_EQ(result.Status(), Manifold::Error::NoError);
  EXPECT_TRUE(result.MatchesTriNormals());
  if (options.exportModels) WriteTestOBJ("simple_cube_regression.obj", result);
}

#if defined(MANIFOLD_DEBUG) && defined(MANIFOLD_ASSERT)
// In a parallel BatchBoolean, the small pair below throws from the
// orientation check while the pair of spheres is still being computed. The
// spheres' Boolean must finish normally and the exception must reach the
// caller. The two pairs race, so this repeats.
TEST(Boolean, BatchBooleanThrowingPair) {
  const Manifold cube = Manifold::Cube(vec3(1), true);
  const MeshGL cubeMesh = cube.GetMeshGL();
  MeshGL overlapping;
  overlapping.numProp = 3;
  for (const vec3 offset : {vec3(0.0), vec3(0.5)}) {
    const uint32_t firstVert = overlapping.NumVert();
    for (size_t i = 0; i < cubeMesh.vertProperties.size(); ++i)
      overlapping.vertProperties.push_back(cubeMesh.vertProperties[i] +
                                           offset[i % 3]);
    for (const uint32_t v : cubeMesh.triVerts)
      overlapping.triVerts.push_back(v + firstVert);
  }
  const Manifold halfCube = cube.Scale(vec3(0.5)).Translate({0.6, 0, 0});
  const Manifold sphere = Manifold::Sphere(1, {256});
  for (int i = 0; i < 5; ++i) {
    EXPECT_THROW(
        Manifold::BatchBoolean({Manifold(overlapping), halfCube, sphere,
                                sphere.Translate({0.3, 0.1, 0.05})},
                               OpType::Add)
            .Status(),
        geometryErr);
  }
}
#endif

TEST(Boolean, BatchUnionExtendsGroupBounds) {
  constexpr int count = 32;
  for (int axis : {0, 1, 2}) {
    for (bool reverse : {false, true}) {
      SCOPED_TRACE(testing::Message() << axis << ", " << reverse);
      std::vector<Manifold> input;
      for (int i = 0; i < count; ++i) {
        vec3 position(0.0);
        position[axis] = 3.0 * (reverse ? count - 1 - i : i);
        input.push_back(Manifold::Cube()
                            .WithPrecision(i % 2 ? 1e-6 : 1e-9)
                            .Translate(position));
      }
      input.push_back(Manifold());
      vec3 position(0.0);
      position[axis] = reverse ? -0.5 : 3.0 * (count - 1) + 0.5;
      input.push_back(Manifold::Cube().Translate(position));
      const Manifold joined = Manifold::BatchBoolean(input, OpType::Add);
      EXPECT_EQ(joined.Status(), Manifold::Error::NoError);
      EXPECT_NEAR(joined.Volume(), count + 0.5, 1e-8);
      EXPECT_EQ(joined.Decompose().size(), count);
    }
  }
}

TEST(Boolean, BatchUnionEmptyInputKeepsPairGrouping) {
  const Manifold empty;
  const Manifold a = Manifold::Cube();
  const Manifold b = Manifold::Cube().Translate({3, 0, 0});
  const Manifold c = Manifold::Cube().Translate({0.5, 0, 0});
  for (bool separated : {false, true}) {
    SCOPED_TRACE(separated);
    std::vector<Manifold> input = {a, empty};
    if (separated) input.push_back(b);
    input.push_back(c);
    const Manifold joined = Manifold::BatchBoolean(input, OpType::Add);
    ASSERT_EQ(joined.Status(), Manifold::Error::NoError);
    EXPECT_NEAR(joined.Volume(), separated ? 2.5 : 1.5, 1e-12);
    // An empty child's expanded box is non-finite. Taking the coarse
    // shortcut changes the original grouping and removes a source run,
    // even though the volume is unchanged.
    EXPECT_EQ(joined.NumVert(), separated ? 20 : 12);
    EXPECT_EQ(joined.NumTri(), separated ? 32 : 20);
    EXPECT_EQ(joined.GetMeshGL64().runOriginalID.size(), separated ? 3 : 2);
  }
}

// Regression: Compose() in csg_tree.cpp used to read the global atomic
// Manifold::Impl::meshIDCounter_ twice — once when shifting `triRef.meshID`
// values and once when shifting `meshIDtransform` keys. If another thread
// advanced the counter between the two reads, the offsets disagreed and
// the resulting Impl had `triRef.meshID` values not present in
// `meshIDtransform`. After IncrementMeshIDs's HashTable lookup, those
// orphan meshIDs collapsed to 0, and GetMeshGL64 emitted runs with the
// default Relation's `originalID = -1` (UINT32_MAX as uint32).
//
// MANIFOLD_PAR guard: emscripten/WASM builds without pthreads can't
// construct std::thread and abort at runtime; the bug also can't manifest
// without concurrent CSG, so skipping there is fine.
#if MANIFOLD_PAR == 1
TEST(Boolean, BatchBooleanComposeMeshIDStable) {
  // Three pairwise-disjoint cubes — forces the Compose path inside
  // BatchBoolean(Add).
  auto build = []() {
    Manifold a = Manifold::Cube(vec3(1, 1, 1)).AsOriginal();
    Manifold b =
        Manifold::Cube(vec3(1, 1, 1)).AsOriginal().Translate({3, 0, 0});
    Manifold c =
        Manifold::Cube(vec3(1, 1, 1)).AsOriginal().Translate({0, 3, 0});
    return Manifold::BatchBoolean({a, b, c}, OpType::Add);
  };

  // Several worker threads each running the same pipeline. The internal
  // ReserveIDs calls during their CSG ops provide the cross-thread counter
  // contention the bug needs.
  std::atomic<int> orphans{0};
  auto worker = [&]() {
    for (int i = 0; i < 200; ++i) {
      MeshGL64 m = build().GetMeshGL64();
      for (uint32_t orig : m.runOriginalID) {
        if (orig == std::numeric_limits<uint32_t>::max()) ++orphans;
      }
    }
  };

  std::vector<std::thread> ts;
  for (int t = 0; t < 8; ++t) ts.emplace_back(worker);
  for (auto& t : ts) t.join();

  EXPECT_EQ(orphans.load(), 0)
      << "Compose produced runs with originalID = -1; indicates a "
         "non-atomic meshIDCounter_ snapshot.";
}

// Regression: a CSG leaf is realized lazily on first const access -
// CsgLeafNode::GetImpl rewrites pImpl_/transform_. A Manifold and its copies
// share the node but not its lock, so two threads realizing one shared node at
// once tore the meshID mapping and faces came back with originalID = -1.
TEST(Boolean, ConcurrentSharedNodeOriginalIDStable) {
  constexpr int kThreads = 8;
  constexpr int kRounds = 256;
  // Each view shares original's realized Impl with a pending transform, so its
  // first touch realizes it - the contended write.
  const Manifold original = Manifold::Cube(vec3(2)).AsOriginal();
  const auto origID = static_cast<uint32_t>(original.OriginalID());
  const size_t expectTri = original.NumTri();
  std::vector<Manifold> shared;
  shared.reserve(kRounds);
  for (int r = 0; r < kRounds; ++r)
    shared.push_back(original.Translate({0.1 * r, 0, 0}));

  SpinBarrier barrier(kThreads);
  std::atomic<int> bad{0};
  auto worker = [&]() {
    for (int r = 0; r < kRounds; ++r) {
      barrier.Sync();
      const MeshGL m = shared[r].GetMeshGL();
      if (m.NumTri() != expectTri) ++bad;
      // A transformed view keeps the original's per-face id in runOriginalID.
      for (uint32_t orig : m.runOriginalID)
        if (orig != origID) ++bad;  // includes the -1 (UINT32_MAX) collapse
    }
  };
  std::vector<std::thread> ts;
  for (int t = 0; t < kThreads; ++t) ts.emplace_back(worker);
  for (auto& t : ts) t.join();

  EXPECT_EQ(bad.load(), 0)
      << "concurrent realization of a shared CSG leaf corrupted originalID or "
         "the mesh; also flagged as a data race under ThreadSanitizer.";
}

// Companion for CsgOpNode's lazy-eval cache_: a shared, unevaluated op node is
// evaluated by all threads at once via per-thread Manifold copies (which share
// pNode_ but get their own pNodeMutex_). Without the guarded cache_
// read/publish the concurrent evaluation tears the result.
TEST(Boolean, ConcurrentSharedOpNodeOriginalIDStable) {
  constexpr int kThreads = 8;
  constexpr int kRounds = 256;
  const Manifold a = Manifold::Cube(vec3(2)).AsOriginal();
  // Disjoint union: each result keeps runs from both originals, none collapsed.
  std::vector<Manifold> shared;
  shared.reserve(kRounds);
  for (int r = 0; r < kRounds; ++r)
    shared.push_back(
        a + Manifold::Cube(vec3(0.2)).Translate({10.0 + 0.1 * r, 0, 0}));
  // Probe a throwaway union so the shared nodes stay unevaluated until the
  // race.
  const size_t expectTri =
      (a + Manifold::Cube(vec3(0.2)).Translate({10, 0, 0})).NumTri();

  SpinBarrier barrier(kThreads);
  std::atomic<int> bad{0};
  auto worker = [&]() {
    for (int r = 0; r < kRounds; ++r) {
      Manifold m = shared[r];  // copy shares the op node, own pNodeMutex_
      barrier.Sync();
      const MeshGL mesh = m.GetMeshGL();
      if (mesh.NumTri() != expectTri) ++bad;
      for (uint32_t orig : mesh.runOriginalID)
        if (orig == std::numeric_limits<uint32_t>::max()) ++bad;  // -1 collapse
    }
  };
  std::vector<std::thread> ts;
  for (int t = 0; t < kThreads; ++t) ts.emplace_back(worker);
  for (auto& t : ts) t.join();

  EXPECT_EQ(bad.load(), 0)
      << "concurrent evaluation of a shared CsgOpNode corrupted originalID or "
         "the mesh; also flagged as a data race under ThreadSanitizer.";
}
#endif  // MANIFOLD_PAR == 1

TEST(Boolean, BatchBoolean) {
  Manifold cube = Manifold::Cube({100, 100, 1});
  Manifold cylinder1 = Manifold::Cylinder(1, 30).Translate({-10, 30, 0});
  Manifold cylinder2 = Manifold::Cylinder(1, 20).Translate({110, 20, 0});
  Manifold cylinder3 = Manifold::Cylinder(1, 40).Translate({50, 110, 0});

  Manifold intersect = Manifold::BatchBoolean(
      {cube, cylinder1, cylinder2, cylinder3}, OpType::Intersect);

  EXPECT_TRUE(intersect.IsEmpty());

  Manifold add = Manifold::BatchBoolean({cube, cylinder1, cylinder2, cylinder3},
                                        OpType::Add);

  ExpectMeshes(add, {{150, 296}});
  EXPECT_FLOAT_EQ(add.Volume(), 16290.478);
  EXPECT_FLOAT_EQ(add.SurfaceArea(), 33156.594);

  Manifold subtract = Manifold::BatchBoolean(
      {cube, cylinder1, cylinder2, cylinder3}, OpType::Subtract);

  ExpectMeshes(subtract, {{102, 200}});
  EXPECT_FLOAT_EQ(subtract.Volume(), 7226.043);
  EXPECT_FLOAT_EQ(subtract.SurfaceArea(), 14904.597);
}

TEST(Boolean, BatchBooleanUnequalMeshSizes) {
  const Manifold sphere = Manifold::Sphere(1, {64});
  for (const OpType op : {OpType::Add, OpType::Intersect}) {
    std::vector<Manifold> inputs{sphere};
    for (int i = 0; i < 16; ++i) {
      // Every small cube lies inside the sphere; every large cube contains it.
      // Both operations must recover the sphere despite very different mesh
      // sizes and intermediate results in the reduction heap.
      const double size = op == OpType::Add ? 0.25 : 2.5;
      inputs.push_back(Manifold::Cube(vec3(size), true)
                           .Translate({0.003 * i, 0.001 * i, 0}));
    }
    for (int order = 0; order < 3; ++order) {
      const Manifold result = Manifold::BatchBoolean(inputs, op);
      EXPECT_EQ(result.Status(), Manifold::Error::NoError);
      EXPECT_EQ(result.NumTri(), sphere.NumTri());
      EXPECT_NEAR(result.Volume(), sphere.Volume(), 1e-10);
      EXPECT_NEAR(result.SurfaceArea(), sphere.SurfaceArea(), 1e-10);
      std::rotate(inputs.begin(), inputs.begin() + 5, inputs.end());
    }
  }
}

TEST(Boolean, NonFiniteTransformInUnion) {
  const Manifold cube = Manifold::Cube();
  const Manifold other = cube.Translate({3, 0, 0});
  const double inf = std::numeric_limits<double>::infinity();
  for (const double value :
       {inf, -inf, std::numeric_limits<double>::quiet_NaN()}) {
    for (int column = 0; column < 4; ++column) {
      for (int row = 0; row < 3; ++row) {
        SCOPED_TRACE(testing::Message()
                     << value << " at " << column << ", " << row);
        mat3x4 transform(la::identity);
        transform[column][row] = value;
        const Manifold evaluated = cube.Transform(transform);
        ASSERT_EQ(evaluated.Status(), Manifold::Error::NonFiniteVertex);
        for (const bool first : {false, true}) {
          const Manifold pending = cube.Transform(transform);
          const Manifold result = first ? pending + other : other + pending;
          const Manifold reference =
              first ? evaluated + other : other + evaluated;
          EXPECT_NO_THROW({ EXPECT_EQ(result.Status(), reference.Status()); });
        }
      }
    }
  }
}

TEST(Boolean, NonFiniteTransformInBatchBoolean) {
  const Manifold cube = Manifold::Cube();
  const double inf = std::numeric_limits<double>::infinity();
  // Include the single-leaf case and both sides of BatchUnion's chunk limit.
  for (const int count : {1, 3, 1000, 1001}) {
    for (const int badIndex : {0, count - 1}) {
      SCOPED_TRACE(testing::Message() << count << " leaves, bad " << badIndex);
      for (const OpType op :
           {OpType::Add, OpType::Subtract, OpType::Intersect}) {
        std::vector<Manifold> pending;
        for (int i = 0; i < count; ++i)
          pending.push_back(cube.Translate({3.0 * i, 0, 0}));
        pending[badIndex] = cube.Translate({inf, 0, 0});
        std::vector<Manifold> evaluated = pending;
        // Keep the pending leaf independent: Status() caches its transform.
        evaluated[badIndex] = cube.Translate({inf, 0, 0});
        ASSERT_EQ(evaluated[badIndex].Status(),
                  Manifold::Error::NonFiniteVertex);
        const Manifold reference = Manifold::BatchBoolean(evaluated, op);
        ASSERT_EQ(reference.Status(), Manifold::Error::NonFiniteVertex);
        const Manifold result = Manifold::BatchBoolean(pending, op);
        EXPECT_NO_THROW({ EXPECT_EQ(result.Status(), reference.Status()); });
      }
    }
  }
}

TEST(Boolean, NonFiniteTransformStatusPrecedence) {
  const Manifold cube = Manifold::Cube();
  const Manifold other = cube.Translate({3, 0, 0});
  const double inf = std::numeric_limits<double>::infinity();
  // Include an empty input and a still-pending Boolean, not only mesh leaves.
  for (int sourceIndex = 0; sourceIndex < 3; ++sourceIndex) {
    const auto source = [&]() {
      if (sourceIndex == 0) return Manifold();
      if (sourceIndex == 1) return Manifold::Sphere(0);
      return cube + cube.Translate({0.5, 0, 0});
    };
    const Manifold evaluated = source().Translate({inf, 0, 0});
    const auto expected = evaluated.Status();
    ASSERT_EQ(expected, sourceIndex == 1 ? Manifold::Error::InvalidConstruction
                                         : Manifold::Error::NonFiniteVertex);
    const Manifold pending = source().Translate({inf, 0, 0});
    EXPECT_NO_THROW({
      EXPECT_EQ(Manifold::BatchBoolean({pending, other}, OpType::Add).Status(),
                expected);
    });
  }
  ExecutionContext ctx;
  ctx.Cancel();
  const Manifold pending = cube.Translate({inf, 0, 0}) + other;
  EXPECT_EQ(pending.WithContext(ctx).Status(), Manifold::Error::Cancelled);
  // Valid empty inputs keep their existing success semantics.
  const Manifold emptyUnion =
      Manifold::BatchBoolean({Manifold(), other}, OpType::Add);
  EXPECT_EQ(emptyUnion.Status(), Manifold::Error::NoError);
  EXPECT_DOUBLE_EQ(emptyUnion.Volume(), 1.0);
}

namespace {
// Convex face pieces, as lists of x, y, z corners, swept by a cube of the
// given half-size (a Minkowski sum of a voxel shape's faces, which is full of
// exactly coplanar faces): their union in one batch must come out as the
// union taken one piece at a time.
void ExpectSweptPiecesUnion(const std::vector<std::vector<double>>& pieces,
                            double size) {
  std::vector<Manifold> hulls;
  for (const auto& corners : pieces) {
    std::vector<vec3> points;
    for (size_t i = 0; i < corners.size(); i += 3)
      for (const int x : {-1, 1})
        for (const int y : {-1, 1})
          for (const int z : {-1, 1})
            points.push_back(vec3(corners[i], corners[i + 1], corners[i + 2]) +
                             vec3(x, y, z) * size);
    hulls.push_back(Manifold::Hull(points));
  }
  const Manifold batch = Manifold::BatchBoolean(hulls, OpType::Add);
  Manifold oneByOne = hulls[0];
  for (size_t i = 1; i < hulls.size(); ++i) oneByOne += hulls[i];
  EXPECT_NEAR(batch.Volume(), oneByOne.Volume(), 1e-9 * oneByOne.Volume());
  EXPECT_NEAR(batch.SurfaceArea(), oneByOne.SurfaceArea(),
              1e-9 * oneByOne.SurfaceArea());
}
}  // namespace

// Where a face normal component was exactly zero, the earlier tie-break
// directions, which follow the normals, could decide a tie both ways, and
// BatchBoolean's unions left a zero-volume flap of overlapping triangles.
TEST(Boolean, CoplanarBatchUnion) {
  const std::vector<std::vector<double>> pieces = {
      {8390772, 25172316, 41953860, 8390772, 114489228, 131270772, 97707684,
       114489228, 131270772},
      {8390772, 25172316, 41953860, 97707684, 114489228, 131270772, 8390772,
       25172316, 220587684},
      {97707684, 131270772, 131270772, 106098456, 139661544, 122880000, 8390772,
       237369228, 220587684},
      {8390772, 237369228, 220587684, 8390772, 25172316, 220587684, 97707684,
       114489228, 131270772, 97707684, 131270772, 131270772},
      {16781544, 245760000, 16781544, 106098456, 139661544, 122880000, 97707684,
       131270772, 131270772, 8390772, 131270772, 131270772, 8390772, 245760000,
       16781544},
      {106098456, 139661544, 122880000, 139661544, 139661544, 122880000,
       237369228, 245760000, 228978456, 8390772, 245760000, 228978456, 8390772,
       237369228, 220587684},
  };
  ExpectSweptPiecesUnion(pieces, 2457600);
}

// Edges of P and Q on one line, with the same faces either side, are parallel
// in projection, where a tie was decided by the old rule from the faces'
// normals: equal, so by their rounding or not at all. BatchBoolean's unions
// left a zero-volume flap.
TEST(Boolean, CollinearEdgesBatchUnion) {
  const std::vector<std::vector<double>> pieces = {
      {73728000, 201523200, 22118400, 137625600, 137625600, 86016000, 231014400,
       208896000, 14745600, 73728000, 208896000, 14745600},
      {122880000, 108134400, 144998400, 137625600, 108134400, 159744000,
       208896000, 36864000, 231014400, 208896000, 14745600, 231014400,
       122880000, 14745600, 144998400},
      {346521600, 122880000, 122880000, 346521600, 14745600,  122880000,
       260505600, 14745600,  36864000,  231014400, 44236800,  7372800,
       231014400, 201523200, 7372800,   245760000, 216268800, 22118400,
       253132800, 216268800, 29491200},
      {14745600, 36864000, 231014400, 14745600, 44236800, 238387200, 7372800,
       44236800, 231014400},
      {7372800, 201523200, 231014400, 14745600, 201523200, 238387200, 14745600,
       208896000, 231014400},
      {108134400, 115507200, 231014400, 108134400, 108134400, 238387200,
       137625600, 108134400, 238387200, 137625600, 115507200, 231014400},
      {137625600, 115507200, 231014400, 137625600, 108134400, 238387200,
       245760000, 216268800, 238387200, 245760000, 223641600, 231014400},
      {152371200, 238387200, 122880000, 231014400, 238387200, 201523200,
       231014400, 238387200, 44236800},
      {7372800, 44236800, 231014400, 7372800, 201523200, 231014400, 7372800,
       122880000, 152371200},
      {253132800, 208896000, 238387200, 253132800, 201523200, 245760000,
       260505600, 208896000, 231014400},
      {260505600, 208896000, 231014400, 245760000, 223641600, 231014400,
       245760000, 216268800, 238387200, 253132800, 208896000, 238387200},
      {144998400, 231014400, 122880000, 144998400, 122880000, 122880000,
       242073600, 219955200, 219955200, 231014400, 231014400, 208896000},
      {108134400, 115507200, 231014400, 137625600, 115507200, 231014400,
       137625600, 115507200, 167116800, 122880000, 115507200, 152371200,
       108134400, 115507200, 167116800},
      {231014400, 231014400, 36864000, 144998400, 231014400, 122880000,
       152371200, 238387200, 122880000, 231014400, 238387200, 44236800},
      {231014400, 231014400, 208896000, 242073600, 219955200, 219955200,
       245760000, 223641600, 216268800, 231014400, 238387200, 201523200},
      {122880000, 115507200, 152371200, 122880000, 108134400, 144998400,
       108134400, 108134400, 159744000, 110592000, 113049600, 162201600},
      {152371200, 238387200, 122880000, 144998400, 231014400, 122880000,
       231014400, 231014400, 208896000, 231014400, 238387200, 201523200},
      {14745600, 208896000, 231014400, 14745600, 122880000, 144998400, 7372800,
       122880000, 152371200, 7372800, 201523200, 231014400},
      {245760000, 216268800, 22118400, 245760000, 223641600, 29491200,
       253132800, 216268800, 29491200},
      {122880000, 115507200, 152371200, 137625600, 115507200, 167116800,
       135168000, 113049600, 162201600},
      {137625600, 108134400, 159744000, 122880000, 108134400, 144998400,
       122880000, 115507200, 152371200, 135168000, 113049600, 162201600},
      {148684800, 119193600, 148684800, 137625600, 108134400, 159744000,
       135168000, 113049600, 162201600, 144998400, 122880000, 152371200},
      {245760000, 223641600, 216268800, 245760000, 223641600, 231014400,
       260505600, 208896000, 231014400, 346521600, 122880000, 122880000},
      {346521600, 122880000, 122880000, 260505600, 208896000, 231014400,
       260505600, 208896000, 260505600, 339148800, 130252800, 339148800,
       346521600, 122880000, 339148800},
      {93388800, 122880000, 144998400, 14745600, 122880000, 144998400, 14745600,
       208896000, 231014400, 93388800, 130252800, 152371200},
      {14745600, 122880000, 144998400, 14745600, 36864000, 231014400, 7372800,
       44236800, 231014400, 7372800, 122880000, 152371200},
      {245760000, 223641600, 231014400, 245760000, 223641600, 216268800,
       242073600, 219955200, 219955200},
  };
  ExpectSweptPiecesUnion(pieces, 7372800);
}

// Swept face pieces with their corners moved by up to 8x the tie tolerance.
// Ties shift comparisons by up to tol, and an extrapolated crossing could put
// an edge-face pair beyond tol, where the broad phase didn't look for it; the
// faces' new edges then didn't close into loops and a release build crashed.
TEST(Boolean, TieReachWithinBroadPhase) {
  const std::vector<std::vector<vec3>> hulls = {
      {{5933171.9995238213, 22714716.000057332, 39496260.000251256},
       {5933171.9989524754, 22714715.999117792, 44411459.999446616},
       {5933171.9998154342, 27629915.999130972, 39496259.999150768},
       {10848372.000114594, 22714716.000184383, 39496259.999733359},
       {10848372.000912903, 22714715.999368619, 44411460.000444435},
       {10848371.998934455, 27629916.000207659, 39496259.999489024},
       {5933172.0005570957, 112031628.00054891, 133728372.00083925},
       {5933172.0010065436, 116946828.00038597, 128813172.00080018},
       {5933172.0000941679, 116946828.00035273, 133728371.99928208},
       {100165284.00020041, 112031627.99903189, 128813171.99899341},
       {100165284.00099257, 112031628.00062613, 133728372.00034028},
       {100165284.00048369, 116946827.99981065, 128813172.00047664},
       {100165283.99938406, 116946827.99997906, 133728371.99991706}},
      {{5933172.0010318272, 234911628.00019982, 218130083.99929783},
       {5933171.9997240566, 234911627.99973357, 223045284.00075388},
       {5933171.999528789, 239826827.99938533, 218130083.99940264},
       {5933172.0007925536, 239826828.00081331, 223045283.9993144},
       {10848372.000566745, 234911627.99897727, 223045284.00104564},
       {10848371.999838663, 239826828.00085419, 218130083.99933782},
       {10848371.99930747, 239826827.99950826, 223045283.99933097},
       {95250083.999651715, 128813171.99966849, 128813172.00061867},
       {95250084.000075668, 128813172.00061968, 133728372.00091676},
       {100165283.99966106, 128813171.99893782, 128813171.99991679},
       {103640856.0000135, 137203943.99936268, 120422399.99971741},
       {103640856.00007004, 142119144.00058144, 120422399.99977161},
       {108556055.99949318, 137203944.00045016, 120422399.99916007},
       {108556056.00018032, 137203944.00066164, 125337599.99902551},
       {108556055.99934056, 142119144.00085351, 120422400.00104116},
       {108556055.9994711, 142119144.00100523, 125337599.9995008},
       {100165283.99948484, 128813172.00022171, 133728371.99896541}},
      {{5933172.000579834, 22714715.999948882, 218130083.99910191},
       {5933172.0006833691, 22714716.000324652, 223045284.0004262},
       {10848371.999146832, 22714715.999958582, 218130083.99922636},
       {10848371.999465054, 22714715.999797001, 223045283.99994576},
       {5933171.9994299067, 239826827.99953941, 218130083.99998271},
       {5933172.000743405, 239826828.00006032, 223045283.9997904},
       {10848371.999528069, 239826828.00040245, 218130083.99983528},
       {10848371.998996811, 239826827.99913597, 223045283.99894264},
       {95250083.999432668, 112031628.00092712, 128813171.99958333},
       {100165284.0007956, 112031627.99984427, 128813172.00017366},
       {100165283.99927248, 112031627.99931455, 133728372.00068122},
       {95250083.999126494, 133728371.99970494, 128813171.9991616},
       {100165283.99913253, 133728371.99934672, 128813171.99983242},
       {100165284.0005192, 133728371.99904262, 133728372.00004923}},
      {{5933172.000852067, 128813171.99992201, 128813171.99993366},
       {5933171.9993507266, 128813171.99978223, 133728371.99975634},
       {5933171.999499443, 133728372.00010563, 133728371.99969386},
       {5933171.9994109338, 243302399.9990561, 14323943.999855841},
       {5933172.0001239982, 248217600.00015983, 14323943.999004491},
       {5933172.0005210768, 248217599.99946705, 19239143.999449778},
       {10848371.999505458, 248217600.00088385, 19239143.999857236},
       {19239144.000821415, 243302399.99971455, 14323944.000301898},
       {19239143.999894802, 248217600.00052258, 14323943.999240793},
       {19239144.000947971, 248217599.9995406, 19239143.999882426},
       {95250083.999684483, 128813171.99982558, 128813172.00011076},
       {95250083.999071851, 128813171.99956167, 133728372.0005184},
       {95250084.000028595, 133728372.00002801, 133728372.00027679},
       {100165284.00050369, 128813172.00062722, 128813172.00081883},
       {100165283.99979374, 128813172.00009625, 133728372.00002313},
       {100165283.99920432, 133728371.99968459, 133728372.00088462},
       {108556056.00007141, 137203943.99945047, 120422400.00081666},
       {108556056.00089914, 137203944.00045934, 125337600.0006575},
       {108556056.00052473, 142119143.99910617, 120422399.99943347},
       {108556056.00076102, 142119143.99893531, 125337599.9991165}},
      {{103640855.99964717, 137203944.00049761, 120422400.00087538},
       {103640855.99947599, 137203944.00057408, 125337599.99965216},
       {103640856.00102103, 142119143.99971345, 120422399.99975768},
       {5933172.0000957195, 234911627.99976182, 218130083.99950951},
       {5933172.000531178, 234911628.00087953, 223045283.99977997},
       {5933171.9995087488, 239826827.99907085, 218130083.99976939},
       {5933172.0003452608, 243302400.00031659, 231436056.00042355},
       {5933172.0003472157, 248217600.00048625, 226520855.99969319},
       {5933172.0006595477, 248217599.99998301, 231436055.99983546},
       {142119144.00074229, 137203944.00026315, 120422399.99956721},
       {142119143.99928084, 137203943.99926022, 125337599.99894974},
       {142119143.99984926, 142119143.99927115, 120422400.00067087},
       {239826828.00054792, 243302399.99984455, 226520855.99952969},
       {239826827.99930415, 243302400.00035706, 231436056.00097376},
       {239826827.99954858, 248217599.99906513, 226520856.00021729},
       {234911627.9998562, 248217600.00037652, 231436055.9996461},
       {239826827.99978614, 248217599.99950948, 231436056.00008646}},
  };
  std::vector<Manifold> parts;
  for (const auto& points : hulls) parts.push_back(Manifold::Hull(points));
  const Manifold batch = Manifold::BatchBoolean(parts, OpType::Add);
  EXPECT_EQ(batch.Status(), Manifold::Error::NoError);
  EXPECT_GT(batch.Volume(), 0.0);
}

// Regression for #1672: a sub-tree shared between two trees must survive when
// one of those trees is destroyed without being evaluated. Previously the
// CsgOpNode destructor emptied descendant impls regardless of whether they
// were still referenced by other live trees, which then manifested as empty
// positive_children in Add/Intersect finalize and a crash in BatchUnion.
TEST(Boolean, SharedSubtreeAfterSiblingDestroyed) {
  Manifold a = Manifold::Cube(vec3(1));
  Manifold b = Manifold::Cube(vec3(1)).Translate(vec3(0.5, 0, 0));
  Manifold c = Manifold::Cube(vec3(1)).Translate(vec3(1.0, 0, 0));
  Manifold shared = a + b;
  Manifold tree2 = shared - c;
  {
    Manifold tree1 = shared + c;
    // tree1 goes out of scope here, its destructor runs while its impl
    // still has original children (never evaluated).
  }
  // Build the same tree without sharing so we can compare — a partial
  // corruption that didn't crash would show up as a tri-count mismatch.
  Manifold reference = (Manifold::Cube(vec3(1)) +
                        Manifold::Cube(vec3(1)).Translate(vec3(0.5, 0, 0))) -
                       Manifold::Cube(vec3(1)).Translate(vec3(1.0, 0, 0));
  EXPECT_EQ(tree2.Status(), Manifold::Error::NoError);
  EXPECT_EQ(tree2.NumTri(), reference.NumTri());
}

// Two cubes offset vertically and booleaned inside / outside a third cube.
// A subsequent union of these two solids should not contain any internal
// triangles along the shared internal face.
//
//             +--------+  z = 100
//             |   b1   |
//    +--------+        |  z = 70
//    |   b2   :        |
//    |        +--------+  z = 0
//    |        |
//    +--------+           z = -30
//    : = shared internal face, should be removed by union
TEST(Boolean, PartialCoincidentFaceUnion) {
  MeshGL64 cube = Manifold::Cube(vec3(100)).Refine(8).GetMeshGL64();
  cube.faceID.resize(cube.NumTri());
  std::iota(cube.faceID.begin(), cube.faceID.end(), 0);
  const Manifold block(cube);
  for (int angle = 1; angle <= 45; ++angle) {
    SCOPED_TRACE("angle = " + std::to_string(angle));
    const Manifold clipper = Manifold::Cube(vec3(150, 300, 200))
                                 .Translate(vec3(-150, -150, -50))
                                 .Rotate(0, 0, -angle);
    const Manifold b1 = block - clipper;
    const Manifold b2 = block.Translate(vec3(0, 0, -30)) ^ clipper;
    const Manifold result = b1 + b2;

    EXPECT_EQ(result.Status(), Manifold::Error::NoError);
    EXPECT_EQ(result.Genus(), 0);
    EXPECT_NEAR(result.Volume(), b1.Volume() + b2.Volume(), 1e-6);
    // Check that the internal face is dropped
    const double overlap = 100 / std::cos(angle * kPi / 180) * 70;
    EXPECT_NEAR(result.SurfaceArea(),
                b1.SurfaceArea() + b2.SurfaceArea() - 2 * overlap, 1e-6);
  }
}

// A point outside but within tolerance of the surface counts as inside, before
// and after a boolean operation, including along a coincident face.
TEST(Boolean, PointWithinToleranceOfCoincidentEdge) {
  const Manifold block = Manifold::Cube(vec3(100));
  const Manifold clipper = Manifold::Cube(vec3(150, 300, 200))
                               .Translate(vec3(-150, -150, -50))
                               .Rotate(0, 0, -30);
  const Manifold b1 = block - clipper;
  const Manifold b2 = block.Translate(vec3(0, 0, -30)) ^ clipper;
  const Manifold result = b1 + b2;
  const double tol = 100 * result.GetPrecision();
  const vec3 edge(50 * std::tan(kPi / 6), 50, 70);
  const vec3 out(-std::cos(kPi / 6), std::sin(kPi / 6), 1);
  const vec3 within = edge + out * (tol / 4);
  const vec3 beyond = edge + out * (4 * tol);
  for (const Manifold& m : {b1, b2, result}) {
    const auto w = m.WindingNumber({within, beyond});
    EXPECT_NE(w[0], 0);
    EXPECT_EQ(w[1], 0);
  }
}

// Faces of the two cubes meet at an angle near tolerance over size, so a band
// as wide as a face is within tolerance. Tie decisions there assemble a
// reversed face loop, which cleanup removes. The result must be the cube.
TEST(Boolean, ReversedFaceNearCoincidentCubes) {
  const std::vector<double> vertA = {
      0.99734743141841853,  -1.0847200733239233, 2.1397851442542604,
      -1.909632850343659,   -0.4950347305107915, 1.6906339025573989,
      1.1952912847113493,   -2.2189604661831654, -0.63047061327970055,
      -1.7116889970507283,  -1.6292751233700336, -1.0796218549765622,
      1.7116889970507283,   1.6292751233700336,  1.0796218549765622,
      -1.1952912847113493,  2.2189604661831654,  0.63047061327970055,
      1.909632850343659,    0.4950347305107915,  -1.6906339025573989,
      -0.99734743141841853, 1.0847200733239233,  -2.1397851442542604,
  };
  const std::vector<double> vertB = {
      0.99734748557661035,  -1.0847201064306684,  2.1397850493602868,
      -1.90963279564509,    -0.49503475852363438, 1.6906338108537413,
      1.1952913347783287,   -2.2189604960784139,  -0.63047070978090436,
      -1.7116889464433718,  -1.6292751481713801,  -1.0796219482874501,
      1.7116890545416337,   1.6292750904986646,   1.0796217629307401,
      -1.1952912266800668,  2.2189604384056985,   0.63047052442419416,
      1.9096329037433519,   0.49503470085091889,  -1.6906339962104513,
      -0.99734737747834867, 1.0847200487579529,   -2.1397852347169972,
  };
  const std::vector<uint64_t> tri = {
      1, 0, 4, 2, 4, 0, 1, 3, 0, 3, 1, 5, 3, 2, 0, 3, 7, 2,
      5, 4, 6, 5, 1, 4, 6, 4, 2, 7, 6, 2, 7, 3, 5, 7, 5, 6,
  };
  MeshGL64 ma, mb;
  ma.numProp = mb.numProp = 3;
  ma.vertProperties = vertA;
  mb.vertProperties = vertB;
  ma.triVerts = mb.triVerts = tri;
  const Manifold a = Manifold(ma).WithPrecision(1e-7);
  const Manifold b = Manifold(mb).WithPrecision(1e-7);
  const Manifold r = a ^ b;
  EXPECT_EQ(r.Status(), Manifold::Error::NoError);
  EXPECT_EQ(r.Genus(), 0);
  EXPECT_NEAR(r.Volume(), 27, 1e-5);
}

// Each result is a unit cube cut from two large slabs, so its epsilon is much
// smaller than the slabs' tie tolerance. Ties reverse a sliver in one result
// and leave a zero-area triangle far from its input plane in the other, and
// both results are still correct.
TEST(Boolean, SmallResultOfLargeOperands) {
  struct Slabs {
    double L, angle, dz;
    vec2 axis;
    vec3 rot;
  };
  const Slabs cases[] = {
      {10, -1.5302060700305386e-09, 2.0583456248727546e-11,
       vec2(-0.051629104578829077, -0.18896875767901877),
       vec3(40.434154788774144, -31.008382069476838, 87.560911149332583)},
      {100, -1.5759222574005132e-09, 1.3515367384088895e-11,
       vec2(0.80409122224676888, -0.51422962661727234),
       vec3(51.37586185344373, 112.55081549824821, 7.7132140902083313)},
  };
  for (const Slabs& c : cases) {
    const Manifold a = Manifold::Cube({c.L + 0.5, c.L + 0.5, 1})
                           .Translate({-c.L, -0.5, -0.5})
                           .Rotate(c.rot.x, c.rot.y, c.rot.z);
    const Manifold b = Manifold::Cube({c.L + 0.5, c.L + 0.5, 1})
                           .Translate({-0.5, -c.L, -0.5 + c.dz})
                           .Rotate(c.angle * c.axis.x, c.angle * c.axis.y, 0)
                           .Rotate(c.rot.x, c.rot.y, c.rot.z);
    const Manifold r = a ^ b;
    EXPECT_EQ(r.Status(), Manifold::Error::NoError);
    EXPECT_EQ(r.Genus(), 0);
    EXPECT_NEAR(r.Volume(), 1, 1e-9);
    EXPECT_NEAR(r.SurfaceArea(), 6, 1e-9);
  }
}

// At coarse precision, the union of these near-coincident boxes leaves a fin
// folded back over its neighbors, about 400 epsilon tall and reversed against
// its input face. MatchesTriNormals must report it.
TEST(Boolean, FoldedFinNearCoincidentBoxes) {
  const std::vector<double> vertA = {
      -0.6936660034033052,  -1.222891477479243,  -0.27309603709979652,
      -0.80760569126423831, -0.9276506258286451, 0.73379486185570175,
      -0.10029503297106053, 1.1161688887336911,  -0.89181021166659935,
      -0.21423472083199363, 1.4114097403842889,  0.11508068728889892,
      0.21423472083199363,  -1.4114097403842889, -0.11508068728889892,
      0.10029503297106053,  -1.1161688887336911, 0.89181021166659935,
      0.80760569126423831,  0.9276506258286451,  -0.73379486185570175,
      0.6936660034033052,   1.222891477479243,   0.27309603709979652,
  };
  const std::vector<double> vertB = {
      -0.69727681350214143,  -1.2197970040442989,  -0.27826660323721814,
      -0.81252411163228044,  -0.92766719894581062, 0.72938260784739872,
      -0.096978146658575043, 1.119877578365253,    -0.88790919866694606,
      -0.21222544478871405,  1.4120073834637412,   0.11974001241767088,
      0.20984321434726813,   -1.4110581232234405,  -0.11906814012778644,
      0.09459591621712915,   -1.1189283181249523,  0.88858107095683048,
      0.81014188119083463,   0.92861645918611135,  -0.72871073555751431,
      0.69489458306069563,   1.2207462642845996,   0.27893847552710255,
  };
  const std::vector<uint64_t> tri = {
      1, 0, 4, 2, 4, 0, 1, 3, 0, 3, 1, 5, 3, 2, 0, 3, 7, 2,
      5, 4, 6, 5, 1, 4, 6, 4, 2, 7, 6, 2, 7, 3, 5, 7, 5, 6,
  };
  ManifoldParamGuard paramGuard;
  ManifoldParams().intermediateChecks = false;
  MeshGL64 ma, mb;
  ma.numProp = mb.numProp = 3;
  ma.vertProperties = vertA;
  mb.vertProperties = vertB;
  ma.triVerts = mb.triVerts = tri;
  const Manifold r =
      Manifold(ma).WithPrecision(1e-3) + Manifold(mb).WithPrecision(1e-3);
  EXPECT_EQ(r.Status(), Manifold::Error::NoError);
  // The fold adds surface area: the union is 11.9746 at fine precision. If tie
  // handling stops producing the fold, this no longer pins anything.
  const bool folded = r.SurfaceArea() > 12;
  EXPECT_EQ(r.MatchesTriNormals(), !folded);
}

// Transformed empty operands have infinite bounds and a non-identity pending
// transform, which must not result in NaN bounds or precision in BatchUnion.
TEST(Boolean, BatchBooleanWithTransformedEmpty) {
  auto emptyExtrude = []() {
    return Manifold::Extrude(Polygons{}, 1).Translate({0, 0, -1});
  };
  auto emptyIntersect = []() {
    return (Manifold::Cube(vec3(1)).Translate({5, 5, 5}) ^
            Manifold::Cube(vec3(1)))
        .Translate({0, 0, -1});
  };

  const Manifold pocket = Manifold::BatchBoolean(
      {Manifold::Cube(vec3(1)),
       Manifold::Cube(vec3(0.5)).Translate({0.25, 0.25, 0.5}), emptyExtrude()},
      OpType::Subtract);
  EXPECT_EQ(pocket.Status(), Manifold::Error::NoError);
  EXPECT_EQ(pocket.Genus(), 0);
  EXPECT_NEAR(pocket.Volume(), 0.875, 1e-6);
  EXPECT_NEAR(pocket.SurfaceArea(), 7.0, 1e-6);

  for (const Manifold& cut :
       {Manifold::Cube(vec3(0.5)).Translate({0.5, 0.5, 0.5}),
        Manifold::Cube(vec3(0.5))}) {
    for (const Manifold& empty :
         {emptyExtrude(), emptyIntersect(),
          Manifold().Rotate(45, 0, 0).Scale({2, 2, 2}).Translate({0, 0, -1})}) {
      const Manifold corner = Manifold::BatchBoolean(
          {Manifold::Cube(vec3(1)), cut, empty}, OpType::Subtract);
      EXPECT_EQ(corner.Status(), Manifold::Error::NoError);
      EXPECT_EQ(corner.Genus(), 0);
      EXPECT_NEAR(corner.Volume(), 0.875, 1e-6);
      EXPECT_NEAR(corner.SurfaceArea(), 6.0, 1e-6);
    }
  }

  const Manifold cube = Manifold::Cube(vec3(0.5));
  for (const std::vector<Manifold>& inputs :
       {std::vector<Manifold>{cube, emptyExtrude()},
        std::vector<Manifold>{emptyExtrude(), cube}}) {
    const Manifold u = Manifold::BatchBoolean(inputs, OpType::Add);
    EXPECT_EQ(u.Status(), Manifold::Error::NoError);
    EXPECT_TRUE(std::isfinite(u.GetPrecision()));
    EXPECT_GT(u.GetPrecision(), 0.0);
    EXPECT_TRUE(u.BoundingBox().IsFinite());
    EXPECT_NEAR(u.Volume(), 0.125, 1e-6);
  }
}

// Operands that overlap must still be united, not just composed, when a
// transformed empty one is among them.
TEST(Boolean, UnionOverlappingWithTransformedEmpty) {
  const Manifold a = Manifold::Cube(vec3(2));
  const Manifold b = a.Translate({1, 0, 0});
  const Manifold noOverlap = a ^ a.Translate({5, 0, 0});
  ASSERT_TRUE(noOverlap.IsEmpty());

  for (const Manifold& empty :
       {Manifold().Translate({1, 0, 0}), noOverlap.Translate({1, 0, 0}),
        noOverlap.Rotate(10, 20, 30)}) {
    for (const Manifold& u :
         {Manifold::BatchBoolean({empty, a, b}, OpType::Add),
          Manifold::BatchBoolean({a, empty, b}, OpType::Add),
          Manifold::BatchBoolean({a, b, empty}, OpType::Add), a + empty + b}) {
      EXPECT_EQ(u.Status(), Manifold::Error::NoError);
      EXPECT_NEAR(u.Volume(), 12, 1e-12);
      EXPECT_NEAR(u.SurfaceArea(), 32, 1e-12);
    }
  }
}

#if MANIFOLD_PAR == 1
// A thread that waits in an isolated region only runs tasks of that region.
// This never finishes if the triangulation waits for tasks of another one and
// there are no other threads to run them.
TEST(Boolean, IsolatedSingleThread) {
  tbb::global_control limit(tbb::global_control::max_allowed_parallelism, 1);
  // Large enough for the triangulation to go parallel (1e5 faces).
  const Manifold sphere = Manifold::Sphere(1, {512});
  Manifold result;
  tbb::this_task_arena::isolate([&] {
    result = sphere - sphere.Translate({0.3, 0.2, 0.1});
    EXPECT_EQ(result.Status(), Manifold::Error::NoError);
  });
  EXPECT_GT(result.NumTri(), 100000);
  EXPECT_EQ(result.Genus(), 0);
}
#endif  // MANIFOLD_PAR == 1
