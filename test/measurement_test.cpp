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

// Tests for measurement-style queries on Manifolds:
//   - `Manifold::RayCast` (ray-mesh intersection)
//   - `Manifold::MinGap` (inter-manifold distance)
//   - `DistanceTriangleTriangleSquared` (the per-triangle primitive
//     MinGap is built on)

#include <cmath>
#include <limits>
#include <utility>

#include "../src/tri_dist.h"
#include "gtest/gtest.h"
#include "manifold/manifold.h"
#include "samples.h"

using namespace manifold;

TEST(Measurement, RayCastHitCube) {
  // Ray through center along Z — also tests watertight shared edge at (0,0)
  Manifold cube = Manifold::Cube(vec3(1), true);

  auto hits = cube.RayCast(vec3(0, 0, -5), vec3(0, 0, 5));
  ASSERT_EQ(hits.size(), 2);
  EXPECT_LT(hits[0].distance, hits[1].distance);
  EXPECT_FLOAT_EQ(hits[0].position.z, -0.5);
  EXPECT_FLOAT_EQ(hits[1].position.z, 0.5);
  // Bottom face normal should point -Z, top +Z
  EXPECT_FLOAT_EQ(hits[0].normal.z, -1.0);
  EXPECT_FLOAT_EQ(hits[1].normal.z, 1.0);
  EXPECT_EQ(hits[0].crossing, 1);
  EXPECT_EQ(hits[1].crossing, -1);
}

TEST(Measurement, RayCastMiss) {
  Manifold cube = Manifold::Cube(vec3(1), true);
  EXPECT_EQ(cube.RayCast(vec3(10, 10, -5), vec3(10, 10, 5)).size(), 0);
}

TEST(Measurement, RayCastNonFinite) {
  const Manifold cube = Manifold::Cube(vec3(2), true);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  EXPECT_TRUE(cube.RayCast(vec3(nan, 0, 0), vec3(5, 0, 0)).empty());
  EXPECT_TRUE(cube.RayCast(vec3(-5, 0, 0), vec3(nan, 0, 0)).empty());
  EXPECT_TRUE(cube.RayCast(vec3(-5, 0, 0), vec3(inf, 0, 0)).empty());
  EXPECT_TRUE(cube.RayCast(vec3(-inf, 0, 0), vec3(5, 0, 0)).empty());
}

TEST(Measurement, RayCastDiagonal) {
  // Diagonal ray — not axis-aligned
  Manifold cube = Manifold::Cube(vec3(1), true);

  auto hits = cube.RayCast(vec3(-5, -5, -5), vec3(5, 5, 5));
  ASSERT_EQ(hits.size(), 2);
  EXPECT_FLOAT_EQ(hits[0].position.z, -0.5);
}

TEST(Measurement, RayCastBehindOrigin) {
  Manifold cube = Manifold::Cube(vec3(1), true);
  EXPECT_EQ(cube.RayCast(vec3(0, 0, 5), vec3(0, 0, 10)).size(), 0);
}

TEST(Measurement, RayCastSphere) {
  Manifold sphere = Manifold::Sphere(1.0, {128});

  auto hits = sphere.RayCast(vec3(0, 0, -5), vec3(0, 0, 5));
  ASSERT_EQ(hits.size(), 2);
  EXPECT_NEAR(la::length(hits[0].position), 1.0, 1e-4);

  EXPECT_EQ(sphere.RayCast(vec3(2, 2, -5), vec3(2, 2, 5)).size(), 0);
}

TEST(Measurement, RayCastTwoCubes) {
  Manifold c1 = Manifold::Cube(vec3(1), true);
  Manifold c2 = Manifold::Cube(vec3(1), true).Translate(vec3(0, 0, 5));
  Manifold both = c1 + c2;

  auto hits = both.RayCast(vec3(0, 0, -5), vec3(0, 0, 10));
  ASSERT_EQ(hits.size(), 4);
  EXPECT_FLOAT_EQ(hits[0].position.z, -0.5);
  EXPECT_FLOAT_EQ(hits[1].position.z, 0.5);
  EXPECT_FLOAT_EQ(hits[2].position.z, 4.5);
  EXPECT_FLOAT_EQ(hits[3].position.z, 5.5);
}

TEST(Measurement, RayCastEmpty) {
  Manifold empty;
  EXPECT_EQ(empty.RayCast(vec3(0, 0, -5), vec3(0, 0, 5)).size(), 0);
}

TEST(Measurement, RayCastAlongX) {
  Manifold cube = Manifold::Cube(vec3(1), true);

  auto hits = cube.RayCast(vec3(-5, 0, 0), vec3(5, 0, 0));
  ASSERT_EQ(hits.size(), 2);
  EXPECT_FLOAT_EQ(hits[0].position.x, -0.5);
}

TEST(Measurement, RayCastAlongY) {
  Manifold cube = Manifold::Cube(vec3(1), true);

  auto hits = cube.RayCast(vec3(0, -5, 0), vec3(0, 5, 0));
  ASSERT_EQ(hits.size(), 2);
  EXPECT_FLOAT_EQ(hits[0].position.y, -0.5);
}

TEST(Measurement, RayCastZeroLength) {
  Manifold cube = Manifold::Cube(vec3(1), true);
  EXPECT_EQ(cube.RayCast(vec3(0, 0, 0), vec3(0, 0, 0)).size(), 0);
}

TEST(Measurement, RayCastWatertightVertex) {
  // Ray exactly through a vertex. Symbolic perturbation should assign
  // the hit to exactly one triangle per face.
  Manifold cube = Manifold::Cube(vec3(1), true);

  auto hits = cube.RayCast(vec3(0.5, 0.5, -5), vec3(0.5, 0.5, 5));
  ASSERT_EQ(hits.size(), 2);
  EXPECT_FLOAT_EQ(hits[0].position.z, -0.5);
}

TEST(Measurement, RayCastSilhouetteEdge) {
  // Ray at the silhouette edge should return 0 or 2 hits, never 1.
  Manifold cube = Manifold::Cube(vec3(1), true);

  auto hits = cube.RayCast(vec3(0.5, 0, -5), vec3(0.5, 0, 5));
  EXPECT_TRUE(hits.size() == 0 || hits.size() == 2);
}

TEST(Measurement, RayCastCrossingMatchesWinding) {
  // The crossings along a ray must account for the change in winding number
  // between its ends. Aim rays at every vertex of a rotated cube, where
  // dot(normal, direction) is least reliable.
  const Manifold cube = Manifold::Cube(vec3(1.0), true).Rotate(30, 40, 50);
  const MeshGL64 mesh = cube.GetMeshGL64();
  for (size_t v = 0; v < mesh.NumVert(); ++v) {
    const double* p = &mesh.vertProperties[mesh.numProp * v];
    const vec3 vert(p[0], p[1], p[2]);
    for (int k = 0; k < 16; ++k) {
      const double theta = 0.7 * k;
      const vec3 dir =
          la::normalize(vec3(cos(theta), sin(theta), 0.5 * sin(3 * theta)));
      for (const double reach : {0.0, 1.0, 2.0}) {
        const vec3 origin = vert - 2.0 * dir;
        const vec3 endpoint = vert + reach * dir;
        const std::vector<int> w = cube.WindingNumber({origin, endpoint});
        int sum = 0;
        for (const RayHit& hit : cube.RayCast(origin, endpoint)) {
          EXPECT_TRUE(hit.crossing == 1 || hit.crossing == -1);
          sum += hit.crossing;
        }
        EXPECT_EQ(w[0] + sum, w[1])
            << "vert " << v << " dir " << k << " reach " << reach;
      }
    }
  }
}

TEST(Measurement, RayCastTiesAtGrazedVertex) {
  // A ray through the same vertex of a row of rotated cubes grazes each one,
  // giving a pair of hits at equal distance per cube. With more than 16 hits
  // std::sort is no longer stable in practice, so RayCast orders ties itself.
  // Each tied pair must still cancel.
  const Manifold cube = Manifold::Cube(vec3(1.0), true).Rotate(30, 40, 50);
  std::vector<Manifold> cubes;
  for (int i = 0; i < 20; ++i) cubes.push_back(cube.Translate({3.0 * i, 0, 0}));
  const Manifold row = Manifold::BatchBoolean(cubes, OpType::Add);
  const MeshGL64 mesh = cube.GetMeshGL64();
  int ties = 0;
  for (size_t v = 0; v < mesh.NumVert(); ++v) {
    const double* p = &mesh.vertProperties[mesh.numProp * v];
    const vec3 vert(p[0], p[1], p[2]);
    const std::vector<RayHit> hits =
        row.RayCast(vert - vec3(3, 0, 0), vert + vec3(60, 0, 0));
    for (size_t i = 1; i < hits.size(); ++i) {
      if (hits[i - 1].distance != hits[i].distance) continue;
      ++ties;
      EXPECT_EQ(hits[i - 1].crossing + hits[i].crossing, 0) << "vert " << v;
    }
  }
  EXPECT_GT(ties, 0);
}

TEST(Measurement, RayCastDistantObliqueGrazing) {
  const Manifold cube = Manifold::Cube(vec3(1.0), true)
                            .Rotate(30, 40, 50)
                            .Translate({1234, -3210, 2470});
  // The two crossings of this grazing segment round to the same parameter.
  // Unrounded slab intervals reject one of the faces: padding by the mesh
  // epsilon is lost when subtracting these much larger endpoint coordinates.
  const vec3 origin(0x1.3496918842dffp+10, -0x1.481e7a5cad4fcp+41,
                    -0x1.481e7a431b114p+39);
  const vec3 endpoint(0x1.3496918842dffp+10, 0x1.16e6b4c64f54dp+42,
                      0x1.16e6b4d318742p+40);
  const std::vector<RayHit> hits = cube.RayCast(origin, endpoint);
  ASSERT_EQ(hits.size(), 2);
  EXPECT_EQ(hits[0].crossing + hits[1].crossing, 0);
  EXPECT_DOUBLE_EQ(hits[0].distance, hits[1].distance);
}

namespace {
// Returns true if p lies on triangle tri of mesh, within tol.
bool PointOnTri(const MeshGL64& mesh, size_t tri, vec3 p, double tol) {
  vec3 v[3];
  for (const int i : {0, 1, 2}) {
    const double* q =
        &mesh.vertProperties[mesh.numProp * mesh.triVerts[3 * tri + i]];
    v[i] = vec3(q[0], q[1], q[2]);
  }
  const vec3 n = la::normalize(la::cross(v[1] - v[0], v[2] - v[0]));
  if (std::abs(la::dot(p - v[0], n)) > tol) return false;
  for (const int i : {0, 1, 2}) {
    if (la::dot(la::cross(v[(i + 1) % 3] - v[i], p - v[i]), n) < -tol)
      return false;
  }
  return true;
}
}  // namespace

TEST(Measurement, RayCastProvenance) {
  // A Boolean result has several runs, and its internal triangle order is not
  // the GetMeshGL order. Each hit must name the run's originalID and the
  // MeshGL faceID of a GetMeshGL triangle under the hit point.
  MeshGL64 cubeGL = Manifold::Cube(vec3(1), true).GetMeshGL64();
  cubeGL.runOriginalID = {Manifold::ReserveIDs(1)};
  cubeGL.faceID.resize(cubeGL.NumTri());
  for (size_t i = 0; i < cubeGL.NumTri(); ++i) cubeGL.faceID[i] = 100 + i;
  const Manifold cube(cubeGL);
  const Manifold sphere = Manifold::Sphere(0.6, {48}).AsOriginal();
  const Manifold cyl = Manifold::Cylinder(2, 0.2, 0.2, {32})
                           .AsOriginal()
                           .Translate({0.3, 0.3, -1});
  const Manifold result = (sphere - cube.Translate({0.5, 0.5, 0.5})) + cyl;
  const MeshGL64 mesh = result.GetMeshGL64();
  ASSERT_EQ(mesh.NumRun(), 3);
  ASSERT_EQ(mesh.faceID.size(), mesh.NumTri());

  int numHits = 0;
  for (int i = 0; i < 100; ++i) {
    const double x = -0.7 + 1.4 * ((i * 37) % 100) / 100.0;
    const double y = -0.7 + 1.4 * ((i * 91) % 100) / 100.0;
    for (const auto& [origin, endpoint] :
         {std::pair<vec3, vec3>{{x, y, -5}, {x, y, 5}},
          {{-5, x, y}, {5, x, y}},
          {{x, -5, y}, {x + 0.3, 5, y - 0.2}}}) {
      for (const RayHit& hit : result.RayCast(origin, endpoint)) {
        ++numHits;
        bool found = false;
        for (size_t run = 0; run < mesh.NumRun(); ++run) {
          for (size_t tri = mesh.runIndex[run] / 3;
               tri < mesh.runIndex[run + 1] / 3; ++tri) {
            if (mesh.runOriginalID[run] == hit.originalID &&
                mesh.faceID[tri] == hit.faceID &&
                PointOnTri(mesh, tri, hit.position, 1e-9)) {
              found = true;
            }
          }
        }
        EXPECT_TRUE(found) << "originalID " << hit.originalID << " faceID "
                           << hit.faceID << " at " << hit.position.x << ", "
                           << hit.position.y << ", " << hit.position.z;
      }
    }
  }
  EXPECT_GT(numHits, 100);
}

TEST(Measurement, MinGapCubeCube) {
  auto a = Manifold::Cube();
  auto b = Manifold::Cube().Translate({2, 2, 0});

  float distance = a.MinGap(b, 1.5);

  EXPECT_FLOAT_EQ(distance, sqrt(2));
}

TEST(Measurement, MinGapCubeCube2) {
  auto a = Manifold::Cube();
  auto b = Manifold::Cube().Translate({3, 3, 0});

  float distance = a.MinGap(b, 3);

  EXPECT_FLOAT_EQ(distance, sqrt(2) * 2);
}

TEST(Measurement, MinGapCubeSphereOverlapping) {
  auto a = Manifold::Cube();
  auto b = Manifold::Sphere(1);

  float distance = a.MinGap(b, 0.1);

  EXPECT_FLOAT_EQ(distance, 0);
}

TEST(Measurement, MinGapUnequalResolutionOperands) {
  const Manifold cube = Manifold::Cube();
  for (int segments : {16, 64}) {
    const Manifold sphere =
        Manifold::Sphere(1, {segments}).Translate({4, 0.5, 0.5});
    ASSERT_LT(cube.NumTri(), sphere.NumTri());
    for (double limit : {0.0, -0.25, 1.0, 2.01, 3.0}) {
      const double expected = std::min(2.0, std::abs(limit));
      EXPECT_NEAR(cube.MinGap(sphere, limit), expected, 1e-12);
      EXPECT_NEAR(sphere.MinGap(cube, limit), expected, 1e-12);
    }
  }
}

TEST(Measurement, MinGapRetessellatedOperands) {
  const Manifold cube = Manifold::Cube();
  for (int divisions : {2, 8}) {
    const Manifold dense = cube.Refine(divisions).Translate({3, 4, 0});
    ASSERT_LT(cube.NumTri(), dense.NumTri());
    // Retessellation leaves the cube unchanged: its closest corners are at
    // axis separations 2 and 3, regardless of which mesh supplies the queries.
    EXPECT_NEAR(cube.MinGap(dense, 4), std::sqrt(13.0), 1e-12);
    EXPECT_NEAR(dense.MinGap(cube, 4), std::sqrt(13.0), 1e-12);
  }
}

TEST(Measurement, MinGapTransformedFaceBounds) {
  const Manifold source = Manifold::Cube({1, 2, 3}, true).Refine(2);
  for (const vec3 scale : {vec3(1.5, 0.5, 2), vec3(-1.5, 0.5, 2)}) {
    for (const vec3 rotation : {vec3(0.0), vec3(90, 0, 90), vec3(23, 37, 51)}) {
      const auto transform = [&](const Manifold& mesh) {
        return mesh.Scale(scale)
            .Rotate(rotation.x, rotation.y, rotation.z)
            .Translate({10, -20, 30});
      };
      const Manifold a = transform(source);
      const Manifold b = transform(source.Translate({1.25, 0, 0}));
      for (double limit : {0.2, 0.4, 1.0}) {
        const double expected = std::min(0.375, limit);
        EXPECT_NEAR(a.MinGap(b, limit), expected, 1e-10);
        EXPECT_NEAR(b.MinGap(a, limit), expected, 1e-10);
      }
    }
  }
}

TEST(Measurement, MinGapAcrossSeparatedComponents) {
  const Manifold cube = Manifold::Cube(vec3(1), true).Refine(2);
  std::vector<Manifold> first, second;
  const std::array<double, 4> gaps = {2, 1.25, 0.5, 0.125};
  for (int i = 0; i < 4; ++i) {
    first.push_back(cube.Translate({4.0 * i, 0, 0}));
    second.push_back(cube.Translate({4.0 * i, 1 + gaps[i], 0}));
  }
  const Manifold a = Manifold::BatchBoolean(first, OpType::Add);
  const Manifold b = Manifold::BatchBoolean(second, OpType::Add);
  for (double angle : {0.0, 37.0, 145.0}) {
    for (double scale : {1e-6, 1.0, 1e6}) {
      const Manifold rotatedA =
          a.Rotate(angle, angle / 2, -angle / 3).Scale(vec3(scale));
      const Manifold rotatedB =
          b.Rotate(angle, angle / 2, -angle / 3).Scale(vec3(scale));
      for (double limit : {0.0625, 0.125, 0.5, 100.0}) {
        SCOPED_TRACE(testing::Message() << "angle=" << angle << " scale="
                                        << scale << " limit=" << limit);
        const double expected = std::min(limit, 0.125);
        EXPECT_NEAR(rotatedA.MinGap(rotatedB, limit * scale) / scale, expected,
                    1e-10);
        EXPECT_NEAR(rotatedB.MinGap(rotatedA, limit * scale) / scale, expected,
                    1e-10);
      }
    }
  }
}

TEST(Measurement, MinGapPreservesThinFaceKernelZeros) {
  // Ill-conditioned thin faces can produce conservative zero distances in
  // the kernel. Compare with every triangle pair, without spatial pruning.
  const auto allPairsGap = [](const Manifold& a, const Manifold& b) {
    if (!(a ^ b).IsEmpty()) return 0.0;
    const MeshGL64 left = a.GetMeshGL64(), right = b.GetMeshGL64();
    double distance = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < left.NumTri(); ++i) {
      for (size_t j = 0; j < right.NumTri(); ++j) {
        std::array<vec3, 3> p, q;
        for (int k = 0; k < 3; ++k) {
          p[k] = left.GetVertPos(left.triVerts[3 * i + k]);
          q[k] = right.GetVertPos(right.triVerts[3 * j + k]);
        }
        distance = std::min(distance, DistanceTriangleTriangleSquared(p, q));
      }
    }
    return std::sqrt(distance);
  };
  for (const vec3 parameters : {vec3(1e3, 1e-6, 1e-3), vec3(1e6, 1e-3, 1e-6),
                                vec3(1e6, 1e-3, 1e-3), vec3(1e6, 1e-3, 0.1)}) {
    SCOPED_TRACE(testing::Message()
                 << parameters.x << " " << parameters.y << " " << parameters.z);
    const Manifold thin = Manifold::Cube({parameters.x, 1, parameters.y}, true)
                              .WithPrecision(kMinRelativePrecision)
                              .Refine(2);
    const Manifold a = thin.Rotate(73, 146, 0);
    const Manifold b = thin.Translate({0, 0, parameters.y * (1 + parameters.z)})
                           .Rotate(73, 146, 0);
    EXPECT_DOUBLE_EQ(a.MinGap(b, 2 * parameters.x), allPairsGap(a, b));
    EXPECT_DOUBLE_EQ(b.MinGap(a, 2 * parameters.x), allPairsGap(b, a));
  }
}

TEST(Measurement, MinGapSphereSphere) {
  auto a = Manifold::Sphere(1);
  auto b = Manifold::Sphere(1).Translate({2, 2, 0});

  float distance = a.MinGap(b, 0.85);

  EXPECT_FLOAT_EQ(distance, 2 * sqrt(2) - 2);
}

TEST(Measurement, MinGapSphereSphereOutOfBounds) {
  auto a = Manifold::Sphere(1);
  auto b = Manifold::Sphere(1).Translate({2, 2, 0});

  float distance = a.MinGap(b, 0.8);

  EXPECT_FLOAT_EQ(distance, 0.8);
}

TEST(Measurement, MinGapBoundingBoxClearance) {
  const auto a = Manifold::Cube(vec3(1), true);
  const auto b = a.Translate({4, 5, 0});
  // The boxes have axis separations 3 and 4: their closest corners are 5 apart.
  // Check both sides of the bound as well as a diagonal gap whose individual
  // axis separations are less than the search distance.
  for (double limit : {0.25, 4.5, std::nextafter(5.0, 0.0), 5.0,
                       std::nextafter(5.0, 6.0), 6.0}) {
    const double expected = std::min(5.0, limit);
    EXPECT_DOUBLE_EQ(a.MinGap(b, limit), expected);
    EXPECT_DOUBLE_EQ(b.MinGap(a, limit), expected);
  }

  // Intersecting bounding boxes do not imply intersecting solids.
  const auto sphere = Manifold::Sphere(1, {32});
  const auto diagonal = sphere.Translate({2, 2, 0});
  EXPECT_DOUBLE_EQ(sphere.MinGap(diagonal, 0.5), 0.5);
  EXPECT_NEAR(sphere.MinGap(diagonal, 1), 2 * std::sqrt(2) - 2, 1e-12);
  EXPECT_DOUBLE_EQ(a.MinGap(a.Translate({0.5, 0, 0}), 0.25), 0);
}

TEST(Measurement, MinGapBoundingBoxEmptyAndNonpositiveLimits) {
  const auto cube = Manifold::Cube();
  const auto far = cube.Translate({10, 0, 0});
  EXPECT_DOUBLE_EQ(Manifold().MinGap(cube, 0.25), 0.25);
  EXPECT_DOUBLE_EQ(cube.MinGap(Manifold(), 0.25), 0.25);
  // Keep the existing nonpositive-limit behavior outside the positive-clearance
  // shortcut, including the absolute value returned for a negative limit.
  for (double limit : {0.0, -0.25}) {
    EXPECT_DOUBLE_EQ(cube.MinGap(far, limit), std::abs(limit));
    EXPECT_DOUBLE_EQ(cube.MinGap(cube, limit), 0);
  }
}

TEST(Measurement, MinGapBoundingBoxPendingCSG) {
  auto make = []() {
    return (Manifold::Cube() + Manifold::Cube().Translate({1, 0, 0}))
        .Rotate(0, 0, 90)
        .Translate({3, 4, 5});
  };
  for (double limit : {0.25, 7.0, 8.0}) {
    for (bool reverse : {false, true}) {
      // Leave both the Boolean and transforms unevaluated until MinGap.
      const auto a = make();
      const auto b = make().Translate({8, 0, 0});
      const double expected = std::min(7.0, limit);
      EXPECT_DOUBLE_EQ(reverse ? b.MinGap(a, limit) : a.MinGap(b, limit),
                       expected);
    }
  }
}

TEST(Measurement, MinGapBoundingBoxTouchingAndContained) {
  const auto outer = Manifold::Cube(vec3(10), true);
  const auto inner = Manifold::Cube(vec3(1), true).Rotate(15, 30, 45);
  // Separated surfaces of nested solids still have zero solid clearance.
  EXPECT_DOUBLE_EQ(outer.MinGap(inner, 0.25), 0);
  EXPECT_DOUBLE_EQ(inner.MinGap(outer, 0.25), 0);

  // Squaring a positive search cap can underflow to zero. A zero box gap
  // must still reach the solid-intersection check instead of returning the cap.
  const double tinyLimit = std::numeric_limits<double>::min();
  EXPECT_DOUBLE_EQ(outer.MinGap(inner, tinyLimit), 0);
  EXPECT_DOUBLE_EQ(inner.MinGap(outer, tinyLimit), 0);

  const auto cube = Manifold::Cube();
  EXPECT_DOUBLE_EQ(cube.MinGap(cube.Translate({1, 0, 0}), 0.25), 0);
  EXPECT_DOUBLE_EQ(cube.MinGap(cube.Translate({2, 0, 0}), tinyLimit),
                   tinyLimit);
  // Preserve the cap even for a positive gap below Boolean's tie tolerance.
  const double offset = std::nextafter(1.0, 2.0);
  const double limit = (offset - 1.0) / 2;
  EXPECT_DOUBLE_EQ(cube.MinGap(cube.Translate({offset, 0, 0}), limit), limit);
}

TEST(Measurement, MinGapClosestPointOnEdge) {
  auto a = Manifold::Cube({1, 1, 1}, true).Rotate(0, 0, 45);
  auto b =
      Manifold::Cube({1, 1, 1}, true).Rotate(0, 45, 0).Translate({2, 0, 0});

  float distance = a.MinGap(b, 0.7);

  EXPECT_FLOAT_EQ(distance, 2 - sqrt(2));
}

TEST(Measurement, MinGapClosestPointOnTriangleFace) {
  auto a = Manifold::Cube();
  auto b = Manifold::Cube().Scale({10, 10, 10}).Translate({2, -5, -1});

  float distance = a.MinGap(b, 1.1);

  EXPECT_FLOAT_EQ(distance, 1);
}

TEST(Measurement, MinGapFaceDistanceScalesWithUnits) {
  // The small box is directly above the interior of the large box's top face.
  // Changing units must not turn this positive clearance into an intersection.
  for (double scale : {1.0, 1e-3, 1e-4, 1e-6}) {
    SCOPED_TRACE(scale);
    const Manifold a = Manifold::Cube(vec3(scale));
    const Manifold b = Manifold::Cube(vec3(0.1 * scale))
                           .Translate(scale * vec3(0.2, 0.6, 1.2));
    ASSERT_EQ(a.Status(), Manifold::Error::NoError);
    ASSERT_EQ(b.Status(), Manifold::Error::NoError);
    ASSERT_TRUE((a ^ b).IsEmpty());
    EXPECT_NEAR(a.MinGap(b, 2 * scale) / scale, 0.2, 1e-12);
    EXPECT_NEAR(b.MinGap(a, 2 * scale) / scale, 0.2, 1e-12);
    EXPECT_NEAR(a.MinGap(b, 0.1 * scale) / scale, 0.1, 1e-12);
  }
}

TEST(Measurement, MingapAfterTransformations) {
  auto a = Manifold::Sphere(1, {512}).Rotate(30, 30, 30);
  auto b =
      Manifold::Sphere(1, {512}).Scale({3, 1, 1}).Rotate(0, 90, 45).Translate(
          {3, 0, 0});

  float distance = a.MinGap(b, 1.1);

  ASSERT_NEAR(distance, 1, 0.001);
}

TEST(Measurement, MingapStretchyBracelet) {
  auto a = StretchyBracelet();
  auto b = StretchyBracelet().Translate({0, 0, 20});

  float distance = a.MinGap(b, 10);

  ASSERT_NEAR(distance, 5, 0.001);
}

TEST(Measurement, MinGapAfterTransformationsOutOfBounds) {
  auto a = Manifold::Sphere(1, {512}).Rotate(30, 30, 30);
  auto b =
      Manifold::Sphere(1, {512}).Scale({3, 1, 1}).Rotate(0, 90, 45).Translate(
          {3, 0, 0});

  float distance = a.MinGap(b, 0.95);

  ASSERT_NEAR(distance, 0.95, 0.001);
}

TEST(Measurement, TriangleDistanceClosestPointsOnVertices) {
  std::array<vec3, 3> p = {vec3{-1, 0, 0}, vec3{1, 0, 0}, vec3{0, 1, 0}};

  std::array<vec3, 3> q = {vec3{2, 0, 0}, vec3{4, 0, 0}, vec3{3, 1, 0}};

  float distance = DistanceTriangleTriangleSquared(p, q);

  EXPECT_FLOAT_EQ(distance, 1);
}

TEST(Measurement, TriangleDistanceClosestPointOnEdge) {
  std::array<vec3, 3> p = {vec3{-1, 0, 0}, vec3{1, 0, 0}, vec3{0, 1, 0}};

  std::array<vec3, 3> q = {vec3{-1, 2, 0}, vec3{1, 2, 0}, vec3{0, 3, 0}};

  float distance = DistanceTriangleTriangleSquared(p, q);

  EXPECT_FLOAT_EQ(distance, 1);
}

TEST(Measurement, TriangleDistanceClosestPointOnEdge2) {
  std::array<vec3, 3> p = {vec3{-1, 0, 0}, vec3{1, 0, 0}, vec3{0, 1, 0}};

  std::array<vec3, 3> q = {vec3{1, 1, 0}, vec3{3, 1, 0}, vec3{2, 2, 0}};

  float distance = DistanceTriangleTriangleSquared(p, q);

  EXPECT_FLOAT_EQ(distance, 0.5);
}

TEST(Measurement, TriangleDistanceClosestPointOnFace) {
  std::array<vec3, 3> p = {vec3{-1, 0, 0}, vec3{1, 0, 0}, vec3{0, 1, 0}};

  std::array<vec3, 3> q = {vec3{-1, 2, -0.5}, vec3{1, 2, -0.5},
                           vec3{0, 2, 1.5}};

  float distance = DistanceTriangleTriangleSquared(p, q);

  EXPECT_FLOAT_EQ(distance, 1);
}

TEST(Measurement, TriangleFaceDistanceScalesWithUnits) {
  for (double scale : {1.0, 1e-3, 1e-4, 1e-6}) {
    SCOPED_TRACE(scale);
    const std::array<vec3, 3> p = {vec3(0.0), scale * vec3(1, 0, 0),
                                   scale * vec3(0, 1, 0)};
    const std::array<vec3, 3> q = {scale * vec3(0.2, 0.2, 0.2),
                                   scale * vec3(0.3, 0.2, 0.2),
                                   scale * vec3(0.2, 0.3, 0.2)};
    const double gapSquared = 0.04 * scale * scale;
    EXPECT_NEAR(DistanceTriangleTriangleSquared(p, q) / gapSquared, 1.0, 1e-12);
    EXPECT_NEAR(DistanceTriangleTriangleSquared(q, p) / gapSquared, 1.0, 1e-12);

    // Exactly degenerate triangles still use the edge/point fallback.
    const std::array<vec3, 3> point = {q[0], q[0], q[0]};
    const std::array<vec3, 3> origin = {p[0], p[0], p[0]};
    EXPECT_NEAR(
        DistanceTriangleTriangleSquared(point, origin) / (3 * gapSquared), 1.0,
        1e-12);
    EXPECT_NEAR(DistanceTriangleTriangleSquared(p, point) / gapSquared, 1.0,
                1e-12);
  }
}

TEST(Measurement, TriangleDistanceOverlapping) {
  std::array<vec3, 3> p = {vec3{-1, 0, 0}, vec3{1, 0, 0}, vec3{0, 1, 0}};

  std::array<vec3, 3> q = {vec3{-1, 0, 0}, vec3{1, 0.5, 0}, vec3{0, 1, 0}};

  float distance = DistanceTriangleTriangleSquared(p, q);

  EXPECT_FLOAT_EQ(distance, 0);
}

TEST(Measurement, TriangleDistanceEdgeThroughFace) {
  const std::array<vec3, 3> p = {vec3(-2, -2, 0), vec3(2, -2, 0),
                                 vec3(0, 2, 0)};
  const std::array<vec3, 3> q = {vec3(-0.25, 0, -1), vec3(0.75, 0, 1),
                                 vec3(-0.75, 0.25, 1)};
  // An edge crosses the other triangle's interior without touching its edges.
  EXPECT_DOUBLE_EQ(DistanceTriangleTriangleSquared(p, q), 0.0);
  EXPECT_DOUBLE_EQ(DistanceTriangleTriangleSquared(q, p), 0.0);
}

TEST(Measurement, NearParallelEdgeDistance) {
  for (double angle : {1e-4, 1e-6, 1e-8}) {
    for (double scale : {1.0, 1e6}) {
      SCOPED_TRACE(angle);
      SCOPED_TRACE(scale);
      const double gap = angle / 10;
      const vec3 p = vec3(-0.5, 0, 0) * scale;
      const vec3 a = vec3(1, 0, 0) * scale;
      const vec3 q = vec3(-0.5, -angle / 2, gap) * scale;
      const vec3 b = vec3(1, angle, 0) * scale;
      vec3 x, y;
      // The two segments cross at their midpoints when projected onto XY.
      EdgeEdgeDist(x, y, p, a, q, b);
      EXPECT_NEAR(la::length(x - y) / (gap * scale), 1.0, 1e-9);
      EXPECT_NEAR(x.x / scale, 0.0, 1e-9);
      EXPECT_NEAR(y.x / scale, 0.0, 1e-9);
      EdgeEdgeDist(y, x, q, b, p, a);
      EXPECT_NEAR(la::length(x - y) / (gap * scale), 1.0, 1e-9);
    }
  }
}

TEST(Measurement, MinGapNearParallelEdges) {
  for (double scale : {1.0, 1e6}) {
    SCOPED_TRACE(scale);
    const double angle = 1e-8;
    const double gap = angle / 10;
    // One tetrahedron lies at z <= 0, the other at z >= gap. Their boundary
    // edges cross in XY at (0, 0), so the exact solid-to-solid gap is gap.
    const Manifold a =
        Manifold::Hull(std::vector<vec3>{
                           {-0.5, 0, 0}, {0.5, 0, 0}, {0, 1, -1}, {0, -1, -1}})
            .Scale(vec3(scale));
    const Manifold b = Manifold::Hull(std::vector<vec3>{{-0.5, -angle / 2, gap},
                                                        {0.5, angle / 2, gap},
                                                        {0, 1, 1 + gap},
                                                        {0, -1, 1 + gap}})
                           .Scale(vec3(scale));
    ASSERT_EQ(a.Status(), Manifold::Error::NoError);
    ASSERT_EQ(b.Status(), Manifold::Error::NoError);
    EXPECT_NEAR(a.MinGap(b, 1e-3 * scale) / (gap * scale), 1.0, 1e-7);
    EXPECT_NEAR(b.MinGap(a, 1e-3 * scale) / (gap * scale), 1.0, 1e-7);
    EXPECT_NEAR(a.MinGap(b, gap * scale / 2) / (gap * scale), 0.5, 1e-7);
  }
}

// A tall box where the query point is far below the top face. The +Z ray from
// the point must reach the top face even though it's well outside the point's
// 3D bounding-box in Z. This exercises the XY-projected collider query.
TEST(Measurement, WindingTallBox) {
  Manifold box = Manifold::Cube(vec3(1, 1, 10), true);  // z in [-5, 5]
  const auto w =
      box.WindingNumber({{0, 0, -4}, {0, 0, 0}, {0, 0, 6}, {0, 0, -6}});
  EXPECT_EQ(w[0], 1);  // inside, near bottom
  EXPECT_EQ(w[1], 1);  // center
  EXPECT_EQ(w[2], 0);  // above
  EXPECT_EQ(w[3], 0);  // below
}

TEST(Measurement, WindingEmpty) {
  const auto w = Manifold{}.WindingNumber({{0, 0, 0}});
  ASSERT_EQ(w.size(), 1u);
  EXPECT_EQ(w[0], 0);
}

TEST(Measurement, WindingVerticalToleranceBand) {
  for (const double shift : {0.0, 1e6}) {
    const Manifold cube = Manifold::Cube(vec3(1), true)
                              .Translate({0, 0, shift})
                              .WithPrecision(1e-12);
    const double eps = cube.GetEpsilon();
    const double low = shift - 0.5, high = shift + 0.5;
    EXPECT_EQ(cube.WindingNumber({{0, 0, high + 0.25 * eps},
                                  {0, 0, high + 0.75 * eps},
                                  {0, 0, high + 2 * eps},
                                  {0, 0, low - 0.25 * eps},
                                  {0, 0, low - 0.75 * eps},
                                  {0, 0, low - 2 * eps}}),
              (std::vector<int>{1, 1, 0, 1, 1, 0}));
  }
}

TEST(Measurement, WindingRoundedVertexBand) {
  // Reduced from a layered-shape query at a vertex. At +epsilon, rounding
  // can place a contributing face just below point.z - epsilon.
  MeshGL64 mesh;
  mesh.vertProperties = {
      -0x1.aa0360729a4bfp-1, 0x1.b157d3f4ac1cbp+1, 0x1.493c971f39f78p-53,
      -0x1.ff7b3940db375p+0, 0x1.895ae42d5c09ap+1, 0x1.493c971f39f78p-53,
      -0x1.dc7fab54f3881p-1, 0x1.9d4a6c6848cdp+1,  -0x1.f1b86d02db31bp-2,
      -0x1.aa0360729a4bfp-1, 0x1.a87984b877945p+1, -0x1.08c74899992c7p-2,
      -0x1.6f3060fc1b20cp-1, 0x1.ad6710fda8278p+1, 0x1.493c971f39f78p-53,
      -0x1.aa0360729a4bfp-1, 0x1.895ae42d5c09ap+1, 0x1.2a7989078e113p+0,
      -0x1.8691d6ec0bceap-2, 0x1.895ae42d5c09ap+1, 0x1.6e389d1287bdap-1,
      -0x1.e5a907325543dp-1, 0x1.97df47c66a1b9p+1, 0x1.83f28d8cf120bp-3};
  mesh.triVerts = {1, 0, 2, 0, 3, 2, 0, 4, 3, 1, 5, 0, 0, 6, 4, 0, 5, 6,
                   7, 1, 2, 7, 2, 3, 7, 3, 4, 7, 5, 1, 7, 4, 6, 7, 6, 5};
  const Manifold fan(mesh);
  ASSERT_EQ(fan.Status(), Manifold::Error::NoError);
  const Manifold precise =
      fan.WithPrecision(0x1.02575ad59268cp-20 / fan.BoundingBox().Scale());
  const double x = mesh.vertProperties[0], y = mesh.vertProperties[1];
  std::vector<vec3> points;
  for (const double z :
       {-0x1.02575ad4edca7p-20, -0x1.02575ad4492c3p-21, 0x1.02575ad6dba55p-21,
        0x1.02575ad637071p-20, 0x1.02575ad5e4b7ep-19}) {
    for (const double near :
         {std::nextafter(z, -INFINITY), z, std::nextafter(z, INFINITY)})
      points.push_back({x, y, near});
  }
  EXPECT_EQ(precise.WindingNumber(points), std::vector<int>(points.size(), 0));
}

TEST(Measurement, WindingStackedComponents) {
  std::vector<Manifold> boxes;
  std::vector<vec3> points;
  std::vector<int> expected;
  for (int i = 0; i < 32; ++i) {
    const double z = 3.0 * i;
    boxes.push_back(Manifold::Cube(vec3(1), true).Translate({0, 0, z}));
    points.insert(points.end(), {{0.2, 0.1, z}, {0.2, 0.1, z + 1}});
    expected.insert(expected.end(), {1, 0});
  }
  const Manifold stack = Manifold::BatchBoolean(boxes, OpType::Add);
  EXPECT_EQ(stack.WindingNumber(points), expected);
}

// Watertight winding across shared cube edges and vertices - must be exactly
// 0 or 1, never 2 from double-counting.
TEST(Measurement, WindingWatertight) {
  Manifold cube = Manifold::Cube(vec3(1), true);
  const auto w =
      cube.WindingNumber({{0.4999, 0.4999, 0}, {0.5, 0, 0}, {0, 0, 0}});
  EXPECT_TRUE(w[0] == 0 || w[0] == 1);  // near shared vertex
  EXPECT_TRUE(w[1] == 0 || w[1] == 1);  // silhouette edge
  EXPECT_EQ(w[2], 1);                   // center
}

// Hollow shell (sphere - sphere): cavity center must return winding 0, wall
// point 1, outside 0. Proves real winding number, not just ray parity.
TEST(Measurement, WindingHollowShell) {
  Manifold shell = Manifold::Sphere(2, {32}) - Manifold::Sphere(1, {32});
  const auto w = shell.WindingNumber({{0, 0, 0}, {0, 0, 1.5}, {0, 0, 3}});
  EXPECT_EQ(w[0], 0);  // cavity
  EXPECT_EQ(w[1], 1);  // wall
  EXPECT_EQ(w[2], 0);  // outside
}

// Cross-check: winding != 0 agrees with RayCast hit-count parity.
TEST(Measurement, WindingMatchesRayCastParity) {
  Manifold cube = Manifold::Cube(vec3(1), true);
  const std::vector<vec3> pts = {{0, 0, 0}, {0.3, 0.2, 0.1}, {0.5, 0.5, 0.5},
                                 {0, 0, 1}, {0, 0, 2},       {-1, 0, 0}};
  const auto winding = cube.WindingNumber(pts);
  for (size_t i = 0; i < pts.size(); ++i) {
    const vec3& p = pts[i];
    const size_t hits = cube.RayCast(p, {p.x, p.y, p.z + 1e6}).size();
    EXPECT_EQ(winding[i] != 0, hits % 2 == 1)
        << "mismatch at (" << p.x << "," << p.y << "," << p.z << ")";
  }
}

TEST(Measurement, NearestPointCube) {
  const auto cube = Manifold::Cube();
  const double farX = 1e6;
  const auto hits = cube.NearestPoint({{2, 0.25, 0.75},
                                       {2, 2, 0.25},
                                       {2, 2, 2},
                                       {0.375, 0.5, 0.75},
                                       {0, 0.25, 0.75},
                                       {farX, 0.25, 0.75}});
  const vec3 expected[] = {{1, 0.25, 0.75}, {1, 1, 0.25},    {1, 1, 1},
                           {0.375, 0.5, 1}, {0, 0.25, 0.75}, {1, 0.25, 0.75}};
  const double distances[] = {1, std::sqrt(2.0), std::sqrt(3.0), 0.25,
                              0, farX - 1};
  ASSERT_EQ(hits.size(), 6u);
  for (size_t i = 0; i < hits.size(); ++i) {
    EXPECT_DOUBLE_EQ(hits[i].distance, distances[i]);
    EXPECT_DOUBLE_EQ(la::length(hits[i].position - expected[i]), 0);
  }
  EXPECT_EQ(hits[0].crossing, 1);
  EXPECT_EQ(hits[3].crossing, -1);
  EXPECT_EQ(hits[4].crossing, 0);
  EXPECT_EQ(hits.back().crossing, 1);
  EXPECT_EQ(hits[0].normal, vec3(1, 0, 0));
  EXPECT_EQ(hits[3].normal, vec3(0, 0, 1));
  EXPECT_TRUE(cube.NearestPoint({}).empty());
  const auto empty = Manifold().NearestPoint({{0, 0, 0}})[0];
  EXPECT_TRUE(std::isinf(empty.distance));
  EXPECT_EQ(empty.crossing, 0);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto invalid = cube.NearestPoint({{nan, 0, 0}})[0];
  EXPECT_TRUE(std::isinf(invalid.distance));
  EXPECT_EQ(invalid.crossing, 0);
}

TEST(Measurement, NearestPointBatchOrder) {
  const auto cube = Manifold::Cube();
  const std::vector<vec3> points = {{2, 0.25, 0.75}, {0.5, 0.5, 0.5},
                                    {0, 0.25, 0.75}, {2, 2, 2}};
  const auto expected = cube.NearestPoint(points);
  std::vector<vec3> batch;
  for (size_t i = 0; i < 513; ++i) batch.push_back(points[i % points.size()]);

  const auto hits = cube.NearestPoint(batch);
  ASSERT_EQ(hits.size(), batch.size());
  for (size_t i = 0; i < hits.size(); ++i) {
    const auto& ref = expected[i % points.size()];
    EXPECT_EQ(hits[i].position, ref.position);
    EXPECT_EQ(hits[i].normal, ref.normal);
    EXPECT_EQ(hits[i].distance, ref.distance);
    EXPECT_EQ(hits[i].crossing, ref.crossing);
    EXPECT_EQ(hits[i].faceID, ref.faceID);
    EXPECT_EQ(hits[i].originalID, ref.originalID);
  }
}

TEST(Measurement, NearestPointNearSurface) {
  const auto cube = Manifold::Cube();
  const double distance = 1e-6;  // Outside the winding tolerance.
  const auto hit = cube.NearestPoint({{-distance, 0.25, 0.75}}).front();
  EXPECT_DOUBLE_EQ(hit.distance, distance);
  EXPECT_EQ(hit.position, vec3(0, 0.25, 0.75));
  EXPECT_EQ(hit.crossing, 1);
}

TEST(Measurement, NearestPointHollowShell) {
  const Manifold shell =
      Manifold::Cube(vec3(4), true) - Manifold::Cube(vec3(2), true);
  const auto hits = shell.NearestPoint({{0.75, 0, 0}, {1.25, 0, 0}});
  ASSERT_EQ(hits.size(), 2u);
  EXPECT_EQ(hits[0].position, vec3(1, 0, 0));
  EXPECT_EQ(hits[1].position, hits[0].position);
  EXPECT_EQ(hits[0].normal, vec3(-1, 0, 0));
  EXPECT_EQ(hits[0].crossing, 1);
  EXPECT_EQ(hits[1].crossing, -1);
}

TEST(Measurement, NearestPointScaledFace) {
  const double scale = 1e62;
  const auto cube = Manifold::Cube().Scale(vec3(scale));
  const auto hits = cube.NearestPoint({scale * vec3(2, 0.25, 0.375)});
  ASSERT_EQ(hits.size(), 1u);
  EXPECT_DOUBLE_EQ(hits[0].distance / scale, 1);
  EXPECT_NEAR(la::length(hits[0].position / scale - vec3(1, 0.25, 0.375)), 0,
              1e-14);
}

TEST(Measurement, NearestPointMatchesBruteForce) {
  MeshGL64 input = Manifold::Cube({1, 2, 3}, true).Refine(3).GetMeshGL64();
  const auto originalID = Manifold::ReserveIDs(1);
  input.runOriginalID = {originalID};
  input.faceID.resize(input.NumTri());
  for (size_t i = 0; i < input.NumTri(); ++i) input.faceID[i] = 100 + i;
  const auto solid = Manifold(input).Scale({-1, 1.5, 0.7}).Rotate(13, 41, -28);
  const MeshGL64 mesh = solid.GetMeshGL64();
  const std::vector<vec3> points = {
      {2, 1.1, 1}, {-3.2, 1.1, -1}, {0.6, 0.2, -2.7}, {0.25, -0.3, 0.08}};
  const auto hits = solid.NearestPoint(points);
  ASSERT_EQ(hits.size(), points.size());
  ASSERT_EQ(mesh.faceID.size(), mesh.NumTri());
  for (size_t i = 0; i < points.size(); ++i) {
    const vec3 p = points[i];
    double best = std::numeric_limits<double>::infinity();
    bool foundFace = false;
    for (size_t tri = 0; tri < mesh.NumTri(); ++tri) {
      vec3 v[3];
      for (int j : {0, 1, 2})
        v[j] = mesh.GetVertPos(mesh.triVerts[3 * tri + j]);
      const vec3 n = la::normalize(la::cross(v[1] - v[0], v[2] - v[0]));
      const double offset = la::dot(p - v[0], n);
      if (PointOnTri(mesh, tri, p - offset * n, 1e-12))
        best = std::min(best, std::abs(offset));
      for (int j : {0, 1, 2}) {
        const vec3 edge = v[(j + 1) % 3] - v[j];
        const double t =
            la::clamp(la::dot(p - v[j], edge) / la::length2(edge), 0.0, 1.0);
        best = std::min(best, la::length(p - (v[j] + t * edge)));
      }
      if (mesh.faceID[tri] == hits[i].faceID &&
          PointOnTri(mesh, tri, hits[i].position, 1e-12))
        foundFace = true;
    }
    EXPECT_NEAR(hits[i].distance, best, 1e-12) << i;
    EXPECT_NEAR(la::length(p - hits[i].position), best, 1e-12) << i;
    EXPECT_EQ(hits[i].originalID, originalID) << i;
    EXPECT_TRUE(foundFace) << i;
  }
}
