// Copyright 2022 The Manifold Authors.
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
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <numeric>

#include "gtest/gtest.h"
#include "manifold/manifold.h"
#include "test.h"

using namespace manifold;

struct CubeVoid {
  double operator()(vec3 p) const {
    const vec3 min = p + vec3(1);
    const vec3 max = vec3(1) - p;
    const double min3 = std::min(min.x, std::min(min.y, min.z));
    const double max3 = std::min(max.x, std::min(max.y, max.z));
    return -1.0 * std::min(min3, max3);
  }
};

struct Layers {
  double operator()(vec3 p) const {
    int a = std::fmod(std::round(2 * p.z), 4.0);
    return a == 0 ? 1 : (a == 2 ? -1 : 0);
  }
};

// The bounding box of empty geometry gives an empty result with no error, so
// a level set bounded by an empty Manifold is empty.
TEST(SDF, EmptyBounds) {
  auto sphere = [](vec3 p) { return 1 - la::length(p); };
  ASSERT_EQ(Manifold().BoundingBox(), Box());
  ExecutionContext ctx;
  for (double edgeLength : {0.5, 2.0}) {
    for (const Manifold& m :
         {Manifold::LevelSet(sphere, Manifold().BoundingBox(), edgeLength),
          ctx.LevelSet(sphere, Box(), edgeLength, 0.5)}) {
      EXPECT_EQ(m.Status(), Manifold::Error::NoError);
      EXPECT_TRUE(m.IsEmpty());
    }
  }
  // An invalid edge length is an error even with empty bounds.
  for (double edgeLength : {0.0, -1.0, double(NAN)}) {
    EXPECT_EQ(Manifold::LevelSet(sphere, Box(), edgeLength).Status(),
              Manifold::Error::InvalidConstruction);
  }
}

TEST(SDF, InvalidGrid) {
  auto sphere = [](vec3 p) { return 1 - la::length(p); };
  const Box box(vec3(-1), vec3(1));
  EXPECT_EQ(Manifold::LevelSet(sphere, box, 0).Status(),
            Manifold::Error::InvalidConstruction);
  EXPECT_EQ(Manifold::LevelSet(sphere, box, -1).Status(),
            Manifold::Error::InvalidConstruction);
  EXPECT_EQ(Manifold::LevelSet(sphere, box, NAN).Status(),
            Manifold::Error::InvalidConstruction);
  Box nanBox = box;
  nanBox.max.x = NAN;
  EXPECT_EQ(Manifold::LevelSet(sphere, nanBox, 0.5).Status(),
            Manifold::Error::InvalidConstruction);
  Box invertedBox = box;
  std::swap(invertedBox.min, invertedBox.max);
  EXPECT_EQ(Manifold::LevelSet(sphere, invertedBox, 0.5).Status(),
            Manifold::Error::InvalidConstruction);
  Box infBox = box;
  infBox.max.x = INFINITY;
  EXPECT_EQ(Manifold::LevelSet(sphere, infBox, 0.5).Status(),
            Manifold::Error::InvalidConstruction);
  EXPECT_EQ(
      Manifold::LevelSet(sphere, Box(vec3(0.0), vec3(3e9, 1, 1)), 1).Status(),
      Manifold::Error::ResultTooLarge);
  EXPECT_EQ(Manifold::LevelSet(sphere, box, 1e-9).Status(),
            Manifold::Error::ResultTooLarge);
  EXPECT_EQ(Manifold::LevelSet(sphere, box, 1e-6).Status(),
            Manifold::Error::ResultTooLarge);
}

TEST(SDF, CoarseGridSamplesFiniteCoordinates) {
  const Box bounds(vec3(-1.0), vec3(1.0));
  for (const double edgeLength : {2.0, 3.0, 10.0}) {
    SCOPED_TRACE(edgeLength);
    int calls = 0;
    bool finite = true;
    const Manifold box = Manifold::LevelSet(
        [&](vec3 p) {
          ++calls;
          finite &= la::all(la::isfinite(p));
          return 1.0;
        },
        bounds, edgeLength, 0.0, -1.0, false);
    EXPECT_GT(calls, 0);
    EXPECT_TRUE(finite);
    EXPECT_EQ(box.Status(), Manifold::Error::NoError);
    EXPECT_FALSE(box.IsEmpty());
    EXPECT_NEAR(box.Volume(), 8.0, 1e-10);
    EXPECT_EQ(box.BoundingBox().min, bounds.min);
    EXPECT_EQ(box.BoundingBox().max, bounds.max);
  }
}

TEST(SDF, ThinBoundsKeepFiniteGridSpacing) {
  for (const int axis : {0, 1, 2}) {
    SCOPED_TRACE(axis);
    vec3 size(2.0);
    size[axis] = 0.1;
    const Box bounds(vec3(0.0), size);
    bool finite = true;
    const Manifold box = Manifold::LevelSet(
        [&](vec3 p) {
          finite &= la::all(la::isfinite(p));
          return 1.0;
        },
        bounds, 0.5, 0.0, -1.0, false);
    EXPECT_TRUE(finite);
    EXPECT_EQ(box.Status(), Manifold::Error::NoError);
    EXPECT_FALSE(box.IsEmpty());
    EXPECT_NEAR(box.Volume(), 0.4, 1e-10);
    EXPECT_EQ(box.BoundingBox().min, bounds.min);
    EXPECT_EQ(box.BoundingBox().max, bounds.max);
  }
}

TEST(SDF, DegenerateBoundsSampleFiniteCoordinates) {
  for (const vec3 size :
       {vec3(0, 2, 2), vec3(2, 0, 2), vec3(2, 2, 0), vec3(0.0)}) {
    SCOPED_TRACE(::testing::Message() << "size=(" << size.x << "," << size.y
                                      << "," << size.z << ")");
    bool finite = true;
    const Manifold empty = Manifold::LevelSet(
        [&](vec3 p) {
          finite &= la::all(la::isfinite(p));
          return 1.0;
        },
        {vec3(0.0), size}, 0.5, 0.0, -1.0, false);
    EXPECT_TRUE(finite);
    EXPECT_EQ(empty.Status(), Manifold::Error::NoError);
    EXPECT_TRUE(empty.IsEmpty());
  }
}

TEST(SDF, FiniteFieldScalingPreservesSurface) {
  const Box bounds(vec3(-1.0), vec3(1.0));
  for (const double tolerance : {-1.0, 1e-3}) {
    for (const double sign : {-1.0, 1.0}) {
      SCOPED_TRACE(::testing::Message()
                   << "tolerance=" << tolerance << ", sign=" << sign);
      const auto field = [sign](vec3 p) {
        return sign * std::tanh(20.0 * (0.3 - p.x));
      };
      const Manifold reference =
          Manifold::LevelSet(field, bounds, 0.5, 0.0, tolerance, false);
      const Manifold scaled =
          Manifold::LevelSet([field](vec3 p) { return 1e308 * field(p); },
                             bounds, 0.5, 0.0, tolerance, false);
      ASSERT_EQ(reference.Status(), Manifold::Error::NoError);
      ASSERT_EQ(scaled.Status(), Manifold::Error::NoError);
      EXPECT_NEAR(scaled.Volume(), reference.Volume(), 1e-10);

      const MeshGL64 expected = reference.GetMeshGL64();
      const MeshGL64 actual = scaled.GetMeshGL64();
      ASSERT_EQ(actual.NumVert(), expected.NumVert());
      ASSERT_EQ(actual.NumTri(), expected.NumTri());
      std::vector<uint64_t> actualToExpected(actual.NumVert());
      std::vector<bool> matched(expected.NumVert(), false);
      for (size_t i = 0; i < actual.NumVert(); ++i) {
        const vec3 position = actual.GetVertPos(i);
        ASSERT_TRUE(la::all(la::isfinite(position)));
        size_t closest = expected.NumVert();
        double distance = 1e-10;
        for (size_t j = 0; j < expected.NumVert(); ++j) {
          const double candidate =
              la::length(position - expected.GetVertPos(j));
          if (candidate < distance) {
            distance = candidate;
            closest = j;
          }
        }
        ASSERT_LT(closest, expected.NumVert());
        ASSERT_FALSE(matched[closest]);
        matched[closest] = true;
        actualToExpected[i] = closest;
      }
      const auto triangles = [](const MeshGL64& mesh,
                                const std::vector<uint64_t>& indices) {
        std::vector<std::array<uint64_t, 3>> result;
        for (size_t i = 0; i < mesh.triVerts.size(); i += 3) {
          const uint64_t a = indices[mesh.triVerts[i]];
          const uint64_t b = indices[mesh.triVerts[i + 1]];
          const uint64_t c = indices[mesh.triVerts[i + 2]];
          result.push_back(std::min(
              {std::array<uint64_t, 3>{a, b, c}, {b, c, a}, {c, a, b}}));
        }
        std::sort(result.begin(), result.end());
        return result;
      };
      std::vector<uint64_t> identity(expected.NumVert());
      std::iota(identity.begin(), identity.end(), 0);
      EXPECT_EQ(triangles(actual, actualToExpected),
                triangles(expected, identity));
    }
  }
}

TEST(SDF, SphereShell) {
  Manifold sphere = Manifold::LevelSet(
      [](vec3 pos) {
        const double r = la::length(pos);
        return la::min(1 - r, r - 0.995f);
      },
      {vec3(-1.1), vec3(1.1)}, 0.01, 0, 0.0001);

  EXPECT_NEAR(sphere.Genus(), 14235, 1000);

  if (options.exportModels) WriteTestOBJ("sphereShellSDF.obj", sphere);
}

TEST(SDF, CubeVoid) {
  CubeVoid voidSDF;

  EXPECT_EQ(voidSDF({0, 0, 0}), -1);
  EXPECT_EQ(voidSDF({0, 0, 1}), 0);
  EXPECT_EQ(voidSDF({0, 1, 1}), 0);
  EXPECT_EQ(voidSDF({-1, 0, 0}), 0);
  EXPECT_EQ(voidSDF({1, 1, -1}), 0);
  EXPECT_EQ(voidSDF({2, 0, 0}), 1);
  EXPECT_EQ(voidSDF({2, -2, 0}), 1);
  EXPECT_EQ(voidSDF({-2, 2, 2}), 1);
}

TEST(SDF, Bounds) {
  const double size = 4;
  const double edgeLength = 1;

  Manifold cubeVoid = Manifold::LevelSet(
      CubeVoid(), {vec3(-size / 2), vec3(size / 2)}, edgeLength);
  Box bounds = cubeVoid.BoundingBox();
  const double epsilon = cubeVoid.GetEpsilon();
  if (options.exportModels) WriteTestOBJ("cubeVoid.obj", cubeVoid);

  EXPECT_EQ(cubeVoid.Status(), Manifold::Error::NoError);
  EXPECT_EQ(cubeVoid.Genus(), -1);
  const double outerBound = size / 2;
  EXPECT_NEAR(bounds.min.x, -outerBound, epsilon);
  EXPECT_NEAR(bounds.min.y, -outerBound, epsilon);
  EXPECT_NEAR(bounds.min.z, -outerBound, epsilon);
  EXPECT_NEAR(bounds.max.x, outerBound, epsilon);
  EXPECT_NEAR(bounds.max.y, outerBound, epsilon);
  EXPECT_NEAR(bounds.max.z, outerBound, epsilon);
}

TEST(SDF, Bounds2) {
  const double size = 4;
  const double edgeLength = 1;

  Manifold cubeVoid = Manifold::LevelSet(
      CubeVoid(), {vec3(-size / 2), vec3(size / 2)}, edgeLength);
  Box bounds = cubeVoid.BoundingBox();
  const double epsilon = cubeVoid.GetEpsilon();
  if (options.exportModels) WriteTestOBJ("cubeVoid2.obj", cubeVoid);

  EXPECT_EQ(cubeVoid.Status(), Manifold::Error::NoError);
  EXPECT_EQ(cubeVoid.Genus(), -1);
  const double outerBound = size / 2;
  EXPECT_NEAR(bounds.min.x, -outerBound, epsilon);
  EXPECT_NEAR(bounds.min.y, -outerBound, epsilon);
  EXPECT_NEAR(bounds.min.z, -outerBound, epsilon);
  EXPECT_NEAR(bounds.max.x, outerBound, epsilon);
  EXPECT_NEAR(bounds.max.y, outerBound, epsilon);
  EXPECT_NEAR(bounds.max.z, outerBound, epsilon);
}

TEST(SDF, Bounds3) {
  const double radius = 1.2;
  Manifold sphere =
      Manifold::LevelSet([radius](vec3 pos) { return radius - length(pos); },
                         {vec3(-1), vec3(1)}, 0.1);
  if (options.exportModels) WriteTestOBJ("sphere.obj", sphere);

  EXPECT_EQ(sphere.Status(), Manifold::Error::NoError);
  EXPECT_EQ(sphere.Genus(), 0);
  const double epsilon = sphere.GetEpsilon();
  Box bounds = sphere.BoundingBox();
  EXPECT_NEAR(bounds.min.x, -1, epsilon);
  EXPECT_NEAR(bounds.min.y, -1, epsilon);
  EXPECT_NEAR(bounds.min.z, -1, epsilon);
  EXPECT_NEAR(bounds.max.x, 1, epsilon);
  EXPECT_NEAR(bounds.max.y, 1, epsilon);
  EXPECT_NEAR(bounds.max.z, 1, epsilon);
}

TEST(SDF, Void) {
  const double size = 4;
  const double edgeLength = 0.5;

  Manifold cubeVoid = Manifold::LevelSet(
      CubeVoid(), {vec3(-size / 2), vec3(size / 2)}, edgeLength);

  Manifold cube = Manifold::Cube(vec3(size), true);
  cube -= cubeVoid;
  Box bounds = cube.BoundingBox();
  const double epsilon = cube.GetEpsilon();
  if (options.exportModels) WriteTestOBJ("cube.obj", cube);

  EXPECT_EQ(cubeVoid.Status(), Manifold::Error::NoError);
  EXPECT_EQ(cube.Genus(), 0);
  EXPECT_NEAR(cube.Volume(), 8, 0.001);
  EXPECT_NEAR(cube.SurfaceArea(), 24, 0.001);
  EXPECT_NEAR(bounds.min.x, -1, epsilon);
  EXPECT_NEAR(bounds.min.y, -1, epsilon);
  EXPECT_NEAR(bounds.min.z, -1, epsilon);
  EXPECT_NEAR(bounds.max.x, 1, epsilon);
  EXPECT_NEAR(bounds.max.y, 1, epsilon);
  EXPECT_NEAR(bounds.max.z, 1, epsilon);
}

TEST(SDF, Resize) {
  const double size = 20;
  Manifold layers = Manifold::LevelSet(Layers(), {vec3(0.0), vec3(size)}, 1);
  if (options.exportModels) WriteTestOBJ("layers.obj", layers);

  EXPECT_EQ(layers.Status(), Manifold::Error::NoError);
  EXPECT_EQ(layers.Genus(), -8);
  const double epsilon = layers.GetEpsilon();
  Box bounds = layers.BoundingBox();
  EXPECT_NEAR(bounds.min.x, 0, epsilon);
  EXPECT_NEAR(bounds.min.y, 0, epsilon);
  EXPECT_NEAR(bounds.min.z, 1.5, epsilon);
  EXPECT_NEAR(bounds.max.x, size, epsilon);
  EXPECT_NEAR(bounds.max.y, size, epsilon);
  EXPECT_NEAR(bounds.max.z, size - 1.5, epsilon);
}

TEST(SDF, SineSurface) {
  Manifold surface = Manifold::LevelSet(
      [](vec3 p) {
        double mid = la::sin(p.x) + la::sin(p.y);
        return (p.z > mid - 0.5 && p.z < mid + 0.5) ? 1.0f : -1.0f;
      },
      {vec3(-1.75 * kPi), vec3(1.75 * kPi)}, 1);

  EXPECT_EQ(surface.Status(), Manifold::Error::NoError);
  EXPECT_EQ(surface.Genus(), 38);
  EXPECT_NEAR(surface.Volume(), 102.4, 0.1);
  EXPECT_NEAR(surface.SurfaceArea(), 392.4, 0.1);

  if (options.exportModels) WriteTestOBJ("sinesurface.obj", surface);
}

TEST(SDF, Determinism) {
  const auto gyroid = [](vec3 p) {
    return la::sin(p.x) * la::cos(p.y) + la::sin(p.y) * la::cos(p.z) +
           la::sin(p.z) * la::cos(p.x);
  };
  const Box bounds = {vec3(-10), vec3(10)};
  const MeshGL first = Manifold::LevelSet(gyroid, bounds, 1.0).GetMeshGL();
  for (int i = 0; i < 10; ++i) {
    const MeshGL mesh = Manifold::LevelSet(gyroid, bounds, 1.0).GetMeshGL();
    ASSERT_EQ(mesh.vertProperties, first.vertProperties);
    ASSERT_EQ(mesh.triVerts, first.triVerts);
  }
}

TEST(SDF, Blobs) {
  const double blend = 1;
  std::vector<vec4> balls = {{0, 0, 0, 2},     //
                             {1, 2, 3, 2},     //
                             {-2, 2, -2, 1},   //
                             {-2, -3, -2, 2},  //
                             {-3, -1, -3, 1},  //
                             {2, -3, -2, 2},   //
                             {-2, 3, 2, 2},    //
                             {-2, -3, 2, 2},   //
                             {1, -1, 1, -2},   //
                             {-4, -3, -2, 1}};
  Manifold blobs = Manifold::LevelSet(
      [&balls, blend](vec3 p) {
        double d = 0;
        for (const auto& ball : balls) {
          d += (ball.w > 0 ? 1 : -1) *
               smoothstep(-blend, blend,
                          std::abs(ball.w) - la::length(vec3(ball) - p));
        }
        return d;
      },
      {vec3(-5), vec3(5)}, 0.05, 0.5);

  const int chi = blobs.NumVert() - blobs.NumTri() / 2;
  const int genus = 1 - chi / 2;
  EXPECT_EQ(genus, 0);

  if (options.exportModels) WriteTestOBJ("blobs.obj", blobs);
}

TEST(SDF, ResizeZeroMovedVerts) {
  // Keep a negative margin inside the box so no positive voxel touches the
  // clamped 0.0 boundary shell, and use equal +/-1.0 magnitudes inside so
  // gridVerts fills while index[0] is still 0 (|val| <= kD * |d|).
  Manifold checker = Manifold::LevelSet(
      [](vec3 p) {
        if (p.x <= 2.0 || p.y <= 2.0 || p.z <= 2.0 || p.x >= 30.0 ||
            p.y >= 30.0 || p.z >= 30.0) {
          return -1.0;
        }
        const int parity = (static_cast<int>(std::floor(p.x)) +
                            static_cast<int>(std::floor(p.y)) +
                            static_cast<int>(std::floor(p.z))) &
                           1;
        return parity ? 1.0 : -1.0;
      },
      {vec3(0.0), vec3(32.0)}, 1.0);
  EXPECT_EQ(checker.Status(), Manifold::Error::NoError);
  EXPECT_GT(checker.NumTri(), 0);
}

namespace {
// Wraps a per-point sdf as a batch sdf and records how it was called.
template <typename F>
struct BatchOf {
  F sdf;
  std::shared_ptr<std::vector<size_t>> callSizes =
      std::make_shared<std::vector<size_t>>();
  std::shared_ptr<Box> sampled = std::make_shared<Box>();
  // LevelSetBatch never calls it from two threads at once; the lock only
  // checks that.
  std::shared_ptr<std::mutex> mutex = std::make_shared<std::mutex>();

  void operator()(VecView<const vec3> points, VecView<double> values) const {
    std::unique_lock<std::mutex> lock(*mutex, std::try_to_lock);
    EXPECT_TRUE(lock.owns_lock());
    if (!lock.owns_lock()) lock.lock();
    EXPECT_EQ(points.size(), values.size());
    callSizes->push_back(points.size());
    for (size_t i = 0; i < points.size(); ++i) {
      sampled->Union(points[i]);
      values[i] = sdf(points[i]);
    }
  }
};

template <typename F>
BatchOf<F> MakeBatch(F sdf) {
  return BatchOf<F>{sdf};
}

void ExpectSameMesh(const Manifold& a, const Manifold& b) {
  ASSERT_EQ(a.Status(), Manifold::Error::NoError);
  ASSERT_EQ(b.Status(), Manifold::Error::NoError);
  const MeshGL64 meshA = a.GetMeshGL64();
  const MeshGL64 meshB = b.GetMeshGL64();
  EXPECT_EQ(meshA.vertProperties, meshB.vertProperties);
  EXPECT_EQ(meshA.triVerts, meshB.triVerts);
}
}  // namespace

// LevelSetBatch gives exactly the LevelSet result for the same function.
TEST(SDF, BatchMatchesLevelSet) {
  const auto gyroid = [](vec3 p) {
    return la::sin(p.x) * la::cos(p.y) + la::sin(p.y) * la::cos(p.z) +
           la::sin(p.z) * la::cos(p.x);
  };
  const Box bounds = {vec3(-10), vec3(10)};
  for (double level : {0.0, 0.3}) {
    for (double tolerance : {-1.0, 0.001}) {
      for (bool canParallel : {true, false}) {
        auto batch = MakeBatch(gyroid);
        const Manifold batched = Manifold::LevelSetBatch(
            batch, bounds, 0.5, level, tolerance, canParallel);
        ExpectSameMesh(batched, Manifold::LevelSet(gyroid, bounds, 0.5, level,
                                                   tolerance, canParallel));
        EXPECT_GT(batch.callSizes->size(), 1);
      }
    }
  }
}

// The grid is sampled in chunks, at the same points LevelSet samples.
TEST(SDF, BatchChunks) {
  const auto sphere = [](vec3 p) { return 1 - la::length(p); };
  const Box bounds = {vec3(-1.5), vec3(1.5)};
  auto batch = MakeBatch(sphere);
  const Manifold batched =
      Manifold::LevelSetBatch(batch, bounds, 0.05, 0, -1, false);

  size_t pointCalls = 0;
  Box pointSampled;
  const Manifold single = Manifold::LevelSet(
      [&](vec3 p) {
        ++pointCalls;
        pointSampled.Union(p);
        return sphere(p);
      },
      bounds, 0.05, 0, -1, false);
  ExpectSameMesh(batched, single);
  EXPECT_NEAR(batched.Volume(), 4.0 / 3.0 * kPi, 0.05);

  // With the default tolerance the grid is the only thing sampled.
  const std::vector<size_t>& sizes = *batch.callSizes;
  ASSERT_GT(sizes.size(), 1);
  for (size_t size : sizes) EXPECT_LE(size, 1 << 16);
  EXPECT_EQ(std::accumulate(sizes.begin(), sizes.end(), size_t(0)), pointCalls);
  EXPECT_EQ(batch.sampled->min, pointSampled.min);
  EXPECT_EQ(batch.sampled->max, pointSampled.max);
}

// Refinement runs its root searches in lockstep, so a positive tolerance adds
// a few calls per search step rather than one call per point.
TEST(SDF, BatchRefinement) {
  const auto gyroid = [](vec3 p) {
    return la::sin(p.x) * la::cos(p.y) + la::sin(p.y) * la::cos(p.z) +
           la::sin(p.z) * la::cos(p.x);
  };
  const Box bounds = {vec3(-10), vec3(10)};
  auto coarse = MakeBatch(gyroid);
  Manifold::LevelSetBatch(coarse, bounds, 0.5, 0, -1);
  auto fine = MakeBatch(gyroid);
  const Manifold refined = Manifold::LevelSetBatch(fine, bounds, 0.5, 0, 1e-6);
  ExpectSameMesh(refined, Manifold::LevelSet(gyroid, bounds, 0.5, 0, 1e-6));

  const std::vector<size_t>& gridSizes = *coarse.callSizes;
  const std::vector<size_t>& sizes = *fine.callSizes;
  ASSERT_GT(sizes.size(), gridSizes.size());
  // The grid is sampled the same way either way.
  EXPECT_TRUE(std::equal(gridSizes.begin(), gridSizes.end(), sizes.begin()));
  const size_t refineCalls = sizes.size() - gridSizes.size();
  const size_t refinePoints =
      std::accumulate(sizes.begin() + gridSizes.size(), sizes.end(), size_t(0));
  for (size_t size : sizes) EXPECT_LE(size, 1 << 16);
  // Two passes of searches, each of at most about 30 steps from an edge of
  // length 0.5 * sqrt(3) down to 1e-6.
  EXPECT_LE(refineCalls, 60);
  EXPECT_GT(refinePoints, 100 * refineCalls);
}

// The level set of an sdf that only applies to the bounds closes on them.
TEST(SDF, BatchBounds) {
  const auto inside = [](vec3) { return 1.0; };
  const Box bounds = {vec3(-1, -2, -3), vec3(1, 2, 3)};
  auto batch = MakeBatch(inside);
  const Manifold box = Manifold::LevelSetBatch(batch, bounds, 0.5);
  ExpectSameMesh(box, Manifold::LevelSet(inside, bounds, 0.5));
  EXPECT_NEAR(box.Volume(), 48, 1e-9);
}

TEST(SDF, BatchInvalidInput) {
  auto batch = MakeBatch([](vec3 p) { return 1 - la::length(p); });
  const Box box(vec3(-1), vec3(1));
  for (double edgeLength : {0.0, -1.0, double(NAN)}) {
    EXPECT_EQ(Manifold::LevelSetBatch(batch, box, edgeLength).Status(),
              Manifold::Error::InvalidConstruction);
  }
  Box invertedBox = box;
  std::swap(invertedBox.min, invertedBox.max);
  EXPECT_EQ(Manifold::LevelSetBatch(batch, invertedBox, 0.5).Status(),
            Manifold::Error::InvalidConstruction);
  const Manifold empty = Manifold::LevelSetBatch(batch, Box(), 0.5);
  EXPECT_EQ(empty.Status(), Manifold::Error::NoError);
  EXPECT_TRUE(empty.IsEmpty());
  EXPECT_TRUE(batch.callSizes->empty());
}

TEST(SDF, RangeQuerySphere) {
  const Box bounds(vec3(-3.1, -2.4, -2.8), vec3(2.6, 3.4, 2.9));
  const double level = 0.125;
  const auto sphere = [](vec3 p) { return 1.25 - la::length(p); };
  const auto range = [&](const Box& box) {
    const vec3 nearest = la::max(vec3(0.0), la::max(box.min, -box.max));
    const vec3 farthest = la::max(la::abs(box.min), la::abs(box.max));
    return sphere(nearest) < level || sphere(farthest) > level;
  };

  for (bool parallel : {false, true}) {
    for (double tolerance : {-1.0, 1e-4}) {
      SCOPED_TRACE(::testing::Message() << parallel << ", " << tolerance);
      std::atomic<size_t> denseCalls{0}, sparseCalls{0};
      std::atomic<size_t> rangeCalls{0};
      const auto dense = Manifold::LevelSet(
          [&](vec3 p) {
            ++denseCalls;
            return sphere(p);
          },
          bounds, 0.11, level, tolerance, parallel);
      const auto sparse = Manifold::LevelSet(
          [&](vec3 p) {
            ++sparseCalls;
            return sphere(p);
          },
          [&](const Box& box) {
            ++rangeCalls;
            return range(box);
          },
          bounds, 0.11, level, tolerance, parallel);
      ASSERT_FALSE(dense.IsEmpty());
      ExpectSameMesh(dense, sparse);
      EXPECT_GT(rangeCalls.load(), 0);
      EXPECT_LT(sparseCalls.load(), denseCalls.load() * 3 / 4);
    }
  }
}

TEST(SDF, RangeQueryMissedCrossing) {
  const Box bounds(vec3(-2), vec3(2));
  const auto sphere = [](vec3 p) { return 1 - la::length(p); };
  const auto check = [&](double scale, double edgeLength) {
    SCOPED_TRACE(::testing::Message() << scale << ", " << edgeLength);
    const auto range = [&](const Box& box) {
      // Underestimate the box radius so some skipped boxes cut the sphere.
      return std::abs(sphere(box.Center())) > scale * la::length(box.Size());
    };
    const auto result = Manifold::LevelSet(sphere, range, bounds, edgeLength);
    EXPECT_EQ(result.Status(), Manifold::Error::InvalidConstruction);
    EXPECT_TRUE(result.IsEmpty());
  };
  check(0.3, 0.1);     // Missing edge vertex.
  check(0.35, 0.125);  // Valid indices, but unpaired edges.
}

TEST(SDF, RangeQueryThinGrid) {
  // Only one tile along x. Splitting y and z must not duplicate
  // or drop boxes along the unsplit axis.
  const Box bounds(vec3(-0.125, -3.0, -2.5), vec3(0.125, 3.0, 2.5));
  const auto field = [](vec3 p) { return 1.0 - la::length(p); };
  const auto dense = Manifold::LevelSet(field, bounds, 0.1);
  const auto run = [&](bool parallel) {
    std::atomic<size_t> calls{0};
    const auto result = Manifold::LevelSet(
        field,
        [&](const Box& box) {
          ++calls;
          return box.min.y > 1 || box.max.y < -1;
        },
        bounds, 0.1, 0, -1, parallel);
    ExpectSameMesh(dense, result);
    return calls.load();
  };
  const size_t serialCalls = run(false);
  EXPECT_GT(serialCalls, 1);
  EXPECT_EQ(run(true), serialCalls);
}

TEST(SDF, RangeQueryBoundaryCap) {
  // All in-bounds samples are inside the surface, but LevelSet caps the
  // boundary. The range query must not prune the samples used by that cap.
  const Box bounds(vec3(-2.3, -1.7, -3.1), vec3(2.7, 2.1, 2.4));
  const auto field = [](vec3 p) { return 2 + 0.1 * p.x; };
  const auto range = [](const Box&) { return true; };
  const auto dense = Manifold::LevelSet(field, bounds, 0.15);
  const auto sparse = Manifold::LevelSet(field, range, bounds, 0.15);
  ASSERT_FALSE(dense.IsEmpty());
  ExpectSameMesh(dense, sparse);
}

TEST(SDF, RangeQuerySkipsEmptyBoundary) {
  // A positive field below the requested level needs no cap.
  const Box bounds(vec3(-2), vec3(2));
  size_t calls = 0;
  const auto result = Manifold::LevelSet(
      [&](vec3) {
        ++calls;
        return 0.25;
      },
      [&](const Box& box) {
        EXPECT_TRUE(bounds.Contains(box));
        return true;
      },
      bounds, 0.2, 0.5, -1, false);
  EXPECT_EQ(result.Status(), Manifold::Error::NoError);
  EXPECT_TRUE(result.IsEmpty());
  EXPECT_EQ(calls, 1u);
}

TEST(SDF, RangeQueryInconclusive) {
  const Box bounds(vec3(-2), vec3(2));
  size_t denseCalls = 0, sparseCalls = 0, rangeCalls = 0;
  const auto dense = Manifold::LevelSet(
      [&](vec3 p) {
        ++denseCalls;
        return 1 - la::length(p);
      },
      bounds, 0.2, 0, -1, false);
  const auto sparse = Manifold::LevelSet(
      [&](vec3 p) {
        ++sparseCalls;
        return 1 - la::length(p);
      },
      [&](const Box&) {
        ++rangeCalls;
        return false;
      },
      bounds, 0.2, 0, -1, false);
  ASSERT_FALSE(dense.IsEmpty());
  ExpectSameMesh(dense, sparse);
  EXPECT_GT(rangeCalls, 0);
  EXPECT_EQ(denseCalls, sparseCalls);
}

TEST(SDF, RangeQueryContext) {
  const Box bounds(vec3(-2), vec3(2));
  const auto field = [](vec3 p) { return 1 - la::length(p); };
  const auto range = [](const Box& box) {
    const vec3 nearest = la::max(vec3(0.0), la::max(box.min, -box.max));
    return la::length(nearest) > 1;
  };
  ExecutionContext ctx;
  const auto dense = Manifold::LevelSet(field, bounds, 0.1);
  ExpectSameMesh(dense, ctx.LevelSet(field, range, bounds, 0.1));
  EXPECT_EQ(ctx.Progress(), 1.0);

  // Cancel from a child query, after the root box has been split.
  ExecutionContext cancelled;
  std::atomic<size_t> queries{0}, calls{0};
  const auto result = cancelled.LevelSet(
      [&](vec3 p) {
        ++calls;
        return field(p);
      },
      [&](const Box&) {
        if (++queries == 2) cancelled.Cancel();
        return false;
      },
      bounds, 0.1);
  EXPECT_EQ(result.Status(), Manifold::Error::Cancelled);
  EXPECT_EQ(calls.load(), 0);
}
