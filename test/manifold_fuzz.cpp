// Copyright 2024 The Manifold Authors.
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

#include <pthread.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <future>

#include "fuzztest/fuzztest.h"
#include "gtest/gtest.h"
#include "manifold/manifold.h"

using namespace fuzztest;
using namespace manifold;

enum class TransformType { Translate, Rotate, Scale };
struct Transform {
  TransformType ty;
  std::array<double, 3> vector;
};
struct CubeOp {
  std::vector<Transform> transforms;
  bool isUnion;
};

// larger numbers may cause precision issues, prefer to test them later
auto GoodNumbers = OneOf(InRange(0.1, 10.0), InRange(-10.0, -0.1));
auto Vec3Domain = ArrayOf<3>(GoodNumbers);
auto TransformDomain = StructOf<Transform>(
    ElementOf({TransformType::Translate, TransformType::Rotate}), Vec3Domain);
auto CsgDomain =
    VectorOf(StructOf<CubeOp>(VectorOf(TransformDomain).WithMaxSize(20),
                              ElementOf({false, true})))
        .WithMaxSize(100);

void SimpleCube(const std::vector<CubeOp>& inputs) {
  ManifoldParams().intermediateChecks = true;
  ManifoldParams().processOverlaps = false;
  Manifold result;
  for (const auto& input : inputs) {
    auto cube = Manifold::Cube();
    for (const auto& transform : input.transforms) {
      switch (transform.ty) {
        case TransformType::Translate:
          cube = cube.Translate({std::get<0>(transform.vector),
                                 std::get<1>(transform.vector),
                                 std::get<2>(transform.vector)});
          break;
        case TransformType::Rotate:
          cube = cube.Rotate(std::get<0>(transform.vector),
                             std::get<1>(transform.vector),
                             std::get<2>(transform.vector));
          break;
        case TransformType::Scale:
          cube = cube.Scale({std::get<0>(transform.vector),
                             std::get<1>(transform.vector),
                             std::get<2>(transform.vector)});
          break;
      }
    }

    pthread_t tid;
    std::atomic<bool> faulted(true);
    auto asyncFuture = std::async(
        std::launch::async, [&result, &faulted, &tid, &cube, &input]() {
          tid = pthread_self();
          if (input.isUnion) {
            result += cube;
          } else {
            result -= cube;
          }
          EXPECT_EQ(result.Status(), Manifold::Error::NoError);
          faulted.store(false);
        });
    if (asyncFuture.wait_for(std::chrono::milliseconds(10000)) ==
        std::future_status::timeout) {
      printf("timeout after %dms...\n", 10000);
      pthread_cancel(tid);
    }

    EXPECT_FALSE(faulted.load());
    if (faulted.load()) break;
  }
}

FUZZ_TEST(ManifoldFuzz, SimpleCube).WithDomains(CsgDomain);

void BoxIntersectionVolume(const std::array<int, 3>& sizeA,
                           const std::array<int, 3>& sizeB,
                           const std::array<int, 3>& offset) {
  const Manifold a = Manifold::Cube(vec3(sizeA[0], sizeA[1], sizeA[2]));
  const Manifold b = Manifold::Cube(vec3(sizeB[0], sizeB[1], sizeB[2]))
                         .Translate(vec3(offset[0], offset[1], offset[2]));

  // Compute the exact volume from the input intervals on each axis.
  int expectedVolume = 1;
  for (int axis = 0; axis < 3; ++axis) {
    const int start = std::max(0, offset[axis]);
    const int end = std::min(sizeA[axis], offset[axis] + sizeB[axis]);
    expectedVolume *= std::max(0, end - start);
  }

  const Manifold intersection = a ^ b;
  ASSERT_EQ(intersection.Status(), Manifold::Error::NoError);
  EXPECT_NEAR(intersection.Volume(), expectedVolume, 1e-8);
}

FUZZ_TEST(ManifoldFuzz, BoxIntersectionVolume)
    .WithDomains(ArrayOf<3>(InRange(1, 8)), ArrayOf<3>(InRange(1, 8)),
                 ArrayOf<3>(InRange(-8, 8)))
    .WithSeeds({
        {{4, 3, 2}, {3, 3, 3}, {2, -1, 1}},  // Partial overlap.
        {{4, 3, 2}, {3, 3, 3}, {5, -1, 1}},  // Disjoint.
        {{4, 3, 2}, {3, 3, 3}, {4, -1, 1}},  // Face contact.
        {{4, 3, 2}, {3, 3, 3}, {4, 3, 1}},   // Edge contact.
        {{4, 3, 2}, {3, 3, 3}, {4, 3, 2}},   // Corner contact.
        {{4, 3, 2}, {4, 3, 2}, {0, 0, 0}},   // Identical.
        {{4, 4, 4}, {2, 2, 2}, {1, 1, 1}},   // B is fully inside A.
    });
