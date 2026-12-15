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
#include <cmath>
#include <future>
#include <limits>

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

// The tests below intersect two boxes and compare Manifold's volume with a
// reference computed without Manifold.
//
// Tolerance: epsilon * (area(A) + area(B)), plus roundoff in Volume(). This
// is an empirical model, not a bound Manifold documents or guarantees: if
// every result vertex stays within epsilon of the exact surface, the volume
// changes by about epsilon times the result's area, and that area is at most
// area(A) + area(B). It matches the scale at which Manifold::Impl::IsVug()
// calls a volume indeterminate, so a result thinner than epsilon may even have
// a small negative volume (see the seeds). A failure means the result is
// outside this model and should be investigated, not that it is proven wrong.
namespace {

using Int3 = std::array<int, 3>;

vec3 ToVec3(const Int3& v) { return vec3(v[0], v[1], v[2]); }

double BoxArea(const vec3& s) {
  return 2 * (s.x * s.y + s.y * s.z + s.z * s.x);
}

void ExpectIntersectionVolume(const Manifold& a, const Manifold& b,
                              const vec3& sizeA, const vec3& sizeB,
                              double expected) {
  const Manifold result = a ^ b;
  ASSERT_EQ(result.Status(), Manifold::Error::NoError);
  const double epsilon = std::max(a.GetEpsilon(), b.GetEpsilon());
  // Volume() sums triple products of absolute coordinates.
  const double extent =
      std::max(a.BoundingBox().Scale(), b.BoundingBox().Scale());
  const double roundoff =
      64 * std::numeric_limits<double>::epsilon() * extent * extent * extent;
  EXPECT_NEAR(result.Volume(), expected,
              epsilon * (BoxArea(sizeA) + BoxArea(sizeB)) + roundoff);
}

}  // namespace

enum class BoxRelation { Overlap, Contained, NearContact, Disjoint };

// Both boxes share one frame. Per local axis, B's offset from A is chosen by
// `relation` (using `position`, 1..15, on each axis):
//   Overlap:     B partly overlaps A on every axis.
//   Contained:   the smaller box lies inside the larger on every axis.
//   NearContact: on the first `axisCount` axes, B touches A's face (min or max
//                side), moved by nudge * 2^nudgeExponent (a thin overlap, exact
//                contact or a small gap); other axes overlap. axisCount 1, 2
//                and 3 give face, edge and corner contact.
//   Disjoint:    the first `axisCount` axes are separated by 1/4 to 2.
// Then both boxes get the same rotation, translation and power-of-two scale.
// The exact volume is the product of the per-axis interval overlaps. Every
// offset is a multiple of 1/16 plus nudge * 2^-30 or coarser, so every step
// of the reference is exact in double.
void BoxIntersectionVolume(const Int3& sizeA, const Int3& sizeB,
                           BoxRelation relation, int axisCount,
                           const Int3& position, int nudge, int nudgeExponent,
                           const Int3& degrees, const Int3& shift,
                           int scaleExponent, bool finePrecision) {
  const double scale = std::ldexp(1.0, scaleExponent);
  const vec3 sA = ToVec3(sizeA), sB = ToVec3(sizeB);
  vec3 offset;
  double expected = scale * scale * scale;
  for (int i = 0; i < 3; ++i) {
    const double a = sA[i], b = sB[i];
    const int t = position[i];
    const bool special = i < axisCount;
    const double overlap = -b + (a + b) * t / 16;  // in (-b, a)
    switch (relation) {
      case BoxRelation::Overlap:
        offset[i] = overlap;
        break;
      case BoxRelation::Contained:  // B in A if a >= b, else A in B
        offset[i] = (a - b) * (t - 1) / 16;
        break;
      case BoxRelation::NearContact:
        offset[i] = special
                        ? (t < 8 ? -b : a) + std::ldexp(nudge, nudgeExponent)
                        : overlap;
        break;
      case BoxRelation::Disjoint:
        offset[i] =
            special ? (t < 8 ? -b - t / 4.0 : a + (t - 7) / 4.0) : overlap;
        break;
    }
    expected *=
        std::max(0.0, std::min(a, offset[i] + b) - std::max(0.0, offset[i]));
  }
  const double precision =
      finePrecision ? kMinRelativePrecision : kDefaultRelativePrecision;
  const auto place = [&](const Manifold& box) {
    return box.Rotate(degrees[0], degrees[1], degrees[2])
        .Translate(ToVec3(shift))
        .Scale(vec3(scale))
        .WithPrecision(precision);
  };
  ExpectIntersectionVolume(place(Manifold::Cube(sA)),
                           place(Manifold::Cube(sB).Translate(offset)),
                           scale * sA, scale * sB, expected);
}

FUZZ_TEST(ManifoldFuzz, BoxIntersectionVolume)
    .WithDomains(ArrayOf<3>(InRange(1, 8)), ArrayOf<3>(InRange(1, 8)),
                 ElementOf({BoxRelation::Overlap, BoxRelation::Contained,
                            BoxRelation::NearContact, BoxRelation::Disjoint}),
                 InRange(1, 3), ArrayOf<3>(InRange(1, 15)), InRange(-4, 4),
                 InRange(-30, -10), ArrayOf<3>(InRange(-180, 180)),
                 ArrayOf<3>(InRange(-8, 8)), InRange(-12, 12),
                 Arbitrary<bool>())
    .WithSeeds({
        // Axis-aligned: partial overlap, B inside A, identical boxes, face,
        // edge and corner contact, and disjoint.
        {{4, 3, 2},
         {3, 3, 3},
         BoxRelation::Overlap,
         1,
         {7, 3, 11},
         0,
         -20,
         {},
         {},
         0,
         false},
        {{4, 4, 4},
         {2, 2, 2},
         BoxRelation::Contained,
         1,
         {8, 8, 8},
         0,
         -20,
         {},
         {},
         0,
         false},
        {{4, 3, 2},
         {4, 3, 2},
         BoxRelation::Contained,
         1,
         {1, 1, 1},
         0,
         -20,
         {},
         {},
         0,
         false},
        {{4, 3, 2},
         {3, 3, 3},
         BoxRelation::NearContact,
         1,
         {8, 3, 11},
         0,
         -20,
         {},
         {},
         0,
         false},
        {{4, 3, 2},
         {3, 3, 3},
         BoxRelation::NearContact,
         2,
         {8, 8, 11},
         0,
         -20,
         {},
         {},
         0,
         false},
        {{4, 3, 2},
         {3, 3, 3},
         BoxRelation::NearContact,
         3,
         {8, 8, 8},
         0,
         -20,
         {},
         {},
         0,
         false},
        {{4, 3, 2},
         {3, 3, 3},
         BoxRelation::Disjoint,
         1,
         {8, 3, 11},
         0,
         -20,
         {},
         {},
         0,
         false},
        // Found by fuzzing: a 2^-21 x 2^-21 x 1.25 overlap, thinner than
        // epsilon, gives volume -1.9e-13 (exact 2.8e-13): indeterminate.
        {{2, 2, 2},
         {2, 2, 2},
         BoxRelation::NearContact,
         2,
         {8, 8, 11},
         -1,
         -21,
         {-75, 136, 37},
         {6, -4, 0},
         0,
         false},
    });
