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
#include <vector>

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

// An independent reference for two boxes in different orientations: the
// intersection is convex, and its boundary is each box's faces clipped to the
// other box (Sutherland-Hodgman), so the divergence theorem gives its volume.
namespace {

using Point = la::vec<long double, 3>;
using Polygon = std::vector<Point>;

struct OrientedBox {
  vec3 size;
  vec3 center;
  mat3 axes;  // columns are the box's local axes
};

struct Face {
  std::array<Point, 4> corners;  // counterclockwise seen from outside
  Point normal;                  // outward
};

mat3 EulerRotation(const Int3& degrees) {
  const double x = radians(degrees[0]), y = radians(degrees[1]),
               z = radians(degrees[2]);
  const double sx = std::sin(x), cx = std::cos(x), sy = std::sin(y),
               cy = std::cos(y), sz = std::sin(z), cz = std::cos(z);
  return mat3({cy * cz, cy * sz, -sy},
              {sx * sy * cz - cx * sz, sx * sy * sz + cx * cz, sx * cy},
              {cx * sy * cz + sx * sz, cx * sy * sz - sx * cz, cx * cy});
}

// Rodrigues' formula: rotation by `angle` radians about `axis`.
mat3 AxisAngle(vec3 axis, double angle) {
  axis = la::normalize(axis);
  const mat3 k({0, axis.z, -axis.y}, {-axis.z, 0, axis.x},
               {axis.y, -axis.x, 0});
  return mat3(la::identity) + std::sin(angle) * k +
         (1 - std::cos(angle)) * la::mul(k, k);
}

std::array<Face, 6> Faces(const OrientedBox& box) {
  std::array<Point, 3> half;
  for (int i = 0; i < 3; ++i)
    half[i] = Point(box.axes[i]) * (box.size[i] / 2.0L);
  std::array<Face, 6> faces;
  for (int i = 0; i < 3; ++i) {
    const Point u = half[(i + 1) % 3], v = half[(i + 2) % 3];
    const Point normal = la::cross(u, v);
    for (int side = 0; side < 2; ++side) {
      const long double sign = side == 0 ? 1 : -1;
      const Point p = Point(box.center) + sign * half[i];
      Face& face = faces[2 * i + side];
      face = {{{p - u - v, p + u - v, p + u + v, p - u + v}}, sign * normal};
      if (side == 1) std::reverse(face.corners.begin(), face.corners.end());
    }
  }
  return faces;
}

// Keep the part of `face` inside every plane of `other`.
Polygon Clip(const Face& face, const std::array<Face, 6>& other) {
  Polygon polygon(face.corners.begin(), face.corners.end());
  for (const Face& plane : other) {
    Polygon clipped;
    for (size_t i = 0; i < polygon.size(); ++i) {
      const Point& p = polygon[(i + polygon.size() - 1) % polygon.size()];
      const Point& q = polygon[i];
      const long double dp = la::dot(p - plane.corners[0], plane.normal);
      const long double dq = la::dot(q - plane.corners[0], plane.normal);
      if ((dp <= 0) != (dq <= 0))
        clipped.push_back(p + (q - p) * (dp / (dp - dq)));
      if (dq <= 0) clipped.push_back(q);
    }
    polygon = std::move(clipped);
  }
  return polygon;
}

// The divergence-theorem sum is exact for any apex on a closed surface. Where
// two faces are nearly coplanar, rounding leaves a sliver gap or overlap
// between their clipped parts, which adds (its area) * (apex's distance to
// it) / 3. An apex on those planes makes that negligible; with an apex at the
// centroid, the reference was wrong by up to 1e6 times the tolerance.
long double ReferenceVolume(const OrientedBox& a, const OrientedBox& b,
                            const Point& apex) {
  const auto aFaces = Faces(a), bFaces = Faces(b);
  long double sixVolume = 0;
  for (int pass = 0; pass < 2; ++pass) {
    for (const Face& face : pass == 0 ? aFaces : bFaces) {
      const Polygon p = Clip(face, pass == 0 ? bFaces : aFaces);
      for (size_t i = 2; i < p.size(); ++i) {
        sixVolume +=
            la::dot(p[0] - apex, la::cross(p[i - 1] - apex, p[i] - apex));
      }
    }
  }
  return sixVolume / 6;
}

}  // namespace

// B is A's frame turned by 2^angleExponent radians about `axis`: up to about
// 2 radians for generic orientations, down to 2^-40 for nearly coplanar faces.
// On each local axis, `modes` places B so its faces nearly coincide with A's:
// 0: generic offset (at least 1/16 from alignment), +-1: same-side faces
// aligned, +-2: opposite faces touching.
//
// Assumptions of the reference (ReferenceVolume):
// 1. Both solids are convex: boxes, or the near-box parallelepiped B becomes
//    when 1 - cos(tilt) rounds to 0. Manifold receives the same matrix.
// 2. No two faces are exactly coplanar with the same orientation, or their
//    shared region would be counted twice. The tilt 2^angleExponent is never
//    0, and generic offsets stay at least 1/16 (scaled) from alignment.
// 3. At most one face pair per local axis is nearly coplanar, and the apex
//    lies on A's face of that pair, so one apex serves all of them. With
//    equal sizes, aligning one face would align the opposite one too, so B
//    is made one unit larger on that axis.
// The generator enforces 2 and 3 below (before the tilt is applied), and the
// reference is checked to lie in [0, min(vol(A), vol(B))].
void RotatedBoxIntersectionVolume(const Int3& sizeA, const Int3& sizeB,
                                  const Int3& modes, const Int3& quarterOffset,
                                  const Int3& degrees, const Int3& axis,
                                  int angleExponent, int scaleExponent,
                                  bool finePrecision) {
  const double scale = std::ldexp(1.0, scaleExponent);
  const mat3 frame = EulerRotation(degrees);
  vec3 sA = scale * ToVec3(sizeA), sB = scale * ToVec3(sizeB);
  vec3 offset, apex;
  for (int i = 0; i < 3; ++i) {
    const int mode = modes[i];
    if (mode == 0) {
      offset[i] = scale * (quarterOffset[i] / 4.0 + 1.0 / 16);
      continue;
    }
    // With equal sizes, aligning one face would align the opposite one too.
    if (std::abs(mode) == 1 && sA[i] == sB[i]) sB[i] += scale;
    const double sign = mode > 0 ? 1 : -1;
    offset[i] =
        sign * (std::abs(mode) == 1 ? sA[i] - sB[i] : sA[i] + sB[i]) / 2;
    apex[i] = sign * sA[i] / 2;
  }
  for (int i = 0; i < 3; ++i) {
    int nearPairs = 0;
    for (const double faceA : {-sA[i] / 2, sA[i] / 2}) {
      for (const double faceB :
           {offset[i] - sB[i] / 2, offset[i] + sB[i] / 2}) {
        if (std::abs(faceA - faceB) < scale / 32) {
          ++nearPairs;
          ASSERT_EQ(apex[i], faceA)
              << "apex must lie on the near-coplanar face";
        }
      }
    }
    ASSERT_LE(nearPairs, 1) << "reference needs <= 1 near-coplanar pair/axis";
  }
  const vec3 tiltAxis = axis == Int3{} ? vec3(1, 2, 3) : ToVec3(axis);
  const OrientedBox a{sA, vec3(), frame};
  const double tilt = std::ldexp(1.0, angleExponent);
  ASSERT_NE(std::sin(tilt), 0.0) << "a zero tilt makes faces exactly coplanar";
  const OrientedBox b{sB, la::mul(frame, offset),
                      la::mul(frame, AxisAngle(tiltAxis, tilt))};
  const double precision =
      finePrecision ? kMinRelativePrecision : kDefaultRelativePrecision;
  const auto solid = [&](const OrientedBox& box) {
    return Manifold::Cube(box.size, true)
        .Transform(mat3x4(box.axes, box.center))
        .WithPrecision(precision);
  };
  const double expected =
      static_cast<double>(ReferenceVolume(a, b, Point(la::mul(frame, apex))));
  const double smaller = std::min(sA.x * sA.y * sA.z, sB.x * sB.y * sB.z);
  ASSERT_GE(expected, -1e-9 * smaller);
  ASSERT_LE(expected, smaller * (1 + 1e-9));
  ExpectIntersectionVolume(solid(a), solid(b), sA, sB, expected);
}

FUZZ_TEST(ManifoldFuzz, RotatedBoxIntersectionVolume)
    .WithDomains(ArrayOf<3>(InRange(1, 8)), ArrayOf<3>(InRange(1, 8)),
                 ArrayOf<3>(InRange(-2, 2)), ArrayOf<3>(InRange(-24, 24)),
                 ArrayOf<3>(InRange(-180, 180)), ArrayOf<3>(InRange(-3, 3)),
                 InRange(-40, 1), InRange(-12, 12), Arbitrary<bool>())
    .WithSeeds({
        // Three nearly coplanar face pairs, tilted by 2^-32 rad. With a
        // centroid apex, the reference was off by 8e-10 (1.9x tolerance);
        // Manifold matched exact rational arithmetic to 2e-15.
        {{8, 6, 8},
         {5, 8, 6},
         {1, -1, -1},
         {1, 6, 1},
         {23, -1, -1},
         {-1, 2, 2},
         -32,
         -1,
         true},
    });
