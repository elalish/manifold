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

#include "manifold/cross_section.h"

#include <gtest/gtest.h>

#include <cmath>
#ifdef MANIFOLD_DEBUG
#include <fstream>
#include <iomanip>
#include <ostream>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <iostream>
#include <limits>
#include <random>
#include <thread>
#include <vector>

#include "manifold/common.h"
#include "manifold/manifold.h"
#include "test.h"

using namespace manifold;

namespace {

SimplePolygon StarRing(const std::vector<double>& radii) {
  SimplePolygon ring;
  ring.reserve(radii.size());
  const int n = static_cast<int>(radii.size());
  for (int i = 0; i < n; ++i) {
    const double r = 0.1 + std::fabs(radii[i]);
    const double theta = 2.0 * kPi * i / n;
    ring.push_back({r * std::cos(theta), r * std::sin(theta)});
  }
  return ring;
}

// Expand run-length radius specs for seeds with long repeated-radius runs:
// Runs({{3, 1000.}, {21, 332.47}}) is 3x 1000. then 21x 332.47.
std::vector<double> Runs(std::initializer_list<std::pair<int, double>> runs) {
  std::vector<double> out;
  for (const auto& run : runs) out.insert(out.end(), run.first, run.second);
  return out;
}

double AreaTol(const CrossSection& a, const CrossSection& b) {
  return 1e-6 * (1.0 + std::fabs(a.Area()) + std::fabs(b.Area()));
}

double AreaTol(const CrossSection& a, const CrossSection& b,
               const CrossSection& c) {
  return 1e-6 * (1.0 + std::fabs(a.Area()) + std::fabs(b.Area()) +
                 std::fabs(c.Area()));
}

void ExpectUnionRetainsArea(const CrossSection& result, double floorArea,
                            double tol, const char* context) {
  if (floorArea <= tol) return;
  EXPECT_GE(result.Area(), floorArea - tol)
      << context << " collapsed below a non-empty input area";
}

// Shared builder for the consolidated star-seed regression tables below
// (BooleanDistributivity/SubtractInvariants/BooleanCommutativity/
// BooleanAssociativity *Seeds). Each fuzz seed is a StarRing optionally
// shifted by a translation; rows carry the raw radii + translate verbatim.
struct Shape {
  std::vector<double> radii;
  vec2 translate{0, 0};
};

CrossSection MakeShape(const Shape& s) {
  CrossSection cs(StarRing(s.radii));
  if (s.translate != vec2{0, 0}) cs = cs.Translate(s.translate);
  return cs;
}

// A tiny feature loop anchored ~1e-12 (a few times the op-epsilon) from a host
// vertex must survive the boolean. Two near-coincident crossings of one host
// edge by the feature were over-merged into a non-manifold pinch, which the
// winding filter then collapsed to an empty result. Swept over a coordinate
// offset because the failure only surfaces where the float grid is finer than
// the op-epsilon. (CrossSectionFuzz.TinyFeatureNearCorner.)
void ExpectTinyFeatureSurvivesNearCorner(
    const std::vector<double>& hostRadii,
    const std::vector<double>& featureRadii, vec2 dir) {
  SimplePolygon host = StarRing(hostRadii);
  SimplePolygon feature = StarRing(featureRadii);
  for (auto& v : feature) {  // shrink to a tiny feature
    v *= 1e-3;
  }
  // Anchor the feature 1e-12 from host vertex 0 along the seed's direction.
  const double dlen = la::length(dir);
  const vec2 anchor{host[0].x + 1e-12 * dir.x / dlen,
                    host[0].y + 1e-12 * dir.y / dlen};
  const vec2 shift{anchor.x - feature[0].x, anchor.y - feature[0].y};
  for (auto& v : feature) {
    v += shift;
  }

  for (double offset : {0.0, 1024.0, 4096.0}) {
    SimplePolygon shiftedHost = host;
    SimplePolygon shiftedFeature = feature;
    for (auto& v : shiftedHost) {
      v += vec2(offset);
    }
    for (auto& v : shiftedFeature) {
      v += vec2(offset);
    }
    const CrossSection a(shiftedHost);
    const CrossSection b(shiftedFeature);
    if (a.IsEmpty() || b.IsEmpty()) continue;

    const auto aUb = a + b;
    const auto aIb = a.Boolean(b, OpType::Intersect);
    const CrossSection soup(Polygons{shiftedHost, shiftedFeature});
    const double scale = 1.0 + std::fabs(a.Area()) + std::fabs(b.Area());
    const double rawHostArea = RawArea(shiftedHost);
    const double rawFeatureArea = RawArea(shiftedFeature);
    ExpectUnionRetainsArea(aUb, rawHostArea, 1e-3 * (1.0 + rawHostArea),
                           "host input");
    ExpectUnionRetainsArea(aUb, rawFeatureArea, 1e-3 * (1.0 + rawFeatureArea),
                           "feature input");
    EXPECT_NEAR(aUb.Area(), a.Area() + b.Area() - aIb.Area(), 1e-3 * scale)
        << "inclusion-exclusion violated at offset " << offset;
    EXPECT_NEAR(soup.Area(), aUb.Area(), 1e-5 * scale)
        << "edge-soup union disagrees with binary union at offset " << offset;
  }
}

// Row types for the consolidated fuzz-seed regression tables below.
struct SubtractCase {
  const char* name;
  Shape a, b;
};
struct CommCase {
  const char* name;
  Shape a, b;
  bool checkIntersect = false;
};
struct PrismCase {
  const char* name;
  double radiusA, radiusB;
};
struct AssocCase {
  const char* name;
  Shape a, b, c;
};
enum class DistribKind { Standard, AreaOnly, Monotonicity };
struct DistribCase {
  const char* name;
  Shape a, b, c;
  DistribKind kind = DistribKind::Standard;
};

}  // namespace

TEST(CrossSection, Square) {
  auto a = Manifold::Cube({5, 5, 5});
  auto b = Manifold::Extrude(CrossSection::Square({5, 5}).ToPolygons(), 5);

  EXPECT_FLOAT_EQ((a - b).Volume(), 0.);
}

TEST(CrossSection, Centroid) {
  auto expectNear = [](vec2 a, vec2 b, double precision) {
    EXPECT_NEAR(a.x, b.x, precision);
    EXPECT_NEAR(a.y, b.y, precision);
  };
  const CrossSection triangle(SimplePolygon{{0, 0}, {3, 0}, {0, 6}});
  expectNear(triangle.Centroid(), {1, 2}, 1e-15);
  // A square of area 16 with a hole of area 1, and an island of area 4.
  const CrossSection plate = CrossSection::Square({4, 4}) -
                             CrossSection::Square({1, 1}).Translate({1, 2}) +
                             CrossSection::Square({2, 2}).Translate({9, 0});
  const vec2 centroid(70.5 / 19, 33.5 / 19);
  expectNear(plate.Centroid(), centroid, 1e-14);
  expectNear(plate.Rotate(90).Centroid(), {-centroid.y, centroid.x}, 1e-14);
  for (const double s : {1e-200, 1e-110, 1e-9, 1e110, 1e150})
    expectNear(plate.Scale({-s, s}).Centroid(),
               {-s * centroid.x, s * centroid.y}, 1e-14 * s);
  // Far away, only the last digits of the coordinates are lost.
  const vec2 offset(1048576, -4194304);
  expectNear(plate.Translate(offset).Centroid(), offset + centroid, 1e-9);
  // It is the same as the centroid of the extrusion.
  const vec3 extruded = Manifold::Extrude(plate.ToPolygons(), 2).Centroid();
  expectNear(extruded.xy(), centroid, 1e-14);

  auto isNaN = [](vec2 v) { return std::isnan(v.x) && std::isnan(v.y); };
  EXPECT_TRUE(isNaN(CrossSection().Centroid()));
  EXPECT_TRUE(isNaN(CrossSection::Square({1, 1}).Scale({0, 0}).Centroid()));
  for (const double degrees : {0, 10, 20, 30, 40}) {
    const CrossSection flat =
        CrossSection::Circle(1, {32}).Scale({1, 0}).Rotate(degrees);
    EXPECT_TRUE(isNaN(flat.Centroid()));
  }
}

TEST(CrossSection, TinyPositiveSquareExtents) {
  for (const double scale : {1e-170, 1e-200, 1e-300}) {
    for (const bool center : {false, true}) {
      SCOPED_TRACE(testing::Message() << scale << " center=" << center);
      const vec2 size = vec2(2, 3) * scale;
      const CrossSection square = CrossSection::Square(size, center);
      EXPECT_EQ(square.NumVert(), 4u);
      EXPECT_EQ(square.NumContour(), 1u);
      const Rect bounds = square.Bounds();
      for (const int axis : {0, 1}) {
        EXPECT_DOUBLE_EQ(bounds.min[axis], center ? -size[axis] / 2 : 0.0);
        EXPECT_DOUBLE_EQ(bounds.max[axis],
                         center ? size[axis] / 2 : size[axis]);
      }
      EXPECT_NEAR(square.Scale(vec2(1 / scale)).Area(), 6.0, 1e-12);
      EXPECT_TRUE(CrossSection::Square(vec2(-scale, scale), center).IsEmpty());
    }
  }
  EXPECT_TRUE(CrossSection::Square(vec2(0.0)).IsEmpty());
}

// Two same-direction squares, one nested in the other. Positive fill only
// cares that the winding is above zero, so the pair is solid; even-odd sees
// winding 2 in the middle and cuts a hole.
TEST(CrossSection, EvenOddNestedContours) {
  const Polygons nested = {
      {{-2, -2}, {2, -2}, {2, 2}, {-2, 2}},
      {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}},
  };

  const CrossSection positive(nested);
  EXPECT_EQ(positive.NumContour(), 1u);
  EXPECT_NEAR(positive.Area(), 16., 1e-9);

  const CrossSection evenOdd = CrossSection::EvenOdd(nested);
  EXPECT_EQ(evenOdd.NumContour(), 2u);
  EXPECT_NEAR(evenOdd.Area(), 12., 1e-9);
}

// Reverse the inner square and the two rules agree: winding 0 is neither
// positive nor odd, so the normal hole convention is unaffected.
TEST(CrossSection, EvenOddReversedInnerIsAHoleEitherWay) {
  const Polygons ring = {
      {{-2, -2}, {2, -2}, {2, 2}, {-2, 2}},
      {{-1, -1}, {-1, 1}, {1, 1}, {1, -1}},
  };

  const CrossSection positive(ring);
  const CrossSection evenOdd = CrossSection::EvenOdd(ring);
  EXPECT_NEAR(positive.Area(), 12., 1e-9);
  EXPECT_NEAR(evenOdd.Area(), 12., 1e-9);
  EXPECT_EQ(positive.NumContour(), evenOdd.NumContour());
}

// One contour crossing itself into two lobes of opposite winding. Positive
// fill keeps only the counter-clockwise lobe; even-odd keeps both, since +1
// and -1 are both odd.
TEST(CrossSection, EvenOddBowtieKeepsBothLobes) {
  const SimplePolygon bowtie = {{0, 0}, {2, 2}, {0, 2}, {2, 0}};

  const CrossSection positive(bowtie);
  EXPECT_EQ(positive.NumContour(), 1u);
  EXPECT_NEAR(positive.Area(), 1., 1e-9);

  const CrossSection evenOdd = CrossSection::EvenOdd(bowtie);
  EXPECT_EQ(evenOdd.NumContour(), 2u);
  EXPECT_NEAR(evenOdd.Area(), 2., 1e-9);
}

// Three same-direction nested squares alternate filled/hole/filled by depth.
// Area() is the signed total, so 36 - 16 + 4 also pins the stored contours to
// alternating orientation - a counter-clockwise middle ring would give 56.
TEST(CrossSection, EvenOddNestingAlternatesByDepth) {
  const Polygons nested = {
      {{-3, -3}, {3, -3}, {3, 3}, {-3, 3}},
      {{-2, -2}, {2, -2}, {2, 2}, {-2, 2}},
      {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}},
  };

  const CrossSection positive(nested);
  EXPECT_EQ(positive.NumContour(), 1u);
  EXPECT_NEAR(positive.Area(), 36., 1e-9);

  const CrossSection evenOdd = CrossSection::EvenOdd(nested);
  EXPECT_EQ(evenOdd.NumContour(), 3u);
  EXPECT_NEAR(evenOdd.Area(), 24., 1e-9);

  // Probe each depth so the totals can't hide a hole in the wrong place.
  const CrossSection probe = CrossSection::Square({0.5, 0.5}, true);
  EXPECT_NEAR((evenOdd ^ probe).Area(), 0.25, 1e-9);
  EXPECT_TRUE((evenOdd ^ probe.Translate({1.5, 0})).IsEmpty());
  EXPECT_NEAR((evenOdd ^ probe.Translate({2.5, 0})).Area(), 0.25, 1e-9);
}

// Even-odd goes by parity, not sign, so a lone clockwise contour (winding -1)
// is filled where positive fill discards it.
TEST(CrossSection, EvenOddFillsAClockwiseContour) {
  const SimplePolygon clockwise = {{0, 0}, {0, 2}, {2, 2}, {2, 0}};

  EXPECT_TRUE(CrossSection(clockwise).IsEmpty());

  const CrossSection evenOdd = CrossSection::EvenOdd(clockwise);
  EXPECT_EQ(evenOdd.NumContour(), 1u);
  EXPECT_NEAR(evenOdd.Area(), 4., 1e-9);
}

// The single-contour overload. A pentagram's core is wound twice by one
// self-crossing path, so positive fills the whole silhouette and even-odd
// leaves the core hollow. Even-odd leaves five triangles that touch only at
// the self-crossings, so it returns five contours.
TEST(CrossSection, EvenOddSelfIntersectingContour) {
  SimplePolygon pentagram;
  for (int i = 0; i < 5; ++i) {
    const double theta = kPi / 2 + i * 4 * kPi / 5;
    pentagram.push_back({std::cos(theta), std::sin(theta)});
  }
  // Points sit on the unit circle and the self-crossings on a circle of
  // radius cos(72 deg) / cos(36 deg). The silhouette is the 10-gon through
  // both, and the twice-wound core is the inner regular pentagon.
  const double r = std::cos(2 * kPi / 5) / std::cos(kPi / 5);
  const double silhouette = 5 * r * std::sin(kPi / 5);
  const double core = 2.5 * r * r * std::sin(2 * kPi / 5);

  const CrossSection positive(pentagram);
  EXPECT_EQ(positive.NumContour(), 1u);
  EXPECT_NEAR(positive.Area(), silhouette, 1e-9);

  const CrossSection evenOdd = CrossSection::EvenOdd(pentagram);
  EXPECT_EQ(evenOdd.NumContour(), 5u);
  EXPECT_EQ(evenOdd.Decompose().size(), 5u);
  EXPECT_NEAR(evenOdd.Area(), silhouette - core, 1e-9);
}

TEST(CrossSection, NonZeroFillsBothSignsAndEvenWinding) {
  const SimplePolygon clockwise = {{0, 0}, {0, 2}, {2, 2}, {2, 0}};
  EXPECT_TRUE(CrossSection(clockwise).IsEmpty());
  EXPECT_NEAR(CrossSection::NonZero(clockwise).Area(), 4., 1e-9);

  const Polygons doubled = {clockwise, clockwise};
  EXPECT_TRUE(CrossSection::EvenOdd(doubled).IsEmpty());
  EXPECT_NEAR(CrossSection::NonZero(doubled).Area(), 4., 1e-9);
  Polygons reversed = doubled;
  for (auto& ring : reversed) std::reverse(ring.begin(), ring.end());
  EXPECT_NEAR(CrossSection::NonZero(reversed).Area(), 4., 1e-9);
}

TEST(CrossSection, NonZeroSameDirectionNestingStaysFilled) {
  Polygons nested = {
      {{-3, -3}, {3, -3}, {3, 3}, {-3, 3}},
      {{-2, -2}, {2, -2}, {2, 2}, {-2, 2}},
      {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}},
  };
  for (int orientation = 0; orientation < 2; ++orientation) {
    const CrossSection nonzero = CrossSection::NonZero(nested);
    EXPECT_EQ(nonzero.NumContour(), 1u);
    EXPECT_NEAR(nonzero.Area(), 36., 1e-9);
    const CrossSection probe = CrossSection::Square({0.5, 0.5}, true);
    for (double x : {0., 1.5, 2.5}) {
      EXPECT_NEAR((nonzero ^ probe.Translate({x, 0})).Area(), 0.25, 1e-9);
    }
    for (auto& ring : nested) std::reverse(ring.begin(), ring.end());
  }
}

TEST(CrossSection, NonZeroSelfIntersectingContour) {
  SimplePolygon pentagram;
  for (int i = 0; i < 5; ++i) {
    const double theta = kPi / 2 + i * 4 * kPi / 5;
    pentagram.push_back({std::cos(theta), std::sin(theta)});
  }
  const double r = std::cos(2 * kPi / 5) / std::cos(kPi / 5);
  const double silhouette = 5 * r * std::sin(kPi / 5);
  for (int orientation = 0; orientation < 2; ++orientation) {
    const CrossSection nonzero = CrossSection::NonZero(pentagram);
    EXPECT_EQ(nonzero.NumContour(), 1u);
    EXPECT_NEAR(nonzero.Area(), silhouette, 1e-9);
    std::reverse(pentagram.begin(), pentagram.end());
  }
}

TEST(CrossSection, NonZeroCancelsOppositeCoincidentContours) {
  const SimplePolygon ccw = {{0, 0}, {2, 0}, {2, 2}, {0, 2}};
  const SimplePolygon cw(ccw.rbegin(), ccw.rend());
  EXPECT_TRUE(CrossSection::NonZero(Polygons{ccw, cw}).IsEmpty());
  // A residual winding of -1 must remain filled after cancellation.
  EXPECT_NEAR(CrossSection::NonZero(Polygons{ccw, cw, cw}).Area(), 4., 1e-9);
  EXPECT_TRUE(CrossSection::NonZero(Polygons{}).IsEmpty());
}

TEST(CrossSection, NonZeroOppositeOverlapsLeaveZeroWindingEmpty) {
  const Polygons input = {{{0, 0}, {3, 0}, {3, 2}, {0, 2}},
                          {{1, 0}, {1, 2}, {4, 2}, {4, 0}}};
  const CrossSection nonzero = CrossSection::NonZero(input);
  EXPECT_NEAR(nonzero.Area(), 4., 1e-9);
  EXPECT_EQ(nonzero.NumContour(), 2);
  EXPECT_NEAR(CrossSection(input).Area(), 2., 1e-9);
  const CrossSection probe = CrossSection::Square({0.5, 0.5});
  EXPECT_NEAR((nonzero ^ probe.Translate({0.25, 0.25})).Area(), 0.25, 1e-9);
  EXPECT_TRUE((nonzero ^ probe.Translate({1.25, 0.25})).IsEmpty());
  EXPECT_NEAR((nonzero ^ probe.Translate({3.25, 0.25})).Area(), 0.25, 1e-9);
}

TEST(CrossSection, NonZeroNormalizesHolesForLaterOperations) {
  const Polygons input = {{{-2, -2}, {-2, 2}, {2, 2}, {2, -2}},
                          {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}};
  const CrossSection nonzero = CrossSection::NonZero(input);
  EXPECT_EQ(nonzero.NumContour(), 2);
  EXPECT_NEAR(nonzero.Area(), 12., 1e-9);
  const CrossSection reread(nonzero.ToPolygons());
  EXPECT_NEAR(reread.Area(), 12., 1e-9);
  EXPECT_TRUE((reread - nonzero).IsEmpty());
  EXPECT_TRUE((nonzero - reread).IsEmpty());
  EXPECT_NEAR(Manifold::Extrude(nonzero.ToPolygons(), 3).Volume(), 36., 1e-9);
  EXPECT_NEAR((CrossSection::Square({4, 4}, true) - nonzero).Area(), 4., 1e-9);
}

TEST(CrossSection, NonZeroSelfIntersectionsMatchPositiveReverseUnion) {
  const Polygons input = {{{0, 0}, {2, 2}, {0, 2}, {2, 0}},
                          {{10, 0}, {10, 2}, {12, 2}, {12, 0}}};
  Polygons reversed = input;
  for (auto& ring : reversed) std::reverse(ring.begin(), ring.end());
  const CrossSection reference = CrossSection(input) + CrossSection(reversed);
  const CrossSection nonzero = CrossSection::NonZero(input);
  EXPECT_NEAR(nonzero.Area(), 6., 1e-9);
  EXPECT_TRUE((nonzero - reference).IsEmpty());
  EXPECT_TRUE((reference - nonzero).IsEmpty());
  EXPECT_NEAR(CrossSection::NonZero(reversed).Area(), nonzero.Area(), 1e-9);
}

// The rule only decides how the input contours are read. What gets stored is
// normal-oriented and positive either way, so re-reading the output with the
// default rule changes nothing and later ops see an ordinary CrossSection.
TEST(CrossSection, EvenOddOutputIsCanonicalPositive) {
  const Polygons nested = {
      {{-2, -2}, {2, -2}, {2, 2}, {-2, 2}},
      {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}},
  };
  const CrossSection evenOdd = CrossSection::EvenOdd(nested);

  const CrossSection reread(evenOdd.ToPolygons());
  EXPECT_EQ(reread.NumContour(), evenOdd.NumContour());
  EXPECT_NEAR(reread.Area(), evenOdd.Area(), 1e-9);

  // The hole survives a boolean against a shape covering the whole thing.
  const CrossSection box(CrossSection::Square({5, 5}, true));
  EXPECT_NEAR((evenOdd ^ box).Area(), evenOdd.Area(), 1e-9);
  EXPECT_NEAR((box - evenOdd).Area(), 13., 1e-9);
}

TEST(CrossSection, MirrorUnion) {
  auto a = CrossSection::Square({5., 5.}, true);
  auto b = a.Translate({2.5, 2.5});
  auto cross = a + b + b.Mirror({1, 1});
  auto result = Manifold::Extrude(cross.ToPolygons(), 5.);

  if (options.exportModels)
    WriteTestOBJ("cross_section_mirror_union.obj", result);

  EXPECT_FLOAT_EQ(2.5 * a.Area(), cross.Area());
  EXPECT_TRUE(a.Mirror(vec2(0.0)).IsEmpty());
}

TEST(CrossSection, MirrorCheckAxis) {
  auto tri = CrossSection({{0., 0.}, {5., 5.}, {0., 10.}});

  auto a = tri.Mirror({1., 1.}).Bounds();
  auto a_expected = CrossSection({{0., 0.}, {-10., 0.}, {-5., -5.}}).Bounds();

  EXPECT_NEAR(a.min.x, a_expected.min.x, 0.001);
  EXPECT_NEAR(a.min.y, a_expected.min.y, 0.001);
  EXPECT_NEAR(a.max.x, a_expected.max.x, 0.001);
  EXPECT_NEAR(a.max.y, a_expected.max.y, 0.001);

  auto b = tri.Mirror({-1., 1.}).Bounds();
  auto b_expected = CrossSection({{0., 0.}, {10., 0.}, {5., 5.}}).Bounds();

  EXPECT_NEAR(b.min.x, b_expected.min.x, 0.001);
  EXPECT_NEAR(b.min.y, b_expected.min.y, 0.001);
  EXPECT_NEAR(b.max.x, b_expected.max.x, 0.001);
  EXPECT_NEAR(b.max.y, b_expected.max.y, 0.001);
}

TEST(CrossSection, MirrorNormalScale) {
  const CrossSection tri({{0., 0.}, {5., 5.}, {0., 10.}});
  const Rect expected = tri.Mirror({1., 2.}).Bounds();
  // The normal's length must not matter, down to subnormals and up to the
  // largest finite power of two.
  for (int k = std::numeric_limits<double>::min_exponent -
               std::numeric_limits<double>::digits;
       k < std::numeric_limits<double>::max_exponent - 1; ++k) {
    const Rect bounds =
        tri.Mirror({std::ldexp(1., k), std::ldexp(1., k + 1)}).Bounds();
    EXPECT_EQ(bounds.min, expected.min) << "k = " << k;
    EXPECT_EQ(bounds.max, expected.max) << "k = " << k;
  }
  // A component that scales to zero against the other has no effect.
  const Rect xAxis = tri.Mirror({1., 0.}).Bounds();
  EXPECT_EQ(tri.Mirror({1e300, 1e-300}).Bounds().min, xAxis.min);
  EXPECT_EQ(tri.Mirror({1e300, 1e-300}).Bounds().max, xAxis.max);
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_TRUE(tri.Mirror({inf, 1.}).IsEmpty());
  EXPECT_TRUE(tri.Mirror({nan, 1.}).IsEmpty());
  EXPECT_TRUE(tri.Mirror({1., nan}).IsEmpty());
}

TEST(CrossSection, TransformReflectionExponentRange) {
  // The stored coordinates and the transform can have extreme scales even
  // when the resulting geometry is a well-conditioned unit square.
  for (const double size : {1.0, 1e160, 1e200, 1e300}) {
    const CrossSection square = CrossSection::Square(vec2(size));
    const CrossSection reflected = square.Scale({-1 / size, 1 / size});
    EXPECT_NEAR(reflected.Area(), 1.0, 1e-14);
    EXPECT_NEAR(Manifold::Extrude(reflected.ToPolygons(), 1).Volume(), 1.0,
                1e-14);
    EXPECT_EQ(reflected.NumVert(), 4);
    EXPECT_NEAR(reflected.Bounds().min.x, -1.0, 1e-14);
  }

  for (const double scale : {1e160, 1e200, 1e300}) {
    const CrossSection tiny =
        CrossSection::Square(vec2(1)).Scale(vec2(1 / scale));
    // Materialize this transform instead of letting the two scales cancel in
    // the deferred matrix. Both determinant products of the next one overflow.
    EXPECT_EQ(tiny.ToPolygons().size(), 1);
    const CrossSection reflected =
        tiny.Transform(mat2x3({scale, 2 * scale}, {2 * scale, scale}, {0, 0}));
    EXPECT_NEAR(reflected.Area(), 3.0, 1e-14);
    EXPECT_NEAR(Manifold::Extrude(reflected.ToPolygons(), 1).Volume(), 3.0,
                1e-14);

    const CrossSection positive =
        tiny.Transform(mat2x3({2 * scale, scale}, {scale, 2 * scale}, {0, 0}));
    EXPECT_NEAR(positive.Area(), 3.0, 1e-14);
  }

  // Scaling the whole matrix or each column alone would lose its tiny second
  // row. The products themselves are finite and its reflection must survive.
  const CrossSection stretched = CrossSection::Square(vec2(1)).Transform(
      mat2x3({1e300, 1e-300}, {1e300, -1e-300}, {0, 0}));
  EXPECT_NEAR(stretched.Area(), 2.0, 1e-14);
}

TEST(CrossSection, RoundOffset) {
  auto a = CrossSection::Square({20., 20.}, true);
  int segments = 20;
  auto rounded = a.Offset(5., CrossSection::JoinType::Round, 2, {segments});
  auto result = Manifold::Extrude(rounded.ToPolygons(), 5.);

  if (options.exportModels)
    WriteTestOBJ("cross_section_round_offset.obj", result);

  EXPECT_EQ(result.Genus(), 0);
  EXPECT_NEAR(result.Volume(), 4386, 1);
  EXPECT_EQ(rounded.NumVert(), segments + 4);
}

TEST(CrossSection, BevelOffset) {
  auto a = CrossSection::Square({20., 20.}, true);
  int segments = 20;
  auto rounded = a.Offset(5., CrossSection::JoinType::Bevel, 2, {segments});
  auto result = Manifold::Extrude(rounded.ToPolygons(), 5.);

  if (options.exportModels)
    WriteTestOBJ("cross_section_bevel_offset.obj", result);

  EXPECT_EQ(result.Genus(), 0);
  EXPECT_NEAR(result.Volume(),
              5 * (((20. + (2 * 5.)) * (20. + (2 * 5.))) - (2 * 5. * 5)), 1);
  EXPECT_EQ(rounded.NumVert(), 4 + 4);
}

TEST(CrossSection, MiterOffset) {
  auto square = CrossSection::Square({20., 20.}, true);
  auto offset = square.Offset(5., CrossSection::JoinType::Miter);
  auto result = Manifold::Extrude(offset.ToPolygons(), 1.);

  EXPECT_EQ(result.Genus(), 0);
  EXPECT_NEAR(result.Volume(), 30. * 30., 0.01);
  // Each corner is one miter point.
  EXPECT_EQ(offset.NumVert(), 4);
  EXPECT_EQ(offset.Simplify().NumVert(), 4);
}

// A regular hexagon's 120-degree corners are within the default miter limit.
// An outward offset gives each corner a miter join. An inward offset makes
// every corner concave on the offset side, where the fill rule trims the
// crossing offset edges to one vertex.
TEST(CrossSection, OffsetMiterHexagonVertexCount) {
  const CrossSection hexagon = CrossSection::Circle(10, {6});
  const double inradius = 10 * std::cos(kPi / 6);
  for (double delta : {1.0, -1.0}) {
    SCOPED_TRACE(delta);
    const CrossSection out =
        hexagon.Offset(delta, CrossSection::JoinType::Miter);
    const double r = inradius + delta;
    EXPECT_NEAR(out.Area(), 6 * r * r * std::tan(kPi / 6), 1e-9);
    EXPECT_EQ(out.NumVert(), 6);
    EXPECT_EQ(out.Simplify().NumVert(), 6);
  }
}

// A Square join cuts each corner of a square off with a flat edge
// perpendicular to the corner's bisector.
TEST(CrossSection, OffsetSquareJoinSquareVertexCount) {
  const CrossSection square = CrossSection::Square({20., 20.}, true);
  const CrossSection out = square.Offset(5., CrossSection::JoinType::Square);
  // Each flat edge removes a right isosceles triangle with legs
  // 5 * (2 - sqrt(2)) from the 30 x 30 square that Miter joins would give.
  const double leg = 5 * (2 - std::sqrt(2.0));
  EXPECT_NEAR(out.Area(), 30. * 30. - 4 * leg * leg / 2, 1e-9);
  // Each corner is the flat edge's two ends.
  EXPECT_EQ(out.NumVert(), 8);
  EXPECT_EQ(out.Simplify().NumVert(), 8);
}

// Offset keeps collinear input vertices: a square with a vertex at the middle
// of each edge keeps an offset copy of each midpoint.
TEST(CrossSection, OffsetMiterKeepsCollinearInputVerts) {
  const SimplePolygon square = {{-10, -10}, {0, -10}, {10, -10}, {10, 0},
                                {10, 10},   {0, 10},  {-10, 10}, {-10, 0}};
  const CrossSection cs(square);
  ASSERT_EQ(cs.NumVert(), 8);
  const CrossSection out = cs.Offset(1., CrossSection::JoinType::Miter);
  EXPECT_NEAR(out.Area(), 22. * 22., 1e-9);
  // Four offset midpoints and four miter points.
  EXPECT_EQ(out.NumVert(), 8);
  const Polygons polys = out.ToPolygons();
  ASSERT_EQ(polys.size(), 1);
  for (const vec2 mid :
       {vec2(0, -11), vec2(11, 0), vec2(0, 11), vec2(-11, 0)}) {
    EXPECT_NE(std::find(polys[0].begin(), polys[0].end(), mid), polys[0].end())
        << "missing offset midpoint (" << mid.x << ", " << mid.y << ")";
  }
}

// Found by fuzzing. This self-crossing ring touches itself at one point. The
// offset matches Clipper2's.
TEST(CrossSection, OffsetMiterSelfTouchingRing) {
  const SimplePolygon ring = {{4, 3},  {10, 1}, {8, 3},
                              {9, -2}, {8, 1},  {9.999999998, 4.999999996}};
  const CrossSection cs(ring);
  const CrossSection out =
      cs.Offset(1.0083379023984145, CrossSection::JoinType::Miter);
  EXPECT_EQ(out.NumContour(), 1);
  EXPECT_NEAR(out.Area(), 30.696439315160, 1e-9);
  EXPECT_EQ(out.NumVert(), 8);
}

TEST(CrossSection, OffsetWithHole) {
  SimplePolygon outer = {{-10, -10}, {10, -10}, {10, 10}, {-10, 10}};
  SimplePolygon hole = {{-2, -2}, {-2, 2}, {2, 2}, {2, -2}};
  // CCW outer + CW hole are already oriented for Positive fill, which yields
  // the same annulus as EvenOdd here and is the only rule CrossSection
  // supports.
  CrossSection cs({outer, hole});

  auto inflated = cs.Offset(1., CrossSection::JoinType::Miter);
  EXPECT_NEAR(inflated.Area(), 484. - 4., 0.01);

  auto inset = cs.Offset(-1., CrossSection::JoinType::Miter);
  EXPECT_NEAR(inset.Area(), 324. - 36., 0.01);
}

TEST(CrossSection, OffsetThinPinch) {
  CrossSection thin = CrossSection::Square({100., 2.}, true);
  auto inset = thin.Offset(-1., CrossSection::JoinType::Miter);

  EXPECT_TRUE(inset.IsEmpty() || inset.Area() < 0.01);
}

TEST(CrossSection, OffsetMultipleDisjointOuters) {
  SimplePolygon a = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
  SimplePolygon b = {{10, 0}, {11, 0}, {11, 1}, {10, 1}};
  CrossSection cs({a, b});

  auto separated = cs.Offset(0.5, CrossSection::JoinType::Miter);
  EXPECT_EQ(separated.NumContour(), 2);
  EXPECT_NEAR(separated.Area(), 8., 0.01);

  auto merged = cs.Offset(5., CrossSection::JoinType::Miter);
  EXPECT_EQ(merged.NumContour(), 1);
}

// An inset past a near-circle's radius must remove it, not leave a phantom.
TEST(CrossSection, OffsetCollapsedOuterVanishes) {
  const CrossSection disc = CrossSection::Circle(1, {64});
  for (double delta : {-1.0, -1.5, -3.0}) {
    for (auto jt :
         {CrossSection::JoinType::Round, CrossSection::JoinType::Miter,
          CrossSection::JoinType::Square, CrossSection::JoinType::Bevel}) {
      EXPECT_TRUE(disc.Offset(delta, jt, 2, {64}).IsEmpty())
          << "delta " << delta << " join " << static_cast<int>(jt);
    }
  }
  const CrossSection large = CrossSection::Circle(5, {64}).Translate({20, 0});
  const CrossSection inset =
      (disc + large).Offset(-2, CrossSection::JoinType::Round, 2, {64});
  EXPECT_EQ(inset.NumContour(), 1);
  EXPECT_NEAR(inset.Area(),
              large.Offset(-2, CrossSection::JoinType::Round, 2, {64}).Area(),
              1e-6);
}

// The dual case: a hole narrower than twice the dilation fills in.
TEST(CrossSection, OffsetCollapsedHoleVanishes) {
  const CrossSection plate = CrossSection::Circle(10, {128});
  const CrossSection ring = plate - CrossSection::Circle(1, {64});
  ASSERT_EQ(ring.NumContour(), 2);
  for (double delta : {1.0, 1.5, 3.0}) {
    const CrossSection grown =
        ring.Offset(delta, CrossSection::JoinType::Round, 2, {64});
    const CrossSection solid =
        plate.Offset(delta, CrossSection::JoinType::Round, 2, {64});
    EXPECT_EQ(grown.NumContour(), 1) << "delta " << delta;
    EXPECT_NEAR(grown.Area(), solid.Area(), 1e-6) << "delta " << delta;
  }
  // A hole wider than twice the dilation must survive.
  const CrossSection big = plate - CrossSection::Circle(4, {64});
  const CrossSection partial =
      big.Offset(1.5, CrossSection::JoinType::Round, 2, {64});
  EXPECT_EQ(partial.NumContour(), 2);
}

// Other shapes turn phantom only once the offset passes about their
// circumradius, well after they should vanish.
TEST(CrossSection, OffsetFarCollapsedContoursVanish) {
  const auto round = CrossSection::JoinType::Round;
  const auto rounded = [&](const CrossSection& cs, double r) {
    return cs.Offset(-r, round, 2, {64}).Offset(r, round, 2, {64});
  };
  SimplePolygon triangle;
  for (int i = 0; i < 3; ++i) {
    const double a = kPi / 2 + 2 * kPi * i / 3;
    triangle.push_back({2 * std::cos(a), 2 * std::sin(a)});
  }
  const CrossSection annulus =
      CrossSection::Circle(4, {128}) - CrossSection::Circle(3, {128});
  const SimplePolygon wedge = {{0, 0}, {8, -4}, {8, 4}};
  struct Case {
    const char* name;
    CrossSection shape;
    std::vector<double> deltas;  // Past the shape's phantom onset.
  };
  const std::vector<Case> cases = {
      {"pill",
       CrossSection::Square({4, 1e-4}, true).Offset(1, round, 2, {64}),
       {5, 50}},
      {"rounded rectangle",
       rounded(CrossSection::Square({4, 2}, true), 0.5).Rotate(30),
       {3, 50}},
      {"tilted bar", CrossSection::Square({10, 0.5}, true).Rotate(37), {6, 50}},
      {"triangle", CrossSection(triangle), {4.5, 50}},
      {"rounded C", rounded(annulus - CrossSection(wedge), 0.49), {4.5, 50}},
  };
  const CrossSection plate = CrossSection::Circle(100, {256});
  for (const auto& c : cases) {
    for (double d : c.deltas) {
      EXPECT_TRUE(c.shape.Offset(-d, round, 2, {64}).IsEmpty())
          << c.name << " inset " << d;
      const CrossSection grown = (plate - c.shape).Offset(d, round, 2, {64});
      EXPECT_EQ(grown.NumContour(), 1) << c.name << " hole dilate " << d;
      EXPECT_NEAR(grown.Area(), plate.Offset(d, round, 2, {64}).Area(), 1e-6)
          << c.name << " hole dilate " << d;
    }
  }
}

TEST(CrossSection, FourConcurrentEdges) {
  auto rhomb = [](double angleDegrees) {
    const double angle = angleDegrees * kPi / 180.;
    const double cosA = std::cos(angle);
    const double sinA = std::sin(angle);
    constexpr double radius = 1.0;
    constexpr double width = 0.1;
    return SimplePolygon{{radius * cosA, radius * sinA},
                         {-width * sinA, width * cosA},
                         {-radius * cosA, -radius * sinA},
                         {width * sinA, -width * cosA}};
  };

  Polygons polys;
  for (double angle : {0., 45., 90., 135.}) polys.push_back(rhomb(angle));
  CrossSection cs(polys);

  EXPECT_EQ(cs.NumContour(), 1);
  EXPECT_NEAR(cs.Area(), 0.644423, 1e-4);
  for (const auto& loop : cs.ToPolygons()) {
    for (const vec2& v : loop) {
      // The rhombi sit on the unit circle (radius 1), so the union must too:
      // a bound just above 1 is a no-blowup guard (and trips on NaN).
      EXPECT_LE(la::length(v), 1.0 + 1e-6);
    }
  }
}

TEST(CrossSection, ConcurrentIndependentEdgePairs) {
  auto rhomb = [](double angleDegrees) {
    const double angle = angleDegrees * kPi / 180.;
    const double cosA = std::cos(angle);
    const double sinA = std::sin(angle);
    constexpr double radius = 1.0;
    constexpr double width = 0.08;
    return SimplePolygon{{radius * cosA, radius * sinA},
                         {-width * sinA, width * cosA},
                         {-radius * cosA, -radius * sinA},
                         {width * sinA, -width * cosA}};
  };

  Polygons polys;
  for (double angle : {0., 30., 90., 120.}) polys.push_back(rhomb(angle));
  CrossSection cs(polys);

  EXPECT_EQ(cs.NumContour(), 1);
  EXPECT_NEAR(cs.Area(), 0.527482, 1e-4);
  for (const auto& loop : cs.ToPolygons()) {
    for (const vec2& v : loop) {
      // The rhombi sit on the unit circle (radius 1), so the union must too:
      // a bound just above 1 is a no-blowup guard (and trips on NaN).
      EXPECT_LE(la::length(v), 1.0 + 1e-6);
    }
  }
}

// Position-inclusive eps scales with bBox.Scale() (the absolute coordinate),
// matching Boolean3, so the shallow concurrency of these ~1-unit rhombi is not
// preserved when shifted to 2^40: the rhombi fall far below eps and collapse to
// empty. Translation invariance is intentionally given up; see the cleanup's
// length in docs/Boolean2.md.
TEST(CrossSection, TranslatedShallowConcurrentEdges) {
  auto rhomb = [](double angleDegrees, vec2 offset) {
    const double angle = angleDegrees * kPi / 180.;
    const double cosA = std::cos(angle);
    const double sinA = std::sin(angle);
    constexpr double radius = 1.0;
    constexpr double width = 0.08;
    return SimplePolygon{
        offset + radius * vec2(cosA, sinA), offset + width * vec2(-sinA, cosA),
        offset - radius * vec2(cosA, sinA), offset + width * vec2(sinA, -cosA)};
  };

  auto polysAt = [&](vec2 offset) {
    Polygons polys;
    for (double angle : {0., 6., 90., 96.})
      polys.push_back(rhomb(angle, offset));
    return polys;
  };

  const double base = std::ldexp(1.0, 40);
  CrossSection origin(polysAt({0., 0.}));
  CrossSection shifted(polysAt({base, -base}));

  // At the origin the shallow concurrency resolves to one contour.
  EXPECT_EQ(origin.NumContour(), 1);
  EXPECT_NEAR(origin.Area(), 0.420546, 1e-4);
  // At 2^40 the radius-1 rhombi sit far below the position-scaled eps and
  // collapse to nothing.
  EXPECT_TRUE(shifted.IsEmpty());
}

// Position-inclusive eps scales with bBox.Scale() (matching Boolean3), so a
// 10-unit square at ~2^49 sits far below eps and is intentionally not resolved
// - a feature much smaller than its distance from the origin is dropped. See
// the cleanup's length in docs/Boolean2.md.
TEST(CrossSection, TranslatedSmallPolygonDroppedBelowEps) {
  const double base = std::ldexp(1.0, 49) * 1.5;
  SimplePolygon square = {{base, -base},
                          {base + 10.0, -base},
                          {base + 10.0, -base + 10.0},
                          {base, -base + 10.0}};

  CrossSection cs(square);

  EXPECT_TRUE(cs.IsEmpty());
}

TEST(CrossSection, TinyFeatureNearCornerEdgeSoupParity) {
  ExpectTinyFeatureSurvivesNearCorner(
      {0., 0.14864156234381307, 0., 0.}, {0., 0., 0., 0.},
      {0.11230272954875442, 0.72082846036740955});
}

// Same failure with host and feature roles swapped.
TEST(CrossSection, TinyFeatureNearCornerHostFeatureSwap) {
  ExpectTinyFeatureSurvivesNearCorner(
      {0., 0., 0., 0.},
      {299.80431860145183, 188.67283503085034, 4.2284094583496739, 0.},
      {0.9901767613117145, 0.60823663500743508});
}

// A tiny piece point-touches a big piece ~1e-9 from one of the big piece's
// vertices; the two are disjoint, so the correct union keeps both, at an
// offset of 1024 and of 4096.
TEST(CrossSection, TinyFeatureNearCornerHostDropAtOffset4096) {
  const std::vector<double> bigRadii = {
      0., 356.3220416075996, 176.46461822660299, 2.451081611797258, 1.};
  SimplePolygon big;
  for (int k = 0; k < 5; ++k) {
    const double theta = 2.0 * kPi * k / 5;
    big.push_back(
        {bigRadii[k] * std::cos(theta), bigRadii[k] * std::sin(theta)});
  }
  const std::vector<double> tinyRadii = {
      999.86970256972995, 1., 1., 823.03853274897119, 253.38906741827319};
  SimplePolygon tiny;
  for (int k = 0; k < 5; ++k) {
    const double theta = 2.0 * kPi * k / 5;
    tiny.push_back({1e-3 * tinyRadii[k] * std::cos(theta),
                    1e-3 * tinyRadii[k] * std::sin(theta)});
  }
  const double dirX = 0.41098114346248393, dirY = -0.227966841143317;
  const double dlen = std::sqrt(dirX * dirX + dirY * dirY);
  const vec2 anchor{big[1].x + 1e-9 * dirX / dlen,
                    big[1].y + 1e-9 * dirY / dlen};
  const vec2 shift{anchor.x - tiny[0].x, anchor.y - tiny[0].y};
  for (auto& v : tiny) {
    v += shift;
  }
  for (auto& v : big) {
    v += vec2(4096.0);
  }
  for (auto& v : tiny) {
    v += vec2(4096.0);
  }
  const CrossSection ca(big), cb(tiny);
  const auto aUb = ca + cb;
  const double rawBigArea = RawArea(big);
  const double rawTinyArea = RawArea(tiny);
  ASSERT_GT(rawBigArea, 0.0);
  ASSERT_GT(rawTinyArea, 0.0);
  ExpectUnionRetainsArea(aUb, rawBigArea, 1e-3 * (1.0 + rawBigArea),
                         "big piece");
  EXPECT_NEAR(aUb.Area(), rawBigArea + rawTinyArea,
              1e-3 * (1.0 + rawBigArea + rawTinyArea))
      << "union does not match independent raw big+tiny area";
  // The tiny piece only point-touches the big piece (~1e-9 from a vertex), so
  // they are disjoint: the intersection is empty and the union is the whole
  // big + tiny piece. The bound is a loose area-relative one (not eps-derived);
  // the bug drops the whole big piece (the ~30107-area one), well past any such
  // bound.
  const auto inter = ca.Boolean(cb, OpType::Intersect);
  const double tol = 1e-3 * (1.0 + ca.Area() + cb.Area());
  EXPECT_NEAR(inter.Area(), 0.0, tol)
      << "tiny piece only point-touches the big piece";
  EXPECT_NEAR(aUb.Area(), ca.Area() + cb.Area() - inter.Area(), tol);
}

// Two polygons whose corners poke ~2e-9 through each other: in exact
// arithmetic two edges of each cross two of the other. The union keeps both
// areas, including the ~422k-area b, joined into one contour. Two contours
// would also be valid at this distance.
TEST(CrossSection, NearCornerTouchDropsMacroFeature) {
  const SimplePolygon a = {{0, 0},
                           {83.857939034036775, 258.08819842650098},
                           {-172.27469772718226, 125.16489439806644},
                           {-2.9290637642324677, -2.1280893919543549},
                           {0.15484825622114765, -0.47657392893212197}};
  const SimplePolygon b = {{83.857939035728577, 258.08819842543426},
                           {-1433.9774541367817, 260.0062722781451},
                           {-1435.7133694432041, 258.89661890546085},
                           {-1434.6006741103567, 258.08819842543426},
                           {-1254.542401839961, -296.07418187338237}};
  const CrossSection ca(a), cb(b);
  const auto inter = ca.Boolean(cb, OpType::Intersect);
  const double tol = 1e-3 * (1.0 + ca.Area() + cb.Area());
  EXPECT_NEAR(inter.Area(), 0.0, tol) << "the overlap is ~1e-18";
  EXPECT_NEAR((ca + cb).Area(), ca.Area() + cb.Area(), tol)
      << "union must keep both pieces; the bug drops the ~422k b";
  const size_t numContour = (ca + cb).NumContour();
  EXPECT_TRUE(numContour == 1 || numContour == 2) << numContour;
}

// Two heavily-overlapping near-duplicate shapes far from the origin must
// still produce a valid
// arrangement (no closed-walk assertion, no dropped area). The axis-aligned
// (now disabled) OffsetIsInvariantUnderLargeTranslation could not catch this
// (zero slope = no cancellation).
TEST(CrossSection, NearCoincidentLargeCoordIsValid) {
  const SimplePolygon shape = {{0, 0}, {100, 13}, {37, 100}, {-20, 40}};
  for (const double t : {1e6, 1e9, 1e12}) {
    SimplePolygon pa, pb;
    for (const vec2 p : shape) pa.push_back(p + vec2(t, t));
    for (const vec2 p : shape) pb.push_back(p + vec2(t + 1e-3, t - 1e-3));
    const CrossSection a(pa), b(pb);
    const auto u = a + b;
    EXPECT_GT(u.Area(), 0.0) << "near-coincident union dropped at scale " << t;
    EXPECT_GE(u.Area(), a.Area() - 1e-9 * a.Area())
        << "union smaller than a single operand at scale " << t;
    EXPECT_LE(u.NumContour(), 2u);
  }
}

// A centered near-degenerate corner touch whose two crossings sit ~2.8x eps
// apart - just outside the merge band. Snapping the constructed crossings
// used to collapse them inconsistently, leaving a retained vertex with
// in != out degree and a non-closing boundary walk; point-order insertion
// keeps them exactly distinct and the walk closes.
TEST(CrossSection, CenteredSubEpsNonClosingWalk) {
  const SimplePolygon big = {{16.326654361604518, -168.72132050147599},
                             {126.43622068872992, 170.16107906902442},
                             {-126.4362206896044, -64.998020356457175},
                             {14.343687683060599, -170.16203012505568},
                             {16.635671355979465, -169.67237701777114}};
  const SimplePolygon tiny = {{126.4362206896044, 170.16107906853938},
                              {125.43666000402905, 170.16203012505565},
                              {125.43554197004028, 170.16166685379164},
                              {124.77049882701533, 169.67730915692113},
                              {125.51465251505573, 169.92009174481331}};
  const auto u = CrossSection(big) + CrossSection(tiny);
  EXPECT_NEAR(u.Area(), 30107.44255, 1e-3);
  EXPECT_EQ(u.NumContour(), 1);
}

// Companion to CenteredSubEpsNonClosingWalk, in the same class but a guard
// rather than a fixed repro (it already resolves on master): three triangles
// share a nearly-common corner on y = 0 (corners within eps but distinct) and
// two of their sides cross just below it. The joint arrangement must keep that
// crossing distinct and agree with the sequential union, which exact-identity
// insertion must preserve.
TEST(CrossSection, NearCoincidentCornersMatchSequentialUnion) {
  const double eps = 3.519281e-10;  // EpsilonFromScale(160)
  const SimplePolygon t0 = {{100, 0}, {70, -20}, {120, 0}};
  const SimplePolygon t1 = {{100 - 1.5 * eps, 0}, {40, -50}, {150, 0}};
  const SimplePolygon t2 = {{100 - 3.0 * eps, 0}, {150, -20}, {160, 0}};
  // The joint constructor arranges all three together (where the drop happens);
  // the sequential union pre-cleans each operand and is the correct reference
  // (area 1630.196399, one contour).
  const CrossSection joint(Polygons{t0, t1, t2});
  const CrossSection sequential =
      CrossSection(t0) + CrossSection(t1) + CrossSection(t2);
  EXPECT_NEAR(joint.Area(), sequential.Area(),
              1e-6 * (1.0 + sequential.Area()));
  EXPECT_EQ(joint.NumContour(), sequential.NumContour());
}

// An ordinary Extrude -> Project/Slice round-trip that used to fail the
// closed-walk assert. The 4-ring input mixes ~1000-scale edges with 1e-6-scale
// near-origin verts; slicing the extruded prism feeds the 2D overlap removal a
// near-coincident tangle. The anchors are self-consistency, not recorded
// output: a prism's projection and any slice must reproduce the base
// section's area, and the slice must reproduce the regularized base's own
// contour count. Two raw rings meet in a sub-eps tangle whose
// separate-or-pinched resolution is a decision-band call, so cross-pipeline
// counts may differ (Project resolves it through the 3D mesh); area may not.
// Same class as CenteredSubEpsNonClosingWalk, reached from a 3D round-trip
// instead of a 2D construct.
TEST(CrossSection, ExtrudeProjectSliceNonClosingWalk) {
  const Polygons inputPolys = {
      {{0., 9.9999999999999995e-07},
       {1024., 1000.},
       {-1., 0.},
       {0., -1000.},
       {-364.96862275285457, -1024.}},
      {{1000., 3.385490849236616},
       {368.52866094522233, -9.9999999999999995e-07},
       {-1., 9.9999999999999995e-07},
       {-0., -1.},
       {1024., 9.9999999999999995e-07},
       {-9.9999999999999995e-07, -9.9999999999999995e-07}},
      {{-0., -1.},
       {-9.9999999999999995e-07, 0.},
       {0., 9.9999999999999995e-07},
       {1024., -998.2714902694496}},
      {{0., -9.9999999999999995e-07},
       {0., -1024.},
       {996.36854414150923, 1024.},
       {-9.9999999999999995e-07, 1000.}}};
  const double height = 3.4451635980796125;

  const CrossSection input(inputPolys);
  const double baseArea = input.Area();  // 1007807.5149243348
  const auto solid = Manifold::Extrude(input.ToPolygons(), height, 4);
  ASSERT_EQ(solid.Status(), Manifold::Error::NoError);

  const CrossSection projected(solid.Project());
  EXPECT_NEAR(projected.Area(), baseArea, 1e-6 * baseArea);

  const CrossSection middle(solid.Slice(height * 0.5));
  EXPECT_NEAR(middle.Area(), baseArea, 1e-6 * baseArea);
  EXPECT_EQ(middle.NumContour(), input.NumContour());

  const CrossSection reingested(middle.ToPolygons());
  EXPECT_EQ(reingested.NumContour(), middle.NumContour())
      << "sliced output is not a fixed point on re-ingest";
}

// Rows for DenseNeedleClusterNonClosingWalk: clusters of 3-vertex
// needles (~256 long) whose long edges all cross near one point. ClusterA and
// ClusterB are ~8 eps wide; ClusterAWide is ClusterA with each needle fattened
// to width 160 (only the third vertex moves, so the long edges - and their
// crossings - are identical).
struct DenseNeedleCase {
  const char* name;
  Polygons polys;
};
const DenseNeedleCase kDenseNeedleClusterCases[] = {
    {"ClusterA",
     {{{-52.844785200907552, 11.738195865789642},
       {180.84478520105384, 116.26180413371509},
       {-52.844785201225143, 11.7381958664997}},
      {{184.21607975286577, 20.044406852645196},
       {-56.216079752192982, 107.95559314730275},
       {184.21607975228173, 20.044406851047878}},
      {{183.78007103303065, 18.869804085086884},
       {-55.780071032939389, 109.1301959152371},
       {183.78007103275826, 18.869804084363938}},
      {{-59.508159390888785, 30.388475727204394},
       {187.50815939057648, 97.611524271982049},
       {-59.508159391287123, 30.388475728668116}},
      {{-63.918266323361621, 59.426473917584424},
       {191.91826632337171, 68.573526081913101},
       {-63.918266323478399, 59.426473920850682}}}},
    {"ClusterB",
     {{{104.04456739522388, -57.574802579199783},
       {23.955432604325701, 185.57480257870571},
       {104.04456739252515, -57.574802580088694}},
      {{73.112160047524867, -63.675246383911869},
       {54.887839952808484, 191.67524638452852},
       {73.112160045423437, -63.67524638406185}},
      {{68.972209083850558, -63.903389856805731},
       {59.027790916471098, 191.90338985654023},
       {68.972209082544964, -63.903389856856485}},
      {{3.8527157899330007, -48.988071061439712},
       {124.14728421024159, 176.98807106106776},
       {3.8527157875442106, -48.988071060168082}},
      {{154.85567166460123, -26.162336518078007},
       {-26.855671664628098, 154.16233651777404},
       {154.85567166184316, -26.162336520857281}}}},
    {"ClusterAWide",
     {{{-52.844785200907552, 11.738195865789642},
       {180.84478520105384, 116.26180413371509},
       {-118.17204036836097, 157.79417736701549}},
      {{184.21607975286577, 20.044406852645196},
       {-56.216079752192982, 107.95559314730275},
       {129.2715883187048, -130.22569283801653}},
      {{183.78007103303065, 18.869804085086884},
       {-55.780071032939389, 109.1301959152371},
       {127.36732613918676, -130.8552847061444}},
      {{-59.508159390888785, 30.388475727204394},
       {187.50815939057648, 97.611524271982049},
       {-101.52256473137481, 184.77367496562019}},
      {{-63.918266323361621, 59.426473917584424},
       {191.91826632337171, 68.573526081913101},
       {-69.63517392606704, 219.32430682179276}}}},
};

// Dense needle clusters whose pairwise crossings land within eps of each
// other. Snapping used to collapse the near-coincident crossings
// inconsistently and either fail the closed-walk assert or silently drop the
// cluster (ClusterB came back empty). ClusterAWide guards feature-size
// independence: the needles are fattened to 160 x 256 wedges but the long
// edges - and their crossings - are identical, so it exercises the same
// tangle.
TEST(CrossSection, DenseNeedleClusterNonClosingWalk) {
  for (const auto& c : kDenseNeedleClusterCases) {
    SCOPED_TRACE(c.name);
    const CrossSection cs(c.polys);
    EXPECT_GT(cs.Area(), 0.0) << "needle cluster dropped entirely";
  }
}

// A dense near-concurrent fan: seven thin triangles whose long edges all pass
// within ~1 ulp of a common point. This is a regression against master, which
// resolves it to one positive region (area ~1.01e29). Keeping constructed
// crossings exactly distinct leaves two near-coincident crossings whose
// sub-edges cross, so the retained graph is non-manifold: construction throws
// the closed-walk assert with asserts on and silently drops the whole region
// with asserts off. Reproduces at every scale (verified from ~1e3 up to 2^60);
// irregular geometry is required, which is why the symmetric needle clusters
// above do not trigger it.
TEST(CrossSection, DenseNearConcurrentFanNonClosingWalk) {
  const Polygons fan = {
      {{59517310903986.016, 275227482880513.75},
       {20649604556759.438, 251161349675909.44},
       {579350395443240.88, -651161349675909.25}},
      {{-246975444669931.22, -585938137005999.5},
       {-219529778661818.47, -619896154117160},
       {819529778661818.62, 219896154117159.78}},
      {{147473383423457.41, -696078580400449.88},
       {181663560574651.72, -704104581308617.12},
       {418336439425347, 304104581308617.44}},
      {{477120205194571.38, -549531644009214.44},
       {501984621138576.69, -534518327170141.75},
       {98015378861423.172, 134518327170141.72}},
      {{546200240516309.75, -818792851748143.62},
       {568072302752725.25, -809167762485802},
       {31927697247276.043, 409167762485802.5}},
      {{538266378181197.31, -930929118489626},
       {545918584749244.25, -928345427098964.88},
       {54081415250756.258, 528345427098965.06}},
      {{392560430378768.94, -644468286981061},
       {401641806989572.88, -642381746258070.88},
       {198358193010426.28, 242381746258070.59}},
  };
  const CrossSection u(fan);
  EXPECT_GT(u.Area(), 0.0) << "dense near-concurrent fan dropped entirely";
}

// Offset consumes boolean output directly, before any re-quantization pass
// can fuse it, so output around a resolved tangle (constructed verts closer
// than eps) must not destabilize it: a degenerate edge's offset normal is
// noise-directed and a wrong join lands a full |delta| away. The anchors are
// containment-style: outward offset grows the area, inward shrinks it.
TEST(CrossSection, OffsetOverBooleanOutput) {
  const CrossSection cs(kDenseNeedleClusterCases[0].polys);
  ASSERT_GT(cs.Area(), 0.0);
  const CrossSection grown = cs.Offset(2.0, CrossSection::JoinType::Miter);
  EXPECT_GT(grown.Area(), cs.Area());
  const CrossSection shrunk = cs.Offset(-0.5, CrossSection::JoinType::Miter);
  EXPECT_LT(shrunk.Area(), cs.Area());
  EXPECT_GE(shrunk.Area(), 0.0);
}

// A pencil of eps-wide needles through a nearly common center (each member is
// offset from the shared point by a fraction of eps along its normal). Same
// class as DenseNeedleClusterNonClosingWalk: the crossings inside one eps
// neighborhood used to collapse inconsistently and the output came back
// silently empty without the assert.
TEST(CrossSection, NearParallelPencilNonClosingWalk) {
  const Polygons pencil = {{{-63.979717401988935, 61.721418487951532},
                            {191.97971740203434, 66.2785815094974},
                            {-63.979717402039057, 61.72141849076651}},
                           {{79.643622392174876, -63.040454495609566},
                            {48.356377607563161, 191.04045449557731},
                            {79.643622389380553, -63.040454495953654}},
                           {{168.87708292123006, -9.3811793168618607},
                            {-40.877082922188407, 137.3811793154922},
                            {168.87708291961599, -9.3811793191686856}},
                           {{186.42006459837165, 26.619152180153641},
                            {-58.420064599014012, 101.3808478177427},
                            {186.42006459754944, 26.619152177460951}},
                           {{191.51680774298507, 52.888576012113219},
                            {-63.516807743206556, 75.111423985344928},
                            {191.51680774274067, 52.888576009308423}}};
  const CrossSection cs(pencil);
  EXPECT_GT(cs.Area(), 0.0) << "needle pencil dropped entirely";
}

// Unlike the two classes above, this one reproduces only at large
// coordinates. A chain of overlapping triangles whose apexes step along
// y = 2^40 at 0.5 * eps spacing; at this magnitude eps is ~3.0 absolute, so
// the apex spacing is sub-eps while the triangles are only ~10..60 eps across.
// Construction used to fail the closed-walk assert ("retained directed edges
// must form closed walks"). The reference below is the same chain translated
// to the origin: every coordinate offset from 2^40 is exactly representable,
// so the subtraction is exact and the reference is the same geometry at a
// magnitude where it resolves at full precision into one contour. At 2^40 the
// arrangement is valid but eps-quantized: near-coincident chain edges bent
// through the same within-eps vertices cancel, so sliver pockets narrower
// than eps are collapsed. The area deviation from the full-precision
// reference is bounded by eps times the input perimeter, and the quantized
// tangle may resolve with a different contour count, so the anchors are the
// quantization envelope and re-ingest stability, not exact topology.
TEST(CrossSection, CornerChainLargeCoord) {
  const Polygons chain = {{{1099511627871.4653, 1099511627776},
                           {1099511627843.8198, 1099511627749},
                           {1099511627898.7, 1099511627775.85}},
                          {{1099511627869.9539, 1099511627776},
                           {1099511627843.2, 1099511627746},
                           {1099511627899.6001, 1099511627776}},
                          {{1099511627863.908, 1099511627776},
                           {1099511627840.5, 1099511627749},
                           {1099511627903.2, 1099511627776.1499}},
                          {{1099511627862.3962, 1099511627776},
                           {1099511627839.6599, 1099511627746},
                           {1099511627904.1001, 1099511627775.85}}};
  const double base = 1099511627776.0;  // 2^40
  Polygons originChain = chain;
  for (auto& poly : originChain)
    for (auto& v : poly) v -= vec2(base, base);
  // The translation round-trips exactly.
  ASSERT_EQ(originChain[0][0].x + base, chain[0][0].x);
  ASSERT_EQ(originChain[0][0].y + base, chain[0][0].y);
  const CrossSection reference(originChain);
  ASSERT_EQ(reference.NumContour(), 1);
  double perimeter = 0.0;
  for (const auto& poly : chain) {
    for (size_t i = 0; i < poly.size(); ++i) {
      perimeter += la::length(poly[(i + 1) % poly.size()] - poly[i]);
    }
  }
  // Upper bound on the inferred eps: EpsilonFromScale rounds the scale up to
  // a power of two, so eps <= (1000 + 1) * 12.37 * 2^-53 * 2 * scale.
  const double eps = 1001 * 12.37 * std::ldexp(2.0, -53) * base;
  CrossSection cs(chain);
  EXPECT_NEAR(cs.Area(), reference.Area(), eps * perimeter)
      << "large-coordinate corner chain lost more than the eps envelope";
  EXPECT_GT(cs.Area(), 0.0);
  // Construction is not a one-pass fixed point here: the next pass's input
  // merge fuses micro features the first pass kept distinct. It must reach a
  // bit-stable fixed point within a few passes, and the converged result has
  // the reference's topology.
  double prev = cs.Area();
  bool fixed = false;
  for (int it = 0; it < 4 && !fixed; ++it) {
    cs = CrossSection(cs.ToPolygons());
    fixed = cs.Area() == prev;
    prev = cs.Area();
  }
  EXPECT_TRUE(fixed) << "re-ingest did not reach a fixed point";
  EXPECT_EQ(cs.NumContour(), reference.NumContour());
  EXPECT_NEAR(cs.Area(), reference.Area(), eps * perimeter);
}

// Three edges crossing near one point with two of them near-vertical, the
// configuration where exact-coordinate identity could in principle be
// inconsistent: the crossing of the horizontal edge A with each near-vertical
// edge (A-B, A-C) can round to the same exact point while B-C rounds elsewhere.
// It cannot leave a residual crossing: two straight segments meet at most once,
// so if A-B and A-C coincide, B and C are attached to that shared vertex and
// their own single crossing either coincides with it or shares both endpoints
// with it (a zero-area 2-gon that cancels) - never a second proper crossing.
// The union must construct (no closed-walk assert), stay non-empty, and be a
// stable re-ingest fixed point. Adversarially checked over ~1000 near-vertical
// and near-horizontal concurrences at scales up to 2^50, including 351 with the
// A-B == A-C rounding: zero residual crossings, zero asserts.
TEST(CrossSection, NearVerticalConcurrenceStaysConsistent) {
  // A horizontal, B and C near-vertical with slightly different slope and a
  // small x-offset, long edges crossing near the origin.
  const SimplePolygon a = {{-100, 0}, {100, 0}, {0, 3}};
  const SimplePolygon b = {{-0.10, -100}, {0.10, 100}, {2.0, 98}};
  const SimplePolygon c = {{0.19, -100}, {0.21, 100}, {2.2, -98}};
  const CrossSection u(Polygons{a, b, c});
  EXPECT_GT(u.Area(), 0.0) << "near-vertical concurrence dropped entirely";
  const CrossSection reingested(u.ToPolygons());
  EXPECT_NEAR(reingested.Area(), u.Area(), 1e-9 * (1.0 + u.Area()))
      << "concurrence output is not a re-ingest fixed point";

  // The same shape at 2^40, where the coarse ulp makes the A-B / A-C crossings
  // more likely to round equal; features stay above the inferred eps.
  const double base = 1099511627776.0;
  const vec2 o{base, base};
  const SimplePolygon a2 = {o + vec2{-1e4, 0}, o + vec2{1e4, 0},
                            o + vec2{0, 30}};
  const SimplePolygon b2 = {o + vec2{-10, -1e4}, o + vec2{10, 1e4},
                            o + vec2{200, 9800}};
  const SimplePolygon c2 = {o + vec2{19, -1e4}, o + vec2{21, 1e4},
                            o + vec2{220, -9800}};
  const CrossSection u2(Polygons{a2, b2, c2});
  EXPECT_GT(u2.Area(), 0.0)
      << "large-coordinate near-vertical concurrence dropped entirely";
}

// A big square built together with a tiny self-intersecting feature whose edges
// cross the square's edge at nearly the same spot (within epsilon). Those
// crossings are distinct and must stay distinct: treating them as one collapses
// the square's boundary and drops the whole square (area -> 0). A regression
// guard against a crossing merge that reaches too far.
TEST(CrossSection, TinyEdgeFeatureKeepsSquare) {
  const SimplePolygon square = {{-2097152.0, 0.0},
                                {2097152.0, 0.0},
                                {2097152.0, 4194304.0},
                                {-2097152.0, 4194304.0}};
  const SimplePolygon feature = {
      {1500000.0, -4e-05},     {1500000.000024, 5e-05}, {1500000.000012, 2e-05},
      {1500000.00002, -5e-05}, {1500000.000016, 5e-05}, {1500000.00002, 4e-05},
      {1500000.00002, -5e-05}};
  const CrossSection cs(Polygons{square, feature});
  // 2^22 x 2^22, independent of the engine; the tiny feature adds < 1.
  const double squareArea = 4194304.0 * 4194304.0;
  EXPECT_NEAR(cs.Area(), squareArea, 1e-3 * squareArea)
      << "clustered edge crossings merged and dropped the square";
  EXPECT_GT(cs.NumContour(), 0) << "square dropped entirely";
}

// The large-offset variant (this class passes at the origin): the StarRing big
// piece plus an 8-vertex tiny piece anchored 1e-9 from big[1].
TEST(CrossSection, TinyFeatureNearCornerHostDropAtOffset1024) {
  SimplePolygon big = StarRing({0., 1., 0., 181.7694024845519});
  SimplePolygon tiny =
      StarRing({712.03169893044037, 1., 549.34829370834473, 0., 0.,
                0.84629435037780809, 593.99733078452005, 738.68366086294714});
  for (auto& v : tiny) {
    v *= 1e-3;
  }
  const double dirX = 0.20051392197659679, dirY = -0.51476208035366366;
  const double dlen = std::sqrt(dirX * dirX + dirY * dirY);
  const vec2 anchor{big[1].x + 1e-9 * dirX / dlen,
                    big[1].y + 1e-9 * dirY / dlen};
  const vec2 shift{anchor.x - tiny[0].x, anchor.y - tiny[0].y};
  for (auto& v : tiny) {
    v += shift;
  }
  for (double offset : {0.0, 1024.0, 4096.0}) {
    SimplePolygon sBig = big, sTiny = tiny;
    for (auto& v : sBig) {
      v += vec2(offset);
    }
    for (auto& v : sTiny) {
      v += vec2(offset);
    }
    const CrossSection ca(sBig), cb(sTiny);
    const auto aUb = ca + cb;
    const double rawBigArea = RawArea(sBig);
    const double rawTinyArea = RawArea(sTiny);
    ASSERT_GT(rawBigArea, 0.0);
    ASSERT_GT(rawTinyArea, 0.0);
    ExpectUnionRetainsArea(aUb, rawBigArea, 1e-3 * (1.0 + rawBigArea),
                           "big piece");
    EXPECT_NEAR(aUb.Area(), rawBigArea + rawTinyArea,
                1e-3 * (1.0 + rawBigArea + rawTinyArea))
        << "union does not match independent raw big+tiny area at offset="
        << offset;
    const auto inter = ca.Boolean(cb, OpType::Intersect);
    const double tol = 1e-3 * (1.0 + ca.Area() + cb.Area());
    EXPECT_NEAR(inter.Area(), 0.0, tol) << "offset=" << offset;
    EXPECT_NEAR(aUb.Area(), ca.Area() + cb.Area() - inter.Area(), tol)
        << "offset=" << offset;
  }
}

// Near-degenerate cases at the eps scale.

// A unit square unioned with a tiny triangle whose middle vertex is exactly
// 2*eps from a corner.
//
TEST(CrossSection, SquareAnnihilation) {
  const CrossSection a(SimplePolygon{{0, 0}, {1, 0}, {1, 1}, {0, 1}});
  const CrossSection b(
      SimplePolygon{{1.5000023810829433e-06, -8.6602402906521135e-07},
                    {2.3810953209135732e-12, 1.3747192273300745e-12},
                    {2.3810953209135732e-12, -1.7320494328496497e-06}});
  EXPECT_GT((a + b).Area(), a.Area() - AreaTol(a, b)) << "square annihilated";
}

// Two disjoint triangles, one's vertex ~0.80 eps off the other's long sloped
// edge. The topology is exact (disjoint, empty intersection); only the union
// area wobbles by ~eps*length below the resolution floor. See the body.
TEST(CrossSection, InclusionExclusionSliver) {
  // a and b are disjoint: a's middle vertex (0.5, 5e-9) sits ~0.80 eps off b's
  // nearest (sloped) edge (eps ~5.6e-9 is the rounding scale that Simplify
  // uses at these coordinates).
  // The engine keeps the exact topology - union is two contours, intersection
  // empty - so NumContour is the load-bearing check. The union boundary can
  // still shift ~eps, and b's ~4096-long base levers that into an ~eps*length
  // area wobble (~4e-6 here) past a tight AreaTol, so the area bound is loose.
  const CrossSection a(SimplePolygon{{0.0, 1e-8}, {0.5, 5e-9}, {1.0, 0.5}});
  const CrossSection b(
      SimplePolygon{{2048.0, 0.0}, {4096.0, 4.096e-6}, {0.0, 0.0}});
  const auto u = a + b;
  const auto inter = a.Boolean(b, OpType::Intersect);
  EXPECT_EQ(u.NumContour(), 2) << "disjoint inputs must remain two contours";
  EXPECT_EQ(inter.NumContour(), 0) << "disjoint inputs have empty intersection";
  EXPECT_NEAR(u.Area(), a.Area() + b.Area() - inter.Area(), 5e-5)
      << "inclusion-exclusion area outside the eps*length floor";
}

// A rectangle overlap 5.6e-9 wide and 256 tall, at coordinates of ~2048.
TEST(CrossSection, ThinRectangleOverlap) {
  const CrossSection a(
      SimplePolygon{{0, 0}, {2048, 0}, {2048, 2048}, {0, 2048}});
  const CrossSection b(SimplePolygon{{2047.9999999943693, 512},
                                     {2303.9999999943693, 512},
                                     {2303.9999999943693, 768},
                                     {2047.9999999943693, 768}});
  const CrossSection overlap = a.Boolean(b, OpType::Intersect);
  EXPECT_EQ(overlap.NumVert(), 4);
  EXPECT_DOUBLE_EQ(overlap.Area(), 256 * (2048 - 2047.9999999943693));
}

// A tiny square unioned with a huge thin strip (~1e6:1 aspect
// ratio) that clips the square's corner. The corner sits ~0.12 eps off the
// strip's ~1.4e6-long edge; the engine keeps the topology exact (one connected
// region), but that sub-eps placement, levered by the strip length, shifts the
// area by ~eps*length - here ~0.06 on 20.07 (0.3%). A tight relative area bound
// is unachievable at this aspect ratio, so NumContour is the load-bearing check
// and the area tolerance below is deliberately loose.
TEST(CrossSection, CornerCrossingStrip) {
  const CrossSection a(SimplePolygon{{0, 0},
                                     {4.1400636649775659, 0},
                                     {4.1400636649775659, 4.1400636649775659},
                                     {0, 4.1400636649775659}});
  const CrossSection b(
      SimplePolygon{{-708434.62837340333, -85773.605469182352},
                    {708434.62837640126, 85773.605469897113},
                    {708434.62837615469, 85773.605471933799},
                    {-708434.62837364990, -85773.605467145666}});
  // Independent shoelace + convex clip: the strip clips the square's corner
  // with a ~8.6e-6 overlap, so the union is one connected region of area
  // ~20.0681.
  const auto u = a + b;
  // Loose by design (~1%): per the aspect-ratio note above, the area floor here
  // is ~eps*length, not the usual tight relative bound.
  EXPECT_NEAR(u.Area(), 20.068131036304429, 1e-2 * 20.068131036304429)
      << "corner-crossing strip union area outside the aspect-ratio floor";
  EXPECT_EQ(u.NumContour(), 1) << "union split into multiple contours";
}

// Regression test for the BR-cell hole pattern from Samples.Sponge4. Two
// CCW polygons that share an endpoint AND form a T-junction at the
// non-shared endpoint of one edge. Before the broad-phase / fused-pass
// shared-endpoint filter fix, the (long, short) edge pair was dropped at
// the broad phase, so the narrow phase never inserted the T-junction
// vertex on the long edge. Canonical sub-edges came out with the wrong
// multiplicities, the DCEL face traversal merged faces of different
// windings, and small CW holes were silently dropped from the output.
TEST(CrossSection, TJunctionAtSharedEndpoint) {
  // Outer CCW unit square plus a smaller CCW square sharing the (0,0)
  // corner. The outer's bottom edge (0,0)->(1,0) has the inner's
  // (0.5,0) vertex on its interior; both share endpoint (0,0).
  SimplePolygon outer = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
  SimplePolygon inner = {{0.0, 0.0}, {0.5, 0.0}, {0.5, 0.5}, {0.0, 0.5}};

  CrossSection cs(Polygons{outer, inner});
  // Union with Positive fill rule: the inner CCW square is fully inside
  // the outer, so the result is just the outer's area.
  EXPECT_EQ(cs.NumContour(), 1);
  EXPECT_NEAR(cs.Area(), 1.0, 1e-9);

  // A more demanding case from the same family: a butterfly polygon with
  // cancel-pair retraces (one CW lobe around a unit cell) combined with
  // an adjacent CCW staircase polygon whose edge runs along the cell's
  // boundary, creating a T-junction at a vertex shared with the
  // butterfly. This is the minimal three-poly pattern that produced a
  // missing hole in Samples.Sponge4 before the fix.
  SimplePolygon hex = {{-1.0, -1.0}, {1.0, -1.0}, {1.0, 1.0}, {-1.0, 1.0}};
  // CW butterfly enclosing the cell (-0.2, -0.2) .. (0.2, 0.2) with a
  // cancel-pair retrace at (-0.5, 0.0)/(0.0, -0.5) to mimic the Sponge16
  // shape. Net signed area is negative (a hole-bearing loop).
  SimplePolygon butterfly = {{-0.2, 0.0}, {-0.2, 0.2}, {-0.5, 0.2}, {-0.2, 0.2},
                             {0.0, 0.2},  {0.2, 0.2},  {0.2, 0.0},  {0.5, -0.2},
                             {0.2, -0.2}, {0.2, -0.5}, {0.2, -0.2}, {0.0, -0.2},
                             {-0.2, -0.2}};
  // CCW staircase whose v6->v7 edge ((0.2, -0.2) -> (-0.2, -0.2)) is the
  // butterfly's bottom edge, sharing both endpoints with butterfly
  // sub-edges (-0.2, -0.2)..(0.0, -0.2)..(0.2, -0.2) and creating a
  // T-junction at (0.0, -0.2).
  SimplePolygon staircase = {
      {0.2, -0.2}, {-0.2, -0.2}, {-0.2, -0.4}, {0.2, -0.4}};

  CrossSection csBR(Polygons{hex, butterfly, staircase});
  // The butterfly's full interior (cell 0.16 + SE detour triangle 0.03 =
  // 0.19) is a connected CW hole. The CCW staircase below the cell is
  // double-covered (winding 2: hex + staircase), so it stays filled.
  // Expected: outer hex CCW + one CW hole at the butterfly's interior.
  // Without the fix, the butterfly's edges along y=-0.2 (which share
  // endpoints with the staircase's edge) miss the T-junction split at
  // (0.0, -0.2), the canonical mults come out wrong, and the hole
  // collapses or merges with neighboring faces.
  EXPECT_EQ(csBR.NumContour(), 2);
  EXPECT_NEAR(csBR.Area(), 4.0 - 0.19, 1e-9);
}

// Audit follow-up: regression tests for boolean2 filters the post-
// Sponge4 audit argued were correct but didn't have a targeted case.
// Each test verifies a specific topology against a closed-form expected
// result.

// Audit target: canonical sub-edge multiplicity summing for collinear
// overlapping edges. Two CCW rectangles share a collinear segment along
// their boundary but not endpoints; the narrow phase must split A's
// edge at B's endpoints, then Finalize must sum the contributing mults
// correctly so the shared interior segment cancels and only the outer
// "T" outline remains. Without correct mult summing the result would
// drop the shared bottom strip entirely or carry a spurious interior
// edge.
TEST(CrossSection, CollinearSegmentOverlap) {
  SimplePolygon A = {{0.0, 0.0}, {10.0, 0.0}, {10.0, 1.0}, {0.0, 1.0}};
  SimplePolygon B = {{3.0, 0.0}, {7.0, 0.0}, {7.0, 2.0}, {3.0, 2.0}};

  CrossSection cs(Polygons{A, B});

  EXPECT_EQ(cs.NumContour(), 1);
  // A = 10, B = 8, overlap (4x1 strip on shared bottom) = 4, union = 14.
  EXPECT_NEAR(cs.Area(), 14.0, 1e-9);
}

// Audit target: pairs of edges that share an end in the arrangement. N polygon
// wedges all share the origin as a vertex; every pair shares that
// endpoint. The gate must exempt pairs that fan out at the center (no
// T-junction possible) while keeping pairs whose non-shared endpoints
// need checking. Result must be the inscribed regular N-gon: one
// contour, area = N/2 * sin(2pi/N). If the gate exempts something
// needed, interior wedge boundaries leak through.
TEST(CrossSection, ManyPolygonsShareCenterVertex) {
  constexpr int N = 8;
  Polygons polys;
  for (int i = 0; i < N; ++i) {
    const double a1 = 2.0 * kPi * i / N;
    const double a2 = 2.0 * kPi * (i + 1) / N;
    polys.push_back({{0.0, 0.0},
                     {std::cos(a1), std::sin(a1)},
                     {std::cos(a2), std::sin(a2)}});
  }
  CrossSection cs(polys);

  EXPECT_EQ(cs.NumContour(), 1);
  const double expectedArea = 0.5 * N * std::sin(2.0 * kPi / N);
  EXPECT_NEAR(cs.Area(), expectedArea, 1e-9);
}

// 20-gon with
//   extreme-magnitude radii alternating between O(0.1) and O(8.9).
//   Strict Positive-only cleanup with the old single-miter concave raw-offset
//   emission returned a polygon with area ~ input.Area(), effectively a no-op.
//   Clipper2-style concave emission should let the positive cleanup expand it.
TEST(CrossSection, OffsetPositiveOnExtremeRadiusStar) {
  const std::vector<double> radii = {0.,
                                     0.40098345505108085,
                                     4.7498113621644447e-99,
                                     3.7120810186334277,
                                     8.8389852354367608,
                                     7.8626648130962875e-111,
                                     0.37816850000826657,
                                     0.,
                                     2.0448856906274785e-158,
                                     0.,
                                     0.2582179499017509,
                                     0.,
                                     7.224596115948677e-174,
                                     0.,
                                     0.21952411055214244,
                                     0.,
                                     9.550952284653982e-128,
                                     0.18006645730017631,
                                     0.,
                                     3.9220883255587997e-118};
  SimplePolygon ring;
  ring.reserve(radii.size());
  const int n = static_cast<int>(radii.size());
  for (int i = 0; i < n; ++i) {
    const double r = 0.1 + std::fabs(radii[i]);
    const double theta = 2.0 * kPi * i / n;
    ring.push_back({r * std::cos(theta), r * std::sin(theta)});
  }
  const CrossSection input(ring);
  ASSERT_FALSE(input.IsEmpty());
  ASSERT_GT(std::fabs(input.Area()), 1e-9);

  const double delta = 7.2097955766145416;
  const auto output = input.Offset(delta, CrossSection::JoinType::Bevel,
                                   /*miter_limit=*/2.0);
  EXPECT_FALSE(output.IsEmpty());
  // A positive offset on a non-self-intersecting ring should always
  // grow the area. Observed locally: output.Area() ~= input.Area(),
  // i.e. Offset is effectively a no-op for this input.
  EXPECT_GE(output.Area(), input.Area() - 1e-6 * (1.0 + input.Area()));
}

// Consolidated SubtractInvariants* fuzz-seed regressions, one row per seed,
// radii + translate verbatim. Each was a real area-invariant failure that now
// passes; the per-seed note records the distinguishing geometry.
// SubtractInvariantsEmptyIntersectionDrop stays standalone (below): it is
// boolean2-gated and asserts only a single subtract identity.
const SubtractCase kSubtractInvariantsSeeds[] = {
    // Extreme magnitude mismatch: A ~1e-9 scale, B ~100 scale. The subtract
    // invariants used to break where A's tiny scale got crushed by B's eps.
    {"TinyVsLargeStars",
     {{2.0371964671064575e-14, 1.814002251251902e-10, 0.,
       2.1825088357767143e-09}},
     {{113.5978182908662, 0., 114.34968677141997, 6.5076626333939721e-10},
      {0., 4.667562921730494e-33}}},
    // Two spiky stars at origin: A 5-pointed with two ~1000 spikes and a
    // near-zero vertex, B 4-pointed with three ~1000 spikes. Large-spike
    // collision geometry, distinct from the TinyVsLargeStars needle case.
    {"SpikyStars",
     {{1000., 886.10628147264833, 1000., 1., 0.}},
     {{1000., 827.10387617193078, 548.20533789242359, 0.}}},
    // 17-vertex star (most radii ~0.1) vs a 4-pointed star with one ~112
    // spike. Used to leak ~232 of b.Area()=634 from the subtract identity.
    {"LeakySparseStar",
     {{627.11994612906153, 0.11978140887764367, 601.04982226530046,
       102.31660501134466, 2.1549912703437601, 0., 0., 0., 0., 0., 0., 0., 0.,
       0., 0., 0., 0.}},
     {{112.00504648760347, 4.3823848227606392, 1.2795858846899296e-07,
       6.7216166802304542},
      {-2.7193614970785894e-29, 0.}}},
    // 19-vertex sparse star (2 nonzero radii ~39, ~21) vs a 4-pointed star
    // with one ~73 spike. Used to be off by ~234 from b.Area()=788.
    {"TwoNonzeroVsNeedle",
     {{0., 39.150613710409736, 0., 21.472413919643575, 0., 0., 0., 0., 0., 0.,
       0., 0., 0., 0., 0., 0., 0., 0., 3.237760857312173e-24}},
     {{72.814105930277677, 21.384583693573447, 1.6644635543899127e-243,
       1.6688953794582528e-229}}},
    // 34-vert star vs 20-vert star, each with one dominant radius (~33, ~36)
    // and the rest tiny. Inclusion-exclusion used to be violated by ~8 on a
    // combined area of ~10.
    {"DominantSpikeStars",
     {{0.15588462038906103,
       0.00015361176400222398,
       5.8511202761938412e-16,
       3.3009196314697135e-10,
       2.7199740700330746e-09,
       4.690497141269639e-14,
       8.9922571322790269e-10,
       6.3553011716417212e-16,
       4.2872009761335588e-18,
       5.6483346599537904e-17,
       3.479258338980731e-12,
       9.9500479914355979e-14,
       1.822663758661907e-10,
       3.7366088533519133e-05,
       7.6137290475474603e-12,
       1.5917667211519553e-08,
       1.3293803091881353e-06,
       6.5804393417497265e-09,
       0.0015777855119048808,
       3.5317048943785664e-07,
       1.353313563107637e-09,
       1.1788667553671715e-05,
       0.00014847370669519226,
       1.509263403954591e-11,
       6.5516568176598574e-10,
       3.8749326674543751e-07,
       3.450117114134831e-06,
       8.3840226251340948e-08,
       3.0175612629932874e-07,
       33.778786246753299,
       0.033251289695133752,
       0.,
       0.,
       1.5817601023378236}},
     {{3.910135632588194e-07,
       1.0064704530951155e-13,
       2.0158855952179934e-14,
       1.4165380430901347e-21,
       3.6148752792123783e-11,
       1.3306453783491879e-10,
       2.3794160990202857e-13,
       4.0821728496033454e-14,
       4.6816579341479393e-18,
       1.7855060689360453e-17,
       2.4858744170474308e-10,
       1.5313588823631113e-11,
       6.6960358868004941e-08,
       2.1802650917628242e-10,
       5.5611296920831909e-13,
       1.9586931478995027e-08,
       0.,
       36.09032519236748,
       0.,
       7.5123873966542927e-05},
      {0.72140998591309213, 0.}}},
};

TEST(CrossSection, SubtractInvariantsSeeds) {
  for (const auto& c : kSubtractInvariantsSeeds) {
    SCOPED_TRACE(c.name);
    // Flush the seed name so a hard crash is still attributable.
    // std::cerr << "[seed] " << c.name << std::endl;
    const CrossSection a = MakeShape(c.a), b = MakeShape(c.b);
    const auto aIb = a ^ b;
    const auto aUb = a + b;
    const double tol = AreaTol(a, b);
    EXPECT_NEAR((a - b).Area() + aIb.Area(), a.Area(), tol)
        << "area(A - B) + area(A intersection B) != area(A)";
    EXPECT_NEAR((b - a).Area() + aIb.Area(), b.Area(), tol)
        << "area(B - A) + area(A intersection B) != area(B)";
    EXPECT_NEAR(aUb.Area(), a.Area() + b.Area() - aIb.Area(), tol)
        << "inclusion-exclusion violated";
    ExpectUnionRetainsArea(aUb, std::max(a.Area(), b.Area()), tol, "union");
  }
}

// Consolidated BooleanCommutativity* fuzz-seed regressions, one row per seed.
// Each row carries that seed's radii + translate verbatim. Every seed asserts
// union commutativity (A + B vs B + A: area + contour count); checkIntersect
// additionally asserts intersect commutativity (A ∩ B vs B ∩ A: area +
// contour count).
const CommCase kBooleanCommutativitySeeds[] = {
    // Asymmetric handling of two
    //   inputs in the boolean engine - A+B and B+A produce different
    //   results. A is an 11-pointed star with mixed magnitudes
    //   (~115 down to ~1e-32); B is a 6-pointed star with mixed
    //   magnitudes (~96 down to ~1e-53); translation (-0.72, -4.58).
    //   The boolean engine treats one input as "subject" and one as
    //   "clip"; an order-dependent bug in vertex merge or winding sign
    //   would surface here.
    {"MixedScaleStars",
     {{3.0969192681814191e-32, 2.3071236813515518e-31, 2.353005480384586e-24,
       115.24729490924352, 83.850539440722784, 4.3348536506605848,
       3.0129653594607548, 3.1208956318387746, 4.4747952332988792,
       51.973983183682101, 5.99364665010221e-15}},
     {{3.9905161863280855e-53, 0., 96.331001430191975, 0., 0.43952001502476951,
       48.319452987958854},
      {-0.72134106089064531, -4.5808240251267858}},
     /*checkIntersect=*/true},
    // 11-vertex star vs 12-vertex
    //   star both with extreme-magnitude radii ranging from O(1e-40)
    //   to O(55), translated by (-0.36, 2.83). A+B = 11.12 but B+A =
    //   72.75 - off by ~62. Different inputs from
    //   BooleanCommutativityMixedScaleStars.
    {"VeryMixedStars",
     {{5.5755616189085049e-09, 55.713117722084, 0.24425911685471227,
       12.355613962816753, 3.2696445771376686e-21, 7.7223346956456043e-27,
       9.1566312909847612e-29, 1.1757300951916251e-32, 7.5589164688107744e-40,
       2.1073720366622818e-34, 4.7311936525798036e-23}},
     {{0., 55.263016827250659, 0., 2.1568234275576556e-26,
       4.3751784176513804e-26, 3.0217717245002794e-34, 0., 0., 0.,
       5.2142580450244983e-22, 6.1161686141794186e-15, 2.8398350775198264},
      {-0.35827067719250716, 2.8298129605573439}}},
    // A+B and B+A produce different
    //   contour counts: A+B has 14, B+A has 13. Order-dependent
    //   commutativity violation: depending on which input is "subject"
    //   vs "clip", one contour appears/vanishes. Input shapes are
    //   adversarial - 42-vertex star A with extreme magnitudes
    //   (mix of 0, 1, 1000) vs 33-vertex star B with mostly small
    //   radii plus a few in the 700-900 range, translated by
    //   (1.71, -0.50). Likely a vertex-merge or sort tie-break path
    //   that depends on input order rather than canonical position.
    {"ExtremeMagStars",
     {Runs({{1, 849.58267006542974},
            {1, 1000.},
            {1, 1.},
            {1, 1000.},
            {2, 0.},
            {1, 1.},
            {2, 0.},
            {1, 673.91660850339099},
            {1, 641.26963903267847},
            {1, 0.84355834285842513},
            {6, 0.},
            {1, 633.12578243694929},
            {1, 52.949291739509349},
            {1, 596.41353494815576},
            {1, 659.59815503253992},
            {1, 907.85583546669454},
            {1, 2.3971527824334933},
            {1, 0.},
            {1, 744.77799184771879},
            {1, 0.},
            {1, 668.48707869911436},
            {1, 436.35135227432249},
            {3, 0.},
            {1, 1000.},
            {1, 0.},
            {1, 938.50101700824371},
            {1, 84.188304887665581},
            {1, 470.75422504731279},
            {1, 89.810808608112893},
            {1, 992.99533690532235},
            {1, 152.76119378800999},
            {1, 1000.},
            {1, 0.}})},
     {{681.1551582487607,
       1.,
       226.83285963348141,
       25.271695356113401,
       903.10565859434519,
       25.271695356113401,
       27.294237080468665,
       205.64018204902527,
       708.55499051253935,
       934.95934725410712,
       597.99208744386829,
       937.31857430425612,
       1.,
       3.0503172192082628,
       1.,
       1.,
       1000.,
       1000.,
       1.,
       1.,
       901.26525729886407,
       1.,
       1000.,
       1.6267135216510802,
       449.23493668120602,
       449.23493668120602,
       3.1828449559882372,
       6.9538585160876147,
       1.7485381697954843,
       696.88681861119551,
       1.,
       183.08811014255667,
       1.},
      {1.7126290778198534, -0.5023590407011973}}},
};

TEST(CrossSection, BooleanCommutativitySeeds) {
  for (const auto& c : kBooleanCommutativitySeeds) {
    SCOPED_TRACE(c.name);
    // Flush the seed name so a hard crash is still attributable.
    // std::cerr << "[seed] " << c.name << std::endl;
    const CrossSection a = MakeShape(c.a), b = MakeShape(c.b);
    const auto aPlusB = a + b;
    const auto bPlusA = b + a;
    const double tol = AreaTol(a, b);
    EXPECT_NEAR(aPlusB.Area(), bPlusA.Area(), tol) << "A + B != B + A";
    EXPECT_EQ(aPlusB.NumContour(), bPlusA.NumContour());
    ExpectUnionRetainsArea(aPlusB, std::max(a.Area(), b.Area()), tol, "A+B");
    ExpectUnionRetainsArea(bPlusA, std::max(a.Area(), b.Area()), tol, "B+A");
    if (c.checkIntersect) {
      const auto aIntB = a.Boolean(b, OpType::Intersect);
      const auto bIntA = b.Boolean(a, OpType::Intersect);
      EXPECT_NEAR(aIntB.Area(), bIntA.Area(), tol) << "A ∩ B != B ∩ A";
      EXPECT_EQ(aIntB.NumContour(), bIntA.NumContour());
    }
  }
}

// Consolidated PrismBooleanMatchesCrossSection fuzz-seed regressions, one row
// per seed. Each builds two regular triangles at near-equal circumradii,
// extrudes them to prisms, and asserts the union's Volume matches the 2D union
// area times the height. Rows differ only in the two radii. Ungated: runs on
// both backends.
const PrismCase kPrismSeeds[] = {
    // Two equilateral triangles with
    //   circumradii 0.1 and 0.1+6.88e-13, op=Add. Two near-IDENTICAL
    //   triangles - the union should be essentially one triangle.
    //   Volume check fails by ~0.26 absolute on h=5; the
    //   narrowing of Prism only skipped Project/Slice for Subtract,
    //   not the Volume check which catches this.
    {"NearIdenticalTriangles", 0.10000000000000001, 0.10000000000068791},
    // Two equilateral triangles
    //   with circumradii 1.675 vs 1.669, op=Add. Volume check fails by
    //   ~20 absolute on h=5. Different from the earlier
    //   PrismNearIdenticalTrianglesAdd seed which had radii differing
    //   by 6.88e-13; this one has a ~0.4% radius difference. Verified
    //   against post-68cbade7 binary..
    {"CloseRadiiTriangles", 1.6750962039134867, 1.6691810932888278},
};

TEST(CrossSection, PrismSeeds) {
  auto regular = [](int sides, double radius) {
    SimplePolygon ring;
    const double r = 0.1 + std::fabs(radius);
    for (int i = 0; i < sides; ++i) {
      const double th = 2.0 * kPi * i / sides;
      ring.push_back({r * std::cos(th), r * std::sin(th)});
    }
    return ring;
  };
  for (const auto& c : kPrismSeeds) {
    SCOPED_TRACE(c.name);
    // std::cerr << "[seed] " << c.name << std::endl;
    const CrossSection a(regular(3, c.radiusA));
    const CrossSection b(regular(3, c.radiusB));
    const auto expected = a + b;
    const double h = 5.0;
    const auto solidA = Manifold::Extrude(a.ToPolygons(), h);
    const auto solidB = Manifold::Extrude(b.ToPolygons(), h);
    const auto result = solidA + solidB;
    const double tolScale = 1.0 + std::fabs(a.Area()) + std::fabs(b.Area()) +
                            std::fabs(expected.Area());
    EXPECT_NEAR(result.Volume(), expected.Area() * h, 1e-5 * tolScale * h);
  }
}

// Consolidated BooleanAssociativity* fuzz-seed regressions, one row per seed.
// Each row carries that seed's radii + translate verbatim. Both seeds assert
// union-associativity area equality ((A ∪ B) ∪ C vs A ∪ (B ∪ C)); neither
// asserted intersect associativity.
const AssocCase kBooleanAssociativitySeeds[] = {
    // Three 4-vertex stars with
    //   mixed magnitudes; (A∪B)∪C = 2.994 but A∪(B∪C) = 5.472 - off
    //   by 2.48. Intersection associativity is fine (matches to 3e-17),
    //   so the asymmetry is in the union's binary-vs-batch path.
    //   Translations are all near-zero (~1e-35 to 1e-28); the trigger
    //   is the radii distribution, not translation.
    {"UnionMixedTriples",
     {{24.575460587300253, 2.4572617728922851e-10, 3.3952718785303559e-06, 0.}},
     {{29.731318514644453, 1.5729051003875837e-06, 0.0082858661009423962, 0.},
      {-9.1863209962415243e-35, -9.8444830049208569e-28}},
     {{0., 0., 6.5474426075871467e-16, 2.9296729904240054e-06},
      {-6.0489837474564476e-29, 0.}}},
    // Three 4-vertex stars with
    //   near-zero radii. (A∪B)∪C = 0.04 but A∪(B∪C) = 0.02 - the
    //   second form drops one unit of area, likely a contour-merge
    //   bug. Distinct from
    //   UnionMixedTriples seed above, which had
    //   larger radii. Verified against post-68cbade7 binary.
    {"TinyStars",
     {{0., 0., 0., 2.9078938473355343e-13}},
     {{1.4795645772678251e-12, 2.4342935254638573e-13, 1.4800031437954507e-12,
       1.1368244372782033e-305},
      {0., 0.}},
     {{0., 0., 0., 0.}}},
};

TEST(CrossSection, BooleanAssociativitySeeds) {
  for (const auto& c : kBooleanAssociativitySeeds) {
    SCOPED_TRACE(c.name);
    // Flush the seed name so a hard crash is still attributable.
    // std::cerr << "[seed] " << c.name << std::endl;
    const CrossSection a = MakeShape(c.a), b = MakeShape(c.b),
                       cc = MakeShape(c.c);
    const auto ab_c = (a + b) + cc;
    const auto a_bc = a + (b + cc);
    const double tol = AreaTol(a, b, cc);
    EXPECT_NEAR(ab_c.Area(), a_bc.Area(), tol) << "(A ∪ B) ∪ C != A ∪ (B ∪ C)";
    ExpectUnionRetainsArea(ab_c, std::max({a.Area(), b.Area(), cc.Area()}), tol,
                           "(A+B)+C");
    ExpectUnionRetainsArea(a_bc, std::max({a.Area(), b.Area(), cc.Area()}), tol,
                           "A+(B+C)");
  }
}

// Consolidated BooleanDistributivity* fuzz-seed regressions, one row per
// seed. Each row carries that seed's radii and translate inputs verbatim;
// DistribKind selects which assertions the original standalone test made:
//   AreaOnly     - only the area-equality check
//   Standard     - area-equality plus both one-directional area-difference
//                  checks
//   Monotonicity - the Standard checks plus the two containment checks
//                  (A intersect B and A intersect C each inside the union)
// Kept as a single TEST in the CrossSection suite so the CrossSection.*
// CI filter keeps exercising every seed.
const DistribCase kDistributivitySeeds[] = {
    // Three 4-vertex stars with all
    //   near-zero radii. A∩(B∪C) returns 0 but (A∩B)∪(A∩C) returns
    //   0.02 - off by 0.02. Tiny inputs near eps; the distributivity
    //   path may have lost a contour during simplification. Verified
    //   against post-68cbade7 binary.
    {"TinyStars",
     {{0., 0., 0., 0.}},
     {{0., 0., 0., 2.6526376418441693e-13}, {0., 0.}},
     {{5.8033140339376039e-12, 4.8677534136980153e-13, 0., 0.},
      {-2.4305117516652688e-13, 0.}},
     DistribKind::AreaOnly},
    // Left side `A ∩ (B ∪ C)` has
    //   NumContour=24, right side `(A ∩ B) ∪ (A ∩ C)` has NumContour=23.
    //   Off-by-one in contour decomposition. Inputs are three mid-size
    //   stars (34/46/48 verts) with extreme-magnitude radii (mix of 0,
    //   1, 1000-ish) and translations in [-2.4, 3.9] x [-1.0, 2.4].
    //   Likely the interleaved Union+Intersect path produces or drops
    //   a contour relative to the (Intersect, Intersect, Union)
    //   ordering. Related to but distinct from previously-drained
    //   BooleanCommutativity / BooleanAssociativity classes.
    {"ExtremeMagStars",
     {{22.40352672886273,
       1000.,
       1.930469114705216,
       1000.,
       995.07901723564635,
       450.42497103653432,
       1.,
       1000.,
       442.67830885450564,
       974.26213405728731,
       762.40083808845225,
       375.22374612076686,
       311.70408869554416,
       4.6596927406080066,
       1000.,
       993.53293688808651,
       545.61942022366179,
       902.87869535025561,
       857.23036058152354,
       1.,
       997.14305195601548,
       998.81543502854458,
       4.287799655231888,
       1.9578049801330417,
       212.99717518614997,
       539.98252283023282,
       814.2147123777587,
       6.4135462648884491,
       386.69166945488905,
       642.25190405836315,
       671.02238904111891,
       1000.,
       0.,
       959.32882825167917}},
     {{596.78699570023025,
       0.,
       0.,
       4.8215130310908281,
       134.35969768300723,
       514.84369184653679,
       514.84369184653679,
       514.84369184653679,
       134.35969768300723,
       134.35969768300723,
       1000.,
       1.,
       1000.,
       0.,
       926.29500965174145,
       0.,
       134.35969768300723,
       0.90493025476122824,
       95.854999537523781,
       1000.,
       0.,
       0.,
       460.32237309958083,
       2.9791218075989327,
       30.186663600739344,
       1.,
       5.732788180417673,
       487.77994489187455,
       1.,
       639.36782925291504,
       1.,
       1.,
       405.85342012592389,
       405.85342012592389,
       405.85342012592389,
       706.56289376450047,
       405.85342012592389,
       405.85342012592389,
       1.,
       1.,
       872.8336783186561,
       5.1830997334306659,
       313.84753596061228,
       3.3318960586713984,
       22.317598513501498,
       4.1956604335614083},
      {3.4425093025001434, -0.89018350575014171}},
     {{279.68331311398725,
       670.56312431772176,
       812.15251441725718,
       1000.,
       0.,
       996.64035079388486,
       1.,
       1000.,
       1.,
       146.36259356992105,
       1000.,
       1.2440205144455736,
       2.4903214421341642,
       558.11442117895865,
       667.56514527125182,
       601.28991029625661,
       0.,
       0.,
       1.,
       485.29900078511309,
       205.35289543499823,
       1.,
       1.,
       999.13575735403208,
       0.,
       343.12355139003932,
       124.51182502694519,
       0.44553220583928932,
       512.45895098827191,
       2.5455428684940777,
       0.,
       1000.,
       1000.,
       0.,
       595.63567011806413,
       2.5851695628219766,
       3.2720224325713057,
       354.45821723238265,
       4.2476895774067867,
       956.03225557664916,
       0.,
       1000.,
       0.,
       98.799661756610732,
       0.,
       619.55626420041142,
       0.,
       999.86711403007541},
      {3.8936971336588151, 2.3137657561842939}},
     DistribKind::AreaOnly},
    // A ∩ (B ∪ C) != (A ∩ B) ∪ (A ∩ C)
    //   on large-area stars. left.Area=216374, right.Area=215961, diff=412
    //   (relative ~0.2%, exceeds 1e-6 * sum-of-areas tol of 2.34).
    //   Inputs: 16-vertex star A with mixed radii, 4-vertex star B (small),
    //   37-vertex star C with most radii repeated as 332.47 (degenerate-ish
    //   shape). Translations: B by (4.89, 3.65), C by (-1.53, -2.63).
    //   Distinct from previously-fixed BooleanDistributivityExtremeMagStars
    //   (hash 659ec969) - that was a contour-count off-by-one, this is
    //   area drift in absolute terms.
    {"RepeatedRadiusStarC",
     {{1., 283.64569337262878, 0., 705.96814039386641, 332.07185213769458,
       534.61157622175767, 1000., 1000., 1000., 1000., 1000., 1000., 1000., 1.,
       1., 1000.}},
     {{974.53903971669604, 443.79612063734504, 0.60212977272176105,
       601.54223181860084},
      {4.890230810667985, 3.6470913496183108}},
     {Runs({{1, 2.8991656937704362},
            {1, 1000.},
            {1, 1.},
            {21, 332.4725376862869},
            {2, 384.70682133429182},
            {2, 332.4725376862869},
            {1, 682.65150344752476},
            {1, 737.43471827249516},
            {1, 327.59982985461647},
            {2, 332.4725376862869},
            {1, 1.},
            {3, 1000.}}),
      {-1.5262817329731697, -2.6347725451611175}}},
    // Sibling of the just-drained
    //   RepeatedRadiusStarC. Smaller magnitude (left.Area=80787,
    //   right.Area=80781, diff=5.9 vs tol=1.28). Star C has many zeros
    //   mixed with mid-range values - a different degeneracy pattern
    //   than the previous all-repeated-radius case.
    {"ZeroMixStarC",
     {{1000.,
       1000.,
       255.79995725682645,
       1.,
       454.29432950304715,
       995.65401133735929,
       1000.,
       811.86733957046874,
       1.,
       437.04103091878892,
       195.25477231407794,
       1.8268273914683537,
       4.5954160688751484,
       3.2030613706914481,
       511.5935307510378,
       2.0771806846580496,
       570.21917979539887,
       1.9769538901315753,
       467.93526395973339,
       1.,
       959.79674877569607,
       0.076792444298594276,
       503.25635714266843,
       0.,
       89.215459767705454,
       0.,
       1000.,
       0.06374847983784826,
       995.14671048524883,
       1.,
       0.}},
     {{271.39306287742255, 997.96011166439871, 909.94463259654469,
       364.30795394492606},
      {0.12749108485042271, 2.533194291154123}},
     {{812.15251441725718,
       0.,
       601.28991029625661,
       0.,
       482.34411167146169,
       0.,
       588.04482477271347,
       0.,
       169.03839642543201,
       0.44553220583928932,
       4.0649812370918958,
       512.45895098827191,
       0.,
       1000.,
       0.,
       999.90271349806335,
       459.5889801989477,
       105.49723198609914,
       0.,
       0.,
       748.07738025389699,
       1.7632947108253827,
       0.,
       0.,
       4.9202747062496162,
       751.85659442712381,
       732.78647234489199,
       0.,
       375.32896975602767,
       0.},
      {-2.5843878979814856, -4.3357952411613461}}},
    // Residual distributivity failure
    //   after a9cfd4ff "Use nonzero union for boolean2 set add". A is a
    //   33-radii star, C is a 32-radii star with zeros interleaved with
    //   mid-large radii. Area asymmetry: left.Area ~ 71882, right.Area
    //   ~ 66448, diff 5435 (~7%). The right side (A ∩ B) ∪ (A ∩ C) is
    //   contained in left ((right - left).Area == 0) but is missing
    //   5435 area units. NumContour also diverges (left=1, right=5).
    //   The zero-radius vertices collapse to the 0.1 baseline floor,
    //   producing dense near-degenerate slivers that the intersect path
    //   appears to drop on one side of the distributivity identity.
    {"NonzeroUnionResidual",
     {{1000.,
       1000.,
       1.,
       454.29432950304715,
       995.65401133735929,
       1000.,
       1.,
       1000.,
       437.04103091878892,
       195.25477231407794,
       1.8268273914683537,
       4.5954160688751484,
       3.2030613706914481,
       511.5935307510378,
       2.0771806846580496,
       643.7557324509894,
       570.21917979539887,
       1.9769538901315753,
       467.93526395973339,
       2.8343333181297945,
       832.7231586632563,
       1.9935416909420567,
       3.4941254801335897,
       503.25635714266843,
       0.,
       677.87894521363603,
       1000.,
       0.,
       1000.,
       0.06374847983784826,
       995.14671048524883,
       1.,
       0.}},
     {{381.47868752207233, 271.38539902365324, 902.29172154497269,
       369.78142089265032},
      {-4.2594328040756597, -3.826038498814941}},
     {{812.15251441725718,
       0.,
       996.64035079388486,
       1.2440205144455736,
       845.2781504274202,
       1.7150332286725525,
       601.28991029625661,
       0.,
       482.34411167146169,
       0.,
       588.04482477271347,
       0.,
       169.03839642543201,
       512.45895098827191,
       3.4002817704521431,
       793.8531142632803,
       234.81914439627278,
       0.,
       999.90271349806335,
       105.49723198609914,
       0.,
       1000.,
       0.,
       705.33517104963164,
       2.2547666355380791,
       949.94413913719598,
       0.,
       4.9202747062496162,
       751.85659442712381,
       0.,
       375.32896975602767,
       0.},
      {-4.6033649212771799, -4.3357952411613461}},
     DistribKind::Monotonicity},
    // Companion to
    //   BooleanDistributivityNonzeroUnionResidual above, but
    //   with the zeros in A and an intermediate-sized B - 28-radii A
    //   with leading 0., 0. plus repeated 85.93 values, 16-radii B
    //   dominated by 1000s with a few small/zero values, 4-radii simple
    //   C. Same failure shape: left has 1 contour, right has 3, right
    //   strictly contained in left, missing ~4001 area units out of
    //   ~16255 (~25%). Confirms the intersect-path sliver-drop bug is
    //   not specific to which input carries the zeros.
    {"ZerosInANonzeroUnion",
     {Runs({{2, 0.},
            {2, 85.932045280269435},
            {1, 503.627431790542},
            {1, 85.932045280269435},
            {2, 90.069450175585047},
            {7, 1.},
            {1, 3.0409033274230679},
            {1, 90.340071855270295},
            {1, 88.580867960622072},
            {1, 261.53938936688053},
            {1, 1.},
            {6, 85.932045280269435},
            {1, 1000.},
            {1, 1.}})},
     {{0., 1000., 1000., 150.433665233841, 1000., 1000., 1., 1000., 1000.,
       1000., 1000., 177.35813950095334, 0.04587971958967612,
       635.76724699191789, 0., 801.00098835163021},
      {0.70686431311486997, 4.2881751021813148}},
     {{2.2620915191424817, 352.8271046252292, 124.40008725909412,
       583.15656615652506},
      {1.9937691377314026, 4.7666664390133615}},
     DistribKind::Monotonicity},
    // Small-residual failure on the
    //   OPPOSITE side from the previous nonzero-union residuals: here
    //   right > left, with left.Area=172524 and right.Area=172618 -
    //   diff only 94.6 (~0.06%) but (left-right).Area==0 and
    //   (right-left).Area=94. NumContour also reversed: left=25,
    //   right=8 - right side collapses many contours into fewer.
    //   Suggests the right-hand `(A∩B) ∪ (A∩C)` is over-merging
    //   adjacent components and accidentally including area that the
    //   left-hand `A ∩ (B∪C)` correctly carves out. Distinct from the
    //   "right is strictly contained in left, missing area" shape of
    //   86029efb/278f30ca seeds which were fixed by the recent
    //   nonzero-outer-face classifier change.
    {"RightOverMerges",
     {{1000., 995.07901723564635, 1., 1000., 974.26213405728731,
       974.26213405728731, 887.65436435582899, 1000., 0., 1000., 1000.,
       0.06374847983784826, 671.02238904111891, 671.02238904111891,
       671.02238904111891, 0.}},
     {Runs({{1, 165.9646574194592},
            {2, 134.35969768300723},
            {3, 0.},
            {1, 134.35969768300723},
            {1, 0.90493025476122824},
            {1, 95.854999537523781},
            {1, 0.},
            {1, 730.30962259021919},
            {1, 0.},
            {1, 460.32237309958083},
            {1, 2.9791218075989327},
            {1, 30.186663600739344},
            {1, 1.},
            {1, 90.446292042234916},
            {1, 5.732788180417673},
            {1, 487.77994489187455},
            {1, 4.5933105105744643},
            {1, 110.52720785200476},
            {3, 1.},
            {1, 338.4042053897046},
            {2, 1.},
            {2, 405.85342012592389},
            {1, 0.},
            {1, 1.},
            {1, 405.85342012592389},
            {1, 706.56289376450047},
            {2, 405.85342012592389},
            {9, 1.}}),
      {0.61958285855050033, -2.9878148015921839}},
     {{279.68331311398725,
       814.7527470368675,
       812.15251441725718,
       1000.,
       0.,
       996.64035079388486,
       1.,
       1000.,
       1.,
       0.,
       146.36259356992105,
       1000.,
       1.2440205144455736,
       2.4903214421341642,
       1.4267332381508839,
       1.0658012274682902,
       937.2477438999249,
       601.28991029625661,
       0.,
       482.34411167146169,
       0.,
       999.13575735403208,
       0.,
       124.51182502694519,
       0.44553220583928932,
       4.0649812370918958,
       512.45895098827191,
       1000.,
       0.,
       0.,
       0.,
       595.63567011806413,
       2.5851695628219766,
       354.45821723238265,
       4.2476895774067867,
       956.03225557664916,
       0.,
       0.,
       98.799661756610732,
       0.,
       1000.,
       1.},
      {2.4887547431653907, 4.8411440198518338}}},
    // Same failure shape as the
    //   already-drained 86029efb/278f30ca residuals - right strictly
    //   contained in left, missing area - but on larger inputs (34/19/45
    //   radii). Area diff 26631 (~19% of left), NumContour 11 vs 10.
    //   Demonstrates that the nonzero-outer-face classifier fix did not
    //   fully drain the bug class: the specific seeded counterexamples
    //   pass, but neighbors in the same family with larger zero/repeat
    //   counts still trigger the same misclassification.
    {"LargeInputsResidual",
     {Runs({{1, 215.54119679461166},
            {1, 0.},
            {1, 1000.},
            {2, 85.932045280269435},
            {1, 503.627431790542},
            {1, 85.932045280269435},
            {1, 1.6560313083633313},
            {2, 90.069450175585047},
            {4, 1.},
            {1, 0.},
            {4, 1.},
            {1, 87.027104618165325},
            {1, 85.932045280269435},
            {1, 258.81750993550418},
            {1, 1000.},
            {1, 1.},
            {1, 0.},
            {1, 89.294011990045064},
            {5, 85.932045280269435},
            {2, 1000.},
            {1, 1.}})},
     {{1000., 0., 997.02489346940774, 997.07890660881435, 319.71364680208376,
       675.57216392823045, 997.55565490398703, 619.18266326889307,
       345.22578984765374, 3.1502725292253997, 121.95185049831551,
       585.41131030666656, 999.93563090020007, 1000., 0., 177.35813950095334,
       0.04587971958967612, 882.24641989432973, 1.1946278115288917},
      {-4.3860291464683625, 2.2730433830580954}},
     {Runs({{1, 1.},
            {1, 1000.},
            {1, 1.},
            {1, 282.41410155737179},
            {1, 1.},
            {4, 282.41410155737179},
            {1, 1000.},
            {1, 1.},
            {2, 1000.},
            {2, 0.},
            {15, 1000.},
            {1, 578.55699544670244},
            {13, 1000.},
            {1, 1.}}),
      {0.99578244833742113, -4.0475870932225444}}},
};

TEST(CrossSection, BooleanDistributivitySeeds) {
  for (const auto& c : kDistributivitySeeds) {
    SCOPED_TRACE(c.name);
    // Print the seed name unconditionally: SCOPED_TRACE is not flushed on a
    // raw abort/segfault, so this line is what attributes a hard crash to a
    // specific seed.
    // std::cerr << "[seed] " << c.name << std::endl;
    const CrossSection a = MakeShape(c.a), b = MakeShape(c.b),
                       cc = MakeShape(c.c);
    if (c.kind == DistribKind::AreaOnly) {
      const auto bUc = b + cc;
      const double tol = AreaTol(a, b, cc);
      ExpectUnionRetainsArea(bUc, std::max(b.Area(), cc.Area()), tol,
                             "B union C");
      EXPECT_NEAR(
          a.Boolean(bUc, OpType::Intersect).Area(),
          (a.Boolean(b, OpType::Intersect) + a.Boolean(cc, OpType::Intersect))
              .Area(),
          tol)
          << "A ∩ (B ∪ C) != (A ∩ B) ∪ (A ∩ C)";
    } else {
      const auto bUc = b + cc;
      const auto left = a.Boolean(bUc, OpType::Intersect);
      const auto right =
          a.Boolean(b, OpType::Intersect) + a.Boolean(cc, OpType::Intersect);
      const double tol = AreaTol(a, b, cc);
      ExpectUnionRetainsArea(bUc, std::max(b.Area(), cc.Area()), tol,
                             "B union C");
      EXPECT_NEAR(left.Area(), right.Area(), tol)
          << "A intersect (B union C) != (A intersect B) union (A intersect C)";
      EXPECT_NEAR((left - right).Area(), 0.0, tol)
          << "distributivity: left-right difference is non-empty";
      EXPECT_NEAR((right - left).Area(), 0.0, tol)
          << "distributivity: right-left difference is non-empty";
    }
    if (c.kind == DistribKind::Monotonicity) {
      const double tol = AreaTol(a, b, cc);
      const auto right =
          a.Boolean(b, OpType::Intersect) + a.Boolean(cc, OpType::Intersect);
      EXPECT_NEAR((a.Boolean(b, OpType::Intersect) - right).Area(), 0.0, tol)
          << "union monotonicity: (A ∩ B) is not contained in right";
      EXPECT_NEAR((a.Boolean(cc, OpType::Intersect) - right).Area(), 0.0, tol)
          << "union monotonicity: (A ∩ C) is not contained in right";
    }
  }
}

// Regression in CrossSection::Offset (src/cross_section.cpp).
//   Regular triangle, Miter join exactly on the miter_limit=2.0
//   threshold; the Offset(d).Offset(-d) round-trip drifts -0.35% in area
//   in a way that's scale-invariant (same percentage at r=0.15, r=1.5,
//   r=15). n>=4 has zero drift (verified probe), so the bug is specific
//   to the miter-limit boundary of the equilateral triangle.
TEST(CrossSection, OffsetInverseTriangleMiter) {
  // Equilateral triangle inscribed in r=0.15 (effective radius via the
  // 0.1 + |radius| convention used in cross_section_fuzz).
  SimplePolygon ring;
  const double r = 0.15;
  for (int i = 0; i < 3; ++i) {
    const double theta = 2.0 * kPi * i / 3;
    ring.push_back({r * std::cos(theta), r * std::sin(theta)});
  }
  const CrossSection input(ring);
  const double delta = -0.0094938192047002799;

  const auto expanded =
      input.Offset(delta, CrossSection::JoinType::Miter, /*miter_limit=*/2.0);
  const auto roundTrip = expanded.Offset(-delta, CrossSection::JoinType::Miter,
                                         /*miter_limit=*/2.0);

  // For Miter join with miter_limit=2.0 exactly at the equilateral triangle
  // threshold, equality should still take the miter path. Observed:
  // 0.357% absolute drift when rounded normals spuriously square the join.
  const double tol = 1e-4 * (1.0 + std::fabs(input.Area()));
  EXPECT_NEAR(roundTrip.Area(), input.Area(), tol)
      << "Triangle Miter Offset round-trip drifted by "
      << (roundTrip.Area() - input.Area()) / input.Area() * 100 << "%";
  EXPECT_EQ(roundTrip.NumContour(), input.NumContour());
}

// CrossSection::Decompose path,
//   most likely the containment/face-classification step that picks
//   which rings to emit per component. An 8-vertex star outer with
//   a small translated hole produces a 2-contour CrossSection
//   (NumContour=2: outer+hole, Area=911.40 = 911.70 outer - 0.30
//   hole). Decompose returns 1 component whose Area=911.70 and
//   NumContour=1 - the hole is silently dropped. Compose then gives
//   a full-outer result, losing 0.3 area worth of hole. Area
//   conservation invariant violated; bidirectional Decompose/Compose
//   should be the identity on multi-ring inputs.
TEST(CrossSection, DecomposeRecomposeOuterStarWithSmallHole) {
  const std::vector<double> outerRadii = {
      1., 1., 1., 50., 50., 0., 3.987798525003551, 1.};
  const std::vector<double> holeRadii = {0., 0., 1., 0.29444504003509697};
  const CrossSection outer(StarRing(outerRadii));
  const CrossSection hole =
      CrossSection(StarRing(holeRadii)).Translate({0., 1.});
  const auto holed = outer - hole;
  ASSERT_EQ(holed.NumContour(), 2u);  // sanity: subtract produced
                                      // outer + hole
  const double holedArea = holed.Area();

  const auto components = holed.Decompose();
  ASSERT_FALSE(components.empty());

  double componentArea = 0.0;
  size_t componentContourSum = 0;
  for (const auto& component : components) {
    componentArea += component.Area();
    componentContourSum += component.NumContour();
  }
  const double tol = 1e-6 * (1.0 + std::fabs(holedArea));
  EXPECT_NEAR(componentArea, holedArea, tol)
      << "Decompose lost area on holed input: " << "sum(components.Area)="
      << componentArea << " vs holed.Area()=" << holedArea;
  EXPECT_EQ(componentContourSum, holed.NumContour())
      << "Decompose lost contours on holed input: "
      << "sum(components.NumContour)=" << componentContourSum
      << " vs holed.NumContour()=" << holed.NumContour();

  const auto recomposed = CrossSection::BatchBoolean(components, OpType::Add);
  EXPECT_NEAR(recomposed.Area(), holedArea, tol);
  EXPECT_EQ(recomposed.NumContour(), holed.NumContour());
}

// Same Decompose area-conservation
//   class as DecomposeRecomposeOuterStarWithSmallHole but a distinct
//   counterexample. 5-vertex outer star (radii skewed: 48.55, 5.05,
//   1, 1, 50 - one large spike) minus a 5-vertex inner star
//   (radii 1, 3.75, 0.573, 1, 0) translated by (0, 1.0012).
//   componentArea=1304.5424 but holed.Area()=1304.5751, diff 0.0327
//   exceeds tol 0.0013. Decompose drops a chunk of hole-adjacent
//   area rather than the entire hole this time. Possible: when the
//   hole is near-tangent to the outer (the 1.0012 offset puts it
//   very close to an outer edge), face classification miscategorizes
//   a sliver that gets dropped on the decompose path.
TEST(CrossSection, DecomposeRecomposeNearTangentSmallHole) {
  // Match the fuzz target's exact construction (outer - hole) so the
  // reproducer goes through the same Boolean Subtract -> Decompose
  // path that fuzzing exercised.
  const std::vector<double> outerRadii = {48.55001516665169, 5.0536385110757127,
                                          1., 1., 50.};
  const std::vector<double> holeRadii = {1., 3.7464608085566375,
                                         0.57299724595371804, 1., 0.};
  const CrossSection outer(StarRing(outerRadii));
  const CrossSection hole =
      CrossSection(StarRing(holeRadii)).Translate({-0., 1.0011960822937693});
  const auto holed = outer - hole;
  ASSERT_FALSE(holed.IsEmpty());
  ASSERT_GE(holed.NumContour(), 2u)
      << "expected outer + hole, got NumContour=" << holed.NumContour();
  const double holedArea = holed.Area();

  const auto components = holed.Decompose();
  ASSERT_FALSE(components.empty());

  double componentArea = 0.0;
  size_t componentContourSum = 0;
  for (const auto& c : components) {
    componentArea += c.Area();
    componentContourSum += c.NumContour();
  }
  const double tol = 1e-6 * (1.0 + std::fabs(holedArea));
  EXPECT_NEAR(componentArea, holedArea, tol)
      << "Decompose lost area on holed input: sum(components.Area)="
      << componentArea << " vs holed.Area()=" << holedArea;
  EXPECT_EQ(componentContourSum, holed.NumContour())
      << "Decompose split or merged contours unexpectedly";

  const auto recomposed = CrossSection::BatchBoolean(components, OpType::Add);
  EXPECT_NEAR(recomposed.Area(), holedArea, tol)
      << "Compose(Decompose(holed)) changed area";
  EXPECT_EQ(recomposed.NumContour(), holed.NumContour())
      << "Compose(Decompose(holed)) changed contour count";
}

// Inclusion-exclusion fails when
//   one vertex of B is set exactly coincident with a vertex of A
//   (op=2 in the DegenerateInputFuzz harness). Both stars are 6
//   vertices with mid-range radii. unionAB.Area=436995 but
//   ca.Area+cb.Area-intersectAB.Area=434285, diff 2710 (~0.6%) far
//   above the 4.34 tol. intersectAB.Area only 0.51 - tiny sliver,
//   yet the union absorbs ~2710 extra area. Likely the coincident
//   vertex is mis-classified during merge, creating phantom area
//   in the union or losing it from the intersection.
TEST(CrossSection, DegenerateCoincidentVertexUnion) {
  const std::vector<double> radiiA = {1.0169016983060246, 1000., 1.,
                                      578.85382959129936, 0.,    0.};
  const std::vector<double> radiiB = {0.,
                                      1000.,
                                      999.83083173100238,
                                      7.275875880519048,
                                      726.89009231357352,
                                      3.880747251022969};
  SimplePolygon a = StarRing(radiiA);
  SimplePolygon b = StarRing(radiiB);
  for (auto& v : b) {
    v.x += 0.0030378301550779696;
  }
  // op=94 % 4 = 2 in DegenerateInputFuzz: set b[j] = a[i] to create
  // a coincident-vertex degeneracy. idxA=25 % 6 = 1, idxB=52 % 6 = 4.
  b[4] = a[1];

  const CrossSection ca(a);
  const CrossSection cb(b);
  const auto unionAB = ca + cb;
  const auto intersectAB = ca.Boolean(cb, OpType::Intersect);
  const double sum = ca.Area() + cb.Area() - intersectAB.Area();
  const double tol = 1e-5 * (1.0 + std::fabs(ca.Area()) + std::fabs(cb.Area()));
  EXPECT_NEAR(unionAB.Area(), sum, tol)
      << "Inclusion-exclusion violated on coincident-vertex degenerate input";
}

// Reduced from DegenerateCoincidentVertexUnion after constructor round-trip:
// already-regularized inputs still reproduce the original ~2710 area residual.
// This keeps both B triangles and drops two A vertices.
TEST(CrossSection, DegenerateCoincidentVertexUnionReduced) {
  const Polygons a = {{
      {500.05000000000018, 866.11200632481712},
      {-0.54999999999999716, 0.95262794416288443},
      {-578.95382959129938, 5.6843418860808015e-14},
      {-0.049999999999997158, -0.08660254037846471},
  }};
  const Polygons b = {
      {{500.04999974215514, 866.1120058797319},
       {-499.96237803534598, 865.96550230635103},
       {-7.3728380503639697, 0}},
      {{500.04999974215514, 866.1120058797319},
       {499.66038873910634, 865.43178211833663},
       {500.05303783015518, 866.11200632481712}},
  };

  const CrossSection ca(a);
  const CrossSection cb(b);
  const auto unionAB = ca + cb;
  const auto intersectAB = ca.Boolean(cb, OpType::Intersect);
  const CrossSection combined(Polygons{a[0], b[0], b[1]});
  const double sum = ca.Area() + cb.Area() - intersectAB.Area();
  const double tol = 1e-5 * (1.0 + std::fabs(ca.Area()) + std::fabs(cb.Area()));
  EXPECT_NEAR(unionAB.Area(), sum, tol)
      << "Inclusion-exclusion violated on reduced coincident-vertex input";
  EXPECT_NEAR(combined.Area(), sum, tol)
      << "Constructor edge soup lost area on reduced coincident-vertex input";
}

// Smaller 4+3 reduction from the same parked seed: keeping only the tiny top
// B triangle isolates the near-corner edge-vertex double-hit that used to make
// both binary union and single-constructor edge soup lose the large A contour.
TEST(CrossSection, DegenerateCoincidentVertexUnionTinyTriangle) {
  const Polygons a = {{
      {500.05000000000018, 866.11200632481712},
      {-0.54999999999999716, 0.95262794416288443},
      {-578.95382959129938, 5.6843418860808015e-14},
      {-0.049999999999997158, -0.08660254037846471},
  }};
  const Polygons b = {{
      {500.04999974215514, 866.1120058797319},
      {499.66038873910634, 865.43178211833663},
      {500.05303783015518, 866.11200632481712},
  }};

  auto translate = [](Polygons polys, double delta) {
    for (auto& loop : polys) {
      for (vec2& p : loop) {
        p.x += delta;
        p.y += delta;
      }
    }
    return polys;
  };

  for (double offset : {0.0, 1024.0, 4096.0, 8192.0}) {
    SCOPED_TRACE(offset);
    const Polygons shiftedA = translate(a, offset);
    const Polygons shiftedB = translate(b, offset);
    const CrossSection ca(shiftedA);
    const CrossSection cb(shiftedB);
    const auto unionAB = ca + cb;
    const auto intersectAB = ca.Boolean(cb, OpType::Intersect);
    const CrossSection combined(Polygons{shiftedA[0], shiftedB[0]});
    const double sum = ca.Area() + cb.Area() - intersectAB.Area();
    const double tol =
        1e-5 * (1.0 + std::fabs(ca.Area()) + std::fabs(cb.Area()));
    const double tinyContributionTol = 0.01 * cb.Area();
    EXPECT_GT(cb.Area(), 1e-4);
    EXPECT_GT(unionAB.Area(), ca.Area() + 0.5 * cb.Area())
        << "Binary union dropped most of the tiny triangle contribution";
    EXPECT_GT(combined.Area(), ca.Area() + 0.5 * cb.Area())
        << "Constructor edge soup dropped most of the tiny triangle "
           "contribution";
    EXPECT_NEAR(unionAB.Area(), sum, tol)
        << "Inclusion-exclusion violated on tiny-triangle reduction";
    EXPECT_NEAR(unionAB.Area(), sum, tinyContributionTol)
        << "Binary union dropped the tiny triangle contribution";
    EXPECT_NEAR(combined.Area(), sum, tinyContributionTol)
        << "Constructor edge soup dropped the tiny triangle contribution";
  }
}

TEST(CrossSection, NonFiniteInputReturnsEmpty) {
  const double inf = std::numeric_limits<double>::infinity();
  SimplePolygon bad = {{0.0, 0.0}, {1.0, 0.0}, {inf, 1.0}, {0.0, 1.0}};

  CrossSection constructed(bad);
  EXPECT_TRUE(constructed.IsEmpty());
}

TEST(CrossSection, NonFiniteCircleIsEmpty) {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const CrossSection valid = CrossSection::Square({2, 3});
  for (double radius : {nan, inf, -inf}) {
    for (int segments : {0, 8}) {
      SCOPED_TRACE(testing::Message() << radius << ", segments=" << segments);
      const CrossSection circle = CrossSection::Circle(radius, {segments});
      EXPECT_TRUE(circle.IsEmpty());
      EXPECT_EQ(circle.NumVert(), 0);
      EXPECT_DOUBLE_EQ(circle.Area(), 0);
      EXPECT_DOUBLE_EQ((valid + circle).Area(), 6);
    }
  }
}

TEST(CrossSection, NonFiniteSquareIsEmpty) {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const CrossSection valid = CrossSection::Square({2, 3});
  for (double value : {nan, inf, -inf}) {
    for (int axis = 0; axis < 2; ++axis) {
      for (bool center : {false, true}) {
        SCOPED_TRACE(testing::Message()
                     << value << ", axis=" << axis << ", center=" << center);
        vec2 size(1);
        size[axis] = value;
        const CrossSection square = CrossSection::Square(size, center);
        EXPECT_TRUE(square.IsEmpty());
        EXPECT_EQ(square.NumVert(), 0);
        EXPECT_DOUBLE_EQ(square.Area(), 0);
        EXPECT_DOUBLE_EQ((valid + square).Area(), 6);
      }
    }
  }
}

TEST(CrossSection, NonFiniteRectangleIsEmpty) {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const CrossSection valid = CrossSection::Square({2, 3});
  for (double value : {nan, inf, -inf}) {
    for (int axis = 0; axis < 2; ++axis) {
      for (bool upper : {false, true}) {
        SCOPED_TRACE(testing::Message()
                     << value << ", axis=" << axis << ", upper=" << upper);
        Rect rect({0, 0}, {1, 1});
        (upper ? rect.max : rect.min)[axis] = value;
        const CrossSection section(rect);
        EXPECT_TRUE(section.IsEmpty());
        EXPECT_EQ(section.NumVert(), 0);
        EXPECT_DOUBLE_EQ(section.Area(), 0);
        EXPECT_DOUBLE_EQ((valid + section).Area(), 6);
      }
    }
  }
}

// Position-inclusive eps scales with the absolute coordinate (matching
// Boolean3), so Offset is intentionally NOT invariant under a large
// translation: at 1e12 the round-join arc falls below eps and collapses, while
// at the origin it is kept. See the cleanup's length in docs/Boolean2.md.
TEST(CrossSection, OffsetNotInvariantUnderLargeTranslation) {
  const CrossSection square = CrossSection::Square({10.0, 10.0}, true);
  const CrossSection origin =
      square.Offset(1.0, CrossSection::JoinType::Round, 2.0, {8});
  const CrossSection translated =
      square.Translate({1e12, -1e12})
          .Offset(1.0, CrossSection::JoinType::Round, 2.0, {8})
          .Translate({-1e12, 1e12});

  // The macro shape survives (one contour), but the round join's arc verts are
  // below eps at 1e12 and collapse, so the two offsets diverge. The ends of
  // each arc are 1.41 times the precision apart. Whether they stay or join is
  // open, so the area has no lower bound here. With the ends in place, each
  // corner loses the middle of its arc, 0.207 of area.
  EXPECT_EQ(origin.NumContour(), translated.NumContour());
  EXPECT_GT(origin.NumVert(), translated.NumVert());
  EXPECT_LT(std::abs(origin.Area() - translated.Area()), 1.0);
}

TEST(CrossSection, SimplifyPostFiltersBoolean2Output) {
  const double apex = 1.0148512233354445e-6;
  const SimplePolygon tri = {{-1.0, 0.0}, {1.0, 0.0}, {0.0, apex}};
  const SimplePolygon quad = {
      {-0.05, -1.0}, {0.05, -1.0}, {0.05, 2.0}, {-0.05, 2.0}};
  const CrossSection input(Polygons{tri, quad});

  const CrossSection once = input.Simplify();
  const CrossSection twice = once.Simplify();

  // 10 verts (incl. the apex at ~1e-6, well above the geometry's natural eps):
  // Simplify(0) reduces at the rounding scale of the bounds, so the apex
  // survives.
  EXPECT_EQ(once.NumContour(), 1);
  EXPECT_EQ(once.NumVert(), 10);
  EXPECT_EQ(twice.NumContour(), once.NumContour());
  EXPECT_EQ(twice.NumVert(), once.NumVert());
  EXPECT_NEAR(twice.Area(), once.Area(), 1e-12);
}

TEST(CrossSection, SimplifyRemovesCollinearVertices) {
  // RDP: vertices within eps of the line through their neighbors (the edge
  // midpoints here) are dropped; the four corners are kept.
  const SimplePolygon boxWithMidpoints = {{0, 0}, {1, 0}, {2, 0}, {2, 1},
                                          {2, 2}, {1, 2}, {0, 2}, {0, 1}};
  const CrossSection simplified = CrossSection(boxWithMidpoints).Simplify(1e-3);
  EXPECT_EQ(simplified.NumVert(), 4);
  EXPECT_NEAR(simplified.Area(), 4.0, 1e-9);
}

TEST(CrossSection, SimplifyNaNTolerance) {
  // NaN simplifies like 0, at the cross-section's own tolerance.
  const CrossSection simplified = CrossSection::Square({2, 2}).Simplify(NAN);
  EXPECT_EQ(simplified.NumVert(), 4);
  EXPECT_NEAR(simplified.Area(), 4.0, 1e-9);
}

TEST(CrossSection, SimplifyReducesCurveWithoutCollapsing) {
  // A moderate epsilon reduces a dense curve but must never delete it
  // (regression: feeding epsilon as the boolean merge tolerance collapsed
  // circles to empty once epsilon exceeded the vertex spacing).
  const CrossSection circle = CrossSection::Circle(10.0, {64});
  const double area0 = circle.Area();
  const CrossSection simplified = circle.Simplify(0.5);
  EXPECT_FALSE(simplified.IsEmpty());
  EXPECT_LT(simplified.NumVert(), 64u);
  EXPECT_GT(simplified.NumVert(), 4u);
  EXPECT_GT(simplified.Area(), 0.9 * area0);
}

TEST(CrossSection, SimplifyDeviationsAcrossScales) {
  const CrossSection circle = CrossSection::Circle(1.0, {256});
  const CrossSection annulus = circle - CrossSection::Circle(0.5, {128});
  for (const double scale : {1.0, 1e-150, 1e-90, 1e90, 1e150}) {
    SCOPED_TRACE(scale);
    for (const CrossSection& shape : {circle, annulus}) {
      const CrossSection input = shape.Scale(vec2(scale));
      const Polygons before = input.ToPolygons();
      const CrossSection simplified = input.Simplify(0.001 * scale);
      EXPECT_EQ(simplified.NumContour(), shape.NumContour());
      EXPECT_GT(simplified.NumVert(), 40u);
      EXPECT_LT(simplified.NumVert(), shape.NumVert());
      const CrossSection normalized = simplified.Scale(vec2(1 / scale));
      EXPECT_NEAR(normalized.Area(), shape.Area(), 0.01);
      EXPECT_EQ(input.ToPolygons(), before);
    }
  }
}

TEST(CrossSection, SimplifyEqualDeviationsKeepDeterministicCorners) {
  // Every initial vertex is sqrt(0.4) from the line through its neighbors.
  // Removing tied vertices in their original order leaves these four corners,
  // in this cyclic order (the fill rule pass picks the ring's start).
  const CrossSection input(SimplePolygon{
      {0, 0}, {2, 0}, {3, 1}, {3, 3}, {2, 4}, {0, 4}, {-1, 3}, {-1, 1}});
  const Polygons before = input.ToPolygons();
  const Polygons actual = input.Simplify(1.1).ToPolygons();
  const SimplePolygon expected = {{-1, 1}, {2, 0}, {3, 3}, {0, 4}};

  ASSERT_EQ(actual.size(), 1);
  ASSERT_EQ(actual[0].size(), expected.size());
  const size_t start =
      std::find(actual[0].begin(), actual[0].end(), expected[0]) -
      actual[0].begin();
  ASSERT_LT(start, actual[0].size());
  for (size_t i = 0; i < expected.size(); ++i) {
    const vec2 v = actual[0][(start + i) % actual[0].size()];
    EXPECT_EQ(v.x, expected[i].x);
    EXPECT_EQ(v.y, expected[i].y);
  }
  const Polygons after = input.ToPolygons();
  ASSERT_EQ(after[0].size(), before[0].size());
  for (size_t i = 0; i < before[0].size(); ++i) {
    EXPECT_EQ(after[0][i].x, before[0][i].x);
    EXPECT_EQ(after[0][i].y, before[0][i].y);
  }
}

TEST(CrossSection, SimplifyKeepsResolvedContours) {
  const CrossSection annulus =
      CrossSection::Circle(20, {256}) - CrossSection::Circle(5, {128});
  const CrossSection profile =
      annulus + CrossSection::Circle(3, {64}).Translate({30, 0});
  for (const CrossSection& input :
       {profile, profile.Rotate(23).Mirror({1, 2}).Translate({1e4, -2e4})}) {
    const Polygons before = input.ToPolygons();
    for (double tolerance : {0.0, 1e-6}) {
      SCOPED_TRACE(tolerance);
      const Polygons actual = input.Simplify(tolerance).ToPolygons();
      ASSERT_EQ(actual.size(), before.size());
      for (size_t i = 0; i < before.size(); ++i) {
        ASSERT_EQ(actual[i].size(), before[i].size());
        for (size_t j = 0; j < before[i].size(); ++j) {
          EXPECT_EQ(actual[i][j].x, before[i][j].x);
          EXPECT_EQ(actual[i][j].y, before[i][j].y);
        }
      }
    }
    EXPECT_EQ(input.ToPolygons(), before);
  }
}

TEST(CrossSection, SimplifyMixedContourDeviations) {
  // At this tolerance the outer contour is already resolved, while the hole
  // still needs removals. Returning one ring must not skip the other ring.
  const CrossSection profile =
      CrossSection::Circle(100, {128}) - CrossSection::Circle(1, {128});
  const Polygons before = profile.ToPolygons();
  const CrossSection simplified = profile.Simplify(0.003);
  const Polygons actual = simplified.ToPolygons();
  ASSERT_EQ(before.size(), 2);
  ASSERT_EQ(actual.size(), 2);
  for (size_t i = 0; i < before.size(); ++i) {
    if (RawSignedArea(before[i]) > 0) {
      EXPECT_EQ(actual[i], before[i]);
    } else {
      EXPECT_LT(actual[i].size(), before[i].size());
      EXPECT_GT(actual[i].size(), 3);
      EXPECT_LT(RawSignedArea(actual[i]), 0);
    }
  }
  EXPECT_NEAR(simplified.Area(), profile.Area(), 0.01);
  EXPECT_EQ(profile.ToPolygons(), before);
}

// Simplify(0.1) removes the dent vertex at (0, 0.05), so A's bottom edge cuts
// through the top of B. If the overlap survives as winding 2, Intersect (which
// keeps winding > 1 over both operands) returns it even against an empty
// operand.
TEST(CrossSection, SimplifyKeepsContoursDisjoint) {
  const CrossSection c =
      CrossSection(
          Polygons{{{-10, 0}, {0, 0.05}, {10, 0}, {10, 5}, {-10, 5}},
                   {{-0.2, -1}, {0.2, -1}, {0.2, 0.025}, {-0.2, 0.025}}})
          .Simplify(0.1);
  const CrossSection sq = CrossSection::Square({1, 1});
  const CrossSection far = sq.Translate({50, 50});

  EXPECT_NEAR(c.Area(), 100.4, 1e-9);
  EXPECT_TRUE((CrossSection() ^ c).IsEmpty());
  EXPECT_TRUE((far ^ c).IsEmpty());
  EXPECT_TRUE(
      CrossSection::BatchBoolean({c, far, sq}, OpType::Intersect).IsEmpty());
  EXPECT_NEAR((c - CrossSection::Square({1, 1}, true)).Area(), 99.7, 1e-9);
}

// The outer ring's long spike gives it a 100-wide box but area ~1, so the area
// filter drops it at tolerance 0.02 and keeps its 0.8 x 0.8 hole. A lone hole
// must not survive as negative area.
TEST(CrossSection, SimplifyDropsOrphanedHole) {
  const CrossSection s =
      CrossSection(Polygons{{{0, 0},
                             {1, 0},
                             {1, 0.5},
                             {100, 0.5},
                             {100, 0.5001},
                             {1, 0.5001},
                             {1, 1},
                             {0, 1}},
                            {{0.1, 0.1}, {0.1, 0.9}, {0.9, 0.9}, {0.9, 0.1}}})
          .Simplify(0.02);
  EXPECT_TRUE(s.IsEmpty());
  EXPECT_TRUE((CrossSection() - s).IsEmpty());
}

// Simplify can fold a ring over itself or across a neighbor. Over generated
// rings and tolerances, its output must still behave as a regularized
// CrossSection in every boolean.
TEST(CrossSection, SimplifyOutputIsRegularized) {
  std::mt19937_64 rng(2056);
  auto unit = [&rng]() {
    return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
  };
  int changed = 0;
  for (int seed = 0; seed < 300; ++seed) {
    Polygons rings;
    if (seed % 3 == 0) {
      // A shallow dent in a wide ring, with a post poking into it: removing
      // the dent vertex makes the two contours overlap.
      const double w = 5 + 15 * unit(), d = 0.02 + 0.06 * unit(),
                   p = 0.12 + 0.4 * unit(), h = 0.5 + 2.5 * unit();
      rings = {{{-w, 0}, {0, d}, {w, 0}, {w, 5}, {-w, 5}},
               {{-p, -h}, {p, -h}, {p, d / 2}, {-p, d / 2}}};
    } else {
      const int numRings = 1 + static_cast<int>(rng() % 8);
      for (int r = 0; r < numRings; ++r) {
        std::vector<double> radii(8 + rng() % 56);
        for (double& radius : radii) radius = unit();
        const vec2 center(5 * unit() - 2.5, 5 * unit() - 2.5);
        for (vec2& v : rings.emplace_back(StarRing(radii))) v += center;
      }
    }
    const CrossSection in = CrossSection(rings).Rotate(360 * unit());
    const CrossSection s = in.Simplify(0.02 + 0.5 * unit());
    const CrossSection self(s.ToPolygons());
    const Rect box = s.Bounds();
    const CrossSection cover(Rect(box.min - vec2(1), box.max + vec2(1)));
    const CrossSection other = CrossSection(StarRing({1, 2, 1, 2, 1, 2}))
                                   .Translate({6 * unit() - 3, 6 * unit() - 3});
    const double tol = 1e-9 * (1 + cover.Area());
    if (std::fabs(s.Area() - in.Area()) > tol) ++changed;

    EXPECT_NEAR(s.Area(), self.Area(), tol) << "seed " << seed;
    for (const OpType op : {OpType::Add, OpType::Subtract, OpType::Intersect}) {
      EXPECT_NEAR(CrossSection().Boolean(s, op).Area(),
                  CrossSection().Boolean(self, op).Area(), tol)
          << "seed " << seed << " op " << static_cast<int>(op);
      EXPECT_NEAR(s.Boolean(CrossSection(), op).Area(),
                  self.Boolean(CrossSection(), op).Area(), tol)
          << "seed " << seed << " op " << static_cast<int>(op);
      EXPECT_NEAR(s.Boolean(other, op).Area(), self.Boolean(other, op).Area(),
                  tol)
          << "seed " << seed << " op " << static_cast<int>(op);
      EXPECT_NEAR(other.Boolean(s, op).Area(), other.Boolean(self, op).Area(),
                  tol)
          << "seed " << seed << " op " << static_cast<int>(op);
    }
    EXPECT_NEAR((cover + s).Area(), cover.Area(), tol) << "seed " << seed;
    EXPECT_NEAR((s - cover).Area(), 0, tol) << "seed " << seed;
    EXPECT_LE((s ^ other).Area(), std::min(s.Area(), other.Area()) + tol)
        << "seed " << seed;
  }
  // The tolerances must actually move vertices for this to test anything.
  EXPECT_GT(changed, 150);
}

TEST(CrossSection, Empty) {
  Polygons polys(2);
  auto e = CrossSection(polys);
  EXPECT_TRUE(e.IsEmpty());
}

TEST(CrossSection, Rect) {
  double w = 10;
  double h = 5;
  auto rect = Rect({0, 0}, {w, h});
  CrossSection cross(rect);
  auto area = rect.Area();

  EXPECT_FLOAT_EQ(area, w * h);
  EXPECT_FLOAT_EQ(area, cross.Area());
  EXPECT_TRUE(rect.Contains({5, 5}));
  EXPECT_TRUE(rect.Contains(cross.Bounds()));
  EXPECT_TRUE(rect.Contains(Rect()));
  EXPECT_TRUE(rect.DoesOverlap(Rect({5, 5}, {15, 15})));
  EXPECT_TRUE(Rect().IsEmpty());
}

TEST(CrossSection, EmptyRectTransformStaysEmpty) {
  const mat2x3 m({0, 1}, {-1, 0}, {10, 20});
  const Rect transformed = CrossSection().Bounds().Transform(m);
  EXPECT_TRUE(transformed.IsEmpty());
  const Rect point({1, 2}, {1, 2});
  EXPECT_EQ(transformed.Union(point).min, point.min);
  EXPECT_EQ(transformed.Union(point).max, point.max);
}

TEST(CrossSection, RectAxisAlignedTransform) {
  const Rect original({1, 2}, {4, 6});
  const struct {
    const char* name;
    mat2x3 transform;
    Rect expected;
  } cases[] = {
      {"translate", {{1, 0}, {0, 1}, {10, 20}}, {{11, 22}, {14, 26}}},
      {"mirror x", {{-1, 0}, {0, 1}, {10, 20}}, {{6, 22}, {9, 26}}},
      {"mirror y", {{1, 0}, {0, -1}, {10, 20}}, {{11, 14}, {14, 18}}},
      {"rotate 90", {{0, 1}, {-1, 0}, {10, 20}}, {{4, 21}, {8, 24}}},
      {"rotate 180", {{-1, 0}, {0, -1}, {10, 20}}, {{6, 14}, {9, 18}}},
      {"rotate 270", {{0, -1}, {1, 0}, {10, 20}}, {{12, 16}, {16, 19}}},
      {"scale", {{-2, 0}, {0, 3}, {10, 20}}, {{2, 26}, {8, 38}}},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(test.name);
    const Rect transformed = original.Transform(test.transform);
    EXPECT_DOUBLE_EQ(transformed.min.x, test.expected.min.x);
    EXPECT_DOUBLE_EQ(transformed.min.y, test.expected.min.y);
    EXPECT_DOUBLE_EQ(transformed.max.x, test.expected.max.x);
    EXPECT_DOUBLE_EQ(transformed.max.y, test.expected.max.y);
    EXPECT_DOUBLE_EQ(transformed.Area(), test.expected.Area());
    EXPECT_FALSE(transformed.IsEmpty());
    EXPECT_TRUE(transformed.Contains(test.expected.Center()));
  }
}

TEST(CrossSection, RectScaleKeepsBoundsOrdered) {
  const Rect original({1, 2}, {4, 6});
  const vec2 scale(-2, 3);
  const Rect expected({-8, 6}, {-2, 18});
  Rect inPlace = original;
  inPlace *= scale;
  for (const Rect& scaled : {original * scale, inPlace}) {
    EXPECT_EQ(scaled.min, expected.min);
    EXPECT_EQ(scaled.max, expected.max);
    EXPECT_DOUBLE_EQ(scaled.Area(), expected.Area());
    EXPECT_FALSE(scaled.IsEmpty());
    EXPECT_TRUE(scaled.Contains(expected.Center()));
  }
  EXPECT_TRUE((Rect() * vec2(-1, 1)).IsEmpty());
}

TEST(CrossSection, LargeRotationsPreserveArea) {
  const CrossSection rectangle = CrossSection::Square({2, 3});
  for (const double angle : {1e18, -1e18, 1e20, -1e20}) {
    EXPECT_NEAR(rectangle.Rotate(angle).Area(), rectangle.Area(), 1e-10);
  }
}

TEST(CrossSection, Transform) {
  auto sq = CrossSection::Square({10., 10.});
  auto a = sq.Rotate(45).Scale({2, 3}).Translate({4, 5});

  mat3 trans({1.0, 0.0, 0.0},  //
             {0.0, 1.0, 0.0},  //
             {4.0, 5.0, 1.0});
  mat3 rot({cosd(45), sind(45), 0.0},   //
           {-sind(45), cosd(45), 0.0},  //
           {0.0, 0.0, 1.0});
  mat3 scale({2.0, 0.0, 0.0},  //
             {0.0, 3.0, 0.0},  //
             {0.0, 0.0, 1.0});

  auto b = sq.Transform(mat2x3(trans * scale * rot));
  auto b_copy = CrossSection(b);

  auto ex_b = Manifold::Extrude(b.ToPolygons(), 1.).GetMeshGL();
  Identical(Manifold::Extrude(a.ToPolygons(), 1.).GetMeshGL(), ex_b);

  // same transformations are applied in b_copy (giving same result)
  Identical(ex_b, Manifold::Extrude(b_copy.ToPolygons(), 1.).GetMeshGL());
}

TEST(CrossSection, Warp) {
  auto sq = CrossSection::Square({10., 10.});
  auto a = sq.Scale({2, 3}).Translate({4, 5});
  auto b = sq.Warp([](vec2& v) { v = v * vec2(2, 3) + vec2(4, 5); });

  EXPECT_EQ(sq.NumVert(), 4);
  EXPECT_EQ(sq.NumContour(), 1);
}

TEST(CrossSection, Decompose) {
  auto a = CrossSection::Square({2., 2.}, true) -
           CrossSection::Square({1., 1.}, true);
  auto b = a.Translate({4, 4});
  auto ab = a + b;
  auto decomp = ab.Decompose();
  auto recomp = CrossSection::BatchBoolean(decomp, OpType::Add);

  EXPECT_EQ(decomp.size(), 2);
  EXPECT_EQ(decomp[0].NumContour(), 2);
  EXPECT_EQ(decomp[1].NumContour(), 2);

  Identical(Manifold::Extrude(a.ToPolygons(), 1.).GetMeshGL(),
            Manifold::Extrude(decomp[0].ToPolygons(), 1.).GetMeshGL());
  Identical(Manifold::Extrude(b.ToPolygons(), 1.).GetMeshGL(),
            Manifold::Extrude(decomp[1].ToPolygons(), 1.).GetMeshGL());
  Identical(Manifold::Extrude(ab.ToPolygons(), 1.).GetMeshGL(),
            Manifold::Extrude(recomp.ToPolygons(), 1.).GetMeshGL());
}

// Regions that touch only at points are separate components, even when
// together they enclose a gap. Here four unit squares each touch the next at
// a corner and surround a unit-square gap.
TEST(CrossSection, DecomposePointTouchingRing) {
  auto sq = [](double x, double y) {
    return SimplePolygon{{x, y}, {x + 1, y}, {x + 1, y + 1}, {x, y + 1}};
  };
  const Polygons squares = {sq(1, 0), sq(2, 1), sq(1, 2), sq(0, 1)};

  const CrossSection direct(squares);
  std::vector<CrossSection> parts;
  for (const auto& s : squares) parts.emplace_back(s);
  const CrossSection unioned = CrossSection::BatchBoolean(parts, OpType::Add);
  const CrossSection folded = ((parts[0] + parts[1]) + parts[2]) + parts[3];

  for (const CrossSection* cs : {&direct, &unioned, &folded}) {
    EXPECT_EQ(cs->NumContour(), 4);
    EXPECT_NEAR(cs->Area(), 4.0, 1e-12);
    const auto components = cs->Decompose();
    EXPECT_EQ(components.size(), 4);
    for (const auto& c : components) {
      EXPECT_EQ(c.NumContour(), 1);
      EXPECT_NEAR(c.Area(), 1.0, 1e-12);
    }
  }
}

// 2D and 3D agree on the four-square ring: extruding it gives four separate
// cubes, not one solid torus, and slicing or projecting four cubes in the same
// ring gives four squares.
TEST(CrossSection, PointTouchingRingMatches3D) {
  auto sq = [](double x, double y) {
    return SimplePolygon{{x, y}, {x + 1, y}, {x + 1, y + 1}, {x, y + 1}};
  };
  const CrossSection ring({sq(1, 0), sq(2, 1), sq(1, 2), sq(0, 1)});
  const Manifold extruded = Manifold::Extrude(ring.ToPolygons(), 1);
  EXPECT_EQ(extruded.Decompose().size(), 4);
  EXPECT_EQ(extruded.Genus(), -3);

  std::vector<Manifold> cubes;
  for (const vec2 p : {vec2(1, 0), vec2(2, 1), vec2(1, 2), vec2(0, 1)})
    cubes.push_back(Manifold::Cube({1, 1, 1}).Translate({p.x, p.y, 0}));
  const Manifold cubeRing = Manifold::BatchBoolean(cubes, OpType::Add);
  EXPECT_EQ(cubeRing.Decompose().size(), 4);
  for (const Polygons& polys : {cubeRing.Slice(0.5), cubeRing.Project()}) {
    const CrossSection cs(polys);
    EXPECT_EQ(cs.NumContour(), 4);
    EXPECT_EQ(cs.Decompose().size(), 4);
  }
}

// Diagonal touches split the same way however many squares a checkerboard
// has.
TEST(CrossSection, DecomposeCheckerboard) {
  for (int n = 2; n <= 5; ++n) {
    Polygons squares;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        if ((i + j) % 2 == 0)
          squares.push_back({{double(i), double(j)},
                             {i + 1., double(j)},
                             {i + 1., j + 1.},
                             {double(i), j + 1.}});
    const CrossSection board(squares);
    EXPECT_EQ(board.NumContour(), squares.size()) << n << "x" << n;
    EXPECT_EQ(board.Decompose().size(), squares.size()) << n << "x" << n;
  }
}

// A hole that touches its outer contour at several points splits the region
// into separate components. Here a diamond hole touches the middle of each
// side of a square, leaving four corner triangles.
TEST(CrossSection, DecomposeHoleTouchingOuterAtSeveralPoints) {
  const CrossSection square = CrossSection::Square({2, 2});
  const CrossSection diamond(SimplePolygon{{1, 0}, {2, 1}, {1, 2}, {0, 1}});
  const CrossSection corners = square - diamond;
  EXPECT_EQ(corners.NumContour(), 4);
  EXPECT_NEAR(corners.Area(), 2.0, 1e-12);
  EXPECT_EQ(corners.Decompose().size(), 4);

  // A hole that touches its outer contour at one point stays in the same
  // component.
  const CrossSection notch =
      square - CrossSection(SimplePolygon{{1, 0}, {1.5, 1}, {0.5, 1}});
  EXPECT_EQ(notch.NumContour(), 2);
  EXPECT_EQ(notch.Decompose().size(), 1);
}

TEST(CrossSection, DecomposeNestedHoleAndIsland) {
  SimplePolygon outer = {{-5, -5}, {5, -5}, {5, 5}, {-5, 5}};
  SimplePolygon hole = {{-3, -3}, {-3, 3}, {3, 3}, {3, -3}};
  SimplePolygon island = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
  CrossSection input({outer, hole, island});

  auto components = input.Decompose();
  ASSERT_EQ(components.size(), 2);

  double totalArea = 0.0;
  size_t donutCount = 0;
  size_t islandCount = 0;
  for (const auto& component : components) {
    totalArea += component.Area();
    if (component.NumContour() == 2) {
      ++donutCount;
    } else if (component.NumContour() == 1) {
      ++islandCount;
    }
  }

  EXPECT_EQ(donutCount, 1);
  EXPECT_EQ(islandCount, 1);
  EXPECT_NEAR(totalArea, input.Area(), 1e-9);
  EXPECT_NEAR(CrossSection::BatchBoolean(components, OpType::Add).Area(),
              input.Area(), 1e-9);
}

TEST(CrossSection, DecomposeCurvedHolesAndContainmentBoundaries) {
  const CrossSection circle = CrossSection::Circle(20, {256});
  const CrossSection hole = CrossSection::Circle(4, {64});
  const CrossSection island =
      CrossSection::Circle(1, {32}) - CrossSection::Circle(0.3, {16});
  const CrossSection nested = circle - hole.Translate({-8, 0}) -
                              hole.Translate({8, 0}) +
                              island.Translate({-8, 0});
  // The inner circle fits, but its bounding box corners are outside the outer.
  const CrossSection closeRing = circle - CrossSection::Circle(17, {128});
  const CrossSection concave(SimplePolygon{{-20, -20},
                                           {20, -20},
                                           {20, 20},
                                           {6, 20},
                                           {6, -6},
                                           {-6, -6},
                                           {-6, 20},
                                           {-20, 20}});
  const CrossSection separate =
      concave - hole.Translate({-12, 0}) + CrossSection::Circle(2, {32});
  const CrossSection touching = CrossSection::Square({20, 20}, true) -
                                CrossSection::Circle(5, {64}).Translate({5, 0});
  std::vector<std::pair<CrossSection, size_t>> cases = {
      {nested, 2}, {closeRing, 1}, {separate, 2}, {touching, 1}};
  // More than 256 rings exercise the spatial index with convex containment.
  std::vector<CrossSection> grid;
  const CrossSection annulus =
      CrossSection::Circle(4, {16}) - CrossSection::Circle(1, {8});
  for (int y = 0; y < 12; ++y)
    for (int x = 0; x < 12; ++x)
      grid.push_back(annulus.Translate({10.0 * x, 10.0 * y}));
  cases.emplace_back(CrossSection::BatchBoolean(grid, OpType::Add),
                     grid.size());
  for (const auto& [shape, count] : cases) {
    for (double scale : {1.0, 1e-5}) {
      const CrossSection input = shape.Rotate(23)
                                     .Mirror({1, 2})
                                     .Scale({scale, scale})
                                     .Translate({1000 * scale, -2000 * scale});
      const auto before = input.ToPolygons();
      const auto components = input.Decompose();
      ASSERT_EQ(components.size(), count);
      size_t contours = 0, vertices = 0;
      double area = 0;
      for (const auto& component : components) {
        contours += component.NumContour();
        vertices += component.NumVert();
        area += component.Area();
      }
      EXPECT_EQ(contours, input.NumContour());
      EXPECT_EQ(vertices, input.NumVert());
      EXPECT_NEAR(area, input.Area(), 1e-8 * scale * scale);
      EXPECT_EQ(input.ToPolygons(), before);
      const auto recomposed =
          CrossSection::BatchBoolean(components, OpType::Add);
      EXPECT_NEAR((recomposed - input).Area(), 0.0, 1e-8 * scale * scale);
      EXPECT_NEAR((input - recomposed).Area(), 0.0, 1e-8 * scale * scale);
    }
  }
}

TEST(CrossSection, WarpAffineMatchesScaleTranslate) {
  CrossSection sq = CrossSection::Square({10, 10}, true);
  CrossSection scaled = sq.Scale({2, 3}).Translate({5, -1});
  CrossSection warped =
      sq.Warp([](vec2& v) { v = {2 * v.x + 5, 3 * v.y - 1}; });
  EXPECT_EQ(warped.NumVert(), scaled.NumVert());
  EXPECT_NEAR(warped.Area(), scaled.Area(), 1e-6);
  EXPECT_NEAR(warped.Bounds().min.x, scaled.Bounds().min.x, 1e-6);
}

TEST(CrossSection, ShearTransformPreservesArea) {
  CrossSection sq = CrossSection::Square({10, 10}, true);
  CrossSection sheared = sq.Transform(mat2x3({1, 0}, {0.5, 1}, {0, 0}));
  CrossSection warped = sq.Warp([](vec2& v) { v.x += 0.5 * v.y; });
  EXPECT_NEAR(sheared.Area(), 100.0, 1e-6);  // shear preserves area
  EXPECT_NEAR(sheared.Area(), warped.Area(), 1e-6);
}

TEST(CrossSection, InformationPreservesDeferredTransforms) {
  const CrossSection source = CrossSection::Square({1, 1});
  const Polygons expected = source.ToPolygons();
  // At this magnitude, applying the translation to individual vertices loses
  // the unit square. Information queries should leave the two translations
  // available for cancellation before any vertex coordinates are evaluated.
  const double offset = std::ldexp(1.0, 54);
  for (int query = 0; query < 3; ++query) {
    SCOPED_TRACE(query);
    CrossSection translated = source.Translate({offset, offset});
    if (query == 0) {
      EXPECT_EQ(translated.NumVert(), 4u);
    } else if (query == 1) {
      EXPECT_EQ(translated.NumContour(), 1u);
    } else {
      EXPECT_FALSE(translated.IsEmpty());
    }
    const CrossSection restored = translated.Translate({-offset, -offset});
    EXPECT_EQ(restored.ToPolygons(), expected);
    EXPECT_DOUBLE_EQ(restored.Area(), 1.0);
  }
}

TEST(CrossSection, InformationMatchesTransformedContours) {
  const std::vector<CrossSection> sources{
      CrossSection(), CrossSection::Square({1, 1}),
      CrossSection::Square({4, 4}, true) - CrossSection::Square({2, 2}, true),
      CrossSection::Square({1, 1}) +
          CrossSection::Square({1, 1}).Translate({3, 0})};
  const std::vector<mat2x3> transforms{
      mat2x3(la::identity), mat2x3({-2, 0}, {0, 3}, {5, -7}),
      mat2x3({1, 0}, {0.5, 1}, {-3, 2}), mat2x3({0, 0}, {0, 3}, {5, -7}),
      mat2x3({0, 0}, {0, 0}, {5, -7})};
  for (const CrossSection& source : sources) {
    for (const mat2x3& transform : transforms) {
      const CrossSection section = source.Transform(transform);
      const Polygons expected = source.Transform(transform).ToPolygons();
      size_t vertices = 0;
      for (const SimplePolygon& contour : expected) vertices += contour.size();
      EXPECT_EQ(section.NumVert(), vertices);
      EXPECT_EQ(section.NumContour(), expected.size());
      EXPECT_EQ(section.IsEmpty(), expected.empty());
      EXPECT_EQ(section.ToPolygons(), expected);
    }
  }
}

// Native-only: the WASM build is single-threaded (no pthread), so std::thread
// construction throws, which aborts under -fno-exceptions.
#if !defined(__EMSCRIPTEN__) && !defined(MANIFOLD_NO_THREADS)
TEST(CrossSection, ConcurrentConstAccessorsAreRaceFree) {
  // Meaningful under TSan (the upstream continuous-fuzz lane builds with it):
  // 16 threads materialize the lazy transform and read const accessors.
  const CrossSection cs = CrossSection::Circle(10, {64}).Translate({1e6, -1e6});
  std::array<double, 16> results{};
  std::vector<std::thread> threads;
  for (int i = 0; i < 16; ++i) {
    threads.emplace_back(
        [&, i] { results[i] = cs.Area() + cs.Bounds().Size().x; });
  }
  for (auto& t : threads) t.join();
  for (double r : results) EXPECT_EQ(r, results[0]);
}

TEST(CrossSection, ConcurrentInformationAndMaterialization) {
  const CrossSection cs =
      CrossSection::Circle(10, {1024}).Scale({-2, 3}).Translate({5, -7});
  std::array<size_t, 16> results{};
  std::vector<std::thread> threads;
  std::atomic<bool> start{false};
  for (int i = 0; i < 16; ++i) {
    threads.emplace_back([&, i] {
      while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
      if (i % 4 == 0) {
        results[i] = cs.NumVert();
      } else if (i % 4 == 1) {
        results[i] = cs.NumContour();
      } else if (i % 4 == 2) {
        results[i] = cs.IsEmpty();
      } else {
        results[i] = cs.ToPolygons().front().size();
      }
    });
  }
  start.store(true, std::memory_order_release);
  for (auto& thread : threads) thread.join();
  for (int i = 0; i < 16; ++i) {
    const size_t expected = i % 4 == 1 ? 1 : i % 4 == 2 ? 0 : 1024;
    EXPECT_EQ(results[i], expected);
  }
  const Rect bounds = cs.Bounds();
  EXPECT_EQ(bounds.min, vec2(-15, -37));
  EXPECT_EQ(bounds.max, vec2(25, 23));
}
#endif

TEST(CrossSection, PublicRoundOffsetRoundTripsMismatchCount) {
  const int segments = 420;
  CrossSection square = CrossSection::Square({20, 20}, true);

  CrossSection rounded =
      square.Offset(5.0, CrossSection::JoinType::Round, 2.0, {segments});

  EXPECT_EQ(rounded.NumVert(), segments + 4);
}

TEST(CrossSection, OffsetRoundNonFiniteAndHugeDelta) {
  // Round offset derives its default segment count from |delta| via
  // CircularQuality::SegmentsFor, whose internal 2*pi*r/edge -> int conversion
  // would be undefined for non-finite or very large radii; it is guarded at the
  // source (double, not int, intermediate). Non-finite delta is rejected by
  // Offset (empty); huge finite delta still yields a finite bounded result.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  CrossSection square = CrossSection::Square({10, 10}, true);

  EXPECT_EQ(square.Offset(nan, CrossSection::JoinType::Round).NumVert(), 0u);
  EXPECT_EQ(square.Offset(inf, CrossSection::JoinType::Round).NumVert(), 0u);

  CrossSection huge = square.Offset(1e9, CrossSection::JoinType::Round);
  EXPECT_GT(huge.NumVert(), 0u);
  for (const SimplePolygon& ring : huge.ToPolygons())
    for (const vec2& v : ring) {
      EXPECT_TRUE(la::all(la::isfinite(v)));
    }
}

TEST(CrossSection, OffsetDoesNotInflateToleranceDownstream) {
  // A Round offset must not fold its round-join faceting sagitta into
  // tol: that would silently over-merge features finer than the sagitta
  // in the next boolean. The offset output must behave like a fresh
  // reconstruction of the same paths.
  CrossSection sq = CrossSection::Square({100, 100}, true);
  CrossSection rounded = sq.Offset(50.0, CrossSection::JoinType::Round);
  CrossSection fresh(rounded.ToPolygons());  // same geometry, fresh tolerance
  // A thin sliver (~7.5 area) far below the faceting sagitta (~0.19); folding
  // that sagitta into tol on `rounded` would over-merge it, diverging
  // from fresh.
  CrossSection slivR = rounded - rounded.Scale({0.9999, 0.9999});
  CrossSection slivF = fresh - fresh.Scale({0.9999, 0.9999});
  ASSERT_GT(slivF.Area(), 1.0);  // the sliver is a real feature
  EXPECT_NEAR(slivR.Area(), slivF.Area(), 1e-6);
  EXPECT_EQ(slivR.NumVert(), slivF.NumVert());
}

TEST(CrossSection, OffsetConcaveCornerLeavesNoHoleOrIsland) {
  // Concave corners v0 and v2 on either side of convex v1, 0.022 and 0.008
  // away. Without v0 in the offset ring, the chord from v0's endPrev to its
  // startNext crosses v1's join and leaves a region of winding 0: a hole in
  // the dilated sliver, and an island when the sliver is a hole of an inset
  // plate. Round joins show this with 12 segments (the default for delta 1.5)
  // but not with 16 or more, so pin the count; Bevel joins show it at any
  // count, with a hole of area 0.41 that reaches within 0.17 of the input.
  const SimplePolygon sliver = {{0.606049, 4.873517},    {0.616137, 4.853595},
                                {0.622306, 4.859088},    {2.636269, 3.005457},
                                {-14.543714, 19.047682}, {-15.1632, 18.254622}};
  const CrossSection cs(sliver);
  const CrossSection plate = CrossSection::Square({100, 100}, true) - cs;
  // 1.43574 from the input; its projection lies on edge v5-v0
  const vec2 nearEdge = {-0.56, 3.98};
  for (auto jt :
       {CrossSection::JoinType::Round, CrossSection::JoinType::Bevel}) {
    const CrossSection grown = cs.Offset(1.5, jt, 2, {12});
    EXPECT_EQ(grown.NumContour(), 1u) << "join " << static_cast<int>(jt);
    EXPECT_EQ(grown.WindingNumber({nearEdge})[0], 1)
        << "join " << static_cast<int>(jt);
    EXPECT_EQ(grown.Offset(-1.5, jt, 2, {12}).Decompose().size(), 1u)
        << "join " << static_cast<int>(jt);
    const CrossSection inset = plate.Offset(-1.5, jt, 2, {12});
    EXPECT_EQ(inset.NumContour(), 2u) << "join " << static_cast<int>(jt);
    EXPECT_EQ(inset.Decompose().size(), 1u) << "join " << static_cast<int>(jt);
    EXPECT_EQ(inset.WindingNumber({nearEdge})[0], 0)
        << "join " << static_cast<int>(jt);
  }
}

TEST(CrossSection, OffsetCrossingAtExactCollapse) {
  // Squares with sides of exactly 10 and 106 and inradii 5 and 53, rotated
  // so that the bounding-box collapse check leaves them to the offset. At
  // the inradius the corners' crossings coincide; rounded apart, they must
  // not leave a contour that a later offset regrows.
  const auto round = CrossSection::JoinType::Round;
  const CrossSection small(SimplePolygon{{1, -7}, {7, 1}, {-1, 7}, {-7, -1}});
  const CrossSection big(
      SimplePolygon{{-17, -73}, {73, -17}, {17, 73}, {-73, 17}});
  for (const auto& [square, r] :
       {std::pair{small, 5.0}, std::pair{big, 53.0}}) {
    const CrossSection gone = square.Offset(-r, round, 2, {12});
    EXPECT_TRUE(gone.IsEmpty()) << r;
    EXPECT_TRUE(gone.Offset(1, round, 2, {12}).IsEmpty()) << r;
    EXPECT_TRUE(square.Offset(-r * (1 + 1e-6), round, 2, {12}).IsEmpty()) << r;
    // just short of the inradius: a square of side 2e-6 * r remains
    const CrossSection rest = square.Offset(-r * (1 - 1e-6), round, 2, {12});
    EXPECT_EQ(rest.NumContour(), 1u) << r;
    EXPECT_NEAR(rest.Area(), 4e-12 * r * r, 1e-13 * r * r) << r;
  }
}

TEST(CrossSection, OffsetIgnoresCollapsedDistantContour) {
  // A contour the offset erases must not raise the tolerance for the rest
  // (one that survives does). A strip 2e-5 wide remains of the body.
  const CrossSection body = CrossSection::Square({4, 2}, true);
  const CrossSection distant =
      CrossSection::Square({0.5, 0.5}, true).Translate({1e8, -1e8});
  const CrossSection combined = body + distant;
  ASSERT_EQ(combined.NumContour(), 2u);
  const CrossSection inset = combined.Offset(-0.99999);
  EXPECT_EQ(inset.NumContour(), 1u);
  EXPECT_NEAR(inset.Area(), 4.00004e-5, 1e-10);
}

TEST(CrossSection, OffsetTinyInsetWithHugeMiterLimit) {
  // The miter limit must not overflow the offset's rounding scale, and only
  // bounds Miter joins. The exact inset is a 64-gon of circumradius 1e-3 with
  // sides of 9.8e-5, just below the precision of 1e-4 at 1e8. Every second
  // corner joins the one before it, so the result is a 32-gon.
  const CrossSection circle =
      CrossSection::Circle(2, {64}).Translate({1e8, -1e8});
  const double delta = -1.999 * std::cos(kPi / 64);
  for (auto jt :
       {CrossSection::JoinType::Round, CrossSection::JoinType::Miter,
        CrossSection::JoinType::Square, CrossSection::JoinType::Bevel}) {
    const CrossSection inset = circle.Offset(delta, jt, 2);
    EXPECT_EQ(inset.NumContour(), 1u) << "join " << static_cast<int>(jt);
    for (double limit : {1e5, std::numeric_limits<double>::max()}) {
      const CrossSection large = circle.Offset(delta, jt, limit);
      EXPECT_EQ(large.NumContour(), 1u)
          << "join " << static_cast<int>(jt) << " limit " << limit;
      EXPECT_NEAR(large.Area(), inset.Area(), 1e-9)
          << "join " << static_cast<int>(jt) << " limit " << limit;
    }
  }
}

TEST(CrossSection, OffsetKeepsTinyInsetFarFromOrigin) {
  // The inset leaves a 64-gon of circumradius ~0.001, with sides of 9.8e-5.
  // At 1e8 from the origin the sides are just below the precision of 1e-4,
  // and the polygon is twenty times the precision across: it stays. Every
  // second corner joins the one before it there, and a 32-gon has 0.48% less
  // area.
  const CrossSection circle = CrossSection::Circle(1, {64});
  const double inset = -0.999 * std::cos(kPi / 64);
  for (const vec2 at : {vec2(0, 0), vec2(1e8, -1e8)}) {
    const CrossSection result = circle.Translate(at).Offset(inset);
    EXPECT_EQ(result.NumContour(), 1u) << at.x;
    EXPECT_NEAR(result.Area(), 3.13655e-6, at.x == 0 ? 1e-9 : 2e-8) << at.x;
    EXPECT_GE(result.NumVert(), 32u) << at.x;
  }
}

// A square with a bump 1e-9 high at one corner. Moved to 1e4, the bump's
// edge is shorter than the offset's tolerance, and its own direction points
// away from both of its neighbors' normals. The offset must take its direction
// from the neighbors: its own would put a join 0.18 outside the offset of the
// square.
TEST(CrossSection, OffsetShortEdgeDirection) {
  const double d = 1e-9;
  const CrossSection bumped(
      SimplePolygon{{0, 0}, {10, 0}, {10, 10}, {10 + d, 10 + d}, {0, 10}});
  ASSERT_EQ(bumped.NumVert(), 5u);
  const CrossSection out = bumped.Translate({1e4, 1e4})
                               .Offset(1, CrossSection::JoinType::Miter)
                               .Translate({-1e4, -1e4});
  EXPECT_EQ(out.NumContour(), 1u);
  EXPECT_NEAR(out.Bounds().max.x, 11, 1e-6);
  EXPECT_NEAR(out.Bounds().max.y, 11, 1e-6);
  // The corner is cut where the normal is halfway between the two sides'.
  const double cut = (std::sqrt(2.0) - 1) * (std::sqrt(2.0) - 1);
  EXPECT_NEAR(out.Area(), 144 - cut, 1e-6);
}

TEST(CrossSection, OffsetKeepsThinRemainderFarFromOrigin) {
  // The crossings on opposite sides of a thin remainder are not adjacent, so
  // the fill merges them once the remainder is about one cleanup length
  // wide (1.8e-4 here). At three tolerances it must survive, with an area
  // close to the exact inset's; three-point joins return 1.5 times that.
  const double a = 175;
  const CrossSection rhombus(SimplePolygon{{a, 0}, {0, 1}, {-a, 0}, {0, -1}});
  const double inradius = a / std::hypot(a, 1.0);
  const double k = 2.77e-4;  // the remainder is the rhombus scaled by k
  const CrossSection inset =
      rhombus.Translate({1e8, -1e8}).Offset(-inradius * (1 - k));
  EXPECT_EQ(inset.NumContour(), 1u);
  EXPECT_NEAR(inset.Area(), 2 * a * k * k, 0.2 * 2 * a * k * k);
}

TEST(CrossSection, OffsetKeepsShrinkingHoleInLargePlate) {
  // A triangular hole of inradius 0.5 in a plate 2000 wide, shrunk to
  // inradius 3e-9, three times the plate's precision. Its center is further
  // than two lengths from its outline, so it stays open.
  const CrossSection plate =
      CrossSection::Square({2000, 2000}, true) - CrossSection::Circle(1, {3});
  const CrossSection result =
      plate.Offset(0.5 * (1 - 6e-9), CrossSection::JoinType::Bevel);
  EXPECT_EQ(result.NumContour(), 2u);
  EXPECT_EQ(result.WindingNumber({{0, 0}})[0], 0);
}

TEST(CrossSection, PublicOffsetSquareInsetCapStaysOnSolidSide) {
  SimplePolygon L = {{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}};

  CrossSection out(L);
  out = out.Offset(-0.25, CrossSection::JoinType::Square);

  for (const SimplePolygon& ring : out.ToPolygons()) {
    for (const vec2& v : ring) {
      const bool inNotch = v.x > 1.0 && v.x < 2.0 && v.y > 1.0 && v.y < 2.0;
      EXPECT_FALSE(inNotch) << "cap vertex (" << v.x << ", " << v.y
                            << ") is in the removed notch";
    }
  }
  EXPECT_LT(out.Area(), 1.35);
}

TEST(CrossSection, HullDegenerateInputIsEmpty) {
  // Collinear/coincident points have no 2D hull: empty, not a degenerate
  // 2-vertex zero-area contour that would extrude to an invalid solid.
  EXPECT_TRUE(
      CrossSection::Hull(SimplePolygon{{0, 0}, {1, 1}, {2, 2}}).IsEmpty());
  EXPECT_TRUE(
      CrossSection::Hull(SimplePolygon{{5, 5}, {5, 5}, {5, 5}}).IsEmpty());
  EXPECT_TRUE(CrossSection::Hull(SimplePolygon{{0, 0}, {1, 1}}).IsEmpty());
}

TEST(CrossSection, HullRawContoursPreservesInput) {
  const Polygons contours = {
      {}, {{4, 3}, {0, 0}, {2, 1}, {0, 0}}, {}, {{0, 3}, {4, 0}, {2, 2}}};
  const Polygons original = contours;
  const CrossSection hull = CrossSection::Hull(contours);
  EXPECT_EQ(hull.NumVert(), 4);
  EXPECT_DOUBLE_EQ(hull.Area(), 12.0);
  EXPECT_EQ(
      hull.ToPolygons(),
      CrossSection::Hull(
          SimplePolygon{{4, 3}, {0, 0}, {2, 1}, {0, 0}, {0, 3}, {4, 0}, {2, 2}})
          .ToPolygons());
  EXPECT_EQ(contours, original);

  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const Polygons& degenerate :
       {Polygons{}, Polygons{{}, {}}, Polygons{{{0, 0}}, {{1, 1}}},
        Polygons{{{0, 0}, {2, 2}}, {}, {{1, 1}, {0, 0}}},
        Polygons{{{0, 0}, {1, 0}}, {{nan, 1}}}}) {
    EXPECT_TRUE(CrossSection::Hull(degenerate).IsEmpty());
  }
}

TEST(CrossSection, TransformNonFiniteIsNoOp) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  CrossSection sq = CrossSection::Square({10, 10}, true);
  CrossSection t = sq.Transform(mat2x3({nan, 0}, {0, 1}, {0, 0}));
  EXPECT_NEAR(t.Area(), sq.Area(), 1e-9);  // garbage transform -> no-op
  EXPECT_TRUE(std::isfinite(t.Bounds().Size().x));
  EXPECT_TRUE(
      CrossSection::Hull(SimplePolygon{{0, 0}, {1, 0}, {nan, 1}}).IsEmpty());
}

TEST(CrossSection, SquareDegenerateDimIsEmpty) {
  // boolean2 returns empty for zero-extent inputs (clipper2 emits degenerate
  // contours here); pin the intended behavior.
  EXPECT_TRUE(CrossSection::Square({5, 0}, true).IsEmpty());
  EXPECT_TRUE(CrossSection::Square({0, 5}, false).IsEmpty());
  EXPECT_TRUE(CrossSection::Circle(0.0).IsEmpty());
  EXPECT_TRUE(CrossSection::BatchBoolean({}, OpType::Add).IsEmpty());
}

TEST(CrossSection, Hull) {
  auto circ = CrossSection::Circle(10, {360});
  auto circs = std::vector<CrossSection>{circ, circ.Translate({0, 30}),
                                         circ.Translate({30, 0})};
  auto circ_tri = CrossSection::Hull(circs);
  auto centres = SimplePolygon{{0, 0}, {0, 30}, {30, 0}, {15, 5}};
  auto tri = CrossSection::Hull(centres);

  if (options.exportModels) {
    auto circ_tri_ex = Manifold::Extrude(circ_tri.ToPolygons(), 10);
    WriteTestOBJ("cross_section_hull_circ_tri.obj", circ_tri_ex);
  }

  auto circ_area = circ.Area();
  EXPECT_FLOAT_EQ(circ_area, (circ - circ.Scale({0.8, 0.8})).Hull().Area());
  EXPECT_FLOAT_EQ(
      circ_area * 2.5,
      (CrossSection::BatchBoolean(circs, OpType::Add) - tri).Area());
}

TEST(CrossSection, HullError) {
  auto rounded_rectangle = [](double x, double y, double radius, int segments) {
    auto circ = CrossSection::Circle(radius, {segments});
    std::vector<CrossSection> vl{};
    vl.push_back(circ.Translate(vec2{radius, radius}));
    vl.push_back(circ.Translate(vec2{x - radius, radius}));
    vl.push_back(circ.Translate(vec2{x - radius, y - radius}));
    vl.push_back(circ.Translate(vec2{radius, y - radius}));
    return CrossSection::Hull(vl);
  };
  auto rr = rounded_rectangle(51, 36, 9.0, 36);

  auto rr_area = rr.Area();
  auto rr_verts = rr.NumVert();
  EXPECT_FLOAT_EQ(rr_area, 1765.1790375559026);
  EXPECT_FLOAT_EQ(rr_verts, 40);
}

TEST(CrossSection, HullRetainsSmallNonzeroTurns) {
  for (double scale : {1e-90, 1e-6, 1.0, 1e6, 1e90}) {
    SCOPED_TRACE(scale);
    const SimplePolygon points = {
        {scale, scale}, {0, 0},     {scale / 2, scale / 2},
        {0, scale},     {scale, 0}, {0, 0}};
    const SimplePolygon original = points;
    const Polygons expected = {
        {{0, 0}, {scale, 0}, {scale, scale}, {0, scale}}};
    const CrossSection hull = CrossSection::Hull(points);
    EXPECT_EQ(hull.ToPolygons(), expected);
    EXPECT_EQ(hull.Hull().ToPolygons(), expected);
    EXPECT_EQ(CrossSection::Hull(Polygons{points}).ToPolygons(), expected);
    EXPECT_EQ(CrossSection::Hull(std::vector<CrossSection>{hull}).ToPolygons(),
              expected);
    EXPECT_EQ(points, original);
  }
  for (double value : {std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
    EXPECT_TRUE(CrossSection::Hull(SimplePolygon{{0, 0}, {1, 0}, {value, 1}})
                    .IsEmpty());
  }
}

TEST(CrossSection, BatchBoolean) {
  CrossSection square = CrossSection::Square({100, 100});
  CrossSection circle1 = CrossSection::Circle(30, {30}).Translate({-10, 30});
  CrossSection circle2 = CrossSection::Circle(20, {30}).Translate({110, 20});
  CrossSection circle3 = CrossSection::Circle(40, {30}).Translate({50, 110});

  CrossSection intersect = CrossSection::BatchBoolean(
      {square, circle1, circle2, circle3}, OpType::Intersect);

  EXPECT_FLOAT_EQ(intersect.Area(), 0);
  EXPECT_FLOAT_EQ(intersect.NumVert(), 0);

  CrossSection add = CrossSection::BatchBoolean(
      {square, circle1, circle2, circle3}, OpType::Add);

  CrossSection subtract = CrossSection::BatchBoolean(
      {square, circle1, circle2, circle3}, OpType::Subtract);

  EXPECT_FLOAT_EQ(add.Area(), 16278.637002);
  EXPECT_FLOAT_EQ(add.NumVert(), 66);

  EXPECT_FLOAT_EQ(subtract.Area(), 7234.478452);
  EXPECT_FLOAT_EQ(subtract.NumVert(), 42);
}

TEST(CrossSection, BatchIntersectionEmptyOperands) {
  const auto circle = CrossSection::Circle(10, {256});
  for (int emptyAt : {0, 1, 4, 7}) {
    std::vector<CrossSection> sections(8, circle);
    sections[emptyAt] = CrossSection();
    std::vector<Polygons> originals;
    for (const auto& section : sections)
      originals.push_back(section.ToPolygons());

    const auto result = CrossSection::BatchBoolean(sections, OpType::Intersect);
    EXPECT_TRUE(result.IsEmpty());
    EXPECT_EQ(result.NumContour(), 0);
    EXPECT_EQ(result.NumVert(), 0);
    EXPECT_EQ(result.Area(), 0);
    for (size_t i = 0; i < sections.size(); ++i)
      EXPECT_EQ(sections[i].ToPolygons(), originals[i]);
  }
}

TEST(CrossSection, BatchIntersectionDisjointPrefix) {
  std::vector<CrossSection> sections = {
      CrossSection::Square({1, 1}),
      CrossSection::Square({1, 1}).Translate({2, 0})};
  for (int i = 0; i < 30; ++i)
    sections.push_back(CrossSection::Circle(10, {256}));
  const auto result = CrossSection::BatchBoolean(sections, OpType::Intersect);
  EXPECT_TRUE(result.IsEmpty());
  EXPECT_EQ(result.Area(), 0);
  EXPECT_EQ(result.NumVert(), 0);
}

TEST(CrossSection, IntersectionSeparatedBounds) {
  const auto circle = CrossSection::Circle(10, {512});
  const auto original = circle.ToPolygons();
  for (const vec2 shift :
       {vec2{21, 0}, vec2{-21, 0}, vec2{0, 21}, vec2{0, -21}}) {
    const auto other = circle.Scale({-1, 1}).Rotate(23).Translate(shift);
    const auto otherOriginal = other.ToPolygons();
    EXPECT_TRUE((circle ^ other).IsEmpty());
    EXPECT_TRUE((other ^ circle).IsEmpty());
    EXPECT_TRUE(CrossSection::BatchBoolean({circle, other}, OpType::Intersect)
                    .IsEmpty());
    EXPECT_EQ(circle.ToPolygons(), original);
    EXPECT_EQ(other.ToPolygons(), otherOriginal);
  }
}

TEST(CrossSection, IntersectionBoundsRetainOverlaps) {
  const auto square = CrossSection::Square({2, 2});
  for (const double overlap : {0.0, 1e-8, 1.0, 2.0}) {
    const auto other = square.Translate({2 - overlap, 0});
    EXPECT_NEAR((square ^ other).Area(), 2 * overlap, 1e-13);
    EXPECT_NEAR((other ^ square).Area(), 2 * overlap, 1e-13);
  }
  EXPECT_TRUE((square ^ square.Translate({2, 2})).IsEmpty());

  const auto ring = CrossSection::Square({10, 10}) -
                    CrossSection::Square({6, 6}).Translate({2, 2});
  const auto inHole = square.Translate({4, 4});
  EXPECT_TRUE((ring ^ inHole).IsEmpty());
  EXPECT_TRUE((inHole ^ ring).IsEmpty());
  const auto inSolid = CrossSection::Square({1, 1});
  EXPECT_EQ((ring ^ inSolid).Area(), 1);
  EXPECT_EQ((inSolid ^ ring).Area(), 1);
}

// A 3x3 grid of unit squares, each with a centered 0.5 x 0.5 hole, and a unit
// square clip over the corner of the cell at the origin. The clip covers a
// quarter of that cell's hole and is at least 0.5 from the other eight cells.
TEST(CrossSection, BooleanContoursOutsideOtherBounds) {
  Polygons cells;
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      const vec2 o(2.0 * x, 2.0 * y);
      cells.push_back({o, o + vec2(1, 0), o + vec2(1, 1), o + vec2(0, 1)});
      cells.push_back({o + vec2(0.25, 0.25), o + vec2(0.25, 0.75),
                       o + vec2(0.75, 0.75), o + vec2(0.75, 0.25)});
    }
  }
  const CrossSection grid(cells);
  ASSERT_EQ(grid.NumContour(), 18);
  ASSERT_DOUBLE_EQ(grid.Area(), 6.75);
  const auto clip = CrossSection::Square({1, 1}).Translate({0.5, 0.5});
  const double overlap = 0.25 - 0.0625;

  const auto difference = grid - clip;
  EXPECT_DOUBLE_EQ(difference.Area(), 6.75 - overlap);
  // The clipped cell's hole opens into the notch, leaving one contour.
  EXPECT_EQ(difference.NumContour(), 17);
  const auto sum = grid + clip;
  EXPECT_DOUBLE_EQ(sum.Area(), 6.75 + 1 - overlap);
  EXPECT_EQ(sum.NumContour(), 18);
  const auto product = grid ^ clip;
  EXPECT_DOUBLE_EQ(product.Area(), overlap);
  EXPECT_EQ(product.NumContour(), 1);

  EXPECT_DOUBLE_EQ((clip - grid).Area(), 1 - overlap);
  EXPECT_EQ((clip - grid).NumContour(), 2);
  EXPECT_DOUBLE_EQ((clip + grid).Area(), sum.Area());
  EXPECT_EQ((clip + grid).NumContour(), 18);
  EXPECT_DOUBLE_EQ((clip ^ grid).Area(), overlap);

  const auto far = CrossSection::Square({1, 1}).Translate({10, 10});
  const auto batchDifference =
      CrossSection::BatchBoolean({grid, clip, far}, OpType::Subtract);
  EXPECT_DOUBLE_EQ(batchDifference.Area(), difference.Area());
  EXPECT_EQ(batchDifference.NumContour(), 17);
  EXPECT_EQ((grid - far).NumContour(), 18);
  EXPECT_DOUBLE_EQ((grid - far).Area(), 6.75);
  EXPECT_TRUE((grid ^ far).IsEmpty());
  const auto batchSum =
      CrossSection::BatchBoolean({grid, clip, far}, OpType::Add);
  EXPECT_DOUBLE_EQ(batchSum.Area(), sum.Area() + 1);
  EXPECT_EQ(batchSum.NumContour(), 19);
  EXPECT_DOUBLE_EQ((grid + far).Area(), 7.75);
  EXPECT_EQ((grid + far).NumContour(), 19);
}

// A square whose edge touches the ring's outer edge, or lies 1e-12 from it,
// less than eps, merges with the ring.
TEST(CrossSection, BooleanContoursTouchingOtherBounds) {
  const auto square = CrossSection::Square({1, 1});
  const auto ring = CrossSection::Square({3, 3}) -
                    CrossSection::Square({1, 1}).Translate({1, 1});
  for (const double gap : {0.0, 1e-12}) {
    const auto right = square.Translate({3 + gap, 1});
    EXPECT_NEAR((ring + right).Area(), 9, 1e-9);
    EXPECT_EQ((ring + right).NumContour(), 2);
    EXPECT_NEAR((right + ring).Area(), 9, 1e-9);
    EXPECT_EQ((right + ring).NumContour(), 2);
    EXPECT_NEAR((ring - right).Area(), 8, 1e-9);
    EXPECT_EQ((ring - right).NumContour(), 2);
    EXPECT_TRUE((ring ^ right).IsEmpty());
  }
}

// Scaling a square to zero height, or to a height below eps, flattens its
// contour. Booleans remove the flattened contour even when it lies far from the
// other operand.
TEST(CrossSection, BooleanCollapsedContoursOutsideOtherBounds) {
  const auto far = CrossSection::Square({1, 1}).Translate({5, 5});
  for (const double height : {0.0, 1e-12}) {
    const auto collapsed = CrossSection::Square({1, 1}).Scale({1, height});
    for (const auto& result :
         {collapsed + far, far + collapsed, far - collapsed}) {
      EXPECT_EQ(result.NumContour(), 1);
      EXPECT_DOUBLE_EQ(result.Area(), 1);
    }
    EXPECT_TRUE((collapsed - far).IsEmpty());
    EXPECT_TRUE((collapsed ^ far).IsEmpty());
  }
}

namespace {
// A 10 x 10 square with a spike 5 long and 1e-8 wide on its right side.
CrossSection SpikedSquare() {
  const double w = 1e-8;
  return CrossSection(Polygons{{{0, 0},
                                {10, 0},
                                {10, 5 - w / 2},
                                {15, 5},
                                {10, 5 + w / 2},
                                {10, 10},
                                {0, 10}}});
}

// The largest x of the vertices of `cs` with x below `below`.
double MaxXBelow(const CrossSection& cs, double below) {
  double maxX = -std::numeric_limits<double>::infinity();
  for (const auto& contour : cs.ToPolygons())
    for (const vec2& v : contour)
      if (v.x < below) maxX = std::max(maxX, v.x);
  return maxX;
}

// How many pairs of edges of the contours properly cross.
int CountProperCrossings(const Polygons& polys) {
  std::vector<std::pair<vec2, vec2>> edges;
  for (const auto& contour : polys)
    for (size_t i = 0; i < contour.size(); ++i)
      edges.push_back({contour[i], contour[(i + 1) % contour.size()]});
  const auto side = [](const std::pair<vec2, vec2>& e, vec2 p) {
    const double area = la::cross(e.second - e.first, p - e.first);
    return (area > 0) - (area < 0);
  };
  int crossings = 0;
  for (size_t i = 0; i < edges.size(); ++i)
    for (size_t j = i + 1; j < edges.size(); ++j)
      if (side(edges[i], edges[j].first) * side(edges[i], edges[j].second) <
              0 &&
          side(edges[j], edges[i].first) * side(edges[j], edges[i].second) < 0)
        ++crossings;
  return crossings;
}
}  // namespace

// A Boolean with a square at 1e4 removes the spike, which is 1e-8 wide, the
// precision of that operation, whether or not the square is near the spiked
// square. The spiked square was cleaned at a far smaller length, so the
// Boolean arranges it and does not copy it. For a contour that it copies, see
// BooleanCopiesCleanContour.
TEST(CrossSection, BooleanRemovesFeaturesThinnerThanEps) {
  const CrossSection spiked = SpikedSquare();
  ASSERT_EQ(MaxXBelow(spiked, 100), 15);
  const auto far = CrossSection::Square({1, 1}).Translate({1e4, 1e4});
  EXPECT_EQ(MaxXBelow(spiked + far, 100), 10);
  EXPECT_EQ(MaxXBelow(far + spiked, 100), 10);
  EXPECT_EQ(MaxXBelow(spiked - far, 100), 10);
  EXPECT_EQ(
      MaxXBelow(CrossSection::BatchBoolean({spiked, far}, OpType::Add), 100),
      10);
  // A triangle of the same scale that is not near the spike either, but whose
  // box holds the spiked square, so that all of it is arranged.
  const CrossSection wide(SimplePolygon{{5, 100}, {100, 5}, {10001, 10001}});
  EXPECT_EQ(MaxXBelow(spiked + wide, 100), 10);
  const auto inner = CrossSection::Square({1, 1}).Translate({2, 2});
  EXPECT_EQ(MaxXBelow((spiked + far) + inner, 100), 10);
  const auto sum = spiked + far;
  EXPECT_EQ((sum ^ sum).Area(), sum.Area());
  EXPECT_EQ((sum + sum).Area(), sum.Area());
}

// The two contours of `a` are 3e-9 apart, which is far at their own scale. The
// triangle reaches 1e4, so the sum joins features that are 1e-8 apart. It must
// do so for both contours of `a`, though only one of them is near the
// triangle: otherwise the one that the cleanup moves crosses the other.
TEST(CrossSection, BooleanCleansFarContours) {
  const CrossSection a(Polygons{{{-5, -5}, {0, 0}, {-5, 5}},
                                {{-1, -1 - 3e-9},
                                 {10, -8},
                                 {10, 8},
                                 {-1, 1 + 3e-9},
                                 {-4e-9, 7e-9},
                                 {3e-9, 0}}});
  ASSERT_EQ(a.NumContour(), 2);
  const CrossSection b(SimplePolygon{{10, 8}, {1e4, 8}, {1e4, 1e4}});
  for (const CrossSection& sum : {a + b, b + a}) {
    EXPECT_EQ(CountProperCrossings(sum.ToPolygons()), 0);
    EXPECT_NEAR(sum.Area(), a.Area() + b.Area(), 1e-6);
    EXPECT_EQ(CountProperCrossings((sum + b.Translate({0, 1e4})).ToPolygons()),
              0);
  }
}

// A Boolean copies a contour that is far from the other operand if it was
// cleaned at half the operation's length or more. The spike is 1.2e-11 wide,
// which is 1.5 times the length that the spiked square was cleaned at and 0.75
// of this operation's. Both squares are of the same power of two in size, so
// the sum with the far square copies the spiked one, spike included. Within
// the length either result is valid: this pins the rule of the copy, not the
// spike.
TEST(CrossSection, BooleanCopiesCleanContour) {
  const double w = 1.2e-11;
  const CrossSection spiked(SimplePolygon{{0, 0},
                                          {5, 0},
                                          {5, 2.5 - w / 2},
                                          {8.1, 2.5},
                                          {5, 2.5 + w / 2},
                                          {5, 5},
                                          {0, 5}});
  ASSERT_EQ(MaxXBelow(spiked, 9), 8.1);
  const CrossSection far(
      SimplePolygon{{15.8, 15.8}, {15.9, 15.8}, {15.9, 15.9}, {15.8, 15.9}});
  EXPECT_EQ(MaxXBelow(spiked + far, 9), 8.1);
  EXPECT_EQ(MaxXBelow(far + spiked, 9), 8.1);
  // A triangle of the same size whose box holds the spiked square, so that
  // all of it is arranged: the spike goes where it is thinner than the
  // length.
  const CrossSection wide(SimplePolygon{{-1, 9}, {9, -1}, {15.9, 15.9}});
  EXPECT_LT(MaxXBelow(spiked + wide, 9), 8);
}

// The two squares of `a` are 5e-9 apart, which is far at their own scale. The
// square at 1e4 is far from both, so the sum copies it and arranges `a` alone.
// It must still join what is nearer than the precision of the whole
// operation, 1e-8, and not that of the arranged part.
TEST(CrossSection, BooleanOperationPrecision) {
  const double gap = 5e-9;
  const CrossSection a(
      Polygons{{{0, 0}, {10, 0}, {10, 10}, {0, 10}},
               {{10 + gap, 0}, {20 + gap, 0}, {20 + gap, 10}, {10 + gap, 10}}});
  ASSERT_EQ(a.NumContour(), 2);
  const CrossSection b(SimplePolygon{
      {1e4, 1e4}, {1e4 + 1, 1e4}, {1e4 + 1, 1e4 + 1}, {1e4, 1e4 + 1}});
  for (const CrossSection& sum : {a + b, b + a}) {
    EXPECT_EQ(sum.NumContour(), 2);
    EXPECT_NEAR(sum.Area(), 201 + 10 * gap, 1e-9);
  }
}

// A clean square far from the origin and a contour at the origin that is a
// fraction of the operation's precision across. The Boolean copies or drops
// the square and arranges the small contour alone, at the precision of the
// whole operation, which is far more than the contour's own size. The small
// contour is below the precision, so the result has the area of the square, or
// none where the square is subtracted from the small contour.
TEST(CrossSection, BooleanTinyPart) {
  for (const double f : {1e6, 1e3}) {
    const double precision = 1e-12 * (f + 1);
    const CrossSection a(
        SimplePolygon{{f, f}, {f + 1, f}, {f + 1, f + 1}, {f, f + 1}});
    for (const double ratio :
         {0.5, 0x1p-4, 0x1p-8, 0x1p-12, 0x1p-16, 1e-30, 0.0}) {
      const double s = precision * ratio;
      // A ratio of zero gives a contour of one point, which is empty.
      const CrossSection b(
          SimplePolygon{{0, 0}, {s, 0}, {s, s}, {0.5 * s, 1.5 * s}, {0, s}});
      EXPECT_EQ(b.IsEmpty(), ratio == 0) << ratio;
      for (const CrossSection& result : {a + b, b + a, a - b}) {
        EXPECT_EQ(result.NumContour(), 1) << f << " " << ratio;
        EXPECT_DOUBLE_EQ(result.Area(), 1) << f << " " << ratio;
      }
      EXPECT_LE((b - a).Area(), b.Area()) << f << " " << ratio;
      EXPECT_EQ((a ^ b).Area(), 0) << f << " " << ratio;
      const CrossSection all =
          CrossSection::BatchBoolean({a, b, b.Translate({f, 0})}, OpType::Add);
      EXPECT_NEAR(all.Area(), 1, 1e-9) << f << " " << ratio;
    }
  }
}

// One cleanup can leave a vertex within the precision of an edge: here the tip
// of the second triangle, 0.002 of the precision above the bar's top edge,
// which the cleanup moved up to the first triangle's tip. The second sum moves
// that edge up further, to the tip of `b`, which is not near the second
// triangle's box. The second triangle must not then cross the edge.
TEST(CrossSection, BooleanCopyNearMovedEdge) {
  const CrossSection a(Polygons{{{0, -1}, {10, -1}, {10, 0}, {0, 0}},
                                {{5, 0.9999e-11}, {5.3, 1}, {4.7, 1}},
                                {{4.99, 1.0001e-11}, {5.29, 1}, {4.69, 1}}});
  EXPECT_EQ(CountProperCrossings(a.ToPolygons()), 0);
  const CrossSection b(SimplePolygon{{4.6, 1.82e-11}, {4.5, 1}, {4.4, 1}});
  for (const CrossSection& sum : {a + b, b + a}) {
    EXPECT_EQ(CountProperCrossings(sum.ToPolygons()), 0);
    EXPECT_NEAR(sum.Area(), a.Area() + b.Area(), 1e-6);
  }
}

// The spiked square translated to 1e4 still has the spike, which is thinner
// than eps at that scale. A boolean with a square 100 away removes it.
TEST(CrossSection, BooleanRemovesFeaturesThinnerThanEpsAfterTranslate) {
  const auto spiked = SpikedSquare().Translate({1e4, 1e4});
  ASSERT_EQ(MaxXBelow(spiked, 1e4 + 50), 1e4 + 15);
  const auto near = CrossSection::Square({1, 1}).Translate({1e4 + 100, 1e4});
  EXPECT_EQ(MaxXBelow(spiked + near, 1e4 + 50), 1e4 + 10);
  EXPECT_EQ(MaxXBelow(near + spiked, 1e4 + 50), 1e4 + 10);
  EXPECT_EQ(MaxXBelow(spiked - near, 1e4 + 50), 1e4 + 10);
}

// A 10 x 10 square with a hole 8 long and 5e-8 tall. Subtracting a square at
// 1e4 that doesn't reach it keeps the hole. Subtracting a second square there
// keeps it too.
TEST(CrossSection, BooleanKeepsThinHoleOfResult) {
  const double h = 5e-8;
  const CrossSection shape(Polygons{{{0, 0}, {10, 0}, {10, 10}, {0, 10}},
                                    {{1, 5}, {1, 5 + h}, {9, 5 + h}, {9, 5}}});
  const auto unit = CrossSection::Square({1, 1});
  const auto first = shape - unit.Translate({1e4, 1e4});
  ASSERT_EQ(first.NumContour(), 2);
  const auto second = first - unit.Translate({1e4, 9e3});
  EXPECT_EQ(second.NumContour(), 2);
  EXPECT_DOUBLE_EQ(second.Area(), first.Area());
}

// The grid from BooleanContoursOutsideOtherBounds and a copy shifted 12 to the
// right, whose largest coordinates are 5 and 17, on either side of 16.
TEST(CrossSection, BooleanOperandsOnEitherSideOfPowerOfTwo) {
  Polygons cells;
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      const vec2 o(2.0 * x, 2.0 * y);
      cells.push_back({o, o + vec2(1, 0), o + vec2(1, 1), o + vec2(0, 1)});
      cells.push_back({o + vec2(0.25, 0.25), o + vec2(0.25, 0.75),
                       o + vec2(0.75, 0.75), o + vec2(0.75, 0.25)});
    }
  }
  Polygons moved = cells;
  for (auto& contour : moved)
    for (vec2& v : contour) v.x += 12;
  const CrossSection grid(cells), past16(moved);
  for (const auto& sum : {grid + past16, past16 + grid}) {
    EXPECT_EQ(sum.NumContour(), 36);
    EXPECT_DOUBLE_EQ(sum.Area(), 13.5);
  }
  EXPECT_EQ((grid - past16).NumContour(), 18);
  EXPECT_DOUBLE_EQ((grid - past16).Area(), 6.75);
  EXPECT_EQ((past16 - grid).NumContour(), 18);
  EXPECT_DOUBLE_EQ((past16 - grid).Area(), 6.75);
  EXPECT_TRUE((grid ^ past16).IsEmpty());
}

// Three squares, of which the last two overlap and the first is apart from
// both. At a size of 2^-1040 the cleanup length is too small for a double and
// is zero. The sum must still unite the two clips, which no operation has
// cleaned, as it does at a size of 1.
TEST(CrossSection, BooleanUnitesClipsAtTinyScale) {
  for (const double step : {1.0, 0x1p-1040}) {
    const auto square = [step](double x, double y, double size) {
      const vec2 o(x * step, y * step);
      const double s = size * step;
      return CrossSection(
          SimplePolygon{o, o + vec2(s, 0), o + vec2(s, s), o + vec2(0, s)});
    };
    const CrossSection sum = CrossSection::BatchBoolean(
        {square(0, 0, 1), square(4, 0, 2), square(5, 1, 2)}, OpType::Add);
    EXPECT_EQ(sum.NumContour(), 2) << step;
    EXPECT_EQ(sum.NumVert(), 12) << step;
  }
}

TEST(CrossSection, BatchIntersectionNonemptyAndOtherOperations) {
  const std::vector<CrossSection> sections = {
      CrossSection::Square({10, 10}),
      CrossSection::Square({10, 10}).Translate({2, 0}),
      CrossSection::Square({10, 10}).Translate({0, 3}),
      CrossSection::Square({10, 10}).Translate({1, 1})};
  const auto result = CrossSection::BatchBoolean(sections, OpType::Intersect);
  EXPECT_EQ(result.Area(), 56);
  EXPECT_EQ(result.NumVert(), 4);
  EXPECT_EQ(result.NumContour(), 1);
  EXPECT_EQ(result.Bounds().min, (vec2{2, 3}));
  EXPECT_EQ(result.Bounds().max, (vec2{10, 10}));
  EXPECT_EQ(CrossSection::BatchBoolean(sections, OpType::Add).Area(), 151);
  EXPECT_EQ(CrossSection::BatchBoolean(sections, OpType::Subtract).Area(), 4);
  EXPECT_TRUE(CrossSection::BatchBoolean({}, OpType::Intersect).IsEmpty());
  EXPECT_EQ(
      CrossSection::BatchBoolean({sections[0]}, OpType::Intersect).ToPolygons(),
      sections[0].ToPolygons());
}

// A is a 37-vertex near-degenerate star (many zero-radius vertices); B is a
// 5-vertex star translated ~5e-5 in x so its vertices land just inside A's eps
// band. The intersection of A and B used to return area=0, leaking ~51290 of
// a.Area=90895 from the subtract identity below.
TEST(CrossSection, SubtractInvariantsEmptyIntersectionDrop) {
  const std::vector<double> rA = Runs({{1, 1000.},
                                       {1, 0.},
                                       {2, 1000.},
                                       {1, 68.955135217866953},
                                       {1, 0.},
                                       {1, 1.},
                                       {9, 0.},
                                       {1, 805.7907155879783},
                                       {1, 1.},
                                       {5, 0.},
                                       {1, 4.7952714181195555},
                                       {3, 0.},
                                       {1, 1.2064064151490697},
                                       {1, 0.},
                                       {1, 3.2013961172280205},
                                       {3, 0.},
                                       {1, 13.934542696929423},
                                       {1, 363.29755584701081},
                                       {2, 0.}});
  const std::vector<double> rB = {1000., 731.51526963704362, 680.25141414501888,
                                  1000., 571.57429580441226};
  const CrossSection a(StarRing(rA));
  const CrossSection b =
      CrossSection(StarRing(rB)).Translate({-4.725175119801861e-05, -0.0});
  const auto aMinusB = a - b;
  const auto aIntersectB = a ^ b;
  const double tol = AreaTol(a, b);
  EXPECT_NEAR(aMinusB.Area() + aIntersectB.Area(), a.Area(), tol)
      << "area(A - B) + area(A ∩ B) != area(A)";
}

TEST(CrossSection, BooleanOperatorAssignments) {
  CrossSection a = CrossSection::Square({10, 10});
  CrossSection b = CrossSection::Square({10, 10}).Translate({5, 0});

  EXPECT_NEAR((a + b).Area(), 150.0, 1e-9);
  EXPECT_NEAR((a - b).Area(), 50.0, 1e-9);
  EXPECT_NEAR((a ^ b).Area(), 50.0, 1e-9);

  CrossSection add = a;
  add += b;
  EXPECT_NEAR(add.Area(), 150.0, 1e-9);

  CrossSection subtract = a;
  subtract -= b;
  EXPECT_NEAR(subtract.Area(), 50.0, 1e-9);

  CrossSection intersect = a;
  intersect ^= b;
  EXPECT_NEAR(intersect.Area(), 50.0, 1e-9);
}

TEST(CrossSection, NegativeOffset) {
  CrossSection plusSign = CrossSection::Square({30, 50}, true) +
                          CrossSection::Square({50, 30}, true);
  CrossSection dilated =
      plusSign.Offset(-10, CrossSection::JoinType::Round, 2.0, {1024});
  EXPECT_NEAR(dilated.Area(), 30 * 30 - 10 * 10 * kPi, 0.01);
}

TEST(CrossSection, ResolvedWindingInputsWithVerticalTJunctions) {
  std::vector<CrossSection> sections;
  sections.push_back(CrossSection::Square({100.0, 100.0}, true));
  for (int ix = -3; ix <= 3; ++ix) {
    for (int iy = -3; iy <= 3; ++iy) {
      sections.push_back(
          CrossSection::Circle(4.0, {32}).Translate({ix * 12.0, iy * 12.0}));
    }
  }
  const CrossSection diff =
      CrossSection::BatchBoolean(sections, OpType::Subtract);
  const double expectedArea =
      100.0 * 100.0 - 49.0 * CrossSection::Circle(4.0, {32}).Area();
  EXPECT_NEAR(diff.Area(), expectedArea, 1e-6);
  EXPECT_EQ(diff.NumContour(), 50);
  EXPECT_EQ(diff.NumVert(), 4 + 49 * 32);

  // Shared vertical edge with T-junction breakpoints and opposing orientation.
  const SimplePolygon left = {{0, 0},  {10, 0},  {10, 4},
                              {10, 8}, {10, 10}, {0, 10}};
  const SimplePolygon right = {{10, 2}, {20, 2}, {20, 8}, {10, 8}};
  const CrossSection merged(Polygons{left, right});
  EXPECT_NEAR(merged.Area(), 100.0 + 60.0, 1e-9);
  EXPECT_EQ(merged.NumContour(), 1);

  const CrossSection evenOdd =
      CrossSection::EvenOdd(Polygons{{{0, 0}, {20, 0}, {20, 20}, {0, 20}},
                                     {{4, 4}, {16, 4}, {16, 16}, {4, 16}}});
  EXPECT_NEAR(evenOdd.Area(), 400.0 - 144.0, 1e-9);
  EXPECT_EQ(evenOdd.NumContour(), 2);
}

TEST(CrossSection, WindingSweepCrossingsAndRoundOffsets) {
  // Self-intersecting bowtie crossed by a vertical bar.
  const SimplePolygon bowtie = {{0, 0}, {20, 20}, {20, 0}, {0, 20}};
  const SimplePolygon bar = {{8, -5}, {12, -5}, {12, 25}, {8, 25}};
  const CrossSection u(Polygons{bowtie, bar});
  EXPECT_GT(u.Area(), 120.0);
  const CrossSection reingested(u.ToPolygons());
  EXPECT_NEAR(reingested.Area(), u.Area(), 1e-9);
  EXPECT_EQ(reingested.NumContour(), u.NumContour());

  // Negative round offset of a rectangle with seven rectangular holes.
  CrossSection comb = CrossSection::Square({40.0, 20.0}, true);
  for (int i = -3; i <= 3; ++i) {
    comb -= CrossSection::Square({2.5, 14.0}, true).Translate({i * 5.0, 0.0});
  }
  const CrossSection eroded =
      comb.Offset(-0.625, CrossSection::JoinType::Round, 2.0, {16});
  EXPECT_GT(eroded.Area(), 0.0);
  EXPECT_EQ(eroded.NumContour(), 8);
  const Manifold mesh = Manifold::Extrude(eroded.ToPolygons(), 2.0);
  EXPECT_EQ(mesh.Status(), Manifold::Error::NoError);
  EXPECT_NEAR(mesh.Volume(), eroded.Area() * 2.0, 1e-5);
}

TEST(CrossSection, EmptyDecompositionHasNoComponents) {
  const CrossSection square = CrossSection::Square({2, 2});
  const std::vector<CrossSection> empty = {
      CrossSection(), CrossSection(Polygons{}), square - square,
      square ^ square.Translate({10, 0})};
  for (const CrossSection& section : empty) {
    ASSERT_TRUE(section.IsEmpty());
    EXPECT_TRUE(section.Decompose().empty());
    EXPECT_TRUE(section.Translate({2, 3}).Decompose().empty());
  }
}

TEST(CrossSection, DecompositionCountsNonemptyConnectedComponents) {
  const CrossSection ring = CrossSection::Square({4, 4}) -
                            CrossSection::Square({2, 2}).Translate({1, 1});
  const auto one = ring.Decompose();
  ASSERT_EQ(one.size(), 1);
  EXPECT_EQ(one[0].NumContour(), 2);
  EXPECT_DOUBLE_EQ(one[0].Area(), 12);
  const auto two = (ring + ring.Translate({10, 0})).Decompose();
  ASSERT_EQ(two.size(), 2);
  EXPECT_DOUBLE_EQ(two[0].Area() + two[1].Area(), 24);
}

TEST(CrossSection, WindingNumber) {
  const auto ring =
      CrossSection::Square({4, 4}, true) - CrossSection::Square({2, 2}, true);
  // Inside the ring, in the hole, outside, and level with corners.
  EXPECT_EQ(ring.WindingNumber(
                {{1.5, 0}, {0, 0}, {3, 0}, {-3, 2}, {-3, -1}, {-1.5, 1}}),
            (std::vector<int>{1, 0, 0, 0, 0, 1}));

  // Rays through the vertices of a diamond.
  const auto diamond = CrossSection::Circle(1, {4});
  EXPECT_EQ(diamond.WindingNumber({{0, 0}, {-2, 0}, {-2, 1}, {-2, -1}}),
            (std::vector<int>{1, 0, 0, 0}));

  // Pending transforms apply, and mirroring keeps the winding positive.
  const auto moved = ring.Translate({10, 0}).Mirror({1, 0});
  EXPECT_EQ(moved.WindingNumber({{-11.5, 0}, {-10, 0}, {1.5, 0}}),
            (std::vector<int>{1, 0, 0}));
}

TEST(CrossSection, WindingNumberFillRules) {
  const Polygons squares{{{0, 0}, {2, 0}, {2, 2}, {0, 2}},
                         {{1, 1}, {3, 1}, {3, 3}, {1, 3}}};
  const std::vector<vec2> points{{0.5, 0.5}, {1.5, 1.5}, {2.5, 2.5}};
  EXPECT_EQ(CrossSection(squares).WindingNumber(points),
            (std::vector<int>{1, 1, 1}));
  EXPECT_EQ(CrossSection::EvenOdd(squares).WindingNumber(points),
            (std::vector<int>{1, 0, 1}));
}

TEST(CrossSection, WindingNumberRounding) {
  // One ulp left of v, where the crossings add to 2.
  const vec2 v{0x1.425ed097b425fp-1, 0x1.471c71c71c71dp+1};
  const CrossSection top(SimplePolygon{{-4, 0}, {4, 0}, {4, 4}, v, {-1, 5}});
  EXPECT_EQ(top.WindingNumber({{std::nextafter(v.x, -1.0), v.y}}),
            (std::vector<int>{1}));

  // Just left of the lowest vertex, where they add to -1. The second contour
  // keeps the point inside the bounds.
  const double y = -1.0 / 7;
  const CrossSection bottom(
      Polygons{{{0, 1}, {0, y}, {10.0 / 7, 0}}, {{-2, 2}, {-1, 2}, {-1, 3}}});
  const double x = -std::numeric_limits<double>::denorm_min();
  EXPECT_EQ(bottom.WindingNumber({{x, y}}), (std::vector<int>{0}));
}

TEST(CrossSection, WindingNumberEmptyAndNonFinite) {
  const auto square = CrossSection::Square({1, 1});
  EXPECT_TRUE(square.WindingNumber({}).empty());
  EXPECT_EQ(CrossSection().WindingNumber({{0, 0}}), (std::vector<int>{0}));
  EXPECT_EQ(square.WindingNumber({{NAN, 0.5},
                                  {0.5, NAN},
                                  {INFINITY, 0.5},
                                  {-INFINITY, 0.5},
                                  {0.5, INFINITY},
                                  {0.5, -INFINITY}}),
            (std::vector<int>(6, 0)));
}
