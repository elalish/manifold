// Copyright 2026 The Manifold Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../src/boolean2.h"
#include "../src/boolean2_strips.h"
#include "../src/exact.h"
#include "manifold/common.h"
#include "manifold/cross_section.h"

namespace {
using namespace manifold;

const WindRule kRules[] = {WindRule::Add, WindRule::Intersect,
                           WindRule::EvenOdd, WindRule::NonZero};

bool IsFilled(WindRule rule, int w) {
  switch (rule) {
    case WindRule::Add:
      return w > 0;
    case WindRule::Intersect:
      return w > 1;
    case WindRule::EvenOdd:
      return (w & 1) != 0;
    case WindRule::NonZero:
      return w != 0;
  }
  return false;
}

Polygons Arrange(const Polygons& in, WindRule rule) {
  const auto input = PolygonsToInput(in);
  const OverlapResult r = Arrange2D(input.first, input.second, rule);
  return OutEdgesToPolygons(r.verts, r.edges);
}

// The winding number of the loops around a point that is on none of them.
int Winding(const Polygons& polys, vec2 s) {
  int w = 0;
  for (const SimplePolygon& loop : polys) {
    for (size_t i = 0; i < loop.size(); ++i) {
      const vec2 a = loop[i], b = loop[(i + 1) % loop.size()];
      if ((a.y <= s.y) == (b.y <= s.y)) continue;
      const double x = a.x + (s.y - a.y) * (b.x - a.x) / (b.y - a.y);
      if (x > s.x) w += b.y > a.y ? 1 : -1;
    }
  }
  return w;
}

// For loops on whole numbers with edges along the axes or the diagonals: the
// output must wind once around each sample that the rule fills, and not at all
// around the others. No sample is on an edge.
int CountWrongFill(const Polygons& in, WindRule rule, int lo, int hi) {
  const Polygons out = Arrange(in, rule);
  int wrong = 0;
  for (int i = 2 * lo; i < 2 * hi; ++i) {
    for (int j = 2 * lo; j < 2 * hi; ++j) {
      const vec2 s(i * 0.5 + 0.25, j * 0.5 + 0.375);
      const int expect = IsFilled(rule, Winding(in, s)) ? 1 : 0;
      if (Winding(out, s) != expect) ++wrong;
    }
  }
  return wrong;
}

SimplePolygon Reversed(SimplePolygon loop) {
  std::reverse(loop.begin(), loop.end());
  return loop;
}

SimplePolygon Square(double x0, double y0, double x1, double y1) {
  return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
}

SimplePolygon Diamond(double x, double y, double r) {
  return {{x - r, y}, {x, y - r}, {x + r, y}, {x, y + r}};
}

SimplePolygon Moved(SimplePolygon loop, vec2 by) {
  for (vec2& v : loop) v += by;
  return loop;
}

double Area(const Polygons& polys) {
  double area = 0;
  for (const SimplePolygon& loop : polys)
    for (size_t i = 0; i < loop.size(); ++i)
      area += la::cross(loop[i], loop[(i + 1) % loop.size()]) / 2;
  return area;
}

// No contour may hold two equal points.
int CountEqualPoints(const Polygons& polys) {
  int equal = 0;
  for (const SimplePolygon& loop : polys)
    for (size_t i = 0; i < loop.size(); ++i)
      for (size_t j = i + 1; j < loop.size(); ++j)
        if (loop[i] == loop[j]) ++equal;
  return equal;
}

// The least distance from a vertex to another vertex at a different place, or
// to an edge that does not end at its place.
double Clearance(const Polygons& polys) {
  double least = std::numeric_limits<double>::infinity();
  for (const SimplePolygon& of : polys) {
    for (const vec2 p : of) {
      for (const SimplePolygon& loop : polys) {
        for (size_t i = 0; i < loop.size(); ++i) {
          const vec2 a = loop[i], b = loop[(i + 1) % loop.size()];
          if (p == a || p == b) continue;
          const vec2 ab = b - a;
          const double t = la::dot(p - a, ab) / la::dot(ab, ab);
          least = std::min(
              least, la::length(p - a - std::min(1.0, std::max(0.0, t)) * ab));
        }
      }
    }
  }
  return least;
}

// No contour holds a place twice, and no vertex is within the precision of
// another vertex or of an edge that it is not an end of. A zero-width strip
// has such a vertex at each end. The cleanup gives this for the inputs that
// use it here, not for every input: see CleanupRunsOnce.
void ExpectClean(const CrossSection& result, const std::string& name) {
  const Polygons polys = result.ToPolygons();
  EXPECT_EQ(CountEqualPoints(polys), 0) << name;
  const double scale = result.Bounds().Scale();
  EXPECT_GT(Clearance(polys), kMinRelativePrecision * scale) << name;
}

// A triangle T1, a rectangle R and a triangle S. T1's long edge passes half a
// grid step left of R's right edge at the height of S's leftmost point p, and
// p is two steps right of R. So p is outside both, and the walk to p passes
// T1's edge and R's right edge within three steps of p. All coordinates are
// whole numbers below 2^53.
struct NearEdges {
  SimplePolygon t1, r, s;
  vec2 p;
  double areaS;
};

NearEdges MakeNearEdges(double scale) {
  const double B = 0x1p53;
  const double x0 = 1792383004352676.0;  // T1's edge at height h is x0 + 0.5
  const double h = 56;
  const double px = x0 + 3, xr = x0 + 1;
  NearEdges out;
  out.t1 = SimplePolygon{{-(B - 1), -(B - 1)},
                         {3392887274226904.0, 1334872083101430.0},
                         {-(B - 1), 1334872083101430.0}};
  out.r = Square(xr - 0x1p49, h - 0x1p50, xr, h);
  out.s = SimplePolygon{{px, h}, {px + 0x1p50, h - 0x1p50}, {px + 0x1p50, h}};
  for (SimplePolygon* loop : {&out.t1, &out.r, &out.s})
    for (vec2& v : *loop) v *= scale;
  out.p = vec2(px, h) * scale;
  out.areaS = 0x1p50 * 0x1p50 / 2 * scale * scale;
  return out;
}

// The walk to p counts both edges that pass within three steps of it.
TEST(Boolean2Arrangement, WindingNearEdges) {
  for (const double scale : {1.0, 0x1p-53}) {
    const NearEdges in = MakeNearEdges(scale);
    Polygons polys = {in.t1, in.r, in.s};
    std::sort(polys.begin(), polys.end());
    do {
      const auto input = PolygonsToInput(polys);
      const OverlapResult r =
          Arrange2D(input.first, input.second, WindRule::Add);
      bool hasP = false;
      for (const EdgeM& e : r.edges) hasP |= r.verts[e.v0] == in.p;
      EXPECT_TRUE(hasP) << "scale " << scale;
      const Polygons out = OutEdgesToPolygons(r.verts, r.edges);
      EXPECT_EQ(out.size(), 2u) << "scale " << scale;
      // T1's long edge cuts a triangle off R's top left corner, from half a
      // step left of the top right corner to the left side.
      const vec2 along = in.t1[1] - in.t1[0];
      const double width = 0x1p49 * scale;
      const double overlap = width * width * along.y / along.x / 2;
      const double expect =
          Area({in.t1}) + Area({in.r}) + Area({in.s}) - overlap;
      EXPECT_NEAR(Area(out), expect, 1e-9 * expect) << "scale " << scale;
    } while (std::next_permutation(polys.begin(), polys.end()));
  }
}

// As two unions and an intersection, each straight into the core: the cleanup
// of a CrossSection joins features that are a few steps apart.
TEST(Boolean2Arrangement, WindingNearEdgesOperandOrder) {
  const auto arrange = [](Polygons a, const Polygons& b, WindRule rule) {
    a.insert(a.end(), b.begin(), b.end());
    return Arrange(a, rule);
  };
  for (const double scale : {1.0, 0x1p-53}) {
    const NearEdges in = MakeNearEdges(scale);
    const Polygons t1 = {in.t1}, r = {in.r}, s = {in.s};
    for (const Polygons& all :
         {arrange(arrange(s, r, WindRule::Add), t1, WindRule::Add),
          arrange(arrange(t1, r, WindRule::Add), s, WindRule::Add)}) {
      EXPECT_EQ(all.size(), 2u) << "scale " << scale;
      EXPECT_NEAR(Area(arrange(all, s, WindRule::Intersect)), in.areaS,
                  1e-9 * in.areaS)
          << "scale " << scale;
    }
  }
}

TEST(Boolean2Arrangement, NestedParts) {
  for (const bool alternate : {false, true}) {
    Polygons in;
    for (int k = 1; k <= 6; ++k) {
      const SimplePolygon ring =
          k % 2 == 0 ? Square(-k, -k, k, k) : Diamond(0, 0, 0.5 * k + 0.5);
      in.push_back(alternate && k % 2 == 0 ? Reversed(ring) : ring);
    }
    for (int turn = 0; turn < 6; ++turn) {
      std::rotate(in.begin(), in.begin() + 1, in.end());
      for (const WindRule rule : kRules)
        EXPECT_EQ(CountWrongFill(in, rule, -8, 8), 0)
            << "alternate " << alternate << " turn " << turn;
    }
  }
  // Nothing in the fuzz above pins the count.
  Polygons rings;
  for (int k = 1; k <= 6; ++k) rings.push_back(Square(-k, -k, k, k));
  EXPECT_EQ(Arrange(rings, WindRule::EvenOdd).size(), 6u);
  EXPECT_EQ(Arrange(rings, WindRule::Add).size(), 1u);
  EXPECT_EQ(Arrange(rings, WindRule::Intersect).size(), 1u);
  EXPECT_DOUBLE_EQ(Area(Arrange(rings, WindRule::Intersect)), 100);
}

TEST(Boolean2Arrangement, PartsInsideHoles) {
  for (const bool innerIsHole : {false, true}) {
    // A frame, an island with a hole in the frame's hole, and one more part
    // in the island's hole. Two more parts in the frame's hole are beside the
    // island: one level with its lowest point, one in its box's corner.
    Polygons in = {
        Square(-10, -10, 10, 10),
        Reversed(Square(-8, -8, 8, 8)),
        Diamond(0, 0, 6),
        Reversed(Diamond(0, 0, 4)),
        innerIsHole ? Reversed(Square(-1, -1, 1, 1)) : Square(-1, -1, 1, 1),
        Square(-7, 0, -6, 1),
        Reversed(Square(4, 4, 6, 6))};
    for (size_t turn = 0; turn < in.size(); ++turn) {
      std::rotate(in.begin(), in.begin() + 1, in.end());
      for (const WindRule rule : kRules)
        EXPECT_EQ(CountWrongFill(in, rule, -12, 12), 0)
            << "innerIsHole " << innerIsHole << " turn " << turn;
    }
    if (!innerIsHole) {
      // Frame and its hole, island and its hole, and the two squares that the
      // rule fills.
      EXPECT_EQ(Arrange(in, WindRule::Add).size(), 6u);
      EXPECT_EQ(Arrange(in, WindRule::NonZero).size(), 7u);
    }
  }
}

// One part stays, the other takes every whole offset near it. So the lowest
// point of each is in turn outside the other's box, on its border (on a
// corner too), inside the box but outside the part, and inside the part. The
// offsets where the two touch or overlap make one part of them.
TEST(Boolean2Arrangement, PartsAtEveryOffset) {
  const SimplePolygon cShape = {{0, 0}, {5, 0}, {5, 1}, {1, 1},
                                {1, 4}, {5, 4}, {5, 5}, {0, 5}};
  const std::vector<std::pair<SimplePolygon, SimplePolygon>> pairs = {
      {Diamond(0, 0, 3), Square(0, 0, 1, 1)},
      {Diamond(0, 0, 3), Diamond(0, 0, 3)},
      {Diamond(0, 0, 3), Diamond(0, 0, 1)},
      {cShape, Square(0, 0, 1, 1)},
      {cShape, Diamond(0, 0, 1)},
  };
  for (size_t pair = 0; pair < pairs.size(); ++pair) {
    for (int dx = -8; dx <= 8; ++dx) {
      for (int dy = -8; dy <= 8; ++dy) {
        for (const bool reverse : {false, true}) {
          const SimplePolygon moved = Moved(pairs[pair].second, vec2(dx, dy));
          const Polygons in = {pairs[pair].first,
                               reverse ? Reversed(moved) : moved};
          for (const WindRule rule : kRules)
            ASSERT_EQ(CountWrongFill(in, rule, -12, 14), 0)
                << "pair " << pair << " offset " << dx << ", " << dy
                << " reverse " << reverse << " rule " << static_cast<int>(rule);
        }
      }
    }
  }
}

// A part whose lowest point is on the border of another part's box and
// outside that part, in each of the ways the border can hold it.
TEST(Boolean2Arrangement, PartsOnBoxBorder) {
  const SimplePolygon big = Diamond(0, 0, 3);  // its box is [-3, 3]^2
  const SimplePolygon little = Square(0, 0, 1, 1);
  const vec2 lowest[] = {{-3, -2}, {-3, 2}, {-3, -3}, {-3, 3},
                         {3, 1},   {3, -3}, {3, 3},   {-2, -3},
                         {2, -3},  {-2, 3}, {2, 3},   {3, -1}};
  for (const vec2 at : lowest) {
    const Polygons in = {big, Moved(little, at)};
    for (const WindRule rule : {WindRule::Add, WindRule::EvenOdd}) {
      const Polygons out = Arrange(in, rule);
      EXPECT_EQ(out.size(), 2u) << at.x << ", " << at.y;
      EXPECT_DOUBLE_EQ(Area(out), 19) << at.x << ", " << at.y;
    }
    EXPECT_TRUE(Arrange(in, WindRule::Intersect).empty());
  }
  // The other way around: the big part's lowest point (-3, 0) on the border
  // of the box of a part that it does not touch.
  for (const vec2 center : {vec2(-6, 3), vec2(-6, -3), vec2(-5, 2)}) {
    const Polygons in = {big, Diamond(center.x, center.y, 3)};
    EXPECT_EQ(CountWrongFill(in, WindRule::Add, -12, 12), 0);
    EXPECT_EQ(CountWrongFill(in, WindRule::Intersect, -12, 12), 0);
  }
}

TEST(Boolean2Arrangement, ManySeparateParts) {
  // Squares in a grid. Some hold a hole, some hold a second square, and one
  // frame around the right half holds whole squares in its hole.
  const int n = 16;
  Polygons in;
  int numHoles = 0, numDouble = 0;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const double x = 4 * i, y = 4 * j;
      in.push_back(Square(x, y, x + 3, y + 3));
      if ((i + 2 * j) % 7 == 0) {
        in.push_back(Reversed(Square(x + 1, y + 1, x + 2, y + 2)));
        ++numHoles;
      } else if ((i + 3 * j) % 11 == 0) {
        in.push_back(Square(x + 1, y + 1, x + 2, y + 2));
        ++numDouble;
      }
    }
  }
  ASSERT_GT(numHoles, 0);
  ASSERT_GT(numDouble, 0);
  EXPECT_EQ(Arrange(in, WindRule::Add).size(),
            static_cast<size_t>(n * n + numHoles));
  EXPECT_DOUBLE_EQ(Area(Arrange(in, WindRule::Add)), 9 * n * n - numHoles);
  EXPECT_EQ(Arrange(in, WindRule::Intersect).size(),
            static_cast<size_t>(numDouble));
  in.push_back(Square(4 * n / 2 - 1, -2, 4 * n + 2, 4 * n + 2));
  in.push_back(Reversed(Square(4 * n / 2 - 0.5, -1, 4 * n + 1, 4 * n + 1)));
  std::mt19937 rng(7);
  std::shuffle(in.begin(), in.end(), rng);
  for (const WindRule rule : kRules)
    EXPECT_EQ(CountWrongFill(in, rule, -4, 4 * n + 4), 0)
        << "rule " << static_cast<int>(rule);
}

// How many of the samples the output fills against the rule and the winding
// of the input. A sample within 1e-6 of an edge of the input does not count.
// Adds the number of samples that count to numUsed.
int CountWrongFillAt(const Polygons& in, const std::vector<vec2>& samples,
                     int& numUsed) {
  std::vector<vec2> used;
  for (const vec2 s : samples) {
    bool onEdge = false;
    for (const SimplePolygon& loop : in) {
      for (size_t i = 0; i < loop.size() && !onEdge; ++i) {
        const vec2 a = loop[i], ab = loop[(i + 1) % loop.size()] - a;
        const double t = la::dot(s - a, ab) / la::dot(ab, ab);
        onEdge =
            la::length(s - a - std::min(1.0, std::max(0.0, t)) * ab) < 1e-6;
      }
    }
    if (!onEdge) used.push_back(s);
  }
  numUsed += used.size();
  int wrong = 0;
  for (const WindRule rule : kRules) {
    const Polygons out = Arrange(in, rule);
    for (const vec2 s : used)
      if (Winding(out, s) != (IsFilled(rule, Winding(in, s)) ? 1 : 0)) ++wrong;
  }
  return wrong;
}

// The winding of a part comes from a walk along the level line half a row
// below the strip of the part's lowest point, to just left of that point, and
// then up. Here the grid is the whole numbers: the far square makes its step
// one. So an edge of slope one half to one fifth meets the level line at a
// whole x or between two, and a small part has its lowest point at that x or
// next to it, above the edge or below it. Some parts hang down and right of
// their lowest point, so that an edge can pass just above it. A wrong count
// of one edge fills or empties a whole part, so the samples are the middles
// of the loops.
TEST(Boolean2Arrangement, WalkCornerEdges) {
  std::mt19937_64 rng(1);
  const auto whole = [&](int64_t lo, int64_t hi) {
    return static_cast<double>(
        lo + static_cast<int64_t>(rng() % static_cast<uint64_t>(hi - lo + 1)));
  };
  int numUsed = 0;
  for (int c = 0; c < 150; ++c) {
    Polygons in;
    // Long thin bands: two edges of the slope, up or down, and two upright
    // ends.
    struct Band {
      double x, y, k, sign, run;  // `run` steps in x for one in y
    };
    std::vector<Band> bands;
    const int numBand = static_cast<int>(whole(1, 3));
    for (int i = 0; i < numBand; ++i) {
      const Band band = {whole(0, 40), whole(40, 120), whole(8, 40),
                         whole(0, 1) ? 1.0 : -1.0, whole(2, 5)};
      bands.push_back(band);
      const double t = whole(1, 12);
      const double x1 = band.x + band.run * band.k;
      const double y1 = band.y + band.sign * band.k;
      SimplePolygon loop = {
          {band.x, band.y}, {x1, y1}, {x1, y1 + t}, {band.x, band.y + t}};
      if (whole(0, 3) == 0) std::swap(loop[1], loop[3]);
      in.push_back(loop);
    }
    const int numPart = static_cast<int>(whole(30, 200));
    for (int i = 0; i < numPart; ++i) {
      double x, y;
      if (whole(0, 4) > 0) {
        const Band& band = bands[static_cast<int>(whole(0, numBand - 1))];
        const double j = whole(-2, band.run * band.k + 2);
        x = band.x + j;
        y = band.y + band.sign * std::trunc(j / band.run) + whole(-3, 4);
      } else {
        x = whole(0, 160);
        y = whole(0, 200);
      }
      SimplePolygon loop;
      switch (static_cast<int>(whole(0, 6))) {
        case 0:
          loop = Square(x, y, x + 1, y + 1);
          break;
        case 1:
          loop = SimplePolygon{{x, y}, {x + 2, y + 1}, {x + 1, y + 2}};
          break;
        case 2:
          loop = Diamond(x + 1, y, 1);
          break;
        case 3:
          loop = SimplePolygon{{x, y}, {x + 3, y - 1}, {x + 1, y + 1}};
          break;
        case 4:
          loop = SimplePolygon{{x, y}, {x + 1, y - 1}, {x + 2, y - 1}};
          break;
        case 5:
          loop = SimplePolygon{{x, y}, {x + 2, y - 2}, {x + 3, y - 1}};
          break;
        default:
          loop =
              SimplePolygon{{x, y}, {x + 1, y - 2}, {x + 4, y - 1}, {x + 2, y}};
      }
      if (whole(0, 3) == 0) std::swap(loop[0], loop[2]);
      in.push_back(loop);
    }
    in.push_back(Square(0x1p52, 60, 0x1p52 + 2, 62));
    std::vector<vec2> samples;
    for (const SimplePolygon& loop : in) {
      vec2 sum(0.0);
      for (const vec2 v : loop) sum += v;
      samples.push_back(sum / static_cast<double>(loop.size()));
    }
    EXPECT_EQ(CountWrongFillAt(in, samples, numUsed), 0) << "case " << c;
  }
  EXPECT_GT(numUsed, 10000);
}

// Many parts that do not meet, or meet at single points, in the layouts that
// the walk to a part's lowest point sees in different ways. Every third loop
// turns the other way.
struct ManyParts {
  std::string name;
  Polygons in;
  int x0, x1, y0, y1;  // the samples are at whole numbers plus a fraction
};

std::vector<ManyParts> ManyPartInputs() {
  std::vector<ManyParts> all;
  const int n = 40;
  const auto turn = [](int i, const SimplePolygon& loop) {
    return i % 3 == 2 ? Reversed(loop) : loop;
  };
  {
    Polygons in;
    for (int k = 1; k <= n; ++k) in.push_back(turn(k, Square(-k, -k, k, k)));
    all.push_back({"nested", in, -n - 1, n + 1, -n - 1, n + 1});
  }
  {
    Polygons row, column, lower;
    for (int i = 0; i < n; ++i) {
      row.push_back(turn(i, Square(3 * i, 0, 3 * i + 2, 1 + i % 3)));
      column.push_back(turn(i, Square(0, 3 * i, 1 + i % 3, 3 * i + 2)));
      lower.push_back(turn(i, Square(3 * i, -i / 8.0, 3 * i + 2, 2 - i / 8.0)));
    }
    all.push_back({"side by side, one lowest y", row, -2, 3 * n + 1, -2, 5});
    all.push_back({"in a column, one lowest x", column, -2, 5, -2, 3 * n + 1});
    all.push_back(
        {"side by side, each lower", lower, -2, 3 * n + 1, -n / 8 - 2, 4});
    for (ManyParts parts : {all[1], all[2], all[3]}) {
      const SimplePolygon plate =
          Square(parts.x0 + 1, parts.y0 + 1, parts.x1 - 1, parts.y1 - 1);
      for (const bool holes : {false, true}) {
        ManyParts in = parts;
        in.name += holes ? ", as holes of a plate" : ", on a plate";
        in.in.push_back(holes ? Reversed(plate) : plate);
        all.push_back(in);
      }
    }
  }
  {
    // A frame, an island with a hole in the frame's hole, and one more part
    // in the island's hole, many times, in the hole of one frame.
    Polygons in = {Square(-2, -2, 3 * n + 1, 13),
                   Reversed(Square(-1, -1, 3 * n, 12))};
    for (int i = 0; i < n / 4; ++i) {
      const double x = 12 * i;
      in.push_back(Square(x, 0, x + 11, 11));
      in.push_back(Reversed(Square(x + 1, 1, x + 10, 10)));
      in.push_back(Diamond(x + 5.5, 5.5, 3.5));
      in.push_back(Reversed(Diamond(x + 5.5, 5.5, 2.5)));
      in.push_back(turn(i, Square(x + 5, 5, x + 6, 6)));
    }
    all.push_back({"a part in a hole in a part", in, -4, 3 * n + 3, -4, 15});
  }
  {
    // Diamonds that touch the next at a corner, squares that touch the next
    // at a corner on a diagonal, and diamonds with a corner on a square's
    // side. Each such group is one part.
    Polygons in;
    for (int i = 0; i < n; ++i) {
      in.push_back(turn(i, Diamond(2 * i, -3, 1)));
      in.push_back(turn(i + 1, Square(i, i, i + 1, i + 1)));
      if (i % 8 == 0) {
        in.push_back(Square(i + 10, i, i + 13, i + 4));
        in.push_back(turn(i / 8, Diamond(i + 14, i + 2, 1)));
        in.push_back(turn(i / 8 + 1, Diamond(i + 9, i + 1, 1)));
      }
    }
    all.push_back({"touching at a point", in, -3, 2 * n + 2, -6, n + 6});
  }
  {
    Polygons in = {Square(-1, -1, 3 * n, 3 * n)};
    for (int i = 0; i < n; ++i)
      in.push_back(turn(i, Square(3 * i, 3 * i, 3 * i + 2, 3 * i + 2)));
    all.push_back(
        {"holes on a plate's diagonal", in, -2, 3 * n + 1, -2, 3 * n + 1});
  }
  // A pole makes the strips high. So these are all in a strip or two: bars
  // that span a row of small squares above them and one below, a ramp that
  // crosses under them, and nested bars that end left of a long bar. The walk
  // to each square passes the bars, which reach across all of them.
  for (int y = -50; y < 60; y += 13) {
    const int numBar = 12;
    Polygons in = {Square(-400, -100, -390, 160),
                   {{-350.0, y - 40.0}, {110.0, y - 20.0}, {110.0, y - 19.0}},
                   Square(-125, y - 6, 110, y - 5)};
    for (int k = 0; k < numBar; ++k) {
      in.push_back(turn(k, Square(0, y + 2 * k, 100, y + 2 * k + 1)));
      in.push_back(turn(k + 1, Square(-300 + 10 * k, y + 2 * k, -20 - 10 * k,
                                      y + 2 * k + 1)));
    }
    for (int j = 0; j < 24; ++j) {
      in.push_back(turn(
          j, Square(4 * j, y + 2 * numBar + 1, 4 * j + 2, y + 2 * numBar + 2)));
      in.push_back(turn(j + 1, Square(4 * j + 1, y - 3, 4 * j + 3, y - 2)));
    }
    all.push_back({"wide spans in one strip, at " + std::to_string(y), in, -360,
                   115, y - 45, y + 2 * numBar + 5});
  }
  return all;
}

// The fill of each input of many parts at a lattice of samples, against an
// independent count of the winding of the input, for every rule and for the
// loops in two orders.
TEST(Boolean2Arrangement, ManyPartsFill) {
  std::mt19937 rng(11);
  for (ManyParts parts : ManyPartInputs()) {
    std::vector<vec2> samples;
    // Every third column of the wide inputs, which have the most edges.
    const int step = parts.x1 - parts.x0 > 300 ? 3 : 1;
    for (int i = parts.x0; i < parts.x1; i += step)
      for (int j = parts.y0; j < parts.y1; ++j)
        samples.push_back({i + 0.318309886, j + 0.618033989});
    for (const bool shuffle : {false, true}) {
      if (shuffle) std::shuffle(parts.in.begin(), parts.in.end(), rng);
      int numUsed = 0;
      EXPECT_EQ(CountWrongFillAt(parts.in, samples, numUsed), 0)
          << parts.name << (shuffle ? ", shuffled" : "");
      EXPECT_EQ(numUsed, static_cast<int>(samples.size())) << parts.name;
    }
  }
}

// The second operation gets crossing points that were rounded to doubles, so
// one of its own crossings can round to the double of another point.
TEST(Boolean2Arrangement, NoEqualPoints) {
  const Polygons a = {{{1, 1}, {3, 0}, {3, 2}}};
  const Polygons b = {{{3, 3}, {1, 1}, {2, 0}}, {{3, 0}, {1, 1}, {3, 2}}};
  const CrossSection ca(a), cb(b);
  const Polygons diff = (ca - cb).ToPolygons();
  EXPECT_FALSE(diff.empty());
  EXPECT_EQ(CountEqualPoints(diff), 0);

  // The same straight into the core: points of the output with different ids
  // have different coordinates, and no edge has zero length.
  std::vector<vec2> verts;
  std::vector<EdgeM> edges;
  for (const int sign : {1, -1}) {
    for (const SimplePolygon& loop : (sign > 0 ? ca : cb).ToPolygons()) {
      const int first = verts.size(), n = loop.size();
      for (int i = 0; i < n; ++i) {
        verts.push_back(loop[i]);
        edges.push_back({first + i, first + (i + 1) % n, sign});
      }
    }
  }
  const OverlapResult r = Arrange2D(verts, edges, WindRule::Add);
  std::vector<int> used;
  for (const EdgeM& e : r.edges) {
    EXPECT_NE(e.v0, e.v1);
    used.push_back(e.v0);
  }
  std::sort(used.begin(), used.end());
  used.erase(std::unique(used.begin(), used.end()), used.end());
  for (size_t i = 0; i < used.size(); ++i)
    for (size_t j = i + 1; j < used.size(); ++j)
      EXPECT_FALSE(r.verts[used[i]] == r.verts[used[j]])
          << used[i] << " and " << used[j];
}

// No contour of a random sum, difference or xor holds a point twice.
TEST(Boolean2Arrangement, NoEqualPointsRandom) {
  std::mt19937 rng(1);
  std::uniform_int_distribution<int> coordinate(0, 9), count(1, 3);
  const auto randomLoops = [&]() {
    Polygons polys(count(rng));
    for (SimplePolygon& loop : polys)
      for (int i = 0; i < 3; ++i)
        loop.push_back(vec2(coordinate(rng), coordinate(rng)));
    return polys;
  };
  int equal = 0, results = 0;
  for (int i = 0; i < 3000; ++i) {
    const CrossSection a(randomLoops()), b(randomLoops());
    for (const CrossSection& result : {a + b, a - b, a ^ b}) {
      equal += CountEqualPoints(result.ToPolygons());
      if (!result.IsEmpty()) ++results;
    }
  }
  EXPECT_GT(results, 3000);
  EXPECT_EQ(equal, 0);
}

// The second operation of each chain gets crossings that were rounded off
// their lines, so its exact result has strips of no width, which the cleanup
// removes. The expected counts and areas are those of the direct result.
TEST(Boolean2Arrangement, CleanupStripsChains) {
  {
    const CrossSection a(Polygons{{{1, 1}, {3, 0}, {3, 2}}});
    const CrossSection b(
        Polygons{{{3, 3}, {1, 1}, {2, 0}}, {{3, 0}, {1, 1}, {3, 2}}});
    ExpectClean(a - b, "a - b");
    EXPECT_EQ((a - b).NumContour(), 1u);
    EXPECT_NEAR((a - b).Area(), 2, 1e-12);
    // b's second triangle is a. Its first one meets a at (1, 1) and along an
    // edge from there, so the sum is one contour.
    ExpectClean(a + b, "a + b");
    EXPECT_EQ((a + b).NumContour(), 1u);
    EXPECT_EQ((a + b).NumVert(), 7u);
    EXPECT_NEAR((a + b).Area(), 2 + 38.0 / 35, 1e-12);
  }
  {
    const CrossSection a(Polygons{{{2, 2}, {3, 0}, {4, 4}}});
    const CrossSection b(
        Polygons{{{3, 2}, {0, 1}, {2, 1}}, {{4, 3}, {1, 2}, {1, 1}}});
    const CrossSection direct = a - b, chain = (a + b) - b;
    EXPECT_EQ(direct.NumContour(), 2u);
    EXPECT_EQ(direct.NumVert(), 9u);
    EXPECT_NEAR(direct.Area(), 2.2606601731601734, 1e-12);
    for (const CrossSection& result : {chain, chain.Simplify()}) {
      ExpectClean(result, "(a + b) - b");
      EXPECT_EQ(result.NumContour(), 2u);
      EXPECT_EQ(result.NumVert(), 9u);
      EXPECT_NEAR(result.Area(), direct.Area(), 1e-12);
    }
  }
}

// Simplify arranges the contours again after it removes a vertex, which is a
// second operation on rounded crossings as well.
TEST(Boolean2Arrangement, CleanupStripsSimplify) {
  const Polygons little = {{{3, 1}, {2, 0}, {0, 2}},
                           {{2, 1}, {0, 4}, {3, 0}, {2, 0}, {0, 4}, {2, 4}},
                           {{1, 1}, {2, 0}, {3, 3}, {0, 0}, {3, 2}, {4, 2}}};
  // The same on whole numbers near 1e15.
  Polygons large = little;
  for (SimplePolygon& loop : large)
    for (vec2& v : loop) v = (v + vec2(1e6, -1e6)) * 0x1p30;
  for (const Polygons& in : {little, large}) {
    const CrossSection first = CrossSection::NonZero(in);
    ExpectClean(first, "NonZero");
    EXPECT_EQ(first.NumContour(), 6u);
    EXPECT_EQ(first.NumVert(), 38u);
    const CrossSection simple = first.Simplify();
    ExpectClean(simple, "Simplify");
    EXPECT_EQ(simple.NumContour(), 6u);
    EXPECT_EQ(simple.NumVert(), 37u);
    EXPECT_NEAR(simple.Area(), first.Area(), 1e-9 * first.Area());
  }
  EXPECT_NEAR(CrossSection::NonZero(little).Area(), 6.4621711621711615, 1e-12);
}

// The cleanup removes the strips of no width of random chains too.
TEST(Boolean2Arrangement, CleanupStripsRandom) {
  std::mt19937 rng(2);
  std::uniform_int_distribution<int> coordinate(0, 9), count(1, 3);
  const auto randomLoops = [&]() {
    Polygons polys(count(rng));
    for (SimplePolygon& loop : polys)
      for (int i = 0; i < 3; ++i)
        loop.push_back(vec2(coordinate(rng), coordinate(rng)));
    return polys;
  };
  int results = 0;
  for (int i = 0; i < 1000; ++i) {
    const CrossSection a(randomLoops()), b(randomLoops());
    const CrossSection chains[] = {(a + b) - b, (a + b) ^ a, a - (a - b),
                                   (a - b) + (a ^ b)};
    const CrossSection direct[] = {a - b, a, a ^ b, a};
    for (int k = 0; k < 4; ++k) {
      const std::string name =
          "case " + std::to_string(i) + " chain " + std::to_string(k);
      EXPECT_NEAR(chains[k].Area(), direct[k].Area(), 1e-9) << name;
      if (chains[k].IsEmpty()) continue;
      ExpectClean(chains[k], name);
      ++results;
    }
  }
  EXPECT_GT(results, 2000);
}

// Two crossings of the first arrangement round to one double, so a thin
// triangle shares an edge with a larger contour, in the opposite direction.
// The cleanup must not return that pair of edges: it is a wall of no width.
TEST(Boolean2Arrangement, CleanupOppositeEdges) {
  const Polygons in = {{{5.9152609308338736e-271, 3.5491565585003241e-271},
                        {1.1830521861667747e-271, 7.0983131170006483e-271},
                        {1.183052186268449e-271, 7.0983131168873373e-271}},
                       {{9.4644174893341977e-271, 7.0983131170006483e-271},
                        {3.5491565585003241e-271, 4.7322087446670988e-271},
                        {3.5491565578167902e-271, 4.7322087439794564e-271}},
                       {{1.1830521861667747e-271, 5.9152609308338736e-271},
                        {8.281365303167423e-271, 4.7322087446670988e-271},
                        {8.2813653050233314e-271, 4.7322087451542938e-271}},
                       {{1.1830521861667747e-271, 7.0983131170006483e-271},
                        {3.5491565585003241e-271, 4.7322087446670988e-271},
                        {3.5491565584635948e-271, 4.7322087445939485e-271}}};
  const auto input = PolygonsToInput(in);
  const OverlapResult r =
      ArrangeAndClean2D(input.first, input.second, WindRule::NonZero);
  EXPECT_FALSE(r.edges.empty());
  int opposite = 0;
  for (const EdgeM& e : r.edges)
    for (const EdgeM& f : r.edges)
      if (e.v0 == f.v1 && e.v1 == f.v0) ++opposite;
  EXPECT_EQ(opposite, 0);
}

// The cleanup runs once. Here it moves the bar's top edge up to the tip of the
// first triangle, 0.9999 of the precision above it, which puts the edge next
// to the tip of the second triangle, 1.0001 of the precision above the bar.
// The result may keep that tip apart from the edge or join it: both are valid.
// It must not hold a strip of no width or a place twice, and one more
// operation on it leaves nothing nearer than the precision.
TEST(Boolean2Arrangement, CleanupRunsOnce) {
  const Polygons in = {{{0, -1}, {10, -1}, {10, 0}, {0, 0}},
                       {{5, 0.9999e-11}, {5.3, 1}, {4.7, 1}},
                       {{4.99, 1.0001e-11}, {5.29, 1}, {4.69, 1}}};
  const CrossSection once(in);
  EXPECT_EQ(CountEqualPoints(once.ToPolygons()), 0);
  EXPECT_TRUE(once.NumVert() == 12 || once.NumVert() == 13) << once.NumVert();
  const CrossSection twice(once.ToPolygons());
  ExpectClean(twice, "second operation");
  EXPECT_NEAR(once.Area(), twice.Area(), 1e-9);
}

// The first result has two crossings on one edge of b, 1.2 times the precision
// apart, and each is rounded off that edge. Taking b away again leaves strips
// of no width between them and the edge, and the cleanup removes all of them.
// A third crossing lies between the two, within the precision of both. If the
// cleanup puts a point into an edge whose end then moves away from it, a
// contour stays with an area of 7e-7 and a perimeter of 4.6.
TEST(Boolean2Arrangement, CleanupNoFlatContour) {
  const double x = 68719476736.0;
  const CrossSection a(
      SimplePolygon{{x + 18, -x + 12}, {x + 15, -x + 2}, {x + 23, -x + 27}});
  const CrossSection b(SimplePolygon{
      {x + 24, -x + 1}, {x + 5, -x + 17}, {x + 30, -x + 16}, {x + 14, -x + 3}});
  const double ulp = 0x1p-16;  // of these coordinates
  for (const SimplePolygon& loop : ((a + b) - b).ToPolygons()) {
    double area = 0, perimeter = 0;
    for (size_t i = 0; i < loop.size(); ++i) {
      const vec2 p = loop[i] - loop[0];
      const vec2 q = loop[(i + 1) % loop.size()] - loop[0];
      area += la::cross(p, q) / 2;
      perimeter += la::length(q - p);
    }
    EXPECT_GT(std::abs(area), 2 * ulp * perimeter) << loop.size() << " points";
  }
}

// The same input. Along b's edge lie a corner of the first result, a crossing
// 0.65 of the precision from it, and a second corner 0.57 of the precision
// further on. The crossing joins one of the corners. The corners are 1.21 of
// the precision apart, so they must not become one point: the triangle that
// is left keeps its corner where it was.
TEST(Boolean2Arrangement, CleanupMoveLimit) {
  const double x = 68719476736.0;
  const CrossSection a(
      SimplePolygon{{x + 18, -x + 12}, {x + 15, -x + 2}, {x + 23, -x + 27}});
  const CrossSection b(SimplePolygon{
      {x + 24, -x + 1}, {x + 5, -x + 17}, {x + 30, -x + 16}, {x + 14, -x + 3}});
  const CrossSection sum = a + b;
  // Where a's right side leaves b.
  const vec2 corner(x + 15.783783, -x + 4.449318);
  const double precision = kMinRelativePrecision * x;
  const auto distance = [&](const CrossSection& cs) {
    double least = std::numeric_limits<double>::infinity();
    for (const SimplePolygon& loop : cs.ToPolygons())
      for (const vec2 v : loop) least = std::min(least, la::length(v - corner));
    return least;
  };
  ASSERT_LT(distance(sum), 1e-4);
  const CrossSection rest = sum - b;
  EXPECT_EQ(rest.NumContour(), 1u);
  EXPECT_EQ(rest.NumVert(), 3u);
  EXPECT_LT(distance(rest), 1e-4);
  EXPECT_NEAR(rest.Area(), (a - b).Area(), 30 * precision);
}

// A 64-gon that is 20 times the precision across, with sides just below the
// precision. Each vertex is within the precision of the next one, but the
// polygon is not a feature below the precision: it stays, with fewer vertices
// and an outline that moved by less than the precision.
TEST(Boolean2Arrangement, CleanupShortSides) {
  const double radius = 1e-11;  // the precision is 1e-12 here
  SimplePolygon ring;
  for (int i = 0; i < 64; ++i) {
    const double a = 2 * kPi * i / 64;
    ring.push_back({1 + radius * std::cos(a), radius * std::sin(a)});
  }
  ASSERT_LT(la::length(ring[1] - ring[0]), kMinRelativePrecision);
  const CrossSection result(ring);
  EXPECT_EQ(result.NumContour(), 1u);
  EXPECT_GE(result.NumVert(), 16u);
  EXPECT_LT(result.NumVert(), 64u);
  const vec2 size = result.Bounds().Size();
  EXPECT_NEAR(size.x, 2 * radius, 2e-12);
  EXPECT_NEAR(size.y, 2 * radius, 2e-12);
  EXPECT_NEAR(result.Area(), kPi * radius * radius, 2 * kPi * radius * 1e-12);
}

// The cleanup's guarantee: a point further than twice the precision from the
// boundary of the exact result is inside the cleaned result if and only if it
// is inside the exact one. Checks it at samples on a grid over the input and
// at `inside`, and checks that the cleaned result has no vertex further than
// that from the exact boundary, no place twice in a contour, and no contour
// without area. Returns how many of `inside` were far enough to be tested,
// and found inside both.
int CountKeptInside(const Polygons& in, const std::vector<vec2>& inside,
                    const std::string& name) {
  const auto input = PolygonsToInput(in);
  const OverlapResult e = Arrange2D(input.first, input.second, WindRule::Add);
  const Polygons exact = OutEdgesToPolygons(e.verts, e.edges);
  const OverlapResult c =
      ArrangeAndClean2D(input.first, input.second, WindRule::Add);
  const Polygons clean = OutEdgesToPolygons(c.verts, c.edges);
  vec2 lo(std::numeric_limits<double>::infinity()), hi = -lo;
  for (const vec2 v : input.first) {
    lo = la::min(lo, v);
    hi = la::max(hi, v);
  }
  const double precision =
      kMinRelativePrecision *
      std::max(la::maxelem(la::abs(lo)), la::maxelem(la::abs(hi)));
  // The rounding of the crossings and of the cleanup's grid is far below this.
  const double apart = 2.01 * precision;
  const auto distance = [&](vec2 s) {
    double least = std::numeric_limits<double>::infinity();
    for (const SimplePolygon& loop : exact) {
      for (size_t i = 0; i < loop.size(); ++i) {
        const vec2 a = loop[i], ab = loop[(i + 1) % loop.size()] - a;
        const double t = la::dot(s - a, ab) / la::dot(ab, ab);
        least = std::min(
            least, la::length(s - a - std::min(1.0, std::max(0.0, t)) * ab));
      }
    }
    return least;
  };
  int wrong = 0, kept = 0;
  const auto test = [&](vec2 s) {
    if (distance(s) <= apart) return false;
    const int w = Winding(exact, s);
    if (Winding(clean, s) != w) ++wrong;
    return w == 1;
  };
  const int n = 40;
  const vec2 margin(3 * precision, 3 * precision);
  const vec2 step = (hi - lo + margin + margin) / static_cast<double>(n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      test(lo - margin + vec2(i + 0.37, j + 0.61) * step);
  for (const vec2 s : inside)
    if (test(s)) ++kept;
  EXPECT_EQ(wrong, 0) << name;
  EXPECT_EQ(CountEqualPoints(clean), 0) << name;
  for (const SimplePolygon& loop : clean) {
    double area = 0, perimeter = 0;
    for (size_t i = 0; i < loop.size(); ++i) {
      const vec2 p = loop[i] - loop[0];
      const vec2 q = loop[(i + 1) % loop.size()] - loop[0];
      area += la::cross(p, q) / 2;
      perimeter += la::length(q - p);
      EXPECT_LE(distance(loop[i]), apart) << name;
    }
    EXPECT_GT(std::abs(area), 1e-3 * precision * perimeter) << name;
  }
  return kept;
}

// Shapes with features just below and just above the precision, at three
// distances from the origin. `at` places a point given in units of the
// precision. What is wide enough to hold a point further than twice the
// precision from its boundary must keep that point.
TEST(Boolean2Arrangement, CleanupWideFeatures) {
  for (const double scale : {1.0, 1000.0, 0x1p36}) {
    const double precision = kMinRelativePrecision * scale;
    const auto at = [&](double u, double v) {
      return vec2(scale * 0.75 + precision * u, -scale + precision * v);
    };
    const auto name = [&](const std::string& what, double x, double y) {
      return what + " " + std::to_string(x) + " " + std::to_string(y) + " at " +
             std::to_string(scale);
    };
    // Regular polygons with `side` in units of the precision.
    for (const int n : {8, 64, 200}) {
      for (const double side : {0.5, 0.98, 1.02, 1.5}) {
        const double radius = side / (2 * std::sin(kPi / n));
        SimplePolygon ring;
        for (int i = 0; i < n; ++i)
          ring.push_back(at(radius * std::cos(2 * kPi * i / n),
                            radius * std::sin(2 * kPi * i / n)));
        const int kept =
            CountKeptInside({ring}, {at(0, 0)}, name("polygon", n, side));
        // The polygons of 8 are below the precision and may vanish.
        EXPECT_EQ(kept, radius * std::cos(kPi / n) > 2.1 ? 1 : 0)
            << name("polygon", n, side);
      }
    }
    // A slanted strip 60 long, alone and across a square.
    for (const double width : {0.5, 0.98, 1.02, 3.0, 5.0}) {
      const vec2 along(std::cos(0.3), std::sin(0.3));
      const vec2 across(-along.y, along.x);
      const auto corner = [&](double l, double w) {
        const vec2 p = l * along + w * across;
        return at(p.x, p.y);
      };
      const SimplePolygon strip = {corner(0, 0), corner(60, 0),
                                   corner(60, width), corner(0, width)};
      const std::vector<vec2> middle = {corner(10, width / 2),
                                        corner(50, width / 2)};
      const SimplePolygon square = {at(20, -15), at(40, -15), at(40, 25),
                                    at(20, 25)};
      EXPECT_EQ(CountKeptInside({strip}, middle, name("strip", width, 0)),
                width > 4.2 ? 2 : 0);
      EXPECT_EQ(
          CountKeptInside({strip, square}, middle, name("strip", width, 1)),
          width > 4.2 ? 2 : 0);
    }
    // A comb: a spine 6 thick with 12 teeth 6 long of width `tooth`, `gap`
    // apart. The corners where the teeth meet the spine are in a row.
    for (const vec2 comb : {vec2(0.6, 0.6), vec2(0.98, 0.98), vec2(1.02, 1.02),
                            vec2(0.4, 2.5), vec2(2.5, 0.4), vec2(5, 5)}) {
      const double tooth = comb.x, gap = comb.y, pitch = tooth + gap;
      SimplePolygon loop = {at(0, -6), at(12 * pitch, -6)};
      std::vector<vec2> inside = {at(6, -3), at(7, -3)};
      for (int i = 11; i >= 0; --i) {
        loop.push_back(at(i * pitch + tooth, 0));
        loop.push_back(at(i * pitch + tooth, 6));
        loop.push_back(at(i * pitch, 6));
        loop.push_back(at(i * pitch, 0));
        if (tooth > 4.2) inside.push_back(at(i * pitch + tooth / 2, 3));
      }
      EXPECT_EQ(CountKeptInside({loop}, inside, name("comb", tooth, gap)),
                static_cast<int>(inside.size()));
    }
    // Thin triangles through the top of a bar, so that their crossings with
    // it are in a row, `pitch` apart.
    for (const double pitch : {0.3, 0.7, 0.98, 1.5}) {
      Polygons polys = {{at(-10, -8), at(40, -8), at(40, 0), at(-10, 0)}};
      for (int i = 0; i < 12; ++i)
        polys.push_back({at(2 * i * pitch, -3), at((2 * i + 1.5) * pitch, -3),
                         at((2 * i + 0.75) * pitch, 9)});
      EXPECT_EQ(CountKeptInside(polys, {at(0, -4), at(30, -4)},
                                name("needles", pitch, 0)),
                2);
    }
  }
}

// Three lines through nearly one point: the three crossings are 8e-14 apart.
// No end of an edge is near another edge, so only the short pieces between
// the crossings show that something is near.
TEST(Boolean2Arrangement, CleanupShortPieces) {
  const double d = 0x1p-43;
  const Polygons in = {{{-1, 0}, {0, -3}, {1, 0}},
                       {{0, -1}, {3, 0}, {0, 1}},
                       {{-1, -1 + d}, {1, 1 + d}, {-3, 3}}};
  EXPECT_LT(Clearance(Arrange(in, WindRule::Add)), 1e-13);
  ExpectClean(CrossSection(in), "three lines through nearly one point");
}

// Three nearly parallel lines that cross each other: a hole 1.9e-6 long and
// 8.9e-16 high. It has no short piece and no end of an edge near another
// edge. Only the directions of the pieces around each crossing show it.
TEST(Boolean2Arrangement, CleanupNearParallel) {
  const double th = 0x1p-30, c = 0x1p-20;
  const Polygons in = {{{-1, 0}, {0, -3}, {1, 0}},
                       {{-1, th * (c - 1)}, {1, th * (c + 1)}, {0, 3}},
                       {{-1, th * (1 + c)}, {1, -th * (1 - c)}, {0, 3}}};
  EXPECT_LT(Clearance(Arrange(in, WindRule::Add)), 1e-15);
  ExpectClean(CrossSection(in), "three nearly parallel lines");
}

// Output with nothing nearer than the precision comes back as the exact
// arrangement made it: the same vertices and edges.
TEST(Boolean2Arrangement, CleanupNoOp) {
  Polygons bars, bricks;
  for (int i = 0; i < 8; ++i) {
    bars.push_back(Square(2 * i + 0.123, -1, 2 * i + 1.123, 16));
    bars.push_back(Square(-1, 2 * i + 0.321, 16, 2 * i + 1.321));
    // Each brick's corners are on the sides of the bricks above and below.
    for (int j = 0; j < 8; ++j)
      bricks.push_back(Square(2 * i + j % 2, j, 2 * i + j % 2 + 2, j + 1));
  }
  const Polygons circles = {
      CrossSection::Circle(1, {1000}).ToPolygons()[0],
      Moved(CrossSection::Circle(1, {1000}).ToPolygons()[0], {0.5, 0.1})};
  const Polygons star = {{{0, 0}, {9, 1}, {1, 5}, {5, -3}, {7, 6}}};
  for (const Polygons& in : {bars, bricks, circles, star}) {
    const auto input = PolygonsToInput(in);
    for (const WindRule rule : kRules) {
      const OverlapResult exact = Arrange2D(input.first, input.second, rule);
      const OverlapResult clean =
          ArrangeAndClean2D(input.first, input.second, rule);
      ASSERT_EQ(clean.verts.size(), exact.verts.size());
      ASSERT_EQ(clean.edges.size(), exact.edges.size());
      for (size_t i = 0; i < exact.verts.size(); ++i)
        EXPECT_EQ(clean.verts[i], exact.verts[i]);
      for (size_t i = 0; i < exact.edges.size(); ++i) {
        EXPECT_EQ(clean.edges[i].v0, exact.edges[i].v0);
        EXPECT_EQ(clean.edges[i].v1, exact.edges[i].v1);
      }
    }
  }
  // And a second pass over a regular result returns it, up to the order of
  // the contours and where each starts.
  const auto sorted = [](Polygons polys) {
    for (SimplePolygon& loop : polys)
      std::rotate(loop.begin(), std::min_element(loop.begin(), loop.end()),
                  loop.end());
    std::sort(polys.begin(), polys.end());
    return polys;
  };
  const CrossSection result = CrossSection(bars) - CrossSection(star);
  EXPECT_EQ(sorted(CrossSection(result.ToPolygons()).ToPolygons()),
            sorted(result.ToPolygons()));
}

// The arrangement does not depend on the order of the vertices and edges of
// its input. Contours come in long runs that rise or fall, which sort by a
// merge of the runs. The same input in a random order sorts another way, and
// gives the same vertices and edges.
TEST(Boolean2Arrangement, InputOrder) {
  std::mt19937 rng(3);
  struct Case {
    int numLoop, numVert;
  };
  // Few and many runs, an odd number of them, runs too short to merge, and an
  // input above the size where the sort is parallel.
  for (const Case c : {Case{1, 200}, Case{2, 200}, Case{3, 1001}, Case{5, 333},
                       Case{7, 40}, Case{2, 6000}}) {
    std::vector<vec2> verts;
    std::vector<EdgeM> edges;
    for (int loop = 0; loop < c.numLoop; ++loop) {
      const int base = verts.size();
      for (int i = 0; i < c.numVert; ++i) {
        // Each loop starts at another angle, so the runs break elsewhere.
        const double angle = loop + 2 * kPi * i / c.numVert;
        verts.push_back(vec2(0.3 * loop, 0.1 * loop) +
                        vec2(std::cos(angle), std::sin(angle)));
        edges.push_back({base + i, base + (i + 1) % c.numVert, 1});
      }
    }
    std::vector<int> to(verts.size());
    std::iota(to.begin(), to.end(), 0);
    std::shuffle(to.begin(), to.end(), rng);
    std::vector<vec2> mixedVerts(verts.size());
    for (size_t i = 0; i < verts.size(); ++i) mixedVerts[to[i]] = verts[i];
    std::vector<EdgeM> mixedEdges;
    for (const EdgeM& e : edges)
      mixedEdges.push_back({to[e.v0], to[e.v1], e.mult});
    std::shuffle(mixedEdges.begin(), mixedEdges.end(), rng);
    for (const WindRule rule : kRules) {
      const OverlapResult inRuns = Arrange2D(verts, edges, rule);
      const OverlapResult mixed = Arrange2D(mixedVerts, mixedEdges, rule);
      if (rule == WindRule::Add) {
        EXPECT_GT(inRuns.edges.size(), 0u);
      }
      ASSERT_EQ(inRuns.verts.size(), mixed.verts.size());
      ASSERT_EQ(inRuns.edges.size(), mixed.edges.size());
      for (size_t i = 0; i < inRuns.verts.size(); ++i)
        ASSERT_EQ(inRuns.verts[i], mixed.verts[i]);
      for (size_t i = 0; i < inRuns.edges.size(); ++i) {
        ASSERT_EQ(inRuns.edges[i].v0, mixed.edges[i].v0);
        ASSERT_EQ(inRuns.edges[i].v1, mixed.edges[i].v1);
      }
    }
  }
}

// The number of pairs of output edges that meet anywhere but at an end of
// both. For input on whole numbers up to 64: two points of its arrangement
// that differ are more than 1e-8 apart, and so are a point and an edge that
// it is not on.
int CountMeetings(const OverlapResult& r) {
  const auto isOn = [](vec2 p, vec2 a, vec2 b) {
    const vec2 ab = b - a;
    const double t = la::dot(p - a, ab) / la::dot(ab, ab);
    return la::length(p - a - std::min(1.0, std::max(0.0, t)) * ab) < 1e-9;
  };
  int count = 0;
  for (size_t i = 0; i < r.edges.size(); ++i) {
    const EdgeM& e = r.edges[i];
    const vec2 a = r.verts[e.v0], b = r.verts[e.v1];
    for (size_t j = i + 1; j < r.edges.size(); ++j) {
      const EdgeM& f = r.edges[j];
      const vec2 c = r.verts[f.v0], d = r.verts[f.v1];
      // Boxes apart by more than the tolerance: most pairs.
      if (std::min(c.x, d.x) > std::max(a.x, b.x) + 1e-9 ||
          std::min(a.x, b.x) > std::max(c.x, d.x) + 1e-9 ||
          std::min(c.y, d.y) > std::max(a.y, b.y) + 1e-9 ||
          std::min(a.y, b.y) > std::max(c.y, d.y) + 1e-9)
        continue;
      bool meets = false;
      for (const int v : {f.v0, f.v1})
        meets |= v != e.v0 && v != e.v1 && isOn(r.verts[v], a, b);
      for (const int v : {e.v0, e.v1})
        meets |= v != f.v0 && v != f.v1 && isOn(r.verts[v], c, d);
      meets |= la::cross(b - a, c - a) * la::cross(b - a, d - a) < 0 &&
               la::cross(d - c, a - c) * la::cross(d - c, b - c) < 0;
      if (meets) ++count;
    }
  }
  return count;
}

SimplePolygon Transposed(SimplePolygon loop) {
  for (vec2& v : loop) v = vec2(v.y, v.x);
  return loop;
}

// Inputs on whole numbers from 0 to 64 that try the search for near edges:
// many edges, so that the search cuts the plane into many strips, and edges
// much longer than a strip is high.
std::vector<std::pair<std::string, Polygons>> SearchInputs() {
  std::vector<std::pair<std::string, Polygons>> inputs;
  std::mt19937 rng(11);
  const auto whole = [&](int lo, int hi) {
    return static_cast<double>(std::uniform_int_distribution<int>(lo, hi)(rng));
  };
  {
    // Small triangles. Many ends have equal x or equal y, and some edges are
    // upright or level.
    Polygons in;
    for (int i = 0; i < 220; ++i) {
      const vec2 at(whole(6, 58), whole(6, 58));
      in.push_back({at + vec2(whole(-6, 6), whole(-6, 6)),
                    at + vec2(whole(-6, 6), whole(-6, 6)),
                    at + vec2(whole(-6, 6), whole(-6, 6))});
    }
    inputs.push_back({"small triangles", in});
  }
  {
    // Long slanted edges through many small squares, level bars and upright
    // bars.
    Polygons in;
    for (int k = 0; k < 14; ++k) {
      in.push_back({{0, 4.0 * k}, {64, 64 - 4.0 * k}, {64, 63 - 4.0 * k}});
      in.push_back({{4.0 * k + 1, 0}, {4.0 * k + 9, 64}, {4.0 * k + 8, 64}});
      in.push_back(Square(0, 4 * k + 1, 64, 4 * k + 2));
      in.push_back(Square(4 * k + 2, 0, 4 * k + 3, 64));
    }
    for (int i = 0; i < 120; ++i) {
      const double x = whole(0, 62), y = whole(0, 62);
      in.push_back(Square(x, y, x + whole(1, 2), y + whole(1, 2)));
    }
    inputs.push_back({"long edges", in});
  }
  {
    // Many edges through one point, some ending there, and small squares all
    // around, so that the point is deep inside the order of the edges.
    Polygons in;
    const vec2 center(32, 32);
    for (int i = 0; i < 40; ++i) {
      vec2 dir(whole(-8, 8), whole(-8, 8));
      if (dir.x == 0 && dir.y == 0) dir.x = 1;
      const vec2 third(whole(0, 64), whole(0, 64));
      in.push_back({center - dir, center + 3.0 * dir, third});
      in.push_back({center, center + dir + vec2(whole(-3, 3), whole(-3, 3)),
                    center + vec2(whole(-9, 9), whole(-9, 9))});
    }
    for (int i = 0; i < 150; ++i) {
      const double x = whole(0, 63), y = whole(0, 63);
      in.push_back(Square(x, y, x + 1, y + 1));
    }
    inputs.push_back({"through one point", in});
  }
  {
    // Closed chains inside each other: rings on rounded circles, squares
    // around the same center, and boxes that share their upright sides.
    Polygons in;
    for (int radius = 2; radius <= 30; ++radius) {
      SimplePolygon ring;
      for (int i = 0; i < 24; ++i) {
        const double angle = 2 * kPi * i / 24;
        ring.push_back({std::round(32 + radius * std::cos(angle)),
                        std::round(32 + radius * std::sin(angle))});
      }
      in.push_back(ring);
      in.push_back(
          Square(32 - radius, 32 - radius, 32 + radius - 1, 32 + radius - 1));
    }
    for (int k = 0; k < 16; ++k) in.push_back(Square(10, k, 20, 64 - k));
    inputs.push_back({"nested chains", in});
  }
  {
    // A stack of level bars and a row of upright ones.
    Polygons in;
    for (int k = 0; k < 16; ++k) {
      in.push_back(Square(0, 4 * k, 64, 4 * k + 1));
      in.push_back(Square(4 * k + 1, 0, 4 * k + 3, 64));
    }
    for (int k = 0; k < 64; ++k) in.push_back(Square(k, k, k + 1, 64));
    inputs.push_back({"bars", in});
  }
  // The same with x and y exchanged, since the strips are level.
  const size_t num = inputs.size();
  for (size_t i = 0; i < num; ++i) {
    Polygons turned;
    for (const SimplePolygon& loop : inputs[i].second)
      turned.push_back(Transposed(loop));
    inputs.push_back({inputs[i].first + ", transposed", turned});
  }
  return inputs;
}

// Under the even-odd rule the output holds a piece of every input edge that
// an odd number of edges cover. So if the search for near edges misses two
// edges that meet, two edges of the output meet away from their ends, or the
// fill is wrong. Each pair of output edges is tested here, without a search.
TEST(Boolean2Arrangement, SearchMeetingEdges) {
  for (const auto& input : SearchInputs()) {
    const std::string& name = input.first;
    const Polygons& in = input.second;
    const auto verts = PolygonsToInput(in);
    ASSERT_GT(verts.second.size(), 300u) << name;
    const OverlapResult r =
        Arrange2D(verts.first, verts.second, WindRule::EvenOdd);
    // The input meets itself, so the output has points that the input lacks.
    EXPECT_GT(r.verts.size(), verts.first.size()) << name;
    EXPECT_EQ(CountMeetings(r), 0) << name;
    for (const WindRule rule : {WindRule::EvenOdd, WindRule::NonZero}) {
      const Polygons out = Arrange(in, rule);
      int wrong = 0;
      for (int i = 0; i < 64; ++i) {
        for (int j = 0; j < 64; ++j) {
          // On no edge: no line through two whole points is this close to
          // these fractions.
          const vec2 s(i + 0.318309886, j + 0.618033989);
          const int expect = IsFilled(rule, Winding(in, s)) ? 1 : 0;
          if (Winding(out, s) != expect) ++wrong;
        }
      }
      EXPECT_EQ(wrong, 0) << name << " rule " << static_cast<int>(rule);
    }
  }
}

// Long edges with small triangles that each point a corner at one of them,
// a third of the cleanup's length away from it. The cleanup must find every
// such corner, whichever strip of the long edge it is next to.
TEST(Boolean2Arrangement, SearchEndNearLongEdge) {
  // The rise of the long edges over a run of 60: level, shallow and steep.
  for (const double rise : {0.0, 1.0, 20.0, 150.0}) {
    for (const bool transpose : {false, true}) {
      const std::string name =
          "rise " + std::to_string(rise) + (transpose ? ", transposed" : "");
      Polygons in;
      const double length = CleanupLength(64);
      const int numLong = rise > 60 ? 8 : 13;
      for (int k = 0; k < numLong; ++k) {
        // A thin triangle. Its long edge from a to b has the triangle on its
        // left.
        const vec2 a = rise > 60 ? vec2(5.0 * k, 0) : vec2(0, 3.0 * k);
        const vec2 b =
            a + (rise > 60 ? vec2(60 * 60 / rise, 60) : vec2(60, rise));
        in.push_back({a, b, b + (rise > 60 ? vec2(-1, 0) : vec2(0, 1))});
        const vec2 along = la::normalize(b - a);
        const vec2 out(along.y, -along.x);
        for (int i = 0; i < 30; ++i) {
          const vec2 corner = a + (0.03 + 0.0317 * i + 0.0009 * k) * (b - a) +
                              0.3 * length * out;
          in.push_back({corner, corner + 0.5 * out + 0.2 * along,
                        corner + 0.5 * out - 0.2 * along});
        }
      }
      if (transpose)
        for (SimplePolygon& loop : in) loop = Transposed(loop);
      const auto verts = PolygonsToInput(in);
      ASSERT_GT(verts.second.size(), 700u) << name;
      const OverlapResult exact =
          Arrange2D(verts.first, verts.second, WindRule::NonZero);
      EXPECT_LT(Clearance(OutEdgesToPolygons(exact.verts, exact.edges)),
                0.5 * length)
          << name;
      const OverlapResult clean =
          ArrangeAndClean2D(verts.first, verts.second, WindRule::NonZero);
      // The cleanup's own length is that of the largest coordinate, below 64.
      double scale = 0;
      for (const vec2& v : verts.first)
        scale = std::max({scale, std::abs(v.x), std::abs(v.y)});
      EXPECT_GT(Clearance(OutEdgesToPolygons(clean.verts, clean.edges)),
                CleanupLength(scale))
          << name;
    }
  }
}

// A corner a of a triangle is 0.9 lengths above a corner of another, so it
// moves down to that corner, and its edge to b moves with it. A third
// triangle's corner p is 1.7 lengths below that edge before it moves, and 0.8
// lengths after. The edge must go through p, which the cleanup only finds if
// it looks two lengths around each edge, not one.
TEST(Boolean2Arrangement, CleanupMovedEdge) {
  const double length = 1e-3;
  // Transposed too, since the search works in level strips.
  for (const bool transpose : {false, true}) {
    const vec2 p(3 * length, -1.7 * length);
    // The corner that stays is left of a both ways, so it has the lower id.
    Polygons in = {
        {{0, 0}, {100, 0}, {50, 50}},
        {{-0.1 * length, -0.9 * length}, {-50, 10}, {-50, -50}},
        {p, p + vec2(-10, -50), p + vec2(10, -50)},
    };
    if (transpose)
      for (SimplePolygon& loop : in) loop = Reversed(Transposed(loop));
    const std::string name = transpose ? "transposed" : "as is";
    const auto verts = PolygonsToInput(in);
    const OverlapResult exact =
        Arrange2D(verts.first, verts.second, WindRule::Add);
    // Only the two corners are within the length of anything.
    const double before =
        Clearance(OutEdgesToPolygons(exact.verts, exact.edges));
    EXPECT_GT(before, 0.85 * length) << name;
    EXPECT_LT(before, length) << name;
    bool joined = false;
    const OverlapResult clean = ArrangeAndClean2D(
        verts.first, verts.second, WindRule::Add, length, &joined);
    EXPECT_TRUE(joined) << name;
    EXPECT_GT(Clearance(OutEdgesToPolygons(clean.verts, clean.edges)), length)
        << name;
  }
}

// Two edges cross a quarter of a grid step up and right of the origin, which
// is a corner of a third triangle and on neither edge. No edge joins the
// crossing and the corner, and the cleanup's grid has one point for both. It
// must count that as a change, or it returns the two as they are.
TEST(Boolean2Arrangement, CleanupSharedGridPoint) {
  const double step = 0x1p-51;  // of the grid, for coordinates up to 3
  for (const bool transpose : {false, true}) {
    Polygons in = {{{-1, 0}, {3, step}, {1, 2}},
                   {{0, -1}, {2, 1}, {step, 3}},
                   {{0, 0}, {-2, -1}, {-1, -2}}};
    if (transpose)
      for (SimplePolygon& loop : in) loop = Reversed(Transposed(loop));
    const auto verts = PolygonsToInput(in);
    // How many places the output has vertices at within a grid step of the
    // origin.
    const auto numAtOrigin = [&](const OverlapResult& r) {
      std::vector<std::pair<double, double>> places;
      for (const EdgeM& e : r.edges)
        for (const int v : {e.v0, e.v1})
          if (la::length(r.verts[v]) < step)
            places.push_back({r.verts[v].x, r.verts[v].y});
      std::sort(places.begin(), places.end());
      places.erase(std::unique(places.begin(), places.end()), places.end());
      return places.size();
    };
    const OverlapResult exact =
        Arrange2D(verts.first, verts.second, WindRule::Add);
    EXPECT_EQ(numAtOrigin(exact), 2u) << transpose;
    bool joined = false;
    const OverlapResult clean = ArrangeAndClean2D(verts.first, verts.second,
                                                  WindRule::Add, -1, &joined);
    EXPECT_TRUE(joined) << transpose;
    EXPECT_EQ(numAtOrigin(clean), 1u) << transpose;
  }
}

// A cleanup length far above the size of the input, up to the largest double:
// every vertex is within the length of the lowest one, so nothing is left. The
// same for input that is one point, and for a length that is not finite.
TEST(Boolean2Arrangement, CleanupHugeLength) {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const double size : {1.0, 0x1p-900, 0x1p900, 0.0}) {
    // A size of zero gives three equal vertices.
    const Polygons in = {{{0, 0}, {size, 0}, {0, size}},
                         {{size, size}, {0.5 * size, 0}, {0, 0.25 * size}}};
    const auto verts = PolygonsToInput(in);
    ASSERT_EQ(verts.second.size(), 6u);
    for (const double ratio :
         {2.0, 16.0, 256.0, 4096.0, 65536.0, 0x1p52, 0x1p53, 0x1p54, 0x1p60,
          0x1p100, 1e30, 0x1p1000, inf, nan}) {
      double length = ratio * size;
      if (size == 0)
        length = ratio == inf || ratio != ratio ? ratio : 1 / ratio;
      if (size > 1 && ratio > 0x1p100 && ratio < inf)
        length = std::numeric_limits<double>::max();
      for (const WindRule rule : kRules) {
        bool joined = true;
        const OverlapResult r =
            ArrangeAndClean2D(verts.first, verts.second, rule, length, &joined);
        EXPECT_TRUE(r.edges.empty()) << size << " " << ratio;
        if (!std::isfinite(length)) {
          EXPECT_FALSE(joined);
        }
      }
    }
  }
}

// The fill of the output at points with these fractions, which are on no
// line through two whole points up to 64, against the winding of the input.
int CountWrongFillOffLines(const Polygons& in, WindRule rule, int lo, int hi) {
  const Polygons out = Arrange(in, rule);
  int wrong = 0;
  for (int i = lo; i < hi; ++i) {
    for (int j = lo; j < hi; ++j) {
      const vec2 s(i + 0.318309886, j + 0.618033989);
      const int expect = IsFilled(rule, Winding(in, s)) ? 1 : 0;
      if (Winding(out, s) != expect) ++wrong;
    }
  }
  return wrong;
}

// Three inputs of a few edges, each of which a search can get wrong in one
// way: a corner within the cleanup's length of an edge whose box it is not
// in, a crossing of two edges that start far apart, and a part whose nearest
// edge on its left is not the one that starts nearest.
TEST(Boolean2Arrangement, SearchSmallInputs) {
  {
    // The lowest corner of the triangle is 0.4 lengths above the top edge of
    // the first loop. The far square stretches the range in x.
    const double length = 1e-3;
    const Polygons in = {{{0, 0},
                          {-0.2, -0.3},
                          {-0.2, -0.7},
                          {0, -1},
                          {1, -1},
                          {1.2, -0.7},
                          {1.2, -0.3},
                          {1, 0}},
                         {{0.5, 0.4 * length}, {0.7, 1}, {0.3, 1}},
                         Square(10000, 0, 10001, 1)};
    for (const bool transpose : {false, true}) {
      Polygons turned = in;
      if (transpose)
        for (SimplePolygon& loop : turned) loop = Reversed(Transposed(loop));
      const auto verts = PolygonsToInput(turned);
      EXPECT_EQ(verts.second.size(), 15u);
      bool joined = false;
      ArrangeAndClean2D(verts.first, verts.second, WindRule::Add, length,
                        &joined);
      EXPECT_TRUE(joined) << transpose;
      joined = true;
      ArrangeAndClean2D(verts.first, verts.second, WindRule::Add, 0.3 * length,
                        &joined);
      EXPECT_FALSE(joined) << transpose;
    }
  }
  const Polygons crossing = {{{9, 1}, {8, 1}, {4, 5}},
                             {{3, 1}, {1, 0}, {1, 5}},
                             {{0, 1}, {8, 2}, {2, 4}}};
  const Polygons beside = {{{1, 3}, {0, 2}, {2, 4}},
                           {{2, 0}, {4, 2}, {1, 1}},
                           {{4, 1}, {0, 4}, {1, 1}}};
  for (const Polygons& in : {crossing, beside}) {
    for (const bool transpose : {false, true}) {
      Polygons turned = in;
      if (transpose)
        for (SimplePolygon& loop : turned) loop = Transposed(loop);
      const auto verts = PolygonsToInput(turned);
      const OverlapResult r =
          Arrange2D(verts.first, verts.second, WindRule::EvenOdd);
      EXPECT_GT(r.verts.size(), verts.first.size());
      EXPECT_EQ(CountMeetings(r), 0);
      for (const WindRule rule : kRules)
        EXPECT_EQ(CountWrongFillOffLines(turned, rule, -1, 10), 0)
            << static_cast<int>(rule) << " " << transpose;
    }
  }
}

// SortRuns gives what std::sort gives, for the patterns that it treats in
// different ways: one run, runs too short to merge, long runs that rise or
// fall, an odd and an even number of them, and equal keys. The sizes are
// around the ones where it changes its way: 64 elements, and the size where
// the library's sorts become parallel.
TEST(Boolean2Arrangement, SortRunsPatterns) {
  struct Item {
    int key, tag;
  };
  const auto byKey = [](const Item& p, const Item& q) { return p.key < q.key; };
  const auto byAll = [](const Item& p, const Item& q) {
    return p.key != q.key ? p.key < q.key : p.tag < q.tag;
  };
  const char* names[] = {"sorted",
                         "reversed",
                         "all equal",
                         "up and down by turns",
                         "pairs up and pairs down",
                         "teeth of 37 that rise",
                         "teeth of 37 that fall",
                         "teeth of 1000 that rise",
                         "teeth of 1000 that fall",
                         "teeth that rise and fall",
                         "rising with equal keys",
                         "falling with equal keys",
                         "random with equal keys"};
  std::mt19937 rng(5);
  const auto keyOf = [&](int pattern, int i, int n) -> int {
    switch (pattern) {
      case 0:
        return i;
      case 1:
        return n - i;
      case 2:
        return 7;
      case 3:
        return i % 2 ? -i : i;
      case 4:
        return i % 4 < 2 ? i : -i;
      case 5:
        return i % 37;
      case 6:
        return -(i % 37);
      case 7:
        return i % 1000;
      case 8:
        return -(i % 1000);
      case 9:
        return std::abs(i % 200 - 100);
      case 10:
        return i / 3 % 500;
      case 11:
        return -(i / 3 % 500);
      default:
        return static_cast<int>(rng() % (n / 4 + 1));
    }
  };
  for (const int n :
       {0,  1,   2,   7,   8,    31,    32,    33,    63,     64,
        65, 255, 256, 257, 9999, 10000, 10001, 99999, 100000, 100001}) {
    for (int pattern = 0; pattern < 13; ++pattern) {
      const std::string name =
          std::string(names[pattern]) + ", " + std::to_string(n);
      std::vector<Item> in(n);
      for (int i = 0; i < n; ++i) in[i] = {keyOf(pattern, i, n), i};
      std::vector<Item> want = in;
      std::sort(want.begin(), want.end(), byAll);
      const auto countDiffer = [&](const std::vector<Item>& got) {
        int differ = got.size() != want.size();
        for (size_t i = 0; i < got.size() && i < want.size(); ++i)
          differ += got[i].key != want[i].key || got[i].tag != want[i].tag;
        return differ;
      };
      // With an order of all elements, there is one right answer.
      std::vector<Item> got = in;
      SortRuns(got, byAll);
      EXPECT_EQ(countDiffer(got), 0) << name;
      // With equal elements: in order, and the same elements.
      got = in;
      SortRuns(got, byKey);
      EXPECT_TRUE(std::is_sorted(got.begin(), got.end(), byKey)) << name;
      std::sort(got.begin(), got.end(), byAll);
      EXPECT_EQ(countDiffer(got), 0) << name;
    }
  }
}

// The pairs that the strips give, each with the lower id first, in order.
std::vector<std::pair<int, int>> PairsOf(const Strips& strips) {
  std::vector<std::pair<int, int>> pairs;
  for (size_t strip = 0; strip < strips.NumStrip(); ++strip)
    strips.ForPairs(
        strip,
        [&](int i, int j) {
          pairs.push_back({std::min(i, j), std::max(i, j)});
        },
        [](int, int) { return 0; });
  std::sort(pairs.begin(), pairs.end());
  return pairs;
}

// Boxes that try the strips: `family` is one of kBoxFamilies.
const char* kBoxFamilies[] = {
    "equal",        "level",  "upright",       "through one point",
    "one huge box", "random", "bars by a pole"};
std::vector<Span> MakeBoxes(int family, int n) {
  std::vector<Span> boxes(n);
  std::mt19937 rng(0xB0A + n);
  const auto whole = [&](int lo, int hi) {
    return static_cast<int64_t>(
        std::uniform_int_distribution<int>(lo, hi)(rng));
  };
  // Random boxes are as dense for any number of them.
  const int range = std::max(20, static_cast<int>(3 * std::sqrt(n)));
  for (int i = 0; i < n; ++i) {
    Span& box = boxes[i];
    switch (family) {
      case 0:
        box = {0, 100, 0, 100};
        break;
      case 1:
        box = {200 * i, 200 * i + 300, 0, 1};
        break;
      case 2:
        box = {0, 1, 200 * i, 200 * i + 300};
        break;
      case 3:
        box = {-10000 - 100 * i, 10000 + 100 * i, -i, i};
        break;
      case 4:
        box = {100 * i, 100 * i + 1, 100 * (i % 3), 100 * (i % 3) + 1};
        if (i == n / 2) box = {-100000, 100000 * n, -100000, 100000};
        break;
      case 6:
        // Wide bars over one another, each over the next, in a low band
        // beside a tall pole: the whole strips are far higher than a bar.
        box = {0, 1000, 10 * i, 10 * i + 12};
        if (i == n - 1) box = {-100, -50, -5, 100000 * int64_t(n)};
        break;
      default:
        box.lo = whole(-range, range);
        box.bottom = whole(-range, range);
        box.hi = box.lo + whole(0, 7);
        box.top = box.bottom + whole(0, 7);
    }
    box.id = i;
    box.below = -1;
  }
  return boxes;
}

// For boxes, which have the same range in every strip, the strips give each
// pair that overlaps once and no other pair, and the items of a strip that
// reach a range of x are the ones that a scan of all boxes finds. Up to 40
// boxes fit one strip.
// The larger numbers take many strips, and more than one chunk of the build.
TEST(Boolean2Arrangement, StripsBoxPairs) {
  size_t mostStrips = 0, mostBoxes = 0;
  bool someCut = false;
  std::vector<int> sizes(40);
  std::iota(sizes.begin(), sizes.end(), 1);
  sizes.insert(sizes.end(), {100, 257, 1000, 9000});
  // One object for every build, as the arrangement has: nothing of a build
  // stays for the next one.
  Strips strips;
  for (int family = 0; family < 7; ++family) {
    for (const int n : sizes) {
      // These two have a pair for every two boxes.
      if (n > 1000 && (family == 0 || family == 3)) continue;
      for (const int64_t grow : {0, 25}) {
        const std::string name = std::string(kBoxFamilies[family]) + ", " +
                                 std::to_string(n) + " boxes, grown by " +
                                 std::to_string(grow);
        std::vector<Span> boxes = MakeBoxes(family, n);
        for (Span& box : boxes) {
          box.lo -= grow;
          box.hi += grow;
          box.bottom -= grow;
          box.top += grow;
        }
        strips.Build(n, [&](size_t i, int64_t, int64_t) { return boxes[i]; });
        strips.SetWider();
        mostStrips = std::max(mostStrips, strips.NumStrip());
        mostBoxes = std::max(mostBoxes, boxes.size());
        someCut |= !strips.row.empty();
        std::vector<std::pair<int, int>> want;
        for (int i = 0; i < n; ++i)
          for (int j = i + 1; j < n; ++j)
            if (boxes[i].lo <= boxes[j].hi && boxes[j].lo <= boxes[i].hi &&
                boxes[i].bottom <= boxes[j].top &&
                boxes[j].bottom <= boxes[i].top)
              want.push_back({i, j});
        EXPECT_TRUE(PairsOf(strips) == want) << name;
        // Left of a corner of some of the boxes: the boxes of its strip
        // that start at its x or left of it, and end at the limit or right of
        // it. The limit is none, and then the point's x, for the points in
        // the order of x: the limit of a strip must not fall.
        int wrong = 0;
        std::vector<std::pair<int64_t, int64_t>> corners;
        for (int q = 0; q < n; q += n / 30 + 1) {
          corners.push_back({boxes[q].lo, boxes[q].bottom});
          corners.push_back({boxes[q].hi, boxes[q].top});
        }
        std::sort(corners.begin(), corners.end());
        for (const bool limited : {false, true}) {
          for (const auto& [x, y] : corners) {
            const int64_t limit =
                limited ? x : std::numeric_limits<int64_t>::min();
            std::vector<int> got, expect;
            const int64_t strip = strips.StripOf(y);
            strips.ForReaching(strip, limit, x,
                               [&](const Span& s) { got.push_back(s.id); });
            std::sort(got.begin(), got.end());
            for (int i = 0; i < n; ++i)
              if (boxes[i].lo <= x && boxes[i].hi >= limit &&
                  strips.StripOf(boxes[i].bottom) <= strip &&
                  strip <= strips.StripOf(boxes[i].top))
                expect.push_back(i);
            if (got != expect) ++wrong;
          }
        }
        EXPECT_EQ(wrong, 0) << name;
      }
    }
  }
  // Many strips, whatever height the build chooses for them.
  EXPECT_GT(mostStrips, 8u);
  // The build takes 4096 items to a chunk.
  EXPECT_GT(mostBoxes, 2 * 4096u);
  // Some whole strips were cut into lower ones.
  EXPECT_TRUE(someCut);
  // No items after many: no strips.
  strips.Build(0, [](size_t, int64_t, int64_t) { return Span(); });
  EXPECT_EQ(strips.NumStrip(), 0u);
}

// Few items in one strip skip the passes of the build. The strips are then
// the same in every field as the ones that the passes give, for boxes and for
// slanted segments, whose spans depend on the strip.
TEST(Boolean2Arrangement, StripsFewItems) {
  const auto same = [](const Strips& s, const Strips& t) {
    if (s.bottom != t.bottom || s.shift != t.shift || s.row != t.row ||
        s.numCut != t.numCut || s.start != t.start || s.below != t.below ||
        s.isDeep != t.isDeep || s.spans.size() != t.spans.size())
      return false;
    for (size_t i = 0; i < s.spans.size(); ++i) {
      const Span &p = s.spans[i], &q = t.spans[i];
      if (p.lo != q.lo || p.hi != q.hi || p.bottom != q.bottom ||
          p.top != q.top || p.id != q.id || p.below != q.below)
        return false;
    }
    return true;
  };
  std::vector<int> sizes(70);
  std::iota(sizes.begin(), sizes.end(), 1);
  sizes.insert(sizes.end(), {100, 255, 256, 257, 300});
  Strips direct, full;
  full.maxDirect = 0;
  int numOneStrip = 0, numMore = 0;
  for (const int n : sizes) {
    for (int family = 0; family < 7; ++family) {
      const std::vector<Span> boxes = MakeBoxes(family, n);
      const auto boxOf = [&](size_t i, int64_t, int64_t) { return boxes[i]; };
      direct.Build(n, boxOf);
      full.Build(n, boxOf);
      EXPECT_TRUE(same(direct, full)) << kBoxFamilies[family] << " " << n;
      (full.NumStrip() == 1 ? numOneStrip : numMore) += 1;
    }
    // Segments from a lower point to a higher one, in the order of x, long
    // and short.
    std::mt19937 rng(0x5E6 + n);
    std::uniform_int_distribution<int64_t> coord(-1000000, 1000000);
    std::vector<std::pair<IVec, IVec>> segments(n);
    for (auto& [a, b] : segments) {
      a = {coord(rng), coord(rng)};
      b = {a.x + coord(rng) % (n % 3 == 0 ? 50 : 500000),
           a.y + coord(rng) % 5000};
      if (b.x < a.x) std::swap(a, b);
    }
    std::sort(segments.begin(), segments.end(),
              [](const auto& s, const auto& t) {
                return s.first.x != t.first.x ? s.first.x < t.first.x
                                              : s.first.y < t.first.y;
              });
    const auto spanOf = [&](size_t i, int64_t y0, int64_t y1) {
      return SegmentSpan(segments[i].first, segments[i].second, i, 3, y0, y1);
    };
    direct.Build(n, spanOf);
    full.Build(n, spanOf);
    EXPECT_TRUE(same(direct, full)) << "segments " << n;
    (full.NumStrip() == 1 ? numOneStrip : numMore) += 1;
  }
  // Both kinds of build came up.
  EXPECT_GT(numOneStrip, 100);
  EXPECT_GT(numMore, 5);
}

struct Segment {
  IVec a, b;  // a is not right of b
};

// Which side of the line from a to b the point c is on, exactly.
int SideOf(IVec a, IVec b, IVec c) {
  const IVec u = b - a, v = c - a;
  return Sign(Int<1>(u.x) * Int<1>(v.y) - Int<1>(u.y) * Int<1>(v.x));
}

// Whether the segments have a point in common, exactly.
bool Meet(const Segment& s, const Segment& t) {
  const int c = SideOf(s.a, s.b, t.a), d = SideOf(s.a, s.b, t.b);
  const int a = SideOf(t.a, t.b, s.a), b = SideOf(t.a, t.b, s.b);
  if (c * d < 0 && a * b < 0) return true;
  const auto isInBox = [](const Segment& s, IVec p) {
    return s.a.x <= p.x && p.x <= s.b.x && std::min(s.a.y, s.b.y) <= p.y &&
           p.y <= std::max(s.a.y, s.b.y);
  };
  return (c == 0 && isInBox(s, t.a)) || (d == 0 && isInBox(s, t.b)) ||
         (a == 0 && isInBox(t, s.a)) || (b == 0 && isInBox(t, s.b));
}

// The distance of two segments that do not meet, rounded.
long double Apart(const Segment& s, const Segment& t) {
  const auto fromPoint = [](const Segment& s, IVec p) {
    const long double ux = s.b.x - s.a.x, uy = s.b.y - s.a.y;
    const long double vx = p.x - s.a.x, vy = p.y - s.a.y;
    const long double len2 = ux * ux + uy * uy;
    const long double place =
        len2 > 0 ? std::min(1.0L, std::max(0.0L, (ux * vx + uy * vy) / len2))
                 : 0;
    return std::hypot(vx - place * ux, vy - place * uy);
  };
  return std::min({fromPoint(s, t.a), fromPoint(s, t.b), fromPoint(t, s.a),
                   fromPoint(t, s.b)});
}

// Segments on whole numbers up to `size`: `family` is one of
// kSegmentFamilies.
const char* kSegmentFamilies[] = {"short", "long", "level, upright and short",
                                  "through one point", "moved copies"};
std::vector<Segment> MakeSegments(int family, int n, int64_t size,
                                  int64_t apart, std::mt19937_64& rng) {
  const auto whole = [&](int64_t lo, int64_t hi) {
    return std::uniform_int_distribution<int64_t>(lo, hi)(rng);
  };
  const int64_t reachOfShort =
      std::max<int64_t>(2, size / static_cast<int64_t>(std::sqrt(n)));
  const auto anywhere = [&]() {
    return IVec{whole(-size, size), whole(-size, size)};
  };
  const auto nearTo = [&](IVec p) {
    return IVec{
        std::min(size,
                 std::max(-size, p.x + whole(-reachOfShort, reachOfShort))),
        std::min(size,
                 std::max(-size, p.y + whole(-reachOfShort, reachOfShort)))};
  };
  std::vector<Segment> segments;
  const IVec center = {whole(-size / 4, size / 4), whole(-size / 4, size / 4)};
  for (int i = 0; i < n; ++i) {
    Segment s;
    const IVec at = anywhere();
    switch (family) {
      case 0:
        s = {nearTo(at), nearTo(at)};
        break;
      case 1:
        s = {at, anywhere()};
        break;
      case 2:
        if (i % 3 == 0)
          s = {at, {whole(-size, size), at.y}};
        else if (i % 3 == 1)
          s = {at, {at.x, whole(-size, size)}};
        else
          s = {nearTo(at), nearTo(at)};
        break;
      case 3: {
        const IVec half = {whole(-size / 2, size / 2),
                           whole(-size / 2, size / 2)};
        s = {{center.x - half.x, center.y - half.y},
             {center.x + half.x, center.y + half.y}};
        break;
      }
      default:
        // Each odd one is the one before it, moved up or down by `apart`.
        if (i % 2 == 1) {
          s = segments.back();
          const int64_t by = s.a.y > 0 && s.b.y > 0 ? -apart : apart;
          s.a.y += by;
          s.b.y += by;
        } else {
          s = {{whole(-size, size), whole(-size / 2, size / 2)},
               {whole(-size, size), whole(-size / 2, size / 2)}};
        }
    }
    if (s.a.x > s.b.x) std::swap(s.a, s.b);
    segments.push_back(s);
  }
  return segments;
}

// A span of a segment in a strip must hold each point of the strip that is
// within `reach` of the segment. Such a point is within `reach` of a point of
// the segment between the rows y0 - reach and y1 + reach, so the span must
// reach `reach` further than the segment does at those two rows. Tested with
// exact products, on segments as long as the grid allows, where the place of
// the segment at a row is rounded by several grid steps.
TEST(Boolean2Arrangement, StripsSpanReach) {
  std::mt19937_64 rng(7);
  const auto whole = [&](int64_t lo, int64_t hi) {
    return std::uniform_int_distribution<int64_t>(lo, hi)(rng);
  };
  int tooNarrow = 0, widerThanBox = 0, clipped = 0, tried = 0;
  for (const int64_t size : {int64_t(1) << 10, (int64_t(1) << 53) - 1}) {
    for (int i = 0; i < 100000; ++i) {
      Segment s = {{whole(-size, size), whole(-size, size)},
                   {whole(-size, size), whole(-size, size)}};
      // Some are steep, where one row is less than a step in x.
      if (i % 4 == 0) s.b.x = s.a.x + whole(-size / 1024, size / 1024);
      s.b.x = std::min(size, std::max(-size, s.b.x));
      if (s.a.x > s.b.x) std::swap(s.a, s.b);
      const int64_t reach = i % 3 == 0   ? 1
                            : i % 3 == 1 ? whole(1, 100)
                                         : whole(1, size >> 8);
      const int64_t low = std::min(s.a.y, s.b.y), top = std::max(s.a.y, s.b.y);
      // A strip of some height that the segment reaches into.
      const int64_t height = int64_t(1) << whole(0, size > 2000 ? 54 : 11);
      const int64_t y0 =
          whole(low - reach - std::min(height, size), top + reach);
      const int64_t y1 = y0 + height - 1;
      if (y1 < low - reach) continue;
      ++tried;
      const Span span = SegmentSpan(s.a, s.b, 3, reach, y0, y1);
      EXPECT_EQ(span.id, 3);
      EXPECT_EQ(span.bottom, low - reach);
      EXPECT_EQ(span.top, top + reach);
      if (span.lo < s.a.x - reach || span.hi > s.b.x + reach) ++widerThanBox;
      if (span.lo > s.a.x - reach || span.hi < s.b.x + reach) ++clipped;
      const int64_t dx = s.b.x - s.a.x, dy = s.b.y - s.a.y;
      for (const int64_t row :
           {std::max(low, y0 - reach), std::min(top, y1 + reach)}) {
        if (dy == 0) {
          if (span.lo > s.a.x - reach || span.hi < s.b.x + reach) ++tooNarrow;
          continue;
        }
        // The segment is at x = a.x + (row - a.y) dx / dy there. The sign of
        // (x' - a.x) dy - (row - a.y) dx is that of x' - x, times that of dy.
        const auto sideOf = [&](int64_t x) {
          return (dy > 0 ? 1 : -1) * Sign(Int<1>(x - s.a.x) * Int<1>(dy) -
                                          Int<1>(row - s.a.y) * Int<1>(dx));
        };
        if (sideOf(span.lo + reach) > 0 || sideOf(span.hi - reach) < 0)
          ++tooNarrow;
      }
    }
  }
  EXPECT_EQ(tooNarrow, 0);
  EXPECT_EQ(widerThanBox, 0);
  // Many strips are lower than the segment, and cut it.
  EXPECT_GT(clipped, tried / 4);
  EXPECT_GT(tried, 100000);
}

// With the spans of segments, which differ from strip to strip, the strips
// give every two segments that meet or are within 2 reach - 2 of each other:
// what the arrangement asks of them. Each pair is tested here, without a
// search. At the large size the distance is rounded, so the test leaves out
// the pairs within 8 steps of that limit.
TEST(Boolean2Arrangement, StripsSegmentPairs) {
  std::mt19937_64 rng(13);
  size_t mostStrips = 0, mostSegments = 0;
  int numMeet = 0, numNear = 0;
  for (const int64_t size : {int64_t(1) << 10, (int64_t(1) << 53) - 1}) {
    const int64_t slack = size > 1 << 20 ? 8 : 0;
    for (int family = 0; family < 5; ++family) {
      for (const int n : {40, 300, 2000, 9000}) {
        // Long segments have a pair for most twos of them.
        if (n > (family == 0 ? 9000 : family == 2 ? 2000 : 300)) continue;
        for (const int64_t reach : {int64_t(1), int64_t(16), size >> 7}) {
          const std::string name = std::string(kSegmentFamilies[family]) +
                                   ", " + std::to_string(n) +
                                   " segments up to " + std::to_string(size) +
                                   ", reach " + std::to_string(reach);
          const int64_t within = 2 * reach - 2 - slack;
          const std::vector<Segment> segments =
              MakeSegments(family, n, size, std::max<int64_t>(within, 1), rng);
          Strips strips;
          strips.Build(n, [&](size_t i, int64_t y0, int64_t y1) {
            return SegmentSpan(segments[i].a, segments[i].b, i, reach, y0, y1);
          });
          mostStrips = std::max(mostStrips, strips.NumStrip());
          mostSegments = std::max(mostSegments, segments.size());
          const std::vector<std::pair<int, int>> pairs = PairsOf(strips);
          int twice = 0, missed = 0, farApart = 0;
          for (size_t k = 1; k < pairs.size(); ++k)
            twice += pairs[k] == pairs[k - 1];
          const auto gap = [&](int64_t lo0, int64_t hi0, int64_t lo1,
                               int64_t hi1) {
            return std::max<int64_t>({0,
                                      std::min(lo1, hi1) - std::max(lo0, hi0),
                                      std::min(lo0, hi0) - std::max(lo1, hi1)});
          };
          // No pair has boxes further apart than both reaches.
          for (const auto& [i, j] : pairs) {
            const Segment &s = segments[i], &t = segments[j];
            if (gap(s.a.x, s.b.x, t.a.x, t.b.x) > 2 * reach ||
                gap(s.a.y, s.b.y, t.a.y, t.b.y) > 2 * reach)
              ++farApart;
          }
          for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
              const Segment &s = segments[i], &t = segments[j];
              if (gap(s.a.x, s.b.x, t.a.x, t.b.x) > 2 * reach ||
                  gap(s.a.y, s.b.y, t.a.y, t.b.y) > 2 * reach)
                continue;
              const bool meet = Meet(s, t);
              if (!meet && (within <= 0 || Apart(s, t) > within)) continue;
              ++(meet ? numMeet : numNear);
              if (!std::binary_search(pairs.begin(), pairs.end(),
                                      std::make_pair(i, j)))
                ++missed;
            }
          }
          EXPECT_EQ(missed, 0) << name;
          EXPECT_EQ(farApart, 0) << name;
          EXPECT_EQ(twice, 0) << name;
        }
      }
    }
  }
  // Many strips, whatever height the build chooses for them.
  EXPECT_GT(mostStrips, 8u);
  EXPECT_GT(mostSegments, 2 * 4096u);
  // Both kinds of pair came up, many times.
  EXPECT_GT(numMeet, 10000);
  EXPECT_GT(numNear, 10000);
}

// The arrangement of the loops by the even-odd rule, for its counts of work.
OverlapResult ArrangeCounted(const Polygons& in) {
  const auto input = PolygonsToInput(in);
  return Arrange2D(input.first, input.second, WindRule::EvenOdd);
}

size_t NumEdges(const Polygons& polys) {
  size_t num = 0;
  for (const SimplePolygon& loop : polys) num += loop.size();
  return num;
}

// A tall thin pole makes the strips high, so that all that is in a thin band
// beside it shares a strip.
const SimplePolygon kPole = Square(-0.1, 0, -0.05, 1);

// The walk to the lowest point of a part looks at the spans of its strip from
// where the last walk of that strip ended. In a plate with a row of holes,
// the plate's lower edge reaches under every hole, and each walk skips the
// holes left of the last one by `wider`. So all the walks together look at a
// few spans for each hole, for any number of holes. This counts the spans,
// not the time.
TEST(Boolean2Arrangement, WalkRowOfHoles) {
  for (const size_t n : {1000, 4000}) {
    Polygons in = {Square(-10, -1, 20 * n, 20)};
    for (size_t i = 0; i < n; ++i)
      in.push_back(Square(20 * i, 0, 20 * i + 10, 10));
    const OverlapResult r = ArrangeCounted(in);
    EXPECT_GE(r.cost.walkSeen, n) << n;
    EXPECT_LE(r.cost.walkSeen, 16 * n) << n;
  }
}

// Bars nested in each other end left of a row of small parts, and a long bar
// that starts inside the innermost one reaches under the parts. Each walk to
// a part meets the long bar and then the nest, whose bars all end left of the
// front. The first walk links them past the nest, so the later ones do not
// follow it bar by bar.
TEST(Boolean2Arrangement, WalkNestedBars) {
  const size_t n = 4000, k = 100;
  const double d = 5e-10, y = 0.3, step = 0.1 / k;
  Polygons in = {kPole};
  for (size_t j = 0; j < k; ++j)
    in.push_back(
        Square(j * step, y + 2 * j * d, 0.4 - j * step, y + (2 * j + 1) * d));
  in.push_back(Square(0.1 + step / 2, y - 8 * d, 1.0001, y - 7 * d));
  for (size_t i = 0; i < n; ++i) {
    const double x = 0.5 + 0.5 * i / n;
    in.push_back(Square(x, y - 4 * d, x + 0.2 / n, y - 3 * d));
  }
  const OverlapResult r = ArrangeCounted(in);
  EXPECT_GE(r.cost.walkSeen, n);
  EXPECT_LE(r.cost.walkSeen, 8 * NumEdges(in));
}

// Level bars in a thin band that all start at one x. The walk to a bar
// crosses no edge that starts at the bar's x, so it does not look at the
// other bars.
TEST(Boolean2Arrangement, WalkEdgesAtSameX) {
  const size_t n = 2000;
  Polygons in = {kPole};
  for (size_t i = 0; i < n; ++i)
    in.push_back(Square(0, 2e-8 * (2 * i + 1), 1, 2e-8 * (2 * i + 2)));
  const OverlapResult r = ArrangeCounted(in);
  EXPECT_GE(r.cost.walkSeen, n);
  EXPECT_LE(r.cost.walkSeen, 8 * NumEdges(in));
}

// Squares in a row above long bars, beside a pole. The way up to a square
// passes the bars of its strip. A bar's box tells that it is between the
// level line and the square, so none takes an exact product.
TEST(Boolean2Arrangement, WalkFewExactTests) {
  const size_t bars = 1000, n = 20000;
  const double d = 5e-10, y = 0.3;
  Polygons in = {kPole};
  for (size_t j = 0; j < bars; ++j)
    in.push_back(Square(0, y + 2 * j * d, 1.0001, y + (2 * j + 1) * d));
  for (size_t i = 0; i < n; ++i) {
    const double x = 1.0 * i / n;
    in.push_back(
        Square(x, y + (2 * bars + 2) * d, x + 0.5 / n, y + (2 * bars + 3) * d));
  }
  const OverlapResult r = ArrangeCounted(in);
  EXPECT_GE(r.cost.walkSeen, 16 * n);
  EXPECT_LE(r.cost.walkTested, NumEdges(in));
}

// Squares that are all within the cleanup's length of each other, beside a
// far square that sets that length. The cleanup joins them all into their
// lowest point. Its list of the points beside an edge holds nothing: none of
// their edges is left, and the far square is near no point.
TEST(Boolean2Arrangement, CleanupManyNearEdges) {
  const int n = 200;
  Polygons in = {Square(0x1p52, 0, 0x1p52 + 0x1p40, 0x1p40)};
  for (int i = 0; i < n; ++i)
    in.push_back(Square(10 * i, 4 * (i % 2), 10 * i + 1, 4 * (i % 2) + 1));
  const auto input = PolygonsToInput(in);
  bool joined = false;
  const OverlapResult r =
      ArrangeAndClean2D(input.first, input.second, WindRule::Add, -1, &joined);
  EXPECT_TRUE(joined);
  EXPECT_EQ(r.edges.size(), 4u);
  EXPECT_EQ(r.cost.snapKept, 0u);
}

// Level bars in a low band beside a tall pole. The whole strips are as high
// as all the bars, and the strips that they are cut into hold few bars each.
// So the search does not try every two bars. The same holds when no two bars
// start at one x, when the band is far thinner than a whole strip, and when
// one bar in it is far longer than the others. The strips are no more than
// the items, however thin the band is.
TEST(Boolean2Arrangement, StripsBandBesidePole) {
  struct Band {
    const char* name;
    int64_t shear;
    int thick;  // a bar is 2^thick rows thick
    bool oneLong;
  };
  for (const Band& band :
       {Band{"plain", 0, 24, false}, Band{"sheared", 1000, 24, false},
        Band{"thin", 0, 4, false}, Band{"with one long bar", 0, 24, true}}) {
    const int n = 4000;
    const int64_t one = 1, thick = one << band.thick;
    const int64_t wide = one << (band.oneLong ? 38 : 50);
    std::vector<Segment> segments;
    const auto add = [&](int64_t x0, int64_t y0, int64_t x1, int64_t y1) {
      segments.push_back({{x0, y0}, {x1, y0}});
      segments.push_back({{x0, y1}, {x1, y1}});
      segments.push_back({{x0, y0}, {x0, y1}});
      segments.push_back({{x1, y0}, {x1, y1}});
    };
    add(-(one << 48), 0, -(one << 47), one << 50);
    for (int64_t i = 0; i < n; ++i)
      add(band.shear * i, thick * (2 * i + 1), wide + band.shear * i,
          thick * (2 * i + 2));
    if (band.oneLong)
      add(0, thick * (2 * n + 1), one << 50, thick * (2 * n + 2));
    Strips strips;
    strips.Build(segments.size(), [&](size_t i, int64_t y0, int64_t y1) {
      return SegmentSpan(segments[i].a, segments[i].b, i, 1, y0, y1);
    });
    size_t most = 0;
    int wrongRow = 0;
    for (size_t strip = 0; strip < strips.NumStrip(); ++strip) {
      most = std::max(most, strips.start[strip + 1] - strips.start[strip]);
      // StripOf and Row agree at both ends of each strip.
      const int64_t s = strip;
      wrongRow += strips.StripOf(strips.Row(s)) != s;
      wrongRow += strips.StripOf(strips.Row(s + 1) - 1) != s;
    }
    EXPECT_EQ(wrongRow, 0) << band.name;
    EXPECT_LE(most, static_cast<size_t>(2 * kDeep * kPerStrip)) << band.name;
    EXPECT_LE(strips.spans.size(), 2 * segments.size()) << band.name;
    EXPECT_LE(strips.NumStrip(), segments.size()) << band.name;
    // The build cut the strips, and built again no more than three times.
    EXPECT_GT(strips.numCut, 0) << band.name;
    EXPECT_LE(strips.numCut, 3) << band.name;
  }
}

// Two corners half the cleanup's length apart, where many thin triangles
// end. The cleanup lists each corner beside an edge once, not once for each
// edge that ends at the corner.
TEST(Boolean2Arrangement, CleanupTwoNearCorners) {
  const int n = 300;
  Polygons in;
  for (const int side : {-1, 1}) {
    const vec2 hub(0, side > 0 ? 0.5e-12 : 0);
    for (int i = 0; i < n; ++i) {
      const double a = -0.7 + 1.4 * i / n, b = a + 0.7 / n;
      vec2 p(side * std::cos(a), std::sin(a));
      vec2 q(side * std::cos(b), std::sin(b));
      if (side < 0) std::swap(p, q);
      in.push_back({hub, p, q});
    }
  }
  const auto input = PolygonsToInput(in);
  bool joined = false;
  const OverlapResult r =
      ArrangeAndClean2D(input.first, input.second, WindRule::Add, -1, &joined);
  EXPECT_TRUE(joined);
  EXPECT_GT(r.cost.snapKept, 0u);
  EXPECT_LE(r.cost.snapKept, 8 * NumEdges(in));
}

// A band of level segments beside a pole, with more upright segments through
// it that are as tall as a strip. A cut would turn each upright one into a
// span for every lower strip, so the strips stay whole.
TEST(Boolean2Arrangement, StripsTallSpans) {
  std::vector<Segment> segments;
  const int64_t one = 1;
  segments.push_back({{-(one << 48), -(one << 50)}, {-(one << 48), one << 50}});
  for (int64_t i = 0; i < 2000; ++i)
    segments.push_back({{0, i << 24}, {one << 49, i << 24}});
  for (int64_t i = 1; i <= 3000; ++i)
    segments.push_back({{i << 36, -(one << 45)}, {i << 36, one << 46}});
  Strips strips;
  strips.Build(segments.size(), [&](size_t i, int64_t y0, int64_t y1) {
    return SegmentSpan(segments[i].a, segments[i].b, i, 1, y0, y1);
  });
  EXPECT_LE(strips.spans.size(), 4 * segments.size());
}

// Small squares in a row above long bars, n / 16 of them, in a band beside a
// pole. The strips of the band are cut, so the way up to a square passes few
// bars, not all of them.
TEST(Boolean2Arrangement, WalkBarsInBand) {
  const int bars = 500, n = 8000;
  Polygons in = {kPole};
  const double t = 1e-5 / (2 * bars + 8);
  for (int i = 0; i < bars; ++i)
    in.push_back(Square(0, (2 * i + 3) * t, 1, (2 * i + 4) * t));
  for (int j = 0; j < n; ++j)
    in.push_back(Square(j * 1.0 / n, (2 * bars + 5) * t, (j + 0.4) / n,
                        (2 * bars + 6) * t));
  const OverlapResult r = ArrangeCounted(in);
  EXPECT_GT(r.cost.stripsCut, 0u);
  EXPECT_LE(r.cost.stripsCut, 3u);
  // In one strip each walk would pass both level edges of every bar, 1000
  // spans. With the cut it passes 94 on average.
  EXPECT_LE(r.cost.walkSeen, static_cast<size_t>(128 * n));
}

// Two slanted segments that cross have wide spans in a high strip and narrow
// ones in a low strip. Below their crossing they pass a band of bars, whose
// strip is cut. There their spans are apart, and they overlap in the high
// strips under the band and over it. The strips still give each pair once,
// and miss no pair that meets.
TEST(Boolean2Arrangement, StripsCutPairsOnce) {
  std::vector<Segment> segments;
  const auto add = [&](double x0, double y0, double x1, double y1) {
    Segment s = {{static_cast<int64_t>(x0), static_cast<int64_t>(y0)},
                 {static_cast<int64_t>(x1), static_cast<int64_t>(y1)}};
    if (s.a.x > s.b.x) std::swap(s.a, s.b);
    segments.push_back(s);
  };
  // The two that cross, at a height of 0x1.8p47 times a number from 1 to 3.
  const int numCross = 3;
  for (int k = 1; k <= numCross; ++k) {
    const double c = 0x1.8p47 * k, x = 0x1p49;
    add(x - (c + 0x1p47), -0x1p47, x + 0x1p47, c + 0x1p47);
    add(x - 0.75 * (c + 0x1p47), -0x1p47, x + 0x1.8p46, c + 0x1p47);
  }
  add(-0x1p48, -0x1p50, -0x1p48, 0x1p50);
  for (int i = 0; i < 2000; ++i) add(0, 0x1p24 * i, 0x1p49, 0x1p24 * i);
  const int n = segments.size();
  Strips strips;
  strips.Build(n, [&](size_t i, int64_t y0, int64_t y1) {
    return SegmentSpan(segments[i].a, segments[i].b, i, 1, y0, y1);
  });
  EXPECT_GT(strips.numCut, 0);
  EXPECT_LE(strips.numCut, 3);
  const std::vector<std::pair<int, int>> pairs = PairsOf(strips);
  int twice = 0, missed = 0;
  for (size_t k = 1; k < pairs.size(); ++k) twice += pairs[k] == pairs[k - 1];
  EXPECT_EQ(twice, 0);
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j)
      if (Meet(segments[i], segments[j]) &&
          !std::binary_search(pairs.begin(), pairs.end(), std::make_pair(i, j)))
        ++missed;
  EXPECT_EQ(missed, 0);
  // The input does what it is for: some crossing pair's spans overlap in a
  // strip, then not in a higher one, then again in one above that.
  int numApart = 0;
  for (int k = 0; k < numCross; ++k) {
    int state = 0;
    for (size_t strip = 0; strip < strips.NumStrip(); ++strip) {
      const Span *p = nullptr, *q = nullptr;
      for (size_t at = strips.start[strip]; at < strips.start[strip + 1];
           ++at) {
        if (strips.spans[at].id == 2 * k) p = &strips.spans[at];
        if (strips.spans[at].id == 2 * k + 1) q = &strips.spans[at];
      }
      if (!p || !q) continue;
      const bool overlap = p->lo <= q->hi && q->lo <= p->hi;
      if (state == 0 && overlap) state = 1;
      if (state == 1 && !overlap) state = 2;
      if (state == 2 && overlap) state = 3;
    }
    numApart += state == 3;
  }
  EXPECT_GT(numApart, 0);
}

// Bars in a band beside a pole, whose strips are cut, with thin slanted
// shapes that cross each other above the band and pass through it, and a
// triangle that stands with a corner on the top bar.
Polygons CutStripInput() {
  Polygons in = {kPole};
  const int bars = 200;
  const double t = 1e-7;
  for (int i = 0; i < bars; ++i)
    in.push_back(Square(0, 0.5 + 2 * i * t, 1, 0.5 + (2 * i + 1) * t));
  for (int k = 0; k < 2; ++k) {
    const double c = 0.52 + 0.012 * k, x = 0.3 + 0.3 * k, w = 1e-3;
    for (const double slope : {1.0, 0.75})
      in.push_back({{x - slope * 0.1, c - 0.1},
                    {x - slope * 0.1 + w, c - 0.1},
                    {x + slope * 0.06 + w, c + 0.06},
                    {x + slope * 0.06, c + 0.06}});
  }
  const double top = 0.5 + (2 * bars - 1) * t;
  in.push_back({{0.5, top}, {0.51, top + 0.01}, {0.49, top + 0.01}});
  return in;
}

Polygons Transposed(Polygons polys) {
  for (SimplePolygon& loop : polys) loop = Reversed(Transposed(loop));
  return polys;
}

std::vector<std::pair<double, double>> SortedPoints(const Polygons& polys) {
  std::vector<std::pair<double, double>> points;
  for (const SimplePolygon& loop : polys)
    for (const vec2 v : loop) points.push_back({v.x, v.y});
  std::sort(points.begin(), points.end());
  return points;
}

// The arrangement with strips that were cut: no two output edges meet away
// from their ends, the fill is that of the input, and the output is the one
// that the input gives when it is turned, where no strip is cut.
TEST(Boolean2Arrangement, StripsCutArrangement) {
  const Polygons in = CutStripInput();
  const auto input = PolygonsToInput(in);
  const OverlapResult r =
      Arrange2D(input.first, input.second, WindRule::EvenOdd);
  EXPECT_GT(r.cost.stripsCut, 0u);
  EXPECT_GT(r.verts.size(), input.first.size() + 1000);
  EXPECT_EQ(CountMeetings(r), 0);
  const Polygons out = OutEdgesToPolygons(r.verts, r.edges);
  EXPECT_EQ(CountEqualPoints(out), 0);
  // Samples in each bar and in each gap between two, and all over the band.
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> anyX(-0.1, 1), anyY(0.4, 0.6);
  std::vector<vec2> samples;
  for (int i = 0; i < 400; ++i)
    for (const double x : {0.0137, 0.2173, 0.5031, 0.9137})
      samples.push_back({x, 0.5 + (i + 0.37) * 1e-7});
  for (int i = 0; i < 4000; ++i) samples.push_back({anyX(rng), anyY(rng)});
  int wrong = 0, filled = 0;
  for (const vec2 s : samples) {
    const int expect = IsFilled(WindRule::EvenOdd, Winding(in, s)) ? 1 : 0;
    filled += expect;
    if (Winding(out, s) != expect) ++wrong;
  }
  EXPECT_EQ(wrong, 0);
  EXPECT_GT(filled, 500);

  const Polygons turned = Transposed(in);
  const auto turnedInput = PolygonsToInput(turned);
  const OverlapResult turnedR =
      Arrange2D(turnedInput.first, turnedInput.second, WindRule::EvenOdd);
  EXPECT_EQ(turnedR.cost.stripsCut, 0u);
  EXPECT_EQ(turnedR.verts.size(), r.verts.size());
  EXPECT_EQ(turnedR.edges.size(), r.edges.size());
  EXPECT_TRUE(SortedPoints(Transposed(OutEdgesToPolygons(
                  turnedR.verts, turnedR.edges))) == SortedPoints(out));
}

// The same through the public operations, with a square within the cleanup's
// length of the top bar, which the cleanup joins to it.
TEST(Boolean2Arrangement, StripsCutCrossSection) {
  Polygons in = CutStripInput();
  const double top = 0.5 + 399 * 1e-7;
  in.push_back(Square(0.7, top + 3e-13, 0.71, top + 0.01));
  const Polygons turned = Transposed(in);
  const CrossSection whole(in), wholeTurned(turned);
  EXPECT_EQ(CountEqualPoints(whole.ToPolygons()), 0);
  EXPECT_EQ(whole.NumVert(), wholeTurned.NumVert());
  EXPECT_EQ(whole.NumContour(), wholeTurned.NumContour());
  EXPECT_NEAR(whole.Area(), wholeTurned.Area(), 1e-13);
  // The cleanup did run, on the output of strips that were cut.
  const auto input = PolygonsToInput(in);
  bool joined = false;
  const OverlapResult r =
      ArrangeAndClean2D(input.first, input.second, WindRule::Add, -1, &joined);
  EXPECT_TRUE(joined);
  EXPECT_GT(r.cost.stripsCut, 0u);
  const auto part = [](const Polygons& polys, size_t from, size_t to) {
    return CrossSection(Polygons(polys.begin() + from, polys.begin() + to));
  };
  // The pole and the bars, less the slanted shapes.
  const CrossSection less = part(in, 0, 201) - part(in, 201, 205);
  const CrossSection lessTurned = part(turned, 0, 201) - part(turned, 201, 205);
  EXPECT_EQ(less.NumVert(), lessTurned.NumVert());
  EXPECT_EQ(less.NumContour(), lessTurned.NumContour());
  EXPECT_NEAR(less.Area(), lessTurned.Area(), 1e-13);
  EXPECT_EQ(CountEqualPoints(less.ToPolygons()), 0);
  // Each of the four shapes cuts each bar it passes in two.
  EXPECT_GT(less.NumContour(), 800u);
}

// Triangles without area on one line that share a corner and leave it the
// same way: the corner, a nearer point and the farthest point. Their sides
// overlap and cancel. Each nearer point is inside the long side from the
// corner, and only sides that share an end with that side end there. For 2, 3
// and many lengths, along the axes and slanted, with the corner as the first
// end of its sides and as the last. The result is the square around them.
TEST(Boolean2Arrangement, FanCollinear) {
  const int kMults[] = {1, 2, -1};
  for (const vec2 along : {vec2(1, 0), vec2(0, 1), vec2(3, 1), vec2(-2, 5)}) {
    for (const double way : {1.0, -1.0}) {
      for (const int k : {2, 3, 12}) {
        for (int first = 0; first < 3; ++first) {
          std::vector<vec2> verts = {
              {-1000, -1000}, {1000, -1000}, {1000, 1000}, {-1000, 1000}};
          std::vector<EdgeM> edges = {
              {0, 1, 1}, {1, 2, 1}, {2, 3, 1}, {3, 0, 1}};
          const int corner = 4, farEnd = corner + k;
          verts.push_back({7, -3});
          for (int i = 1; i <= k; ++i)
            verts.push_back(verts[corner] + way * i * i * along);
          for (int i = 1; i < k; ++i) {
            const int mult = kMults[(first + i) % 3];
            edges.push_back({corner, corner + i, mult});
            edges.push_back({corner + i, farEnd, mult});
            edges.push_back({farEnd, corner, mult});
          }
          for (const WindRule rule : kRules) {
            const OverlapResult r = Arrange2D(verts, edges, rule);
            EXPECT_EQ(r.verts.size(), verts.size());
            EXPECT_EQ(r.edges.size(), rule == WindRule::Intersect ? 0u : 4u)
                << along.x << " " << along.y << " " << way << " " << k << " "
                << first;
            for (const EdgeM& e : r.edges)
              for (const int v : {e.v0, e.v1})
                EXPECT_EQ(std::abs(r.verts[v].x) + std::abs(r.verts[v].y),
                          2000);
          }
        }
      }
    }
  }
}

// A triangle without area whose middle corner is inside its long side, over a
// square. The triangle's sides cancel, so the fill is that of the square.
TEST(Boolean2Arrangement, FlatTriangle) {
  const SimplePolygon level = {{1, 2}, {3, 2}, {8, 2}};
  const SimplePolygon slanted = {{1, 1}, {3, 3}, {8, 8}};
  const SimplePolygon out = {{2, 4}, {8, 4}, {11, 4}};
  for (const SimplePolygon& flat : {level, slanted, out}) {
    for (const bool turn : {false, true}) {
      for (const bool back : {false, true}) {
        SimplePolygon loop = turn ? Transposed(flat) : flat;
        if (back) loop = Reversed(loop);
        const Polygons in = {Square(2, 0, 6, 6), loop, loop};
        for (const WindRule rule : kRules)
          EXPECT_EQ(CountWrongFill(in, rule, -1, 12), 0);
      }
    }
  }
}

// Segments between few points: four corners with many segments each, and a
// few points with a segment to each corner and to some of the other points.
// Most pairs share an end. With the runs, the strips give the same pairs as
// with the skip alone, which are the pairs that share no end, and they ask
// about a small part of them.
TEST(Boolean2Arrangement, StripsCommonEnds) {
  std::mt19937_64 rng(3);
  const int64_t size = int64_t(1) << 40;
  const auto random = [&](int64_t below) {
    return static_cast<int64_t>(rng() % static_cast<uint64_t>(below));
  };
  std::vector<IVec> points;
  std::vector<std::pair<int, int>> ends;
  for (int h = 0; h < 4; ++h)
    points.push_back({(h & 1) * size, (h >> 1) * size});
  for (int h = 0; h < 4; ++h) {
    for (int i = 0; i < 400; ++i) {
      ends.push_back({h, static_cast<int>(points.size())});
      points.push_back({points[h].x + random(size / 4) - size / 8,
                        points[h].y + random(size / 4) - size / 8});
    }
  }
  for (int i = 0; i < 12; ++i) {
    const int p = points.size();
    points.push_back({random(size), random(size)});
    for (int h = 0; h < 4; ++h) ends.push_back({h, p});
    for (int k = 0; k < 20; ++k) ends.push_back({4 + int(random(1600)), p});
  }
  // The first end of a segment is not right of its last.
  for (auto& [p, q] : ends)
    if (points[p].x > points[q].x) std::swap(p, q);
  std::sort(ends.begin(), ends.end());
  ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
  Strips strips;
  strips.Build(ends.size(), [&](size_t i, int64_t y0, int64_t y1) {
    return SegmentSpan(points[ends[i].first], points[ends[i].second], i, 1, y0,
                       y1);
  });
  const auto shared = [&](int i, int j) {
    const auto &e = ends[i], &f = ends[j];
    return f.first == e.first || f.first == e.second     ? 1
           : f.second == e.first || f.second == e.second ? 2
                                                         : 0;
  };
  const auto pairsOf = [&](size_t& asked) {
    std::vector<std::pair<int, int>> pairs;
    for (size_t strip = 0; strip < strips.NumStrip(); ++strip)
      strips.ForPairs(
          strip,
          [&](int i, int j) {
            pairs.push_back({std::min(i, j), std::max(i, j)});
          },
          [&](int i, int j) {
            ++asked;
            return shared(i, j);
          });
    std::sort(pairs.begin(), pairs.end());
    return pairs;
  };
  std::vector<std::pair<int, int>> want;
  for (const auto& pair : PairsOf(strips))
    if (shared(pair.first, pair.second) == 0) want.push_back(pair);
  EXPECT_GT(want.size(), 1000u);
  size_t askedWhole = 0, askedRuns = 0;
  EXPECT_TRUE(pairsOf(askedWhole) == want);
  strips.SetRuns(
      [&](int i) { return std::array<int, 2>{ends[i].first, ends[i].second}; });
  ASSERT_FALSE(strips.runs.empty());
  EXPECT_TRUE(pairsOf(askedRuns) == want);
  EXPECT_LT(4 * askedRuns, askedWhole) << askedRuns << " " << want.size();
}

// Many thin triangles that share one corner. Every two of their edges at the
// corner share an end, and the search steps over them, so the pairs that it
// looks at stay a few for each span of an edge. This counts the pairs, not
// the time.
TEST(Boolean2Arrangement, FanFewPairs) {
  for (const int n : {1200, 4000}) {
    Polygons in;
    for (const int side : {-1, 1}) {
      for (int i = 0; i < n; ++i) {
        const double a = -0.7 + 1.4 * i / n, b = a + 0.7 / n;
        vec2 p(side * std::cos(a), std::sin(a));
        vec2 q(side * std::cos(b), std::sin(b));
        if (side < 0) std::swap(p, q);
        in.push_back({vec2(0, 0), p, q});
      }
    }
    const OverlapResult r = ArrangeCounted(in);
    EXPECT_EQ(r.edges.size(), NumEdges(in));
    EXPECT_LE(r.cost.pairsSeen, 64 * NumEdges(in)) << n;
  }
}

// A triangle whose corner is near its long side. Every two of its sides share
// an end, so no pair of edges is tested, and only the pieces around a corner
// show that something is near.
TEST(Boolean2Arrangement, CleanupThinTriangle) {
  const double length = 1e-3;
  for (const bool transpose : {false, true}) {
    for (const double off : {0.5, 1.5}) {
      Polygons in = {{{0, 0}, {10, 0}, {5, off * length}}};
      if (transpose)
        for (SimplePolygon& loop : in) loop = Reversed(Transposed(loop));
      const auto input = PolygonsToInput(in);
      bool joined = false;
      const OverlapResult r = ArrangeAndClean2D(input.first, input.second,
                                                WindRule::Add, length, &joined);
      EXPECT_EQ(joined, off < 1) << transpose << " " << off;
      EXPECT_EQ(r.edges.size(), off < 1 ? 0u : 3u) << transpose << " " << off;
    }
  }
}

// n thin triangles that share the corner (0, 0) and lie right of it, inside
// the unit circle.
Polygons Fan(int n) {
  Polygons fan;
  for (int i = 0; i < n; ++i) {
    const double a = -0.7 + 1.4 * i / n, b = a + 0.7 / n;
    fan.push_back(
        {vec2(0, 0), {std::cos(a), std::sin(a)}, {std::cos(b), std::sin(b)}});
  }
  return fan;
}

// The cleanup's searches step over the edges at one corner too. Two squares
// that nearly touch, far from the corner, make the cleanup run. This counts
// the pairs, not the time.
TEST(Boolean2Arrangement, CleanupFanPairs) {
  const double length = 1e-5;
  for (const int n : {1200, 4000}) {
    Polygons in = Fan(n);
    in.push_back(Square(2, 0, 3, 1));
    in.push_back(Square(2, 1 + length / 2, 3, 2));
    const auto input = PolygonsToInput(in);
    bool joined = false;
    const OverlapResult r = ArrangeAndClean2D(input.first, input.second,
                                              WindRule::Add, length, &joined);
    EXPECT_TRUE(joined) << n;
    EXPECT_EQ(r.edges.size(), 3u * n + 6) << n;
    EXPECT_GT(r.cost.snapSeen, 0u) << n;
    EXPECT_LE(r.cost.snapSeen, 2 * 64 * NumEdges(in)) << n;
  }
}

// Small triangles that cross each other, so far from the origin that the
// default length of the cleanup is larger than all of them together. The
// cleanup joins them into their lowest point. Its searches, and that of the
// arrangement before it, do not look at every two of their edges: not alone,
// not beside a square that stays, and not under an edge of a large triangle,
// which then goes through that point. This counts the pairs, not the time.
TEST(Boolean2Arrangement, CleanupClusterPairs) {
  const double x0 = 0x1p51, wide = 0x1p30;
  struct Case {
    std::string name;
    Polygons more;
    size_t numEdge;  // of the result
    bool isBeside;   // whether an edge that is left has a point beside it
  };
  const std::vector<Case> cases = {
      {"alone", {}, 0, false},
      {"beside a square",
       {Square(x0 - wide, -wide, x0 - wide / 2, wide)},
       4,
       false},
      {"under an edge",
       {{{x0 - wide, 300}, {x0 + wide, 300}, {x0, wide}}},
       4,
       true},
  };
  for (const Case& c : cases) {
    for (const int n : {300, 1200}) {
      Polygons in = c.more;
      for (int i = 0; i < n; ++i) {
        const double x = x0 + 16 * (i % 30), y = 16 * (i / 30);
        in.push_back({{x, y}, {x + 24, y + 4}, {x + 8, y + 24}});
      }
      const auto input = PolygonsToInput(in);
      bool joined = false;
      const OverlapResult r = ArrangeAndClean2D(input.first, input.second,
                                                WindRule::Add, -1, &joined);
      EXPECT_TRUE(joined) << c.name << " " << n;
      EXPECT_EQ(r.edges.size(), c.numEdge) << c.name << " " << n;
      EXPECT_LE(r.cost.snapSeen, 2 * 64 * NumEdges(in)) << c.name << " " << n;
      EXPECT_LE(r.cost.pairsSeen, 2 * 64 * NumEdges(in)) << c.name << " " << n;
      EXPECT_EQ(r.cost.snapKept > 0, c.isBeside) << c.name << " " << n;
    }
  }
}

// What the cleanup must still join at a corner of many edges, although its
// searches see no two edges that share an end. Each case is the fan and one
// or two triangles left of it that share its corner or pass it.
TEST(Boolean2Arrangement, CleanupFanJoins) {
  const double length = 1e-3, e = length / 2;
  struct Case {
    std::string name;
    Polygons more;
    size_t numEdge;  // of the result, without the fan
  };
  const std::vector<Case> cases = {
      // The corner of a triangle near its own long side, which starts at the
      // fan's corner. All of its edges share an end.
      {"thin triangle", {{{0, 0}, {-10, 0}, {-5, -e}}}, 0},
      // A corner of one triangle near a side of another. Both sides start at
      // the fan's corner. The edge and the point join, and the two edges from
      // the fan's corner to the point cancel.
      {"wedge", {{{0, 0}, {-10, 0}, {-10, -1}}, {{0, 0}, {0, 5}, {-5, e}}}, 5},
      {"wedge, mirrored",
       {{{0, 0}, {-10, 1}, {-10, 0}}, {{0, 0}, {-5, -e}, {0, -5}}},
       5},
      // The far ends of two edges from the fan's corner near each other.
      {"point pair",
       {{{0, 0}, {-10, 0}, {-10, -1}}, {{0, 0}, {-10, 1}, {-10, e}}},
       4},
      // An edge that passes the fan's corner goes through it.
      {"edge at the corner", {{{-e, -5}, {-e, 5}, {-3, 0}}}, 4},
  };
  for (const Case& c : cases) {
    Polygons in = Fan(500);
    in.insert(in.end(), c.more.begin(), c.more.end());
    const auto input = PolygonsToInput(in);
    bool joined = false;
    const OverlapResult r = ArrangeAndClean2D(input.first, input.second,
                                              WindRule::Add, length, &joined);
    EXPECT_TRUE(joined) << c.name;
    EXPECT_EQ(r.edges.size(), 3u * 500 + c.numEdge) << c.name;
  }
}

// The corner (-5, -e) of a thin triangle is near its long side and has four
// edges. The first two go to the ends of the long side, so only the third
// makes a pair with it. The thin triangle then cancels, and the other stays.
TEST(Boolean2Arrangement, CleanupThirdEdge) {
  const double length = 1e-3, e = length / 2;
  const Polygons in = {{{-10, 0}, {-5, -e}, {0, 0}},
                       {{-5, -e}, {1, -3}, {2, -3}}};
  const auto input = PolygonsToInput(in);
  bool joined = false;
  const OverlapResult r = ArrangeAndClean2D(input.first, input.second,
                                            WindRule::Add, length, &joined);
  EXPECT_TRUE(joined);
  EXPECT_EQ(r.edges.size(), 3u);
}

bool SameResult(const OverlapResult& r, const OverlapResult& s) {
  const auto sameEdge = [](const EdgeM& e, const EdgeM& f) {
    return e.v0 == f.v0 && e.v1 == f.v1 && e.mult == f.mult;
  };
  return r.verts == s.verts && r.inputVert2Grid == s.inputVert2Grid &&
         r.edges.size() == s.edges.size() &&
         std::equal(r.edges.begin(), r.edges.end(), s.edges.begin(),
                    sameEdge) &&
         r.cost.pairsSeen == s.cost.pairsSeen &&
         r.cost.walkSeen == s.cost.walkSeen &&
         r.cost.walkTested == s.cost.walkTested &&
         r.cost.stripsCut == s.cost.stripsCut &&
         r.cost.snapSeen == s.cost.snapSeen &&
         r.cost.snapKept == s.cost.snapKept;
}

// Inputs that leave an arrangement in different states: crossings, a strip
// that is cut and has runs, parts in holes, overlapping edges from one point,
// near features that the cleanup joins to nothing or to less, edges that all
// cancel, and no edges.
std::vector<Polygons> InputsOfManyKinds() {
  std::vector<Polygons> inputs;
  inputs.push_back({Square(0, 0, 2, 2), Square(1, 1, 3, 3)});
  Polygons fan;
  for (int i = 0; i < 1200; ++i) {
    const double a = -0.7 + 1.4 * i / 1200, b = a + 0.7 / 1200;
    fan.push_back({vec2(0, 0), vec2(std::cos(a), std::sin(a)),
                   vec2(std::cos(b), std::sin(b))});
  }
  inputs.push_back(fan);
  inputs.push_back(CutStripInput());
  inputs.push_back({Square(0, 0, 9, 9), Reversed(Square(1, 1, 8, 8)),
                    Square(2, 2, 3, 3), Square(5, 5, 6, 6)});
  inputs.push_back({Square(-9, -9, 9, 9), {{1, 1}, {2, 2}, {5, 5}}});
  inputs.push_back({{{0, 0}, {10, 0}, {5, 1e-13}}});
  inputs.push_back({Square(0, 0, 1, 1), Square(1 + 1e-13, 0, 2, 1),
                    Square(0, 1 + 1e-13, 2, 2)});
  inputs.push_back({Square(0, 0, 1, 1), Reversed(Square(0, 0, 1, 1))});
  inputs.push_back({});
  return inputs;
}

// ArrangeAndClean2D keeps the buffers of the call before. Whatever that call
// was, a call gives the same result: with a length of zero that of Arrange2D,
// which starts from nothing, and with the cleanup the same after each other
// input.
TEST(Boolean2Arrangement, ReusedBuffers) {
  const std::vector<Polygons> inputs = InputsOfManyKinds();
  std::vector<OverlapResult> cleaned;
  for (size_t before = 0; before < inputs.size(); ++before) {
    const auto first = PolygonsToInput(inputs[before]);
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto input = PolygonsToInput(inputs[i]);
      ArrangeAndClean2D(first.first, first.second, WindRule::Add);
      EXPECT_TRUE(SameResult(
          ArrangeAndClean2D(input.first, input.second, WindRule::Add, 0),
          Arrange2D(input.first, input.second, WindRule::Add)))
          << before << " " << i;
      ArrangeAndClean2D(first.first, first.second, WindRule::Add);
      bool joined = false;
      const OverlapResult r = ArrangeAndClean2D(input.first, input.second,
                                                WindRule::Add, -1, &joined);
      // The thin triangle and the squares that nearly touch.
      EXPECT_EQ(joined, i == 5 || i == 6) << i;
      if (before == 0)
        cleaned.push_back(r);
      else
        EXPECT_TRUE(SameResult(r, cleaned[i])) << before << " " << i;
    }
  }
}

// A length of zero is no cleanup: it gives what Arrange2D gives. Here a
// vertex of the triangle is a third of a grid step from the long edge of the
// other loop, and not on it. Their rounded distance is zero.
TEST(Boolean2Arrangement, CleanupLengthZero) {
  const double k = 0x1p49, low = -0x1p44;
  const Polygons polys = {{{-4 * k - 26, k + 31 + low},
                           {-k - 26, 31 + low},
                           {k - 26, -4 * k + 31 + low}},
                          {{4 * k - 1, k + low},
                           {k - 1, -4 * k + low},
                           {-3 * k - 1, k + low},
                           {-1, low}}};
  const auto in = PolygonsToInput(polys);
  const OverlapResult exact = Arrange2D(in.first, in.second, WindRule::EvenOdd);
  EXPECT_EQ(exact.edges.size(), 11u);
  bool joined = true;
  const OverlapResult cleaned =
      ArrangeAndClean2D(in.first, in.second, WindRule::EvenOdd, 0.0, &joined);
  EXPECT_FALSE(joined);
  EXPECT_EQ(cleaned.edges.size(), 11u);
  EXPECT_TRUE(SameResult(exact, cleaned));
}

// Two threads call at the same time. Each call has its own arrangement, so
// each gives what it gives alone. Not where a thread can't start, or where
// the locks do nothing.
#if !defined(__EMSCRIPTEN__) && !defined(MANIFOLD_NO_THREADS)
TEST(Boolean2Arrangement, ConcurrentCalls) {
  const std::vector<Polygons> inputs = InputsOfManyKinds();
  std::vector<std::pair<std::vector<vec2>, std::vector<EdgeM>>> in;
  std::vector<OverlapResult> alone;
  for (const Polygons& polys : inputs) {
    in.push_back(PolygonsToInput(polys));
    alone.push_back(
        ArrangeAndClean2D(in.back().first, in.back().second, WindRule::Add));
  }
  std::atomic<int> numWrong(0);
  const auto run = [&](size_t step) {
    for (size_t k = 0; k < 40 * in.size(); ++k) {
      const size_t i = k * step % in.size();
      if (!SameResult(
              ArrangeAndClean2D(in[i].first, in[i].second, WindRule::Add),
              alone[i]))
        ++numWrong;
    }
  };
  std::thread other(run, 2);
  run(1);
  other.join();
  EXPECT_EQ(numWrong, 0);
}
#endif

}  // namespace
