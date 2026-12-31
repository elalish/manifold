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

#include <array>
#include <functional>
#include <map>
#include <numeric>
#include <set>

#include "boolean2.h"
#include "boolean3.h"
#include "impl.h"
#include "manifold/math.h"
#include "parallel.h"
#include "polygon_internal.h"

// A loft is made of steps, each from one profile to the next. There are three
// ways to make a step:
//
// Join() connects the same points of two profiles that hardly differ in more
// than size and place, like in a finely divided curve, or all points with a
// tip.
//
// Solver pairs up any two profiles, so that the sides are straight lines from
// one outline to the other. A part or a hole that becomes several ones is first
// divided along the lines in the middle between them. If that doesn't work, one
// without a partner is connected to another one by a cut, or ends at a point on
// the way. This plan, with one pairing for all and a check for crossings, comes
// from madhephaestus and JCSG:
// https://github.com/elalish/manifold/discussions/2341. Only the idea is from
// there, not the code. The cheapest pairing comes from dynamic programming,
// like in Fuchs, Kedem and Uselton, "Optimal surface reconstruction from planar
// contours" (1977).
//
// Overlay is the last resort, if all pairings cross themselves. It overlays the
// profiles in 2D, and makes the sides a height field over the places where only
// one of them is, like in Barequet and Sharir, "Piecewise-linear interpolation
// between polygonal slices" (1996). So the sides can't cross while the planes
// are parallel. If this would leave a narrow connection next to a hole, the
// step first goes to both profiles together, and from there to the other one.

namespace {
using namespace manifold;
using Impl = Manifold::Impl;

constexpr double kInf = std::numeric_limits<double>::infinity();

// The indices below n in this order, and equal ones as they are. All sorts use
// this one, as each other type would add several KB to the WASM bundle.
std::vector<int> Order(int n, const std::function<bool(int, int)>& isBefore) {
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  // Not std::cref, which older versions of clang can't compile here.
  std::stable_sort(order.begin(), order.end(),
                   [&isBefore](int a, int b) { return isBefore(a, b); });
  return order;
}

// Smaller in the WASM bundle than the insert of a vector
void Append(SimplePolygon& to, const SimplePolygon& points) {
  for (const vec2& v : points) to.push_back(v);
}

// Some outlines, averaged along their edges
struct Measure {
  double length = 0;
  vec2 center;
  double radius = 0;  // the mean distance from the center

  explicit Measure(const Polygons& polys) {
    const vec2 origin = polys[0][0];
    vec2 sum(0.0);
    double sumSq = 0;
    for (const SimplePolygon& c : polys) {
      for (size_t i = 0; i < c.size(); ++i) {
        const vec2 a = c[i] - origin;
        const vec2 b = c[(i + 1) % c.size()] - origin;
        const double l = la::length(b - a);
        length += l;
        sum += l * (a + b) / 2.0;
        sumSq += l * (la::dot(a, a) + la::dot(a, b) + la::dot(b, b)) / 3;
      }
    }
    if (length > 0) sum /= length;
    if (length > 0)
      radius = std::sqrt(std::max(0.0, sumSq / length - la::length2(sum)));
    center = origin + sum;
  }
};

// A closed outline by the length along it, which goes on after each turn
struct Outline {
  SimplePolygon pos;
  std::vector<double> at = {0.0};  // where each point is, and the whole length

  explicit Outline(const SimplePolygon& c) : pos(c) {
    for (size_t i = 0; i < c.size(); ++i)
      at.push_back(at.back() + la::length(c[(i + 1) % c.size()] - c[i]));
  }

  double Length() const { return at.back(); }
  int NumPoint() const { return pos.size(); }
  vec2 Point(int i) const { return pos[i % NumPoint()]; }
  double At(int i) const {
    return at[i % NumPoint()] + i / NumPoint() * Length();
  }

  // The first point from this place on
  int Next(double s) const {
    const int turns = Length() > 0 ? std::floor(s / Length()) : 0;
    // This rounds like At().
    const auto isBefore = [&](double x, double s) {
      return x + turns * Length() < s;
    };
    return std::lower_bound(at.begin(), at.end() - 1, s, isBefore) -
           at.begin() + turns * NumPoint();
  }

  vec2 operator()(double s) const {
    const int i = Next(s);
    // Rounding can't make a second point next to one of the outline.
    const double tiny = 1e-12 * Length();
    if (i == 0 || At(i) <= s + tiny) return Point(i);
    if (At(i - 1) >= s - tiny) return Point(i - 1);
    return la::lerp(Point(i - 1), Point(i),
                    (s - At(i - 1)) / (At(i) - At(i - 1)));
  }
};

// The closest place on some outlines. It goes to a point closer than snap.
struct Nearest {
  int contour = 0;
  double at = 0;  // by the length along the contour
  vec2 pos;
  double distance = kInf;

  Nearest(const Polygons& polys, vec2 v, double snap = 0) {
    for (size_t c = 0; c < polys.size(); ++c) {
      double start = 0;
      for (size_t i = 0; i < polys[c].size(); ++i) {
        const vec2 a = polys[c][i];
        const vec2 b = polys[c][(i + 1) % polys[c].size()];
        const double l = la::length(b - a);
        double part =
            l > 0 ? la::clamp(la::dot(v - a, b - a) / l / l, 0.0, 1.0) : 0;
        const double d = la::length(v - la::lerp(a, b, part));
        if (d < distance - kMinRelativePrecision * d) {
          if (part * l < snap) part = 0;
          if ((1 - part) * l < snap) part = 1;
          contour = c;
          at = start + part * l;
          pos = la::lerp(a, b, part);
          distance = d;
        }
        start += l;
      }
    }
  }
};

// How far a point is from the line between two others
double Distance(vec2 v, vec2 a, vec2 b) {
  const double sq = la::length2(b - a);
  const double part =
      sq > 0 ? la::clamp(la::dot(v - a, b - a) / sq, 0.0, 1.0) : 0;
  return la::length(v - la::lerp(a, b, part));
}

// Numbers for places
using Places = std::map<std::array<double, 3>, int>;

// By how much an outline turns from a to b to c, in radians
double Turn(vec2 a, vec2 b, vec2 c) {
  return std::abs(math::atan2(la::cross(b - a, c - b), la::dot(b - a, c - b)));
}

// Points of an outline at about the same distances, and sharp corners between
// them
struct Samples {
  static constexpr int kMost = 3;  // how many go in one step
  Outline outline;
  std::vector<double> at;
  SimplePolygon pos;
  // to the next ones, with the length, which is infinite around a corner
  std::vector<std::array<vec3, kMost + 1>> chord;

  // on: more points on the outline
  Samples(const SimplePolygon& c, double step, const SimplePolygon& on = {})
      : outline(c) {
    step = std::min(step, outline.Length() / 8);
    const double sharp = radians(25);
    std::vector<double> all;
    for (const vec2& v : on) all.push_back(Nearest({c}, v).at);
    double last = -kInf;
    for (int i = 0; i < outline.NumPoint(); ++i) {
      const double from = outline.At(i);
      const double to = outline.At(i + 1);
      if (from - last < step / 2 && to - from < step &&
          (from - last < step / 4 || Turn(outline.Point(i + c.size() - 1), c[i],
                                          outline.Point(i + 1)) < sharp))
        continue;
      last = from;
      const int num = std::max(1.0, std::ceil((to - from) / step - 1e-9));
      for (int k = 0; k < num; ++k)
        all.push_back(la::lerp(from, to, static_cast<double>(k) / num));
    }
    for (const int i :
         Order(all.size(), [&](int i, int j) { return all[i] < all[j]; }))
      if (at.empty() || !(all[i] - at.back() < 1e-3 * step))
        at.push_back(all[i]);
    for (const double s : at) pos.push_back(outline(s));
    const auto point = [&](size_t i) { return pos[i % pos.size()]; };
    chord.resize(pos.size());
    for (size_t i = 0; i < pos.size(); ++i) {
      double length = 0;
      for (int k = 1; k <= kMost; ++k) {
        if (k > 1 &&
            Turn(point(i + k - 2), point(i + k - 1), point(i + k)) >= sharp)
          length = kInf;
        const vec2 d = point(i + k) - pos[i];
        chord[i][k] = vec3(d, length + la::length(d));
      }
    }
  }

  int Size() const { return pos.size(); }
  // Where sample i is. They go on after the last one.
  double At(int i) const {
    return at[i % Size()] + i / Size() * outline.Length();
  }
  int Closest(vec2 v) const {
    const auto closer = [v](vec2 p, vec2 q) {
      return la::length2(p - v) < la::length2(q - v);
    };
    return std::min_element(pos.begin(), pos.end(), closer) - pos.begin();
  }
};

bool IsHole(const SimplePolygon& c) {
  return c.size() == 1 || SignedArea(c) < 0;
}

// The numbers of parts and of holes
ivec2 Count(const Polygons& polys) {
  ivec2 num(0, 0);
  for (const SimplePolygon& c : polys) ++num[IsHole(c)];
  return num;
}

size_t NumPoint(const Polygons& polys) {
  size_t num = 0;
  for (const SimplePolygon& c : polys) num += c.size();
  return num;
}

// Both profiles of a step together
struct Scale {
  double length = 0;
  double radius = 0;
  double size = 0;
  vec2 offset;  // from the first one to the second one, if it's far away

  explicit Scale(const Polygons (&profiles)[2]) {
    vec2 center[2];
    for (const int s : {0, 1}) {
      const Measure m(profiles[s]);
      length += m.length / 2;
      radius += m.radius / 2;
      size = std::max(
          {size, std::sqrt(TotalSignedArea(profiles[s])), m.radius / 10});
      center[s] = m.center;
    }
    offset = center[1] - center[0];
    offset *= std::max(0.0, 1 - radius / la::length(offset));
  }
};

// A mirror line through the center of a profile, or a half turn around it if it
// has no axis
struct Symmetry {
  vec2 center = vec2(0.0);
  vec2 axis = vec2(0.0);

  bool IsTurn() const { return axis == vec2(0.0); }
  vec2 operator()(vec2 v) const {
    return center + 2 * la::dot(v - center, axis) * axis - (v - center);
  }
  // Where an outline crosses the line, starting with all places where it goes
  // to the left. If the outline is symmetric, it's one in each direction. A
  // part of it can be along the line.
  SimplePolygon Crossings(const SimplePolygon& c, double tiny) const {
    SimplePolygon out[2];
    const int n = c.size();
    const auto side = [&](int i) {
      const double d = la::cross(axis, c[i % n] - center);
      return std::abs(d) < tiny ? 0.0 : d;
    };
    int last = 0;
    while (last < n && side(last) == 0) ++last;
    for (int i = last + 1, end = last + n; i <= end; ++i) {
      const double a = side(last);
      const double b = side(i);
      if (b == 0) continue;
      if (a * b < 0)
        out[a > 0].push_back(i == last + 1
                                 ? la::lerp(c[last % n], c[i % n], a / (a - b))
                                 : c[(i - 1) % n]);
      last = i;
    }
    Append(out[0], out[1]);
    return out[0];
  }
};

// What two profiles have in common, for each of them
using Symmetries = std::vector<std::array<Symmetry, 2>>;

// What to try, one after the other: all mirror lines of both profiles, a half
// turn, and nothing. Only the direction of a line counts. A cost alone can't
// keep them: one stem that goes to two legs is cheapest if it becomes one of
// them.
std::vector<Symmetries> CommonSymmetries(const Polygons (&profiles)[2]) {
  Polygons outline[2];
  double thickness[2];
  std::array<Symmetry, 2> none;
  for (const int s : {0, 1}) {
    const Measure m(profiles[s]);
    none[s].center = m.center;
    thickness[s] = TotalSignedArea(profiles[s]) / m.length;
    if (thickness[s] <= 0) return {{}};
    for (const SimplePolygon& c : profiles[s])
      outline[s].push_back(Samples(c, m.length / 80).pos);
    if (NumPoint(outline[s]) > 1000) return {{}};
  }
  // Whether a profile is as good as symmetric. Before, this turns the line to
  // where it fits best.
  const auto fits = [&](int s, Symmetry& x) {
    for (int round = 0;; ++round) {
      double sumSq = 0;
      size_t num = 0;
      vec2 turn(0.0);
      for (const SimplePolygon& c : outline[s]) {
        num += c.size();
        for (const vec2& v : c) {
          const Nearest image(outline[s], x(v));
          sumSq += image.distance * image.distance;
          const vec2 a = v - x.center;
          const vec2 b = image.pos - x.center;
          turn += vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
        }
      }
      const double off = std::sqrt(sumSq / num) / thickness[s];
      const double angle = math::atan2(turn.y, turn.x) / 2;
      vec2 axis(math::cos(angle), math::sin(angle));
      if (la::dot(axis, x.axis) < 0) axis = -axis;
      if (x.IsTurn() || round == 12 || (round > 1 && off > 0.5) ||
          la::length(axis - x.axis) < 1e-6)
        return off < 0.23;
      x.axis = axis;
    }
  };
  Symmetries lines;
  for (int i = 0; i < 16; ++i) {
    std::array<Symmetry, 2> x = none;
    x[0].axis = x[1].axis = {cosd(i * 180.0 / 16), sind(i * 180.0 / 16)};
    const auto angle = [](vec2 a, vec2 b) { return std::abs(la::cross(a, b)); };
    if (fits(0, x[0]) && fits(1, x[1]) && angle(x[0].axis, x[1].axis) < 0.1 &&
        std::none_of(lines.begin(), lines.end(), [&](const auto& y) {
          return angle(x[0].axis, y[0].axis) < 0.34;
        }))
      lines.push_back(x);
  }
  std::vector<Symmetries> out;
  if (!lines.empty()) out.push_back(lines);
  if (lines.size() < 2 && fits(0, none[0]) && fits(1, none[1]))
    out.push_back({none});
  out.push_back({});
  return out;
}

constexpr int kNumRow = 64;

// A point of the first outline and its partner on the second one. The next pair
// can have one of the two points again.
struct Pair {
  vec2 p[2];
  bool isCorner[2] = {false, false};  // whether it's a point of the profile
  bool onCut[2] = {false, false};
  bool onAxis = false;  // whether it's on a mirror line of both profiles
  // whether the outline goes along a cut from here to the next pair
  bool isCut[2] = {false, false};
  // where the side from here to the next pair is divided: a bit for each of
  // the kNumRow parts
  uint64_t rows = 0;
};

// A closed row of pairs, or an outline that starts or ends at a point on the
// way
struct Band {
  std::vector<Pair> pairs;
  double cost = kInf;
  double from = 0;
  double to = 1;
};

// The same sides, the other way around
Band Reversed(Band band) {
  std::vector<Pair>& pairs = band.pairs;
  std::reverse(pairs.begin(), pairs.end());
  for (size_t i = 0; i + 1 < pairs.size(); ++i)
    for (const int s : {0, 1})
      std::swap(pairs[i].isCut[s], pairs[i + 1].isCut[s]);
  return band;
}

// Pairs two outlines like rubber: a step along both costs what they differ in
// direction and length, how far they are apart, and the area of the side.
// Between corners, both can move at different paces, so new corners grow out of
// a stretch and not out of a point. This is like in Srivastava et al., "Shape
// analysis of elastic curves in Euclidean spaces" (2011).
class Matcher {
 public:
  // on: points of both outlines that have to be pairs
  // avoid: places in both outlines that shouldn't be pairs
  Matcher(const SimplePolygon (&outline)[2], const SimplePolygon (&on)[2],
          double step, const Scale& scale, double place,
          const std::vector<vec4>& avoid, int64_t& work)
      : a_(outline[0], step, on[0]),
        b_(outline[1], step, on[1]),
        n_(a_.Size()),
        m_(b_.Size()),
        scale_(scale),
        work_(work) {
    distance_.resize(n_ * m_);
    for (int i = 0; i < n_; ++i)
      for (int j = 0; j < m_; ++j)
        distance_[i * m_ + j] =
            place * la::length2(a_.pos[i] - b_.pos[j] + scale.offset) / 4 /
            (scale.radius * scale.radius);
    // About exp(-d), but the same on all platforms.
    const auto weight = [&](vec2 p, vec2 q) {
      const double d = 50 * la::length2(p - q) / (scale.size * scale.size);
      const double w = std::max(0.0, 1 - d / 8);
      const double sq = w * w;
      return sq * sq * sq * sq;
    };
    for (const vec4& v : avoid) {
      std::vector<double> weights;
      for (const vec2& q : b_.pos) weights.push_back(weight(q, {v.z, v.w}));
      for (int i = 0; i < n_; ++i)
        if (const double w = weight(a_.pos[i], {v.x, v.y}); w > 0)
          for (int j = 0; j < m_; ++j)
            distance_[i * m_ + j] += 0.75 * w * weights[j];
    }
    work_ -= 100 + distance_.size() / 8 + (n_ + m_) * avoid.size() / 10;
  }

  // Goes through all points that have to be pairs, or tries many first pairs.
  // turn: opposite points go to opposite points
  void Search(const SimplePolygon (&on)[2],
              const std::array<Symmetry, 2>* turn) {
    std::vector<ivec2> gates, unsorted;
    for (size_t k = 0; k < on[0].size(); ++k)
      unsorted.push_back({a_.Closest(on[0][k]), b_.Closest(on[1][k])});
    for (const int k : Order(unsorted.size(), [&](int i, int j) {
           return unsorted[i][0] < unsorted[j][0];
         }))
      gates.push_back(unsorted[k]);
    if (!gates.empty()) best_ = Through(gates, !turn);
    for (int j = 0; gates.empty() && j < m_; j += 4) {
      std::vector<ivec2> start = {{0, j}};
      if (turn)
        start.push_back({a_.Closest((*turn)[0](a_.pos[0])),
                         b_.Closest((*turn)[1](b_.pos[j]))});
      const Path path = Through(start, false);
      if (path.cost < best_.cost) best_ = path;
    }
  }

  double Cost() const { return best_.cost / scale_.length; }

  // All points of both outlines and their partners
  std::vector<Pair> Pairs() const {
    const Samples* side[2] = {&a_, &b_};
    // The steps, and the points of the outlines between them
    struct Stop {
      double at;
      int side, point;
    };
    std::vector<Stop> stops;
    const auto at = [&](size_t k, int s) { return best_.steps[k][s]; };
    for (size_t k = 0; k + 1 < best_.steps.size(); ++k) {
      stops.push_back({static_cast<double>(k), 0, -1});
      for (const int s : {0, 1}) {
        const Outline& outline = side[s]->outline;
        for (int i = outline.Next(at(k, s)); outline.At(i) < at(k + 1, s); ++i)
          stops.push_back(
              {k + (outline.At(i) - at(k, s)) / (at(k + 1, s) - at(k, s)), s,
               i});
      }
    }
    std::vector<Pair> out;
    double last = -1;
    for (const int i : Order(stops.size(), [&](int i, int j) {
           return stops[i].at < stops[j].at;
         })) {
      const Stop& stop = stops[i];
      if (stop.at > last + 1e-9) {
        last = stop.at;
        const int k = std::min<int>(last, best_.steps.size() - 2);
        out.push_back({});
        for (const int s : {0, 1})
          out.back().p[s] =
              side[s]->outline(la::lerp(at(k, s), at(k + 1, s), last - k));
      }
      if (stop.point < 0) continue;
      out.back().p[stop.side] = side[stop.side]->outline.Point(stop.point);
      out.back().isCorner[stop.side] = side[stop.side]->Size() > 1;
    }
    return out;
  }

 private:
  static constexpr ivec2 kMoves[] = {{1, 1}, {1, 0}, {0, 1}, {1, 2}, {2, 1},
                                     {1, 3}, {3, 1}, {2, 3}, {3, 2}};

  // A path around both outlines, by the length along them
  struct Path {
    std::vector<vec2> steps;
    double cost = kInf;
  };

  Samples a_, b_;
  int n_, m_;
  Scale scale_;
  int64_t& work_;
  std::vector<double> distance_;
  Path best_;
  std::vector<double> sum_;
  std::vector<int8_t> from_;

  // The cost of move k from samples i and j
  double Cost(int i, int j, int k) const {
    const ivec2 d = kMoves[k];
    const vec3 u = a_.chord[i][d[0]];
    const vec3 v = b_.chord[j][d[1]];
    const double length = u.z + v.z;
    if (!(length > 0 && length < kInf)) return length;
    const int i1 = (i + d[0]) % n_;
    const int j1 = (j + d[1]) % m_;
    // The area of two triangles with the mean direction up, for planes at this
    // distance, and without what every pairing has
    const double height = 0.1 * scale_.radius;
    const vec2 up =
        (b_.pos[j] + b_.pos[j1] - a_.pos[i] - a_.pos[i1]) / 2.0 - scale_.offset;
    const double area =
        la::length(vec2(u.z * height, u.x * up.y - u.y * up.x)) +
        la::length(vec2(v.z * height, v.x * up.y - v.y * up.x));
    return la::length2(u.xy() - v.xy()) / length +
           (distance_[i * m_ + j] + distance_[i1 * m_ + j1]) * length +
           (area - length * height) / 2 / scale_.radius;
  }

  // The best path from one pair to another
  Path Solve(ivec2 from, ivec2 to) {
    Path path;
    if (work_ < 0) return path;
    const int width = to[1] - from[1] + 1;
    const auto at = [&](ivec2 p) {
      return (p[0] - from[0]) * width + p[1] - from[1];
    };
    sum_.assign(at(to) + 1, kInf);
    from_.resize(sum_.size());
    sum_[0] = 0;
    for (int i = from[0]; i <= to[0]; ++i) {
      work_ -= width;
      for (int j = from[1]; j <= to[1]; ++j) {
        const ivec2 p(i, j);
        double& best = sum_[at(p)];
        for (size_t k = 0; k < std::size(kMoves); ++k) {
          const ivec2 q = p - kMoves[k];
          if (q[0] < from[0] || q[1] < from[1] || sum_[at(q)] >= best) continue;
          const double sum = sum_[at(q)] + Cost(q[0] % n_, q[1] % m_, k);
          if (sum >= best) continue;
          best = sum;
          from_[at(p)] = k;
        }
      }
    }
    path.cost = sum_.back();
    if (path.cost == kInf) return path;
    for (ivec2 p = to; p != from; p -= kMoves[from_[at(p)]])
      path.steps.push_back({a_.At(p[0]), b_.At(p[1])});
    path.steps.push_back({a_.At(from[0]), b_.At(from[1])});
    std::reverse(path.steps.begin(), path.steps.end());
    return path;
  }

  // The best path from the first one of these pairs to the second one. The
  // other parts of the outlines repeat it, so the sides stay symmetric.
  // isMirrored: every other part goes backwards. Infinite cost if the pairs
  // aren't in the same order in both outlines.
  Path Through(std::vector<ivec2> gates, bool isMirrored) {
    const int num = gates.size();
    for (ivec2& p : gates)
      if (p[1] < gates[0][1]) p[1] += m_;
    gates.push_back(gates[0] + ivec2(n_, m_));
    for (int k = 0; k < num; ++k)
      if (la::any(la::lequal(gates[k + 1], gates[k]))) return {};
    Path path = Solve(gates[0], gates[1]);
    path.cost *= num;
    if (path.cost >= best_.cost) return {};
    const std::vector<vec2> first = path.steps;
    const vec2 start = first[0];
    const vec2 length = first.back() - start;
    for (int k = 1; k < num; ++k) {
      const vec2 from = path.steps.back();
      const vec2 to(a_.At(gates[k + 1][0]), b_.At(gates[k + 1][1]));
      for (size_t i = 1; i < first.size(); ++i)
        path.steps.push_back(
            isMirrored && k % 2 == 1
                ? la::lerp(to, from,
                           (first[first.size() - 1 - i] - start) / length)
                : la::lerp(from, to, (first[i] - start) / length));
    }
    return path;
  }
};

// Leaves out what makes little difference. Corners of one outline go to those
// of the other one if their partners are this close, so there are no narrow
// strips. Points that aren't corners stay only where the sides would change by
// more than the tolerance.
void Tidy(std::vector<Pair>& pairs, double close, double tolerance) {
  const auto isCorner = [](const Pair& x) {
    return x.isCorner[0] || x.isCorner[1] || x.onAxis;
  };
  const auto half = [](const Pair& x) { return (x.p[0] + x.p[1]) / 2.0; };
  std::vector<Pair> p;
  std::swap(p, pairs);
  // Nothing is between two points.
  if (std::none_of(p.begin(), p.end(), isCorner)) return;
  std::rotate(p.begin(), std::find_if(p.begin(), p.end(), isCorner), p.end());
  for (size_t i = 0; i < p.size(); ++i)
    if (isCorner(p[i]) || Distance(half(p[i]), half(pairs.back()),
                                   half(p[(i + 1) % p.size()])) > tolerance)
      pairs.push_back(p[i]);
  p = pairs;
  const size_t n = p.size();
  for (size_t i = 0; i < n && n > 3; ++i) {
    const int s = p[i].isCorner[0];
    if (p[i].isCorner[s] || !p[i].isCorner[1 - s]) continue;
    double least = close;
    for (const size_t j : {i + n - 1, i + 1}) {
      const Pair& y = p[j % n];
      const double d = std::max(la::length(p[i].p[0] - y.p[0]),
                                la::length(p[i].p[1] - y.p[1]));
      if (!y.isCorner[s] || d >= least) continue;
      least = d;
      pairs[i].p[s] = y.p[s];
    }
  }
}

// Makes sides flat: triangles from an edge of one outline to a point of the
// other one, which bend as little as possible from one to the next. So a circle
// that becomes a square gets a flat triangle on each edge, and a part of a cone
// around each corner. Pairs with a sharp corner or on a mirror line stay.
class Flattener {
 public:
  // up: from one plane to the other. twisted: places in both outlines where the
  // sides stay as they are
  Flattener(vec3 up, double tiny, const std::vector<vec4>& twisted)
      : up_(up), tiny_(tiny), twisted_(twisted) {}

  std::vector<Pair> operator()(std::vector<Pair> p) {
    const int n = p.size();
    if (n == 0) return p;
    const auto at = [&](int i) -> Pair& { return p[(i % n + n) % n]; };
    const auto isSame = [&](int i, int j, int s) {
      return la::length(at(i).p[s] - at(j).p[s]) < tiny_;
    };
    // A corner can have several partners, next to each other.
    int num[2] = {0, 0};
    for (const int s : {0, 1}) {
      for (const int step : {1, -1})
        for (int i = 0; std::abs(i) < 2 * n; i += step)
          at(i + step).isCorner[s] |=
              at(i).isCorner[s] && isSame(i, i + step, s);
      for (int i = 0; i < n; ++i)
        num[s] += at(i).isCorner[s] && !isSame(i, i - 1, s);
    }
    std::vector<bool> isFixed(n, false);
    for (const int s : {0, 1}) {
      for (int i = 0; i < n; ++i) {
        if (at(i).onAxis) isFixed[i] = true;
        if (!at(i).isCorner[s]) continue;
        // up to the next corners on both sides
        int end[2] = {i, i};
        bool isPaired = false;
        for (const int k : {0, 1}) {
          do {
            isPaired |= at(end[k]).isCorner[1 - s] && isSame(i, end[k], s);
            end[k] += 2 * k - 1;
          } while (std::abs(end[k] - i) < n &&
                   (!at(end[k]).isCorner[s] || isSame(i, end[k], s)));
        }
        // Those that are paired with another corner need no other partners. The
        // ends of a ridge can get any.
        if (Turn(at(end[0]).p[s], at(i).p[s], at(end[1]).p[s]) > radians(25) &&
            (at(i).isCorner[1 - s] || (!isPaired && num[1 - s] > 2)))
          isFixed[i] = true;
      }
    }
    if (std::find(isFixed.begin(), isFixed.end(), true) == isFixed.end()) {
      int i = 0;
      while (i < n - 1 && !(p[i].isCorner[0] && p[i].isCorner[1])) ++i;
      isFixed[i] = true;
    }
    const int first =
        std::find(isFixed.begin(), isFixed.end(), true) - isFixed.begin();
    std::rotate(p.begin(), p.begin() + first, p.end());
    std::rotate(isFixed.begin(), isFixed.begin() + first, isFixed.end());
    p.push_back(p[0]);
    std::vector<Pair> out;
    for (int start = 0, stop; start < n; start = stop) {
      stop = start + 1;
      while (stop < n && !isFixed[stop]) ++stop;
      if (!Flatten(p, start, stop, out))
        out.insert(out.end(), p.begin() + start, p.begin() + stop);
    }
    return out;
  }

 private:
  static constexpr int kMore = 8;
  vec3 up_;
  double tiny_;
  const std::vector<vec4>& twisted_;
  SimplePolygon side_[2];  // the points between two pairs

  bool IsOn(int s, vec2 v) const {
    for (size_t i = 0; i < side_[s].size(); ++i)
      if (Distance(v, side_[s][i], side_[s][i > 0 ? i - 1 : 0]) < tiny_)
        return true;
    return false;
  }

  vec3 Line(int i, int j) const {
    return vec3(side_[1][j] - side_[0][i], 0) + up_;
  }

  // The normal of the triangle that ends at this line after a step along s
  vec3 Normal(int i, int j, int s) const {
    const int k = s == 0 ? i : j;
    return la::cross(vec3(side_[s][k] - side_[s][k - 1], 0), Line(i, j));
  }

  // Appends the flat pairs between two others, without the last one. Returns
  // false if they have to stay as they are.
  bool Flatten(const std::vector<Pair>& p, int start, int stop,
               std::vector<Pair>& out) {
    // For each point of the first outline, the partners that it can get, from
    // low to high, and where they are in the arrays: its own ones, those of the
    // points next to it, and some more
    std::vector<int> low, high;
    std::vector<int64_t> from;
    for (SimplePolygon& c : side_) c.clear();
    for (int i = start; i <= stop; ++i) {
      for (const int s : {0, 1}) {
        const vec2 v = p[i].p[s];
        if ((i > start && i < stop && !p[i].isCorner[s]) ||
            (!side_[s].empty() && la::length(side_[s].back() - v) < tiny_))
          continue;
        side_[s].push_back(v);
        if (s == 0) low.push_back(side_[1].size());
      }
      high.resize(low.size(), 0);
      high.back() = side_[1].size() - 1;
    }
    if (std::any_of(twisted_.begin(), twisted_.end(), [this](const vec4& v) {
          return IsOn(0, v.xy()) && IsOn(1, {v.z, v.w});
        }))
      return false;
    const int n = side_[0].size();
    const int m = side_[1].size();
    for (int i = n - 1; i >= 0; --i)
      low[i] = std::max(low[std::max(i - 1, 0)] - kMore, 0);
    int64_t size = 0;
    for (int i = 0; i < n; ++i) {
      high[i] = std::min(high[std::min(i + 1, n - 1)] + kMore, m - 1);
      from.push_back(size - low[i]);
      size += high[i] - low[i] + 1;
    }
    // The least cost of getting to each line, by the step before it
    const auto id = [&](int i, int j, int s) { return 2 * (from[i] + j) + s; };
    std::vector<double> least(2 * size, kInf);
    std::vector<int8_t> last(least.size());
    least[id(0, 0, 0)] = 0;
    for (int i = 0; i < n; ++i) {
      for (int j = low[i]; j <= high[i]; ++j) {
        const vec3 line = Line(i, j);
        const double length = la::length(line);
        for (const int s : {0, 1}) {
          if (least[id(i, j, s)] == kInf) continue;
          for (const int next : {0, 1}) {
            const int i1 = i + 1 - next;
            const int j1 = j + next;
            if (i1 == n || j1 < low[i1] || j1 > high[i1]) continue;
            // If two ways bend the same, the shorter one, or else the one that
            // is convex, so mirrored sides stay mirrored
            double cost = least[id(i, j, s)] + 1e-6 * length;
            if (i + j > 0) {
              const vec3 a = Normal(i, j, s);
              const vec3 b = Normal(i1, j1, next);
              const vec3 c = la::cross(a, b);
              const double angle = math::atan2(la::length(c), la::dot(a, b));
              cost +=
                  angle * angle * length * (la::dot(c, line) > 0 ? 1 : 1.01);
            }
            if (cost >= least[id(i1, j1, next)]) continue;
            least[id(i1, j1, next)] = cost;
            last[id(i1, j1, next)] = s;
          }
        }
      }
    }
    int i = n - 1;
    int j = m - 1;
    int s = least[id(i, j, 1)] < least[id(i, j, 0)];
    if (least[id(i, j, s)] == kInf) return false;
    const size_t num = out.size();
    while (i + j > 0) {
      const int before = last[id(i, j, s)];
      --(s == 0 ? i : j);
      s = before;
      Pair x;
      x.p[0] = side_[0][i];
      x.p[1] = side_[1][j];
      out.push_back(x);
    }
    std::reverse(out.begin() + num, out.end());
    return true;
  }
};

// Cuts start to open only this part of the way behind their profile. So its
// face stays whole, and the two sides of a cut share their edges there instead
// of touching each other.
constexpr double kHold = 0.1;

// From where to where the line from a pair's first point to its second one goes
vec2 Range(const Band& band, const Pair& x) {
  return {x.onCut[0] ? kHold : band.from, x.onCut[1] ? 1 - kHold : band.to};
}

// A line through a profile that has no width there. The outline goes along it
// there and back.
using Cut = std::array<vec2, 2>;

// Marks what is on the cuts of profile s.
void MarkCuts(Band& band, int s, const std::vector<Cut>& cuts, double tiny) {
  if (s == 0 ? band.from > 0 : band.to < 1) return;
  for (size_t i = 0; i < band.pairs.size(); ++i) {
    Pair& x = band.pairs[i];
    const vec2 next = band.pairs[(i + 1) % band.pairs.size()].p[s];
    for (const Cut& cut : cuts) {
      const auto isOn = [&](vec2 v) {
        return Distance(v, cut[0], cut[1]) < tiny;
      };
      if (!isOn(x.p[s])) continue;
      x.onCut[s] = true;
      x.isCut[s] |= isOn(next) && la::length(x.p[s] - next) > tiny;
    }
  }
}

// Finds where the sides cross, as places in both outlines, while all cuts are
// open. All points move straight and evenly, so the outline is simple at each
// height if no point meets an edge on the way.
// Returns false if there's no work left.
bool FindCrossings(const std::vector<Band>& sides, int64_t& work,
                   std::vector<vec4>& out) {
  // A point and the edge from it to the next one
  struct Edge {
    vec2 at, move;  // where the point is at height 0, and how far it goes
    double from, to;
    size_t next;
    const Pair* pair;
    Rect box;
  };
  std::vector<Edge> e;
  double start = 0;
  double stop = 1;
  for (const Band& band : sides) {
    const size_t first = e.size();
    for (const Pair& x : band.pairs) {
      const vec2 range = Range(band, x);
      const vec2 move = (x.p[1] - x.p[0]) / (range[1] - range[0]);
      e.push_back({x.p[0] - range[0] * move, move, band.from, band.to,
                   e.size() + 1, &x, Rect()});
      if (x.onCut[0]) start = kHold;
      if (x.onCut[1]) stop = 1 - kHold;
    }
    if (e.size() > first) e.back().next = first;
  }
  Rect all;
  for (Edge& x : e) {
    x.from = std::max(x.from, start);
    x.to = std::min(x.to, stop);
    for (const Edge& y : {x, e[x.next]})
      for (const double t : {x.from, x.to}) x.box.Union(y.at + t * y.move);
    all = all.Union(x.box);
  }
  const double size = all.Scale();
  const double tiny = 1e-9 * size;
  // Where the point of z meets the edge of x
  const auto meet = [&](const Edge& x, const Edge& z) {
    const Edge& y = e[x.next];
    const vec2 side0 = y.at - x.at, side1 = y.move - x.move;
    const vec2 to0 = z.at - x.at, to1 = z.move - x.move;
    // They are in a line when a * t * t + b * t + c == 0.
    const double a = la::cross(side1, to1);
    const double b = la::cross(side0, to1) + la::cross(side1, to0);
    const double c = la::cross(side0, to0);
    if (std::abs(a) + std::abs(b) < 1e-5 * tiny * size) return;
    const double root =
        -(b + std::copysign(std::sqrt(b * b - 4 * a * c), b)) / 2;
    for (const double t : {root / a, c / root}) {
      if (!(t > std::max(x.from, z.from) + 1e-6 &&
            t < std::min(x.to, z.to) - 1e-6))
        continue;
      const vec2 side = side0 + t * side1;
      const double length = la::length(side);
      const double at = la::dot(to0 + t * to1, side) / length;
      if (!(at > tiny && at < length - tiny)) continue;
      const vec2 p = la::lerp(x.pair->p[0], y.pair->p[0], at / length);
      const vec2 q = la::lerp(x.pair->p[1], y.pair->p[1], at / length);
      out.push_back({p.x, p.y, q.x, q.y});
      out.push_back(
          {z.pair->p[0].x, z.pair->p[0].y, z.pair->p[1].x, z.pair->p[1].y});
    }
  };
  std::vector<int> active;
  for (const int k : Order(e.size(), [&](int i, int j) {
         return e[i].box.min.x < e[j].box.min.x;
       })) {
    if ((work -= active.size() + 1) < 0) return false;
    size_t num = 0;
    for (const int i : active) {
      if (e[i].box.max.x < e[k].box.min.x) continue;
      active[num++] = i;
      if (!e[i].box.DoesOverlap(e[k].box)) continue;
      meet(e[i], e[k]);
      meet(e[k], e[i]);
    }
    active.resize(num);
    active.push_back(k);
  }
  return true;
}

// The triangles of a step. to: from the plane of each profile to its place.
class Mesher {
 public:
  Vec<vec3> pos;
  Vec<ivec3> tris;

  Mesher(std::vector<Band> sides, const mat3x4 (&to)[2], double tolerance)
      : to_{to[0], to[1]} {
    for (Band& band : sides) Divide(band, tolerance);
    MergeOnCuts(sides);
    for (const Band& band : sides) AddBand(band);
    for (const int s : {0, 1}) CloseCuts(s);
    flat_.resize(pos.size());
    for (const auto& level : outlines_) {
      PolygonsIdx face;
      for (const SimplePolygon& c : OutEdgesToPolygons(flat_, level.second)) {
        face.push_back({});
        for (const vec2& p : c)
          face.back().push_back({p, Vert(Place(p, level.first))});
      }
      for (const ivec3& t : TriangulateIdx(face))
        level.first < 0.5 ? Add(t[0], t[2], t[1]) : Add(t[0], t[1], t[2]);
    }
  }

 private:
  struct Knot {
    double at;
    int vert;
  };
  mat3x4 to_[2];
  std::vector<vec2> flat_;
  Places vert_;
  // The faces at both ends by their height
  std::vector<std::pair<double, std::vector<EdgeM>>> outlines_;
  // Where the sides of the cuts start
  std::vector<EdgeM> cuts_[2];
  double tiny_ = 0;

  void Add(int v0, int v1, int v2) {
    if (v0 != v1 && v1 != v2 && v2 != v0) tris.push_back({v0, v1, v2});
  }
  // The place of a point of a profile, moved this part of the way straight to
  // the other plane
  vec3 Place(vec2 p, double at) const {
    const vec4 v(p, 0.0, 1.0);
    return la::lerp(to_[0] * v, to_[1] * v, at);
  }
  // Both sides of a cut have the same verts.
  int Vert(vec3 v) {
    const auto it =
        vert_.insert({{v.x, v.y, v.z}, static_cast<int>(pos.size())});
    if (it.second) pos.push_back(v);
    return it.first->second;
  }

  // Divides twisted sides along the outlines and in height, so that the
  // triangles are closer to them than the tolerance, and turn by less than 20
  // degrees from one to the next. Flat sides stay whole.
  void Divide(Band& band, double tolerance) const {
    std::vector<Pair> out;
    for (size_t i = 0; i < band.pairs.size(); ++i) {
      Pair x = band.pairs[i];
      const Pair& y = band.pairs[(i + 1) % band.pairs.size()];
      const vec3 a = Place(y.p[0], 0) - Place(x.p[0], 0);
      const vec3 b = Place(y.p[1], 1) - Place(x.p[1], 1);
      const vec3 up = (Place(x.p[1], 1) - Place(x.p[0], 0) + Place(y.p[1], 1) -
                       Place(y.p[0], 0)) /
                      2.0;
      const auto at = [&](double t) { return la::lerp(a, b, t); };
      // between both diagonals of the part between these heights
      const auto gap = [&](double from, double to) {
        const vec3 normal = la::cross(at(from) + at(to), up);
        return std::abs(la::dot(at(to) - at(from), SafeNormalize(normal))) / 4;
      };
      const int num = std::max(
          1.0, std::ceil(std::sqrt(gap(0, 1) / tolerance * la::length(at(0.5)) /
                                   la::length(up)) -
                         1e-9));
      const bool isWide =
          std::min(la::length(a), la::length(b)) > tolerance / 10;
      // always in halves, so the rows next to each other fit
      const std::function<void(int, int)> split = [&](int first, int last) {
        const double from = static_cast<double>(first) / kNumRow;
        const double to = static_cast<double>(last) / kNumRow;
        const double off = gap(from, to);
        const double cosine =
            la::dot(SafeNormalize(at(from)), SafeNormalize(at(to)));
        const bool isTurned =
            isWide && off > 1e-3 * tolerance && cosine < cosd(20);
        if ((off <= tolerance * num && !isTurned) || last - first == 1) return;
        const int middle = (first + last) / 2;
        x.rows |= uint64_t(1) << middle;
        split(first, middle);
        split(middle, last);
      };
      split(0, kNumRow);
      const Pair first = x;
      for (int k = 0; k < num; ++k) {
        for (const int s : {0, 1}) {
          x.p[s] = la::lerp(first.p[s], y.p[s], static_cast<double>(k) / num);
          if (k > 0) x.onCut[s] = x.isCut[s];
        }
        out.push_back(x);
      }
    }
    band.pairs = std::move(out);
  }

  // Makes points on cuts the same that only differ by rounding.
  void MergeOnCuts(std::vector<Band>& sides) {
    Rect box;
    std::vector<vec2*> on[2];
    for (Band& band : sides) {
      for (Pair& x : band.pairs) {
        for (const int s : {0, 1}) {
          box.Union(x.p[s]);
          if (x.onCut[s]) on[s].push_back(&x.p[s]);
        }
      }
    }
    tiny_ = 1e-9 * box.Scale();
    for (const auto& points : on) {
      const std::vector<int> order = Order(points.size(), [&](int i, int j) {
        return points[i]->x < points[j]->x;
      });
      for (size_t i = 0; i < order.size(); ++i) {
        vec2& v = *points[order[i]];
        for (size_t j = i; j-- > 0;) {
          const vec2 w = *points[order[j]];
          if (w.x < v.x - tiny_) break;
          if (la::length(v - w) > tiny_) continue;
          v = w;
          break;
        }
      }
    }
  }

  // Both sides of a cut can have different points on the same line. This adds
  // the triangles without area that connect them.
  void CloseCuts(int s) {
    std::vector<int> verts;
    for (const EdgeM& e : cuts_[s])
      for (const int v : {e.v0, e.v1}) verts.push_back(v);
    const std::vector<int> order = Order(verts.size(), [&](int i, int j) {
      return flat_[verts[i]].x < flat_[verts[j]].x;
    });
    for (const EdgeM& e : cuts_[s]) {
      const vec2 start = flat_[e.v0];
      const vec2 along = flat_[e.v1] - start;
      const double least = start.x + std::min(0.0, along.x) - 2 * tiny_;
      const double most = start.x + std::max(0.0, along.x) + 2 * tiny_;
      const auto at = [&](int v) {
        return la::dot(flat_[v] - start, along) / la::length2(along);
      };
      std::vector<int> chain;
      for (auto it = std::partition_point(
               order.begin(), order.end(),
               [&](int i) { return flat_[verts[i]].x < least; });
           it != order.end() && flat_[verts[*it]].x <= most; ++it) {
        const int v = verts[*it];
        if (v == e.v0 || v == e.v1 || at(v) <= 0 || at(v) >= 1 ||
            Distance(flat_[v], start, start + along) > 2 * tiny_)
          continue;
        chain.push_back(v);
        for (size_t k = chain.size() - 1; k > 0 && at(chain[k - 1]) > at(v);
             --k)
          std::swap(chain[k - 1], chain[k]);
      }
      chain.push_back(e.v1);
      for (size_t k = 1; k < chain.size(); ++k)
        s == 0 ? Add(e.v0, chain[k - 1], chain[k])
               : Add(e.v0, chain[k], chain[k - 1]);
    }
  }

  // Closes the gap between the outlines, and adds what they are at both ends.
  void AddBand(const Band& band) {
    const int n = band.pairs.size();
    std::vector<std::vector<Knot>> lines(n);
    for (int i = 0; i < n; ++i) {
      const Pair& x = band.pairs[i];
      const vec2 range = Range(band, x);
      const vec3 start = Place(x.p[0], range[0]);
      const vec3 stop = Place(x.p[1], range[1]);
      const uint64_t rows = band.pairs[(i + n - 1) % n].rows | x.rows;
      if (x.onCut[0]) lines[i] = {{band.from, Vert(Place(x.p[0], band.from))}};
      lines[i].push_back({range[0], Vert(start)});
      for (int row = 1; row < kNumRow; ++row) {
        if (!(rows >> row & 1)) continue;
        const double at =
            la::lerp(band.from, band.to, static_cast<double>(row) / kNumRow);
        const double part = (at - range[0]) / (range[1] - range[0]);
        if (part > 1e-3 && part < 1 - 1e-3)
          lines[i].push_back({at, Vert(la::lerp(start, stop, part))});
      }
      lines[i].push_back({range[1], Vert(stop)});
      if (x.onCut[1])
        lines[i].push_back({band.to, Vert(Place(x.p[1], band.to))});
    }
    for (int i = 0; i < n; ++i) {
      const Pair& x = band.pairs[i];
      const Pair& y = band.pairs[(i + 1) % n];
      auto l = lines[i].begin();
      auto r = lines[(i + 1) % n].begin();
      const double from = x.isCut[0] ? kHold : band.from;
      const double to = x.isCut[1] ? 1 - kHold : band.to;
      while (l->at < from) ++l;
      while (r->at < from) ++r;
      while (l->at < to || r->at < to) {
        const int v0 = l->vert;
        const int v1 = r->vert;
        const double left = l->at < to ? (l + 1)->at : kInf;
        const double right = r->at < to ? (r + 1)->at : kInf;
        if (left <= right) ++l;
        if (right <= left) ++r;
        const int v2 = r->vert;
        const int v3 = l->vert;
        if (la::length2(pos[v0] - pos[v2]) <
            la::length2(pos[v1] - pos[v3]) * (1 - 1e-9)) {
          Add(v0, v1, v2);
          Add(v0, v2, v3);
        } else {
          Add(v0, v1, v3);
          Add(v1, v2, v3);
        }
      }
      for (const int s : {0, 1}) {
        if (x.p[s] == y.p[s]) continue;
        const double at = s ? to : from;
        const int v = Vert(Place(x.p[s], at));
        flat_.resize(pos.size());
        flat_[v] = x.p[s];
        const int w = Vert(Place(y.p[s], at));
        flat_.resize(pos.size());
        flat_[w] = y.p[s];
        const EdgeM edge = {v, w};
        if (x.isCut[s]) {
          cuts_[s].push_back(edge);
          continue;
        }
        size_t k = 0;
        while (k < outlines_.size() && outlines_[k].first != at) ++k;
        if (k == outlines_.size()) outlines_.push_back({at, {}});
        outlines_[k].second.push_back(edge);
      }
    }
  }
};

// The part of an outline from one point on it to another one, or all of it
SimplePolygon Part(const SimplePolygon& c, vec2 from, vec2 to) {
  const Outline outline(c);
  const double tiny = 1e-9 * outline.Length();
  const double start = Nearest({c}, from).at + tiny;
  double end = Nearest({c}, to).at - tiny;
  if (end < start) end += outline.Length();
  SimplePolygon out = {from};
  for (int i = outline.Next(start); outline.At(i) < end; ++i)
    out.push_back(outline.Point(i));
  out.push_back(to);
  return out;
}

// Whether a contour is inside of an outline. They can touch, so only a point
// that isn't on the outline tells.
bool IsInside(const SimplePolygon& c, const Polygons& outline, double tiny) {
  for (size_t i = 0; i < c.size(); ++i)
    for (const vec2& v : {c[i], (c[i] + c[(i + 1) % c.size()]) / 2.0})
      if (Nearest(outline, v).distance > tiny)
        return PointWinding(v, outline) != 0;
  return true;
}

// A profile with cuts. One through a part joins a hole with what it leads to,
// or divides the part. One outside of them is a bridge between two parts.
struct CutProfile {
  Polygons polys;
  // The contour that each one was before, or -1, or For() the one of the other
  // profile that it becomes
  std::vector<int> from;
  std::vector<Cut> cuts;

  // It's its own inverse.
  static int For(int contour) { return -3 - contour; }

  // Cuts from v to w. Returns false if that meets an outline or lies on one.
  // whole: the profile without cuts.
  bool Add(const Polygons& whole, vec2 v, vec2 w, double size) {
    const double least = 0.02 * size;
    if (la::length(v - w) < least) return false;
    // Two cuts that end at the same point would share their edges.
    for (const auto& cut : cuts)
      for (const vec2& p : cut)
        if (std::min(la::length(p - v), la::length(p - w)) < least / 2)
          return false;
    const vec2 v1 = la::lerp(v, w, 1e-6);
    const vec2 w1 = la::lerp(w, v, 1e-6);
    const vec2 middle = (v + w) / 2.0;
    const bool isBridge = PointWinding(middle, whole) <= 0;
    for (const SimplePolygon& c : polys) {
      for (size_t i = 0; i < c.size(); ++i) {
        const vec2 a = c[i];
        const vec2 b = c[(i + 1) % c.size()];
        if (Distance(a, v1, w1) < 1e-9 * size ||
            Distance(middle, a, b) < 1e-9 * size ||
            (CCW(v1, w1, a, 0) * CCW(v1, w1, b, 0) < 0 &&
             CCW(a, b, v1, 0) * CCW(a, b, w1, 0) < 0))
          return false;
      }
    }
    const int i = Nearest(polys, v).contour;
    const int j = Nearest(polys, w).contour;
    const bool isHole = IsHole(polys[i]) || IsHole(polys[j]);
    if (isBridge == (i == j || isHole) || (i == j && isHole)) return false;
    SimplePolygon one = Part(polys[i], v, i == j ? w : v);
    const SimplePolygon two = Part(polys[j], w, i == j ? v : w);
    if (i == j) {
      if (std::min(SignedArea(one), SignedArea(two)) < 1e-3 * size * size)
        return false;
      polys.push_back(two);
      from.push_back(-1);
    } else {
      Append(one, two);
    }
    polys[i] = one;
    from[i] = -1;
    if (i != j) {
      polys.erase(polys.begin() + j);
      from.erase(from.begin() + j);
    }
    cuts.push_back({v, w});
    return true;
  }

  // Divides parts or holes that become several of them in the other profile,
  // along the lines in the middle between those. These lines make a convex cell
  // for each of them, and can meet in a point. What becomes a target is in the
  // same cell, so the sides of two of them can't cross. If the profiles change
  // a little, so do the lines.
  // offset: from this profile to the other one
  // Returns false if there aren't as many as in the other profile then.
  bool Divide(bool isHole, const Polygons& other, vec2 offset, double size) {
    // The contour of each target: the smallest one around it, or the closest
    std::vector<int> owner(other.size(), -1);
    const auto moved = [&](size_t t) {
      SimplePolygon c = other[t];
      for (vec2& v : c) v -= offset;
      return c;
    };
    for (size_t t = 0; t < other.size(); ++t) {
      if (IsHole(other[t]) != isHole) continue;
      const vec2 center = Measure({moved(t)}).center;
      double least = kInf;
      for (size_t i = 0; i < polys.size(); ++i) {
        if (IsHole(polys[i]) != isHole || polys[i].size() < 3) continue;
        const double d = PointWinding(center, {polys[i]}) != 0
                             ? -1 / std::abs(SignedArea(polys[i]))
                             : Nearest({polys[i]}, center).distance;
        if (d >= least) continue;
        least = d;
        owner[t] = i;
      }
    }
    const Polygons whole = polys;
    for (int i = 0; i < static_cast<int>(whole.size()); ++i) {
      if (IsHole(whole[i]) != isHole) continue;
      Polygons targets;
      std::vector<int> index;
      for (size_t t = 0; t < other.size(); ++t) {
        if (owner[t] != i) continue;
        targets.push_back(moved(t));
        index.push_back(t);
      }
      if (targets.empty()) return false;
      if (targets.size() == 1) continue;
      // What is inside of this contour goes with it.
      const Polygons outline = {whole[i]};
      size_t num = 0;
      for (size_t k = 0; k < polys.size(); ++k) {
        if (polys[k] == whole[i] || IsInside(polys[k], outline, 1e-9 * size))
          continue;
        polys[num] = polys[k];
        from[num++] = from[k];
      }
      polys.resize(num);
      from.resize(num);
      if (Divide(isHole, whole, whole[i], targets, index, size)) continue;
      // Some are too far away, so move all of them there.
      const Measure to({whole[i]}), group(targets);
      for (SimplePolygon& c : targets)
        for (vec2& v : c)
          v = to.center + (v - group.center) * to.radius / group.radius;
      if (!Divide(isHole, whole, whole[i], targets, index, size)) return false;
    }
    return true;
  }

 private:
  // How far a point is to the right of a line: its normal, and where it is
  static double Side(const vec3& line, vec2 v) {
    return la::dot(line.xy(), v) - line.z;
  }

  // Adds the parts of one contour of the profile, one for each target.
  bool Divide(bool isHole, const Polygons& whole, SimplePolygon contour,
              const Polygons& target, const std::vector<int>& index,
              double size) {
    if (isHole) std::reverse(contour.begin(), contour.end());
    const Polygons inside = Boolean2D(
        {contour}, whole, isHole ? OpType::Subtract : OpType::Intersect);
    Rect box;
    for (const vec2& v : contour) box.Union(v);
    const int n = target.size();
    const std::vector<vec3> lines = Between(target, size);
    const double tiny = 1e-9 * size;
    SimplePolygon ends;
    CutProfile added;
    for (int t = 0; t < n; ++t) {
      const vec3* first = &lines[t * n];
      SimplePolygon cell = {box.min - size,
                            {box.max.x + size, box.min.y - size},
                            box.max + size,
                            {box.min.x - size, box.max.y + size}};
      for (int j = 0; j < n; ++j) {
        if (j == t) continue;
        SimplePolygon part;
        for (size_t i = 0; i < cell.size(); ++i) {
          const vec2 a = cell[i], b = cell[(i + 1) % cell.size()];
          const double u = Side(first[j], a), v = Side(first[j], b);
          if (u <= 0) part.push_back(a);
          if (u * v < 0) part.push_back(la::lerp(a, b, u / (u - v)));
        }
        cell = part;
      }
      const Polygons piece = Boolean2D(inside, {cell}, OpType::Intersect);
      if (Count(piece)[0] != 1 || TotalSignedArea(piece) < 1e-3 * size * size)
        return false;
      // The line that both points are on, or -1
      const auto on = [&](vec2 a, vec2 b) {
        for (int j = 0; j < n; ++j)
          if (j != t && std::abs(Side(first[j], a)) < tiny &&
              std::abs(Side(first[j], b)) < tiny)
            return j;
        return -1;
      };
      for (const SimplePolygon& outline : piece) {
        // The same ends of the lines for all parts
        SimplePolygon c;
        for (vec2 v : outline) {
          if (on(v, v) >= 0) {
            size_t k = 0;
            while (k < ends.size() && la::length(ends[k] - v) > tiny) ++k;
            if (k == ends.size()) ends.push_back(v);
            v = ends[k];
          }
          if (c.empty() || c.back() != v) c.push_back(v);
        }
        if (c.front() == c.back()) c.pop_back();
        for (size_t i = 0; i < c.size(); ++i) {
          const vec2 a = c[i], b = c[(i + 1) % c.size()];
          const int j = on(a, b);
          if (j >= 0 &&
              PointWinding((a + b) / 2.0 + 1e-6 * size * first[j].xy(),
                           inside) > 0)
            added.cuts.push_back({a, b});
        }
        added.from.push_back(IsHole(c) ? -1 : For(index[t]));
        if (isHole) std::reverse(c.begin(), c.end());
        added.polys.push_back(c);
      }
    }
    for (size_t i = 0; i < added.polys.size(); ++i) {
      polys.push_back(added.polys[i]);
      from.push_back(added.from[i]);
    }
    for (const Cut& cut : added.cuts) cuts.push_back(cut);
    return true;
  }

  // The line between each target and each other one. Each is where the
  // squared distances from two centers differ by a certain amount, which makes
  // all of them fit together. The amounts are such that the lines are in the
  // middle of the gaps, or as close to that as possible, and narrow gaps count
  // most.
  static std::vector<vec3> Between(const Polygons& target, double size) {
    const int n = target.size();
    std::vector<vec2> center;
    for (const SimplePolygon& c : target) center.push_back(Measure({c}).center);
    const auto along = [&](int i, int j) {
      return la::normalize(center[j] - center[i]);
    };
    const auto end = [&](int i, vec2 dir) {
      double most = -kInf;
      for (const vec2& v : target[i]) most = std::max(most, la::dot(v, dir));
      return most;
    };
    std::vector<double> gain(n * n, 0), off(n * n, 0), weight(n, 0);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        if (i == j) continue;
        const vec2 u = along(i, j);
        const double from = end(i, u), to = -end(j, -u);
        const double gap = std::max(to - from, 0.01 * size);
        gain[i * n + j] = 1 / (gap * gap);
        off[i * n + j] = la::dot(center[j] - center[i],
                                 u * (from + to) - center[i] - center[j]);
      }
    }
    for (int round = 0; round < 50; ++round) {
      for (int i = 0; i < n; ++i) {
        double sum = 0, all = 0;
        for (int j = 0; j < n; ++j) {
          sum += gain[i * n + j] * (weight[j] + off[i * n + j]);
          all += gain[i * n + j];
        }
        weight[i] = sum / all;
      }
    }
    std::vector<vec3> lines(n * n);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        if (i != j)
          lines[i * n + j] = {along(i, j),
                              (la::length2(center[j]) - la::length2(center[i]) +
                               weight[i] - weight[j]) /
                                  2 / la::length(center[j] - center[i])};
    return lines;
  }
};

// Finds sides between two profiles that don't cross. Contours that are too many
// get connected with the others by cuts: a hole with the outline around it or
// with another hole, and a part with another part. Or a hole ends at a point on
// the way. So the solid has as many holes and parts as the simpler one of the
// profiles. The cuts with the cheapest pairing are searched roughly.
class Solver {
 public:
  // isGood: whether the finished solid is good, too, with this tolerance
  Solver(const Polygons (&profiles)[2],
         const std::function<bool(const std::vector<Band>&, double)>& isGood)
      : in_{profiles[0], profiles[1]}, scale_(profiles), isGood_(isGood) {}

  // Returns false if there are none. If there are, isGood has seen them last.
  bool Solve() {
    int64_t left = 8000000;
    const std::vector<Symmetries> common = CommonSymmetries(in_);
    for (const bool isDivided : {true, false}) {
      if (!Start(isDivided)) continue;
      for (const Symmetries& symmetries : common) {
        symmetries_ = symmetries;
        for (const int s : {0, 1}) {
          center_[s].clear();
          for (const SimplePolygon& c : in_[s])
            center_[s].push_back(IsHole(c) ? Center(c, s) : vec2(kInf));
        }
        // half of the work that is left, or all of it for the last ones
        const int64_t part =
            !isDivided && &symmetries == &common.back() ? left : left / 2;
        work_ = part;
        for (const double place : {1.0, 4.0, 16.0, 64.0, 0.25}) {
          place_ = place;
          known_.assign((in_[0].size() + 1) * (in_[1].size() + 1), -1);
          if (Search()) return true;
        }
        left -= part - std::max<int64_t>(work_, 0);
      }
    }
    return false;
  }

 private:
  struct State {
    CutProfile cut[2];
    std::vector<ivec2> partners;  // contours of both, or -1 for a point
    double cost = kInf;
  };
  static constexpr double kNever = 1e3;  // a contour without a partner

  Polygons in_[2];
  Scale scale_;
  std::function<bool(const std::vector<Band>&, double)> isGood_;
  int64_t work_ = 0;
  Symmetries symmetries_;
  State start_;
  double place_;                 // how much the distance counts
  std::vector<vec2> center_[2];  // where each hole can end in the other profile
  std::vector<double> known_;    // the cost of each pair, or -1

  // A place in the other profile that's well inside of it, and close to the
  // center of this hole. Not finite if there is none.
  vec2 Center(const SimplePolygon& hole, int s) const {
    const Polygons& other = in_[1 - s];
    const Measure measure({hole});
    const vec2 center =
        measure.center + (s == 0 ? scale_.offset : -scale_.offset);
    const double radius = measure.length / kTwoPi;
    Rect box;
    for (const SimplePolygon& c : other)
      for (const vec2& v : c) box.Union(v);
    vec2 best(kInf);
    double least = kInf;
    // fewer places for a large number of points
    const double num = NumPoint(other) * in_[s].size();
    const int n = std::min(24.0, std::sqrt(5e6 / num));
    for (int i = -1; i < n * n; ++i) {
      vec2 v = i < 0 ? center
                     : box.min + box.Size() * vec2(i % n + 0.5, i / n + 0.5) /
                                     static_cast<double>(n);
      // If the hole is symmetric, so is this place.
      for (const auto& x : symmetries_)
        if (IsImage(x[s], measure.center)) v = (v + x[1 - s](v)) / 2.0;
      if (PointWinding(v, other) <= 0) continue;
      const double room = Nearest(other, v).distance;
      const double off = la::length(v - center) - std::min(room, radius);
      if (room < 0.05 * radius || off > least - 1e-9) continue;
      least = off;
      best = v;
      if (i < 0 && room >= radius) break;
    }
    return best;
  }

  // The profiles before the search. isDivided: with parts and holes divided
  // that become several ones. Returns false if there are none.
  bool Start(bool isDivided) {
    for (const int s : {0, 1}) {
      start_.cut[s] = {in_[s], std::vector<int>(in_[s].size()), {}};
      std::iota(start_.cut[s].from.begin(), start_.cut[s].from.end(), 0);
    }
    bool isAny = false;
    const ivec2 num[2] = {Count(in_[0]), Count(in_[1])};
    for (const int s : {0, 1}) {
      for (const bool isHole : {false, true}) {
        if (!isDivided || num[s][isHole] == 0 ||
            num[s][isHole] >= num[1 - s][isHole])
          continue;
        CutProfile cut = start_.cut[s];
        if (!cut.Divide(isHole, in_[1 - s],
                        s == 0 ? scale_.offset : -scale_.offset, scale_.size))
          continue;
        start_.cut[s] = cut;
        isAny = true;
      }
    }
    return isAny || !isDivided;
  }

  // Whether a contour with this center is its own image
  bool IsImage(const Symmetry& s, vec2 center) const {
    return la::length(s(center) - center) < 0.1 * scale_.size;
  }

  // Adds cuts as long as the profiles have different numbers of holes and
  // parts, always the one with the cheapest pairing. Then pairs up all points
  // with the cheapest number of cuts that works.
  bool Search() {
    std::vector<State> plans;
    State next = start_;
    Evaluate(next);
    // The other half is for pairing up all points.
    const int64_t least = work_ / 2;
    while (next.cost < kInf) {
      if (next.cost < kNever) plans.push_back(next);
      const State last = next;
      next.cost = kInf;
      for (const int s : {0, 1}) AddCut(last, s, least, next);
    }
    for (const int i : Order(plans.size(), [&](int i, int j) {
           return plans[i].cost < plans[j].cost;
         }))
      if (Finish(plans[i])) return true;
    return false;
  }

  // Finds the cheapest way to get closer to the same number of holes and parts
  // with one more cut in this profile.
  void AddCut(const State& state, int s, int64_t least, State& best) {
    const Polygons& p = in_[s];
    // how many holes and parts more or less than the other profile
    const auto excess = [&](const State& t) {
      const ivec2 num = Count(t.cut[s].polys) - Count(t.cut[1 - s].polys);
      return std::abs(num[0]) + std::abs(num[1]);
    };
    if (excess(state) == 0) return;
    const double tiny = 1e-6 * scale_.size;
    const int64_t work = NumPoint(p) + in_[0].size() * in_[1].size();
    const auto attempt = [&](vec2 v, vec2 w) {
      work_ -= work;
      State t = state;
      if (AddImages(t.cut[s], s, v, w) && excess(t) < excess(state)) {
        Evaluate(t);
        if (t.cost < best.cost) best = t;
      }
    };
    for (size_t i = 0; i < p.size(); ++i) {
      for (size_t j = 0; j < p.size(); ++j) {
        if (work_ < least) return;
        // From holes to other holes or to parts, and from parts to parts
        const int order = IsHole(p[i]) - IsHole(p[j]);
        if (order > 0 || (order == 0 && i > j)) continue;
        const Samples places(p[j], scale_.length / 30);
        for (const vec2& v : places.pos)
          attempt(v, Snap(p[i], i == j ? Across(p[j], v) : v));
        // along the mirror lines
        for (const auto& x : symmetries_)
          for (const vec2& v : x[s].Crossings(p[j], tiny))
            for (const vec2& w : x[s].Crossings(p[i], tiny))
              if (i != j) attempt(v, w);
      }
    }
  }

  // Also makes the images of a cut, so the profile stays symmetric.
  bool AddImages(CutProfile& cut, int s, vec2 v, vec2 w) const {
    const double same = 0.02 * scale_.size;
    std::vector<Cut> lines = {{v, w}};
    for (size_t k = 0; k < lines.size() && cut.cuts.size() < 8; ++k) {
      const vec2 p = lines[k][0], q = lines[k][1];
      const auto isSame = [&](const Cut& x) {
        return Distance(p, x[0], x[1]) < same && Distance(q, x[0], x[1]) < same;
      };
      if (std::any_of(cut.cuts.begin(), cut.cuts.end(), isSame)) continue;
      if (!cut.Add(in_[s], p, q, scale_.size)) return false;
      for (const auto& x : symmetries_)
        lines.push_back(
            {Nearest(in_[s], x[s](p)).pos, Nearest(in_[s], x[s](q)).pos});
    }
    return true;
  }

  // The closest place on a contour, or a point of it close by
  vec2 Snap(const SimplePolygon& c, vec2 v) const {
    return Nearest({c}, v, 0.02 * scale_.size).pos;
  }

  // The shortest way across a contour from this place
  vec2 Across(const SimplePolygon& c, vec2 v) const {
    const Outline outline(c);
    const int num = 60;
    const double start = Nearest({c}, v).at;
    const auto place = [&](int i) {
      return outline(start + outline.Length() * i / num);
    };
    const auto distance = [&](int i) { return la::length(place(i) - v); };
    double least = kInf;
    vec2 best = v;
    for (int i = 1; i < num; ++i) {
      const double d = distance(i);
      if (d >= least || d > std::min(distance(i - 1), distance(i + 1)) ||
          d > 0.8 * outline.Length() * std::min(i, num - i) / num)
        continue;
      least = d;
      best = place(i);
    }
    return best;
  }

  // Finds the cheapest partners. What is left over ends at a point.
  void Evaluate(State& state) {
    state.cost = 0;
    state.partners.clear();
    for (const bool isHole : {false, true}) {
      std::vector<int> index[2];
      for (const int s : {0, 1})
        for (size_t i = 0; i < state.cut[s].polys.size(); ++i)
          if (IsHole(state.cut[s].polys[i]) == isHole) index[s].push_back(i);
      const size_t n = std::max(index[0].size(), index[1].size());
      for (const int s : {0, 1}) index[s].resize(n, -1);
      std::vector<std::vector<double>> cost(n);
      for (size_t i = 0; i < n; ++i)
        for (const int j : index[1])
          cost[i].push_back(Cost(state, index[0][i], j));
      std::vector<int> order(n);
      std::iota(order.begin(), order.end(), 0);
      // Swap two of them as long as that's cheaper.
      for (size_t i = 1; i < n; ++i) {
        for (size_t j = 0; j < i; ++j) {
          if (cost[i][order[j]] + cost[j][order[i]] >
              cost[i][order[i]] + cost[j][order[j]] - 1e-9)
            continue;
          std::swap(order[i], order[j]);
          i = 0;
          break;
        }
      }
      for (size_t i = 0; i < n; ++i) {
        state.partners.push_back({index[0][i], index[1][order[i]]});
        state.cost += cost[i][order[i]];
      }
    }
  }

  double Cost(const State& state, int i, int j) {
    const int index[2] = {i, j};
    int from[2];
    for (const int s : {0, 1})
      from[s] = index[s] < 0 ? -2 : state.cut[s].from[index[s]];
    for (const int s : {0, 1})
      if (from[s] < -2 && from[1 - s] >= 0 &&
          from[1 - s] != CutProfile::For(from[s]))
        return kNever;
    const bool canKnow =
        std::min(from[0], from[1]) > -3 && from[0] != -1 && from[1] != -1;
    // A point is the last one.
    const auto place = [&](int s) -> size_t {
      return from[s] < 0 ? in_[s].size() : from[s];
    };
    double unknown = -1;
    double& known =
        canKnow ? known_[place(0) * (in_[1].size() + 1) + place(1)] : unknown;
    if (known >= 0) return known;
    bool isPossible = true;
    for (const int s : {0, 1})
      if (from[s] == -2)
        isPossible &=
            from[1 - s] >= 0 && std::isfinite(center_[1 - s][from[1 - s]].x);
    known = isPossible ? std::min(kNever, Match(state, i, j, {}, true).cost)
                       : kNever;
    return known;
  }

  // Pairs up two contours. One of them can be a point, where the other one
  // ends. isRough: only the cost, for comparing cuts, and faster.
  Band Match(const State& state, int i, int j, const std::vector<vec4>& avoid,
             bool isRough) {
    if (work_ < 0) return {};
    const int index[2] = {i, j};
    SimplePolygon outline[2], on[2];
    for (const int s : {0, 1}) {
      if (index[s] >= 0) {
        outline[s] = state.cut[s].polys[index[s]];
      } else {
        const int from = state.cut[1 - s].from[index[1 - s]];
        outline[s] = {from < 0 ? vec2(0.0) : center_[1 - s][from]};
      }
    }
    const std::array<Symmetry, 2>* turn = nullptr;
    for (const auto& x : symmetries_) {
      if (i < 0 || j < 0) break;
      SimplePolygon own[2];
      bool isOwn[2];
      for (const int s : {0, 1}) {
        own[s] = x[s].Crossings(outline[s], 1e-6 * scale_.size);
        isOwn[s] = x[s].IsTurn() ? IsImage(x[s], Measure({outline[s]}).center)
                                 : own[s].size() == 2;
      }
      if (isOwn[0] != isOwn[1]) return {};
      if (!isOwn[0]) continue;
      if (x[0].IsTurn()) turn = &x;
      for (const int s : {0, 1}) Append(on[s], own[s]);
    }
    Band band;
    const bool isFree = on[0].empty();
    // First roughly, then through a pair of that, and once more through one on
    // the opposite side.
    for (const int num : {30, 100, 100}) {
      if (num == 30 && !isFree && !isRough) continue;
      Matcher matcher(outline, on, scale_.length / num, scale_, place_, avoid,
                      work_);
      matcher.Search(on, turn);
      band.cost = matcher.Cost();
      if (isRough || band.cost == kInf) return band;
      band.pairs = matcher.Pairs();
      for (const auto& x : symmetries_)
        for (Pair& y : band.pairs)
          y.onAxis |=
              i >= 0 && j >= 0 && !x[0].IsTurn() &&
              std::max(la::length(x[0](y.p[0]) - y.p[0]),
                       la::length(x[1](y.p[1]) - y.p[1])) < 1e-6 * scale_.size;
      if (!isFree) break;
      const Pair& x = band.pairs[band.pairs.size() / 2];
      for (const int s : {0, 1}) {
        on[s] = {x.p[s]};
        if (turn) on[s].push_back((*turn)[s](x.p[s]));
      }
    }
    if (i < 0) band.from = 0.25;
    if (j < 0) band.to = 0.75;
    return band;
  }

  // Pairs up all points. Where the sides cross, the next round goes another
  // way.
  bool Finish(const State& state) {
    std::vector<vec4> avoid;
    for (int round = 0; round < 12; ++round) {
      std::vector<Band> all;
      for (const ivec2& x : state.partners) {
        all.push_back(Match(state, x[0], x[1], avoid, false));
        if (all.back().cost == kInf) return false;
      }
      std::vector<vec4> crossings, twisted;
      // First with flat sides, and with twisted ones only where those cross.
      // Then with all of them twisted, and closer and closer to the pairs.
      for (int attempt = 0; attempt < 7; ++attempt) {
        const bool isFlat = attempt < 3;
        const double part = isFlat ? 1 : 8.0 / (1 << attempt);
        const double tolerance = 0.01 * part * scale_.size;
        std::vector<Band> sides = all;
        for (Band& band : sides) {
          Tidy(band.pairs, 6 * tolerance, tolerance);
          if (isFlat)
            band.pairs = Flattener(vec3(scale_.offset, scale_.size),
                                   1e-9 * scale_.size, twisted)(band.pairs);
          for (const int s : {0, 1})
            MarkCuts(band, s, state.cut[s].cuts, 1e-9 * scale_.size);
        }
        crossings.clear();
        if (!FindCrossings(sides, work_, crossings)) return false;
        if (!crossings.empty()) {
          twisted.insert(twisted.end(), crossings.begin(), crossings.end());
          continue;
        }
        int64_t num = 0;
        for (const Band& band : sides) num += band.pairs.size();
        if ((work_ -= 100 * num) < 0) return false;
        // A finer mesh only if that helps
        if (isGood_(sides, 0.01 * scale_.size) ||
            (part < 1 && isGood_(sides, tolerance)))
          return true;
      }
      if (crossings.empty()) return false;
      // each place only once
      const size_t first = avoid.size();
      for (const vec4& v : crossings)
        if (std::none_of(avoid.begin() + first, avoid.end(),
                         [&](const vec4& w) {
                           return la::length(v - w) < 0.03 * scale_.size;
                         }))
          avoid.push_back(v);
    }
    return false;
  }
};
// Which parts or holes of two profiles become each other, if one of them has
// more: each one goes with the closest one of the other profile, or with
// several at the same distance. offset: from the first profile to the second
// one
std::vector<ivec2> Partners(const Polygons (&p)[2], bool isHole, vec2 offset,
                            double tolerance,
                            const std::function<bool(const ivec2&)>& canPair) {
  std::vector<ivec2> pairs;
  const int more = Count(p[1])[isHole] > Count(p[0])[isHole];
  for (const int s : {more, 1 - more}) {
    const std::vector<ivec2> known = pairs;
    for (int i = 0; i < static_cast<int>(p[s].size()); ++i) {
      if (IsHole(p[s][i]) != isHole ||
          std::any_of(known.begin(), known.end(),
                      [&](const ivec2& x) { return x[s] == i; }))
        continue;
      // How far its points are from the area of each other one
      std::vector<std::pair<double, ivec2>> off;
      double least = kInf;
      for (int j = 0; j < static_cast<int>(p[1 - s].size()); ++j) {
        const Polygons other = {p[1 - s][j]};
        const ivec2 pair = s == 0 ? ivec2(i, j) : ivec2(j, i);
        if (IsHole(other[0]) != isHole || !canPair(pair)) continue;
        double sum = 0;
        for (vec2 v : p[s][i]) {
          v += s == 0 ? offset : -offset;
          if (PointWinding(v, other) == 0) sum += Nearest(other, v).distance;
        }
        off.push_back({sum / p[s][i].size(), pair});
        least = std::min(least, off.back().first);
      }
      for (const auto& x : off)
        if (x.first <= least + tolerance) pairs.push_back(x.second);
    }
  }
  return pairs;
}

// Swaps edges between verts in the same plane for edges from one plane to the
// other, wherever that keeps the triangulation valid. The last bit of a vert is
// its plane, and the others are its point. Two triangles that are the same from
// both sides, as where outlines touch in a point, would be a wall without
// volume, so they are removed: all of their verts become -1.
void SwapFlatEdges(HalfedgeTriangulation& tri, const std::vector<vec2>& point) {
  auto& halfedges = tri.halfedges;
  const int first = tri.contourEnd;
  const auto next = [first](int e) {
    return (e - first) % 3 == 2 ? e - 2 : e + 1;
  };
  const auto isCCW = [&](int a, int b, int c) {
    return CCW(point[a / 2], point[b / 2], point[c / 2], tri.epsilon) > 0;
  };
  std::vector<int> queue(halfedges.size() - first);
  std::iota(queue.begin(), queue.end(), first);
  while (!queue.empty()) {
    const int edge = queue.back();
    queue.pop_back();
    const int pair = halfedges[edge].pairedHalfedge;
    if (pair < first) continue;
    const int side[4] = {next(edge), next(next(edge)), next(pair),
                         next(next(pair))};
    const int a = halfedges[edge].startVert;
    const int b = halfedges[pair].startVert;
    const int c = halfedges[side[1]].startVert;
    const int d = halfedges[side[3]].startVert;
    if (c == d && c >= 0) {
      for (const int i : {0, 1}) {
        const int e0 = halfedges[side[i]].pairedHalfedge;
        const int e1 = halfedges[side[3 - i]].pairedHalfedge;
        halfedges[e0].pairedHalfedge = e1;
        halfedges[e1].pairedHalfedge = e0;
        if (e0 >= first) queue.push_back(e0);
      }
      for (const int e : {edge, side[0], side[1], pair, side[2], side[3]})
        halfedges[e] = {-1, -1, -1, -1};
      continue;
    }
    if ((a ^ b) & 1 || !((c ^ d) & 1) || !isCCW(d, c, a) || !isCCW(c, d, b))
      continue;
    const Halfedge turned[4] = {halfedges[side[1]], halfedges[side[2]],
                                halfedges[side[3]], halfedges[side[0]]};
    halfedges[edge] = {d, c, pair, -1};
    halfedges[pair] = {c, d, edge, -1};
    for (const int i : {0, 1, 2, 3}) {
      halfedges[side[i]] = turned[i];
      halfedges[turned[i].pairedHalfedge].pairedHalfedge = side[i];
      queue.push_back(side[i]);
    }
  }
}

// The space between two poses, seen along the direction from one to the other.
// This is that of the lines between points that are the same in 2D, which makes
// no difference if one pose only moves the other.
class View {
 public:
  // Whether what is counter-clockwise in 2D isn't in this view
  bool isClockwise[2];

  View(const mat3x4& pose0, const mat3x4& pose1, vec2 middle, double epsilon) {
    const mat3x4 poses[2] = {pose0, pose1};
    vec3 normal[2] = {la::cross(pose0[0], pose0[1]),
                      la::cross(pose1[0], pose1[1])};
    const vec4 p(middle, 0.0, 1.0);
    dir_ = pose1 * p - pose0 * p;
    // A step within a plane is seen from above.
    for (const vec3& n : normal)
      if (n != vec3(0.0) &&
          std::abs(la::dot(n, dir_)) <= epsilon * la::length(n))
        dir_ = n;
    z_ = la::argmax(la::abs(dir_));
    dir_ /= dir_[z_];
    for (const int plane : {0, 1}) {
      const vec3 n = normal[plane] != vec3(0.0) ? normal[plane] : dir_;
      const double facing = la::dot(n, dir_);
      isClockwise[plane] = facing < 0;
      plane_[plane] =
          vec3(-n[Next3(z_)], -n[Prev3(z_)], la::dot(n, poses[plane][3])) /
          facing;
    }
  }

  vec2 Flatten(const vec3& v) const {
    const vec3 p = v - v[z_] * dir_;
    return vec2(p[Next3(z_)], p[Prev3(z_)]);
  }

  // From the first plane to the second
  double Height(const vec2& p) const {
    return la::dot(plane_[1] - plane_[0], vec3(p, 1.0));
  }

  // How far it is from the first plane to the second
  double Part(const vec3& v) const {
    const vec3 p(Flatten(v), 1.0);
    return (v[z_] - la::dot(plane_[0], p)) / la::dot(plane_[1] - plane_[0], p);
  }

  // The point that is this part of the way from the first plane to the second
  vec3 Lift(const vec2& p, double part) const {
    vec3 v = la::lerp(la::dot(plane_[0], vec3(p, 1.0)),
                      la::dot(plane_[1], vec3(p, 1.0)), part) *
             dir_;
    v[Next3(z_)] += p[0];
    v[Prev3(z_)] += p[1];
    return v;
  }

 private:
  vec3 dir_;  // moves by one along axis z_
  int z_;
  vec3 plane_[2];  // the height of each along axis z_
};

// The space between two poses, distorted so that both planes are level, and
// straight lines stay straight. So faces of different solids at the ends really
// are in the same plane, and Booleans don't leave anything between them.
class LevelSpace {
 public:
  LevelSpace(const mat3x4 (&to)[2], vec2 middle, double epsilon)
      : view_(to[0], to[1], middle, epsilon),
        center_(view_.Flatten(to[0] * vec4(middle, 0.0, 1.0))),
        height_(view_.Height(center_)),
        slope_(view_.Height(center_ + vec2(1, 0)) / height_ - 1,
               view_.Height(center_ + vec2(0, 1)) / height_ - 1),
        size_(height_, std::abs(height_)),
        epsilon_(epsilon) {}

  // Whether the planes don't meet before this point
  bool IsBetween(const vec3& v) const {
    return view_.Height(view_.Flatten(v)) / height_ > kMinRelativePrecision;
  }

  void Enter(Impl& solid) {
    solid.Warp([this](vec3& v) {
      const vec2 p = view_.Flatten(v);
      const vec3 level((p - center_) * size_ / view_.Height(p),
                       Snap(view_.Part(v) * size_.y));
      known_[{level.x, level.y, level.z}] = v;
      v = level;
    });
  }

  // What is still there gets back exactly to its place.
  void Leave(Impl& solid) const {
    solid.Warp([this](vec3& v) {
      v.z = Snap(v.z);
      const auto it = known_.find({v.x, v.y, v.z});
      const vec2 p = v.xy() / size_ * height_;
      v = it != known_.end()
              ? it->second
              : view_.Lift(center_ + p / (1 - la::dot(slope_, p)),
                           v.z / size_.y);
    });
  }

 private:
  View view_;
  vec2 center_;
  double height_;  // from plane to plane at the center
  vec2 slope_;     // by what part of that it grows
  vec2 size_;
  double epsilon_;
  std::map<std::array<double, 3>, vec3> known_;

  double Snap(double z) const {
    if (std::abs(z) < epsilon_) return 0;
    return std::abs(z - size_.y) < epsilon_ ? size_.y : z;
  }
};

// The multiplicity of the edges of the second profile in an Overlay, so that
// one winding number has those of both profiles
constexpr int kSecondMult = 1 << 16;

// The step between two profiles that are laid over each other in a view
class Overlay {
 public:
  Vec<vec3> pos;
  Vec<ivec3> tris;

  Overlay(const std::vector<vec2>& verts, const std::vector<EdgeM>& edges,
          const View& view)
      : view_(view) {
    double size = 0;
    for (const vec2& v : verts) size = std::max(size, la::maxelem(la::abs(v)));
    const Windings2D pieces =
        ArrangeWindings2D(verts, edges, CleanupLength(size));
    // Which profiles are at a winding number: 1 for the first, 2 for the second
    const auto in = [](int winding) {
      const int second = (winding + kSecondMult / 2) >> 16;
      return (winding - second * kSecondMult > 0 ? 1 : 0) +
             (second > 0 ? 2 : 0);
    };
    const auto region = [&](int which) {
      std::vector<EdgeM> outline;
      for (const WoundEdge& e : pieces.edges) {
        const bool right = in(e.right) == which;
        const bool left = in(e.right + e.mult) == which;
        if (left && !right) outline.push_back({e.v0, e.v1});
        if (right && !left) outline.push_back({e.v1, e.v0});
      }
      return AddLoops(pieces.verts, outline);
    };
    const Loops both = region(3);
    const Loops only0 = region(1);
    const Loops only1 = region(2);
    const Loops first = Join(both, only0);
    const Loops second = Join(both, only1);
    const Loops all = Join(first, only1);
    if (!IsLoose(both, first, second, all)) {
      AddVerts();
      AddLayer(0, both, only0, only1);
      return;
    }
    // First from one profile to both of them together, and then to the other.
    // So the solid never gets thinner than the profiles. A gap that's enclosed,
    // but not in a hole of one of them, would become a tunnel, so it's filled.
    const auto isAtNewGap = [&](const std::vector<int>& loop) {
      return IsInOutline(loop, all) && !IsInOutline(loop, first) &&
             !IsInOutline(loop, second);
    };
    Loops filled;
    std::remove_copy_if(all.begin(), all.end(), std::back_inserter(filled),
                        isAtNewGap);
    const Loops rest0 = Join(filled, first, true);
    const Loops rest1 = Join(filled, second, true);
    numLayer_ = 2;
    AddVerts();
    AddLayer(0, first, {}, rest0);
    AddLayer(1, second, rest1, {});
  }

 private:
  // Outlines of a region as the indices of their points, counter-clockwise
  // around what is inside
  using Loops = std::vector<std::vector<int>>;
  using Edges = std::set<std::pair<int, int>>;

  const View& view_;
  int numLayer_ = 1;
  std::vector<vec2> point_;
  Places pointOf_;

  Loops AddLoops(const std::vector<vec2>& verts,
                 const std::vector<EdgeM>& edges) {
    Loops loops;
    for (const SimplePolygon& poly : OutEdgesToPolygons(verts, edges)) {
      loops.push_back({});
      for (const vec2& p : poly) {
        const auto it =
            pointOf_.insert({{p.x, p.y, 0}, static_cast<int>(point_.size())});
        if (it.second) point_.push_back(p);
        loops.back().push_back(it.first->second);
      }
    }
    return loops;
  }

  // Edges in opposite directions cancel.
  static void AddEdges(Edges& edges, const Loops& loops, bool flip = false) {
    for (const auto& loop : loops) {
      for (size_t i = 0; i < loop.size(); ++i) {
        int v0 = loop[i];
        int v1 = loop[i + 1 < loop.size() ? i + 1 : 0];
        if (flip) std::swap(v0, v1);
        if (edges.erase({v1, v0}) == 0) edges.insert({v0, v1});
      }
    }
  }

  // Two regions next to each other as one, or a region without a part of it
  Loops Join(const Loops& a, const Loops& b, bool subtract = false) {
    Edges edges;
    AddEdges(edges, a);
    AddEdges(edges, b, subtract);
    std::vector<EdgeM> out;
    for (const auto& e : edges) out.push_back({e.first, e.second});
    return AddLoops(std::vector<vec2>(point_), out);
  }

  // Twice the area, negative for a hole
  double Area(const std::vector<int>& loop) const {
    double area = 0;
    for (size_t i = 2; i < loop.size(); ++i)
      area += la::cross(point_[loop[i - 1]] - point_[loop[0]],
                        point_[loop[i]] - point_[loop[0]]);
    return area;
  }

  // Whether the overlap connects the profiles in more ways than needed, and one
  // of them is narrow. Between two connections there's a hole.
  bool IsLoose(const Loops& both, const Loops& first, const Loops& second,
               const Loops& all) const {
    struct Size {
      int numPiece = 0;
      double area = 0;
      double least = std::numeric_limits<double>::infinity();
    };
    const auto measure = [this](const Loops& loops) {
      Size size;
      for (const auto& loop : loops) {
        const double area = Area(loop);
        size.area += area;
        if (area <= 0) continue;
        ++size.numPiece;
        size.least = std::min(size.least, area);
      }
      return size;
    };
    const Size overlap = measure(both);
    const Size a = measure(first);
    const Size b = measure(second);
    // As a part of the smaller profile. Without this limit, no step would have
    // a tunnel that's not in a hole of the profiles, but more of them would
    // bulge in the middle.
    constexpr double kNarrow = 0.25;
    return overlap.numPiece + measure(all).numPiece > a.numPiece + b.numPiece &&
           overlap.least < kNarrow * std::min(a.area, b.area);
  }

  // Whether the empty side of this loop is inside of an outer loop of a region
  bool IsInOutline(const std::vector<int>& loop, const Loops& region) const {
    const vec2 p = (point_[loop[0]] + point_[loop[1]]) / 2.0;
    for (const auto& outline : region) {
      if (Area(outline) < 0) continue;
      bool isInside = false;
      int v0 = outline.back();
      for (const int v1 : outline) {
        // An outline is around its other side.
        if (v0 == loop[0] && v1 == loop[1]) {
          isInside = false;
          break;
        }
        const vec2 a = point_[v0];
        const vec2 b = point_[v1];
        if ((a.y > p.y) != (b.y > p.y) &&
            (la::cross(b - a, p - a) > 0) == (b.y > a.y))
          isInside = !isInside;
        v0 = v1;
      }
      if (isInside) return true;
    }
    return false;
  }

  // Each point has a vert in each plane, from the first to the last.
  void AddVerts() {
    for (const vec2& p : point_)
      for (int i = 0; i <= numLayer_; ++i)
        pos.push_back(view_.Lift(p, static_cast<double>(i) / numLayer_));
  }

  // Goes from one region to another in one layer. In here, point i has the
  // verts 2 * i in the lower plane and 2 * i + 1 in the upper one.
  void AddLayer(int layer, const Loops& both, const Loops& only0,
                const Loops& only1) {
    const int numFlat = 2 * point_.size();
    const auto vert = [&](int v) {
      return v < numFlat ? v / 2 * (numLayer_ + 1) + layer + v % 2
                         : v + (numLayer_ - 1) * (numFlat / 2);
    };
    // The layers share the verts of the plane between them, without a face.
    const bool hasFace[2] = {layer == 0, layer == numLayer_ - 1};
    const auto add = [&](int v0, int v1, int v2, bool flip) {
      if (v0 != v1 && v1 != v2 && v2 != v0)
        tris.push_back(flip ? ivec3(vert(v0), vert(v2), vert(v1))
                            : ivec3(vert(v0), vert(v1), vert(v2)));
    };
    Edges edgesBoth, edgesOnly;
    AddEdges(edgesBoth, both);
    AddEdges(edgesOnly, only0);
    AddEdges(edgesOnly, only1);
    // The side is straight where the outlines are the same.
    for (const auto& e : edgesBoth) {
      if (edgesOnly.count({e.second, e.first})) continue;
      add(2 * e.first, 2 * e.second, 2 * e.second + 1, false);
      add(2 * e.first, 2 * e.second + 1, 2 * e.first + 1, false);
    }
    PolygonsIdx flat;
    for (const auto& loop : both) {
      flat.push_back({});
      for (const int i : loop) flat.back().push_back({point_[i], 2 * i});
    }
    for (const ivec3& t : TriangulateIdx(flat)) {
      if (hasFace[0]) add(t[0], t[1], t[2], true);
      if (hasFace[1]) add(t[0] + 1, t[1] + 1, t[2] + 1, false);
    }
    for (const int plane : {0, 1}) {
      PolygonsIdx sloped;
      for (const auto& loop : plane == 0 ? only0 : only1) {
        // The outline of the other profile is in the other plane. At a point
        // of both, the outline goes straight up or down.
        sloped.push_back({});
        const int n = loop.size();
        const auto planeOf = [&](int i) {
          return edgesBoth.count({loop[(i + 1) % n], loop[i]}) ? 1 - plane
                                                               : plane;
        };
        for (int i = 0; i < n; ++i) {
          const int before = planeOf(i > 0 ? i - 1 : n - 1);
          const int after = planeOf(i);
          sloped.back().push_back({point_[loop[i]], 2 * loop[i] + before});
          if (before != after)
            sloped.back().push_back({point_[loop[i]], 2 * loop[i] + after});
        }
      }
      if (!sloped.empty()) AddSlopes(layer, plane, hasFace[plane], sloped, add);
    }
  }

  // Closes a region where only one of the profiles is, with slopes on one
  // side, and with a flat face in its plane on the other.
  template <typename F>
  void AddSlopes(int layer, int plane, bool hasFace, const PolygonsIdx& polys,
                 const F& add) {
    HalfedgeTriangulation tri = TriangulateIdxHalfedges(polys, -1, true);
    SwapFlatEdges(tri, point_);
    // An edge that still connects verts in the same plane gets another vert in
    // between, away from the plane. So the solid is only in the plane where the
    // profile is.
    const int firstMiddle =
        pos.size() - (numLayer_ - 1) * static_cast<int>(point_.size());
    std::vector<vec2> middle;
    const auto addMiddle = [&](const vec2& p) {
      middle.push_back(p);
      return firstMiddle + static_cast<int>(middle.size()) - 1;
    };
    const int contourEnd = tri.contourEnd;
    const int numHalfedge = tri.halfedges.size();
    std::vector<int> middleOf(numHalfedge, -1);
    for (int edge = contourEnd; edge < numHalfedge; edge += 3) {
      int v[3];
      for (const int i : {0, 1, 2}) v[i] = tri.halfedges[edge + i].startVert;
      if (v[0] < 0) continue;
      if (hasFace)
        add(v[0] / 2 * 2 + plane, v[1] / 2 * 2 + plane, v[2] / 2 * 2 + plane,
            plane == 0);
      std::vector<int> ring;
      int center = v[0];
      for (const int i : {0, 1, 2}) {
        ring.push_back(v[i]);
        const int pair = tri.halfedges[edge + i].pairedHalfedge;
        const int end = v[Next3(i)];
        if (pair < contourEnd || (v[i] ^ end) & 1) continue;
        int& there = middleOf[std::min(edge + i, pair)];
        if (there < 0)
          there = addMiddle((point_[v[i] / 2] + point_[end / 2]) / 2.0);
        center = there;
        ring.push_back(center);
      }
      // The middle of an edge can be on the outline, so a flat triangle needs
      // its own.
      const bool isFlat = !((v[0] ^ v[1]) & 1 || (v[0] ^ v[2]) & 1);
      if (isFlat)
        center = addMiddle(
            (point_[v[0] / 2] + point_[v[1] / 2] + point_[v[2] / 2]) / 3.0);
      for (size_t i = 0; i < ring.size(); ++i)
        add(center, ring[i], ring[i + 1 < ring.size() ? i + 1 : 0], plane == 1);
    }

    // The height depends on the distance to the outline of each profile. If one
    // is missing or far away, it's half at most.
    std::vector<vec2> distance(middle.size());
    for_each_n(autoPolicy(middle.size() * numHalfedge, 1e5), countAt(0_uz),
               middle.size(), [&](size_t i) {
                 vec2 d(std::numeric_limits<double>::infinity());
                 for (int e = 0; e < contourEnd; ++e) {
                   const Halfedge& h = tri.halfedges[e];
                   if ((h.startVert ^ h.endVert) & 1) continue;
                   const vec2 p = middle[i] - point_[h.startVert / 2];
                   const vec2 side =
                       point_[h.endVert / 2] - point_[h.startVert / 2];
                   const double sq = la::dot(side, side);
                   const double along =
                       sq > 0 ? la::clamp(la::dot(p, side) / sq, 0.0, 1.0) : 0;
                   double& least = d[h.startVert & 1];
                   least = std::min(least, la::length(p - along * side));
                 }
                 distance[i] = d;
               });
    double most = 0;
    for (const vec2& d : distance) most = std::max(most, la::minelem(d));
    for (size_t i = 0; i < middle.size(); ++i) {
      const vec2 d = la::min(distance[i], vec2(most));
      const double part = d[0] > 0 ? d[0] / (d[0] + d[1]) : 0.0;
      pos.push_back(view_.Lift(middle[i], (layer + part) / numLayer_));
    }
  }
};

class Lofter {
 public:
  Lofter(const std::vector<Polygons>& profiles,
         const std::vector<mat3x4>& poses)
      : poses_(poses), profiles_(profiles.size()), steps_(profiles.size() - 1) {
    Box box;
    for (size_t k = 0; k < profiles.size(); ++k) {
      const auto place = [&](vec2 p) { return poses[k] * vec4(p, 0.0, 1.0); };
      const auto isSame = [&](vec2 p, vec2 q) { return place(p) == place(q); };
      const bool isClockwise = TotalSignedArea(profiles[k]) < 0;
      for (SimplePolygon c : profiles[k]) {
        if (isClockwise) std::reverse(c.begin(), c.end());
        // Points at the same place share a vert, also where a pose makes a tip.
        c.erase(std::unique(c.begin(), c.end(), isSame), c.end());
        while (c.size() > 1 && isSame(c[0], c.back())) c.pop_back();
        if (c.empty()) continue;
        profiles_[k].first.push_back(vertPos_.size());
        for (const vec2& p : c) {
          vertPos_.push_back(place(p));
          box.Union(vertPos_.back());
        }
        profiles_[k].polys.push_back(std::move(c));
      }
    }
    epsilon_ = Impl().relPrecision_ * box.Scale();
  }

  size_t NumVert() const { return vertPos_.size(); }

  bool IsFinite() const {
    return all_of(vertPos_.begin(), vertPos_.end(),
                  [](const vec3& v) { return la::all(la::isfinite(v)); });
  }

  // Finds the sides of all steps.
  void MakeSteps() {
    for_each_n(
        autoPolicy(steps_.size(), 1), countAt(0_uz), steps_.size(),
        [&](size_t k) {
          if (profiles_[k].polys.empty() || profiles_[k + 1].polys.empty())
            return;
          const vec3 along = Center(k + 1) - Center(k);
          const double a = Facing(k, along);
          const double b = Facing(k + 1, along);
          if (a * b >= 0 && Join(k, a * b > 0))
            steps_[k].direction = a + b < 0 ? -1 : 1;
          else if (a * b != 0)
            steps_[k].solid = Match(k, a * b < 0);
        });
  }

  // Appends the solids that make up the steps between two profiles: a single
  // one if it doesn't overlap itself, or else those of each half. Returns false
  // if not even a single step works.
  bool AddSolids(size_t first, size_t last, std::vector<Manifold>& out) const {
    std::shared_ptr<Impl> solid =
        last - first == 1 ? steps_[first].solid : nullptr;
    if (!solid && IsJoined(first, last)) {
      solid = Solid(first, last);
      if (!IsGood(*solid)) solid = nullptr;
    }
    if (!solid && last - first == 1) {
      if (steps_[first].isClose) solid = Match(first, false);
      if (!solid) solid = Blend(first);
    }
    if (solid) {
      using Property = Manifold::Impl::Property;
      if (solid->GetProperty(Property::Volume) >
          solid->epsilon_ * solid->GetProperty(Property::SurfaceArea))
        out.push_back(Manifold::FromImpl(solid));
      return solid->status_ == Manifold::Error::NoError;
    }
    if (last - first == 1) return false;
    const size_t middle = (first + last) / 2;
    return AddSolids(first, middle, out) && AddSolids(middle, last, out);
  }

 private:
  struct Profile {
    Polygons polys;
    std::vector<int> first;  // the first vert of each contour
  };
  struct Step {
    // The triangles between the same points, and which way they go: 1 or -1 if
    // the profiles are seen from the front or from the back
    std::vector<ivec3> band;
    int direction = 0;
    bool isClose = false;  // whether the points are only close to each other
    std::shared_ptr<Impl> solid;  // with other sides
  };

  // How far the same points can be apart, as a part of the radius
  static constexpr double kClose = 0.05;

  const std::vector<mat3x4>& poses_;
  Vec<vec3> vertPos_;
  double epsilon_;
  std::vector<Profile> profiles_;
  std::vector<Step> steps_;

  // Whether a solid doesn't cross itself, if needed without parts thinner than
  // epsilon_
  static bool IsGood(Impl& solid) {
    if (solid.status_ != Manifold::Error::NoError) return false;
    if (!solid.IsOverlapping()) return true;
    solid.RemoveDegenerates();
    solid.SortGeometry();
    return !solid.IsOverlapping();
  }

  // Whether no triangle lies flat on the next one, with nothing between them.
  // IsOverlapping doesn't count that.
  static bool IsUnfolded(const Impl& solid) {
    return all_of(countAt(0_uz), countAt(solid.halfedge_.size()),
                  [&solid](size_t e) {
                    const int pair = solid.halfedge_.Pair(e);
                    return la::dot(solid.faceNormal_[e / 3],
                                   solid.faceNormal_[pair / 3]) > -1 + 1e-12;
                  });
  }

  // Whether the bands between two profiles can be used as a single solid. Steps
  // in opposite directions would cancel each other, and the ends of a closed
  // loop have to be merged.
  bool IsJoined(size_t first, size_t last) const {
    for (size_t k = first; k < last; ++k)
      if (steps_[k].direction == 0 ||
          steps_[k].direction != steps_[first].direction)
        return false;
    return last - first == 1 ||
           la::length(Center(first) - Center(last)) > epsilon_;
  }

  vec3 Center(size_t k) const {
    return poses_[k] * vec4(Measure(profiles_[k].polys).center, 0.0, 1.0);
  }

  // More than zero if a profile is seen from the front in this direction
  double Facing(size_t k, vec3 along) const {
    const double facing = la::dot(la::cross(poses_[k][0], poses_[k][1]), along);
    return std::abs(facing) > epsilon_ * la::length(along) ? facing : 0;
  }

  // The solid from one profile to another, with bands between caps
  std::shared_ptr<Impl> Solid(size_t first, size_t last) const {
    Vec<ivec3> tris;
    for (const ivec3& t : Cap(first)) tris.push_back({t[0], t[2], t[1]});
    for (size_t k = first; k < last; ++k)
      for (const ivec3& t : steps_[k].band) tris.push_back(t);
    for (const ivec3& t : Cap(last)) tris.push_back(t);
    return Finish(vertPos_, tris);
  }

  std::vector<ivec3> Cap(size_t k) const {
    PolygonsIdx polys;
    for (size_t c = 0; c < profiles_[k].polys.size(); ++c) {
      polys.push_back({});
      for (const vec2& p : profiles_[k].polys[c])
        polys[c].push_back(
            {p, profiles_[k].first[c] + static_cast<int>(polys[c].size())});
    }
    polys.erase(std::remove_if(polys.begin(), polys.end(),
                               [](const auto& c) { return c.size() < 3; }),
                polys.end());
    return TriangulateIdx(polys);
  }

  // Connects the same points of two profiles, if they hardly differ in more
  // than size and place. If they differ in nothing else, the outlines can start
  // at other points. A single point is the tip of all contours.
  bool Join(size_t k, bool canMatch) {
    Profile a = profiles_[k];
    Profile b = profiles_[k + 1];
    for (auto [x, y] : {std::pair(&a, &b), std::pair(&b, &a)}) {
      if (x->polys.size() > 1 || x->polys[0].size() > 1) continue;
      x->polys.resize(y->polys.size(), x->polys[0]);
      x->first.resize(y->polys.size(), x->first[0]);
    }
    if (a.polys.size() != b.polys.size()) return false;
    const Measure p(a.polys), q(b.polys);
    std::vector<ivec3> band;
    const auto add = [&](int v0, int v1, int v2) {
      if (v0 != v1 && v1 != v2 && v2 != v0) band.push_back({v0, v1, v2});
    };
    const auto lengthSq = [&](int v0, int v1) {
      return la::length2(vertPos_[v0] - vertPos_[v1]);
    };
    for (size_t c = 0; c < a.polys.size(); ++c) {
      const SimplePolygon& u = a.polys[c];
      const SimplePolygon& v = b.polys[c];
      const bool isTip = std::min(u.size(), v.size()) == 1;
      if (!isTip && u.size() != v.size()) return false;
      const int n = std::max(u.size(), v.size());
      // Whether the points are this close if the second outline starts here
      const auto isWithin = [&](double most, int start) {
        for (int i = 0; i < n; ++i)
          if (la::length((u[i] - p.center) / p.radius -
                         (v[(i + start) % n] - q.center) / q.radius) > most)
            return false;
        return true;
      };
      int start = 0;
      while (!isTip && start < n && !isWithin(1e-9, start)) ++start;
      if (start == n) {
        if (!canMatch || !isWithin(kClose, 0)) return false;
        steps_[k].isClose = true;
      }
      for (int i = 0; i < n; ++i) {
        const int a0 = a.first[c] + i % u.size();
        const int a1 = a.first[c] + (i + 1) % u.size();
        const int b0 = b.first[c] + (i + start) % v.size();
        const int b1 = b.first[c] + (i + start + 1) % v.size();
        // the shorter diagonal, or else the one of Extrude
        if (lengthSq(a0, b1) < lengthSq(a1, b0) * (1 - kMinRelativePrecision)) {
          add(a0, b1, b0);
          add(a0, a1, b1);
        } else {
          add(a0, a1, b0);
          add(a1, b1, b0);
        }
      }
    }
    steps_[k].band = std::move(band);
    return true;
  }

  // Pairs up all points of two profiles. If they face opposite ways, one is
  // seen from the back. Returns null if that would cross itself.
  std::shared_ptr<Impl> Match(size_t k, bool isOpposite) const {
    Polygons p[2] = {profiles_[k].polys, profiles_[k + 1].polys};
    mat3x4 to[2] = {poses_[k], poses_[k + 1]};
    // always in the same order, so the way back is the same
    if (p[1] < p[0]) {
      std::swap(p[0], p[1]);
      std::swap(to[0], to[1]);
    }
    if (isOpposite) {
      // Mirrored along the axis that leaves less of a turn between the
      // profiles, and so that they lie the same way in 2D as in space
      const auto along = [&](int axis) {
        return la::dot(SafeNormalize(to[0][axis]), SafeNormalize(to[1][axis]));
      };
      const int axis = along(0) <= along(1) ? 0 : 1;
      const vec3 dir = to[1][axis];
      const double shift =
          la::dot(to[0][3] - to[1][3], dir) / la::dot(dir, dir);
      to[1][3] += shift * dir;
      to[1][axis] = -dir;
      for (SimplePolygon& c : p[1]) {
        for (vec2& v : c) v[axis] = shift - v[axis];
        std::reverse(c.begin(), c.end());
      }
    }
    std::shared_ptr<Impl> solid;
    if (Count(p[0])[0] != Count(p[1])[0]) solid = Branch(p, to);
    return solid ? solid : Sides(p, to);
  }

  // What is taken away from a solid
  struct Holes {
    std::shared_ptr<Impl> solid;
    ivec2 num = {0, 0};  // of each profile, without those that open to the side
  };

  // The solid between two profiles that see each other from the front. With
  // holes, they go there, and the solid is without them.
  static std::shared_ptr<Impl> Sides(const Polygons (&p)[2],
                                     const mat3x4 (&to)[2],
                                     Holes* holes = nullptr) {
    const double scale = std::max(la::length(to[0][0]), la::length(to[1][0]));
    std::shared_ptr<Impl> solid;
    const auto isGood = [&](const std::vector<Band>& sides, double tolerance) {
      const auto mesh = [&](const std::vector<Band>& some) {
        Mesher mesher(some, to, scale * tolerance);
        auto out = Finish(mesher.pos, mesher.tris);
        // This also makes the points on both sides of a cut the same.
        out->RemoveDegenerates();
        out->SortGeometry();
        return out;
      };
      solid = mesh(sides);
      if (!IsGood(*solid) || !IsUnfolded(*solid)) return false;
      if (!holes) return true;
      *holes = Holes();
      std::vector<Band> own[2];
      for (const Band& band : sides) {
        vec2 area(0.0);
        for (const int s : {0, 1}) {
          SimplePolygon c;
          for (const Pair& x : band.pairs) c.push_back(x.p[s]);
          area[s] = SignedArea(c);
          holes->num[s] += area[s] < 0;
        }
        const bool isHole = area[0] + area[1] < 0;
        own[isHole].push_back(isHole ? Reversed(band) : band);
      }
      solid = mesh(own[0]);
      if (!own[1].empty()) holes->solid = mesh(own[1]);
      return true;
    };
    return Solver(p, isGood).Solve() ? solid : nullptr;
  }

  // Connects whole parts with each of those that they become. The solid is the
  // union of all that, without the same for their holes. So where a pipe
  // becomes several ones, its wall stays closed. Returns null if there is no
  // such solid.
  std::shared_ptr<Impl> Branch(const Polygons (&p)[2],
                               const mat3x4 (&to)[2]) const {
    Rect box;
    for (const Polygons& polys : p)
      for (const SimplePolygon& c : polys)
        for (const vec2& v : c) box.Union(v);
    LevelSpace space(to, box.Center(), epsilon_);
    const Scale scale(p);
    // The part around each hole. There can't be another part in a hole.
    std::vector<int> around[2];
    for (const int s : {0, 1}) {
      for (const SimplePolygon& c : p[s]) {
        for (const vec2& v : c)
          if (!space.IsBetween(to[s] * vec4(v, 0.0, 1.0))) return nullptr;
        around[s].push_back(-1);
        for (size_t j = 0; j < p[s].size(); ++j) {
          if (IsHole(c) == IsHole(p[s][j]) ||
              !IsInside(c, {p[s][j]}, 1e-9 * scale.size))
            continue;
          if (!IsHole(c)) return nullptr;
          around[s].back() = j;
        }
      }
    }
    const auto isIn = [](const std::vector<ivec2>& pairs, const ivec2& x) {
      return std::find(pairs.begin(), pairs.end(), x) != pairs.end();
    };
    const auto parents = [&](const ivec2& x) {
      return ivec2(around[0][x[0]], around[1][x[1]]);
    };
    const std::vector<ivec2> parts =
        Partners(p, false, scale.offset, 0.01 * scale.size,
                 [](const ivec2&) { return true; });
    if (parts.empty()) return nullptr;
    const std::vector<ivec2> holes =
        Partners(p, true, scale.offset, 0.01 * scale.size,
                 [&](const ivec2& x) { return isIn(parts, parents(x)); });

    std::vector<std::shared_ptr<Impl>> solids[2];
    for (const ivec2& part : parts) {
      Polygons own[2];
      bool isFilled[2] = {false, false};
      for (const int s : {0, 1}) {
        own[s] = {p[s][part[s]]};
        for (int i = 0; i < static_cast<int>(p[s].size()); ++i) {
          if (around[s][i] != part[s]) continue;
          // Not those that only have partners in other parts
          bool isAny = false;
          bool isHere = false;
          for (const ivec2& x : holes) {
            isAny |= x[s] == i;
            isHere |= x[s] == i && parents(x) == part;
          }
          if (isHere || !isAny) own[s].push_back(p[s][i]);
          isFilled[s] |= isHere;
        }
      }
      Holes hole;
      solids[0].push_back(Sides(own, to, &hole));
      if (!solids[0].back()) return nullptr;
      // Another part would fill a hole that opens to the side.
      for (const int s : {0, 1})
        if (isFilled[s] && hole.num[s] < Count(own[s])[1]) return nullptr;
      if (hole.solid) solids[1].push_back(hole.solid);
    }
    for (auto& all : solids) {
      for (const auto& solid : all) space.Enter(*solid);
      // the union, always of two of them
      for (; all.size() > 1; all.resize((all.size() + 1) / 2))
        for (size_t i = 0; i < all.size(); i += 2)
          all[i / 2] = i + 1 < all.size()
                           ? Combine(*all[i], *all[i + 1], OpType::Add)
                           : all[i];
    }
    std::shared_ptr<Impl> solid = solids[0][0];
    if (!solids[1].empty())
      solid = Combine(*solid, *solids[1][0], OpType::Subtract);
    space.Leave(*solid);
    solid->InitializeOriginal();
    return solid;
  }

  static std::shared_ptr<Impl> Combine(const Impl& a, const Impl& b,
                                       OpType op) {
    return std::make_shared<Impl>(Boolean3(a, b, op).Result(op));
  }

  // A step between any two profiles, seen along the direction from one to the
  // other. Where both are, it goes straight from plane to plane. Where only one
  // is, the solid ends at a height between them, which is linear from one
  // outline to the other. An outline with nothing on the other side slopes up
  // to a height on the way. So this is a height field that can't cross itself,
  // as long as the planes don't meet inside of the profiles. If they do, this
  // returns null.
  std::shared_ptr<Impl> Blend(size_t k) const {
    Rect box;
    for (const int plane : {0, 1})
      for (const SimplePolygon& c : profiles_[k + plane].polys)
        for (const vec2& p : c) box.Union(p);
    const View view(poses_[k], poses_[k + 1], box.Center(), epsilon_);
    std::vector<vec2> in;
    std::vector<EdgeM> edges;
    double least = kInf;
    double most = -kInf;
    for (const int plane : {0, 1}) {
      const int mult =
          (plane == 0 ? 1 : kSecondMult) * (view.isClockwise[plane] ? -1 : 1);
      for (size_t c = 0; c < profiles_[k + plane].polys.size(); ++c) {
        const int start = in.size();
        const int n = profiles_[k + plane].polys[c].size();
        if (n < 3) continue;
        for (int i = 0; i < n; ++i) {
          edges.push_back({start + i, start + (i + 1) % n, mult});
          in.push_back(
              view.Flatten(vertPos_[profiles_[k + plane].first[c] + i]));
          const double height = view.Height(in.back());
          least = std::min(least, height);
          most = std::max(most, height);
        }
      }
    }
    if (in.empty()) return std::make_shared<Impl>();
    if (!std::isfinite(most - least) || (least < -epsilon_ && most > epsilon_))
      return nullptr;
    Overlay overlay(in, edges, view);
    return Finish(overlay.pos, overlay.tris);
  }

  static std::shared_ptr<Impl> Finish(const Vec<vec3>& pos, Vec<ivec3>& tris) {
    auto impl = std::make_shared<Impl>();
    if (tris.empty()) return impl;
    double volume = 0;
    const vec3 origin = pos[tris[0][0]];
    for (const ivec3& t : tris)
      volume += la::dot(pos[t[0]] - origin,
                        la::cross(pos[t[1]] - origin, pos[t[2]] - origin));
    if (volume < 0)
      for (ivec3& t : tris) std::swap(t[1], t[2]);
    impl->vertPos_ = pos;
    impl->CreateHalfedges(tris);
    if (!impl->IsManifold()) {
      impl->MakeEmpty(Manifold::Error::NotManifold);
      return impl;
    }
    impl->CleanupTopology();
    impl->RemoveUnreferencedVerts();
    impl->CalculateBBox();
    impl->SortGeometry();
    impl->SetFaceAndVertNormals();
    impl->InitializeOriginal();
    return impl;
  }
};
}  // namespace

namespace manifold {

/**
 * Constructs a manifold that passes through a series of 2D profiles in space,
 * like a wing through its sections.
 *
 * Each step from one profile to the next has straight sides, so a curve needs
 * enough profiles. The result is the union of all steps: a path can cross
 * itself, and is closed if it ends where it starts.
 *
 * The profiles can be of any shape. If two of them hardly differ in more than
 * size and place, the same points are pairs. If not, the outlines are paired by
 * the place, the direction and the length of their parts, keep mirror lines and
 * half turns that both have, and are connected by flat triangles that bend as
 * little as possible. Only where those would cross, the sides are twisted, and
 * divided to be closer than 1% of the size of the profiles. This only looks at
 * the 2D coordinates, so to twist the solid, turn the poses, and by less than
 * 90 degrees for each step. Of two profiles that face opposite ways, one is
 * seen from the back.
 *
 * If one profile has more parts than the other one, each whole part goes to all
 * of those that it becomes, and so do its holes. So where a pipe becomes
 * several ones, its wall has no gap. If a part has more holes on one end, a
 * hole opens to the side, ends at a point on the way, or divides in the middle.
 * If the sides would cross in any case, the step connects the profiles where
 * they overlap, seen along its direction. This is not possible if the plane of
 * one profile cuts through the other, which gives an empty Manifold with
 * InvalidConstruction status.
 *
 * A contour of one or two points makes a tip or a ridge, and so does a pose
 * with a scale of zero. A step within a plane adds nothing, so it can be used
 * for a sudden change. If no step has a volume, the result is an empty Manifold
 * with no error.
 *
 * @param profiles Two or more sets of non-overlapping polygons.
 * @param poses The transform of each profile from the XY plane to its place.
 */
Manifold Manifold::Loft(const std::vector<Polygons>& profiles,
                        const std::vector<mat3x4>& poses) {
  ZoneScoped;
  if (profiles.size() != poses.size() || profiles.size() < 2) return Invalid();
  Lofter lofter(profiles, poses);
  if (!lofter.IsFinite()) return Invalid();
  // Each vert needs up to 12 halfedges.
  if (lofter.NumVert() > std::numeric_limits<int>::max() / 12)
    return PropagateStatus(Error::ResultTooLarge);

  lofter.MakeSteps();
  std::vector<Manifold> solids;
  if (!lofter.AddSolids(0, profiles.size() - 1, solids)) return Invalid();
  if (solids.size() == 1) return solids[0];
  return BatchBoolean(solids, OpType::Add).AsOriginal();
}
}  // namespace manifold
