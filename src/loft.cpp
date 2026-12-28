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
#include "impl.h"
#include "parallel.h"
#include "polygon_internal.h"

// A loft is made of steps, each from one profile to the next. There are three
// ways to make a step:
//
// Join() connects the same points of two profiles that only differ in size and
// place, or all points with a tip.
//
// Solver pairs up any two profiles, so that the sides are straight lines from
// one outline to the other. A hole or a part without a partner is connected to
// another one by a cut, or ends at a point on the way. This plan, with one
// pairing for all and a check for crossings, comes from madhephaestus and JCSG:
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

// The closest place on some outlines
struct Nearest {
  int contour = 0;
  int edge = 0;
  vec2 pos;
  double distance = kInf;

  Nearest(const Polygons& polys, vec2 v) {
    for (size_t c = 0; c < polys.size(); ++c) {
      for (size_t i = 0; i < polys[c].size(); ++i) {
        const vec2 a = polys[c][i];
        const vec2 side = polys[c][(i + 1) % polys[c].size()] - a;
        const double sq = la::length2(side);
        const double part = sq > 0 ? la::dot(v - a, side) / sq : 0;
        const vec2 p = a + la::clamp(part, 0.0, 1.0) * side;
        const double d = la::length(v - p);
        if (d >= distance - kMinRelativePrecision * d) continue;
        contour = c;
        edge = i;
        pos = p;
        distance = d;
      }
    }
  }
};

// By how much an outline turns from a to b to c, in radians
double Turn(vec2 a, vec2 b, vec2 c) {
  return std::abs(std::atan2(la::cross(b - a, c - b), la::dot(b - a, c - b)));
}

// Points at even distances along an outline, from its first one
SimplePolygon Even(const SimplePolygon& c, size_t num) {
  SimplePolygon out;
  const double step = Measure({c}).length / num;
  double next = 0;
  for (size_t i = 0; i < c.size(); ++i) {
    const vec2 side = c[(i + 1) % c.size()] - c[i];
    const double l = la::length(side);
    for (; next < l && out.size() < num; next += step)
      out.push_back(c[i] + next / l * side);
    next -= l;
  }
  return out;
}

// An outline from this point on it back to there. The point is there twice.
SimplePolygon StartAt(const SimplePolygon& c, vec2 v, double tiny) {
  SimplePolygon out = {v};
  const int first = Nearest({c}, v).edge + 1;
  for (size_t i = 0; i < c.size(); ++i) {
    const vec2 p = c[(first + i) % c.size()];
    if (la::length(p - v) > tiny) out.push_back(p);
  }
  out.push_back(v);
  return out;
}

bool IsHole(const SimplePolygon& c) {
  return c.size() == 1 || SignedArea(c) < 0;
}

// The numbers of parts and of holes
ivec2 Count(const Polygons& polys) {
  ivec2 num(0, 0);
  for (const SimplePolygon& c : polys) ++num[IsHole(c)];
  return num;
}

// Both profiles of a step together
struct Scale {
  double length = 0;
  double radius = 0;
  double size = 0;

  explicit Scale(const Polygons (&profiles)[2]) {
    for (const Polygons& p : profiles) {
      const Measure m(p);
      length += m.length / 2;
      radius += m.radius / 2;
      size = std::max({size, std::sqrt(TotalSignedArea(p)), m.radius / 10});
    }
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
  // On which side of the line it is
  double Side(vec2 v) const { return la::cross(axis, v - center); }

  // Where an outline crosses the line, starting with all places where it goes
  // to the right. If the outline is symmetric, it's one in each direction.
  SimplePolygon Crossings(const SimplePolygon& c, double tiny) const {
    SimplePolygon out[2];
    const int n = c.size();
    const auto side = [&](int i) {
      const double d = Side(c[i % n]);
      return std::abs(d) < tiny ? 0.0 : d;
    };
    int first = 0;
    while (first < n && side(first) == 0) ++first;
    int last = first;
    for (int i = first + 1; i <= first + n; ++i) {
      if (side(i) == 0) continue;  // along the line
      const double part = side(last) / (side(last) - side(i));
      if (side(last) * side(i) < 0)
        out[side(i) > 0].push_back(
            i == last + 1 ? la::lerp(c[last % n], c[i % n], part)
                          : (c[(last + 1) % n] + c[(i - 1) % n]) / 2.0);
      last = i;
    }
    out[0].insert(out[0].end(), out[1].begin(), out[1].end());
    return out[0];
  }
};

// What two profiles have in common, for each of them
using Symmetries = std::vector<std::array<Symmetry, 2>>;

// Finds the symmetries of a profile. A cost alone can't keep them: one stem
// that goes to two legs is cheapest if it becomes one of them.
class Figure {
 public:
  explicit Figure(const Polygons& polys) : measure_(polys) {
    thickness_ = TotalSignedArea(polys) / measure_.length;
    const double step = measure_.length / 80;
    for (const SimplePolygon& c : polys) {
      const SimplePolygon even = Even(c, std::ceil(Measure({c}).length / step));
      sample_.insert(sample_.end(), even.begin(), even.end());
      // without most of the points where it's smooth and has many
      outline_.push_back({});
      for (const vec2& v : c)
        if (outline_.back().empty() ||
            la::length(v - outline_.back().back()) > step / 4)
          outline_.back().push_back(v);
    }
  }

  // How far the profile is from this symmetry, relative to the thickness of its
  // parts. Also turns the line to where it fits best.
  double Fit(Symmetry& s, int rounds) const {
    s.center = measure_.center;
    for (int round = 0;; ++round) {
      double sumSq = 0;
      vec2 turn(0.0);
      for (const vec2& v : sample_) {
        const Nearest image(outline_, s(v));
        sumSq += image.distance * image.distance;
        const vec2 a = v - s.center;
        const vec2 b = image.pos - s.center;
        turn += vec2(a.x * b.x - a.y * b.y, la::cross(vec2(a.x, -a.y), b));
      }
      const double off = std::sqrt(sumSq / sample_.size()) / thickness_;
      const double angle = std::atan2(turn.y, turn.x) / 2;
      vec2 axis(std::cos(angle), std::sin(angle));
      if (la::dot(axis, s.axis) < 0) axis = -axis;
      if (round == rounds || (round > 1 && off > 0.5) ||
          la::length(axis - s.axis) < 1e-6)
        return off;
      s.axis = axis;
    }
  }

  // All mirror lines that are well apart
  std::vector<Symmetry> Lines() const {
    std::vector<std::pair<double, Symmetry>> all;
    for (int i = 0; i < 16; ++i) {
      Symmetry s;
      s.axis = {cosd(i * 180.0 / 16), sind(i * 180.0 / 16)};
      const double off = Fit(s, 12);
      if (off < kSame) all.push_back({off, s});
    }
    std::stable_sort(all.begin(), all.end(), [](const auto& s, const auto& t) {
      return s.first < t.first;
    });
    std::vector<Symmetry> out;
    for (const auto& s : all)
      if (std::none_of(out.begin(), out.end(), [&](const Symmetry& t) {
            return std::abs(la::cross(s.second.axis, t.axis)) < 0.34;
          }))
        out.push_back(s.second);
    return out;
  }

  // What to try, one after the other: all mirror lines of both, a half turn,
  // and nothing. Only the direction of a line counts.
  static std::vector<Symmetries> Common(const Polygons (&profiles)[2]) {
    if (std::min(TotalSignedArea(profiles[0]), TotalSignedArea(profiles[1])) <=
        0)
      return {{}};
    const Figure figure[2] = {Figure(profiles[0]), Figure(profiles[1])};
    const std::vector<Symmetry> lines[2] = {figure[0].Lines(),
                                            figure[1].Lines()};
    const int k = lines[1].size() < lines[0].size();
    Symmetries common;
    for (const Symmetry& s : lines[k]) {
      std::array<Symmetry, 2> both = {s, s};
      if (figure[1 - k].Fit(both[1 - k], 12) < kSame &&
          std::abs(la::cross(both[0].axis, both[1].axis)) < 0.1)
        common.push_back(both);
    }
    std::vector<Symmetries> out;
    if (!common.empty()) out.push_back(common);
    std::array<Symmetry, 2> turn;
    if (common.size() < 2 && figure[0].Fit(turn[0], 0) < kSame &&
        figure[1].Fit(turn[1], 0) < kSame)
      out.push_back({turn});
    out.push_back({});
    return out;
  }

 private:
  static constexpr double kSame = 0.22;
  Measure measure_;
  double thickness_;
  SimplePolygon sample_;
  Polygons outline_;
};

// The work that is left. It's counted and not timed, so the result is the same
// on every machine.
struct Work {
  int64_t left = 0;
  bool Take(int64_t steps) { return (left -= steps) >= 0; }
};

// A point of the first outline and its partner on the second one. The next pair
// can have one of the two points again.
struct Pair {
  vec2 p[2];
  bool isCorner[2] = {false, false};  // whether it's a point of the profile
  // 1 at the ends of a cut, and 2 between them
  char onCut[2] = {0, 0};
  // whether the outline goes along a cut from here to the next pair
  bool isCut[2] = {false, false};
  // where the side from here to the next pair is divided
  std::vector<double> rows;
};

// A closed row of pairs, or an outline that starts or ends at a point on the
// way
struct Band {
  std::vector<Pair> pairs;
  double cost = kInf;
  double from = 0;
  double to = 1;
};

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
          bool isRough, const Scale& scale, double place,
          const std::vector<vec4>& avoid, Work& work)
      : every_(isRough ? 4 : 2),
        a_(outline[0], scale.length / (isRough ? 40 : 100), on[0]),
        b_(outline[1], scale.length / (isRough ? 40 : 100), on[1]),
        n_(a_.pos.size()),
        m_(b_.pos.size()),
        scale_(scale),
        work_(work) {
    if (!work_.Take(int64_t(n_) * m_ / 8 + (n_ + m_) * avoid.size() / 10))
      return;
    distance_.resize(size_t(n_) * m_);
    for (int i = 0; i < n_; ++i)
      for (int j = 0; j < m_; ++j)
        distance_[i * m_ + j] = la::length2(a_.pos[i] - b_.pos[j]) * place /
                                (scale.radius * scale.radius) / 4;
    for (const vec4& v : avoid) {
      const auto weights = [&](const Samples& s, vec2 p) {
        std::vector<double> out;
        for (const vec2& q : s.pos) {
          const double d = la::length2(p - q) / (scale.size * scale.size) * 50;
          out.push_back(d < 7 ? std::exp(-d) : 0);
        }
        return out;
      };
      const std::vector<double> x = weights(a_, {v.x, v.y});
      const std::vector<double> y = weights(b_, {v.z, v.w});
      for (int i = 0; i < n_; ++i)
        for (int j = 0; j < m_ && x[i] > 0; ++j)
          distance_[i * m_ + j] += 0.75 * x[i] * y[j];
    }
  }

  // The best one of all starts. The best paths of two starts don't cross, so
  // the path of each start between them only has to be searched between theirs.
  void Search() {
    Path first = Solve({0, 0}, {n_, m_}, std::vector<int>(n_ + 1, 0),
                       std::vector<int>(n_ + 1, m_));
    if (first.cost == kInf) return;
    Path last = first;
    for (int i = 0; i <= n_; ++i) {
      last.lo[i] += m_;
      last.hi[i] += m_;
    }
    best_ = first;
    Between(0, m_, first, last);
  }

  // Goes through all points that have to be pairs.
  void Through() {
    std::vector<ivec2> gates;
    for (size_t k = 0; k < a_.on.size(); ++k)
      gates.push_back({a_.on[k], (b_.on[k] - b_.on[0] + m_) % m_ + b_.on[0]});
    std::sort(gates.begin(), gates.end(),
              [](ivec2 p, ivec2 q) { return p[0] < q[0]; });
    best_ = Through(gates);
  }

  // Opposite points go to opposite points.
  void Through(const std::array<Symmetry, 2>& turn) {
    const auto opposite = [&](int s, int i) {
      const SimplePolygon& pos = (s ? b_ : a_).pos;
      return Samples::Closest(pos, turn[s](pos[i]));
    };
    for (int j = 0; j < m_; j += every_) {
      const int k = opposite(1, j);
      const Path path = Through({{0, j}, {opposite(0, 0), k > j ? k : k + m_}});
      if (path.cost < best_.cost) best_ = path;
    }
  }

  double Cost() const { return best_.cost / scale_.length; }

  // All points of both outlines and their partners
  Band Pairs() const {
    Band out;
    out.cost = Cost();
    for (size_t k = 0; k + 1 < best_.steps.size(); ++k)
      AddPairs(best_.steps[k], best_.steps[k + 1], out.pairs);
    return out;
  }

 private:
  static constexpr ivec2 kMoves[] = {{1, 1}, {1, 0}, {0, 1}, {1, 2}, {2, 1},
                                     {1, 3}, {3, 1}, {2, 3}, {3, 2}};

  // Points of an outline at about the same distances, and all corners
  struct Samples {
    SimplePolygon pos;
    std::vector<char> isCorner;
    // the points after each one that are left out for the search
    std::vector<SimplePolygon> skipped;
    // to the next ones, with the length, which is infinite around a corner
    std::vector<std::array<vec3, 4>> chord;
    std::vector<int> on;

    Samples(SimplePolygon c, double step, const SimplePolygon& given) {
      std::vector<char> isOwn(c.size(), c.size() > 1);
      for (const vec2& v : given) {
        const int e = Nearest({c}, v).edge;
        if (std::min(la::length(v - c[e]),
                     la::length(v - c[(e + 1) % c.size()])) < 1e-3 * step)
          continue;
        c.insert(c.begin() + e + 1, v);
        isOwn.insert(isOwn.begin() + e + 1, false);
      }
      if (!given.empty()) {
        const int first = Closest(c, given[0]);
        std::rotate(c.begin(), c.begin() + first, c.end());
        std::rotate(isOwn.begin(), isOwn.begin() + first, isOwn.end());
      }
      const double sharp = radians(25);
      const int num = c.size();
      double since = kInf;
      for (int i = 0; i < num; ++i) {
        const vec2 before = c[(i + num - 1) % num];
        const vec2 next = c[(i + 1) % num];
        since += la::length(c[i] - before);
        const double l = la::length(next - c[i]);
        if (isOwn[i] && since < step / 2 && l < step &&
            Turn(before, c[i], next) < sharp) {
          skipped.back().push_back(c[i]);
          continue;
        }
        since = 0;
        const int parts = std::max(1.0, std::ceil(l / step - 1e-9));
        for (int k = 0; k < parts; ++k) {
          pos.push_back(la::lerp(c[i], next, double(k) / parts));
          isCorner.push_back(k == 0 && isOwn[i]);
          skipped.push_back({});
        }
      }
      for (const vec2& v : given) on.push_back(Closest(pos, v));
      const int n = pos.size();
      const auto at = [&](int i) { return pos[i % n]; };
      chord.resize(n);
      for (int i = 0; i < n; ++i) {
        double length = 0;
        for (int k = 1; k < 4; ++k) {
          if (k > 1 && Turn(at(i + k - 2), at(i + k - 1), at(i + k)) >= sharp)
            length = kInf;
          const vec2 d = at(i + k) - pos[i];
          chord[i][k] = vec3(d, length + la::length(d));
        }
      }
    }

    static int Closest(const SimplePolygon& pos, vec2 v) {
      const auto closer = [v](vec2 p, vec2 q) {
        return la::length2(p - v) < la::length2(q - v);
      };
      return std::min_element(pos.begin(), pos.end(), closer) - pos.begin();
    }
  };

  // A path around both outlines, as the numbers of the samples. They go on
  // after the last one.
  struct Path {
    std::vector<ivec2> steps;
    double cost = kInf;
    std::vector<int> lo, hi;  // the range of the second one for each first one
  };

  int every_;  // how close the starts are
  Samples a_, b_;
  int n_, m_;
  Scale scale_;
  Work& work_;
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
    const vec2 up = (b_.pos[j] + b_.pos[j1] - a_.pos[i] - a_.pos[i1]) / 2.0;
    const double area =
        la::length(vec2(u.z * height, u.x * up.y - u.y * up.x)) +
        la::length(vec2(v.z * height, v.x * up.y - v.y * up.x));
    return la::length2(u.xy() - v.xy()) / length +
           (distance_[i * m_ + j] + distance_[i1 * m_ + j1]) * length +
           (area - length * height) / 2 / scale_.radius;
  }

  // The best path from one pair to another, within these bounds
  Path Solve(ivec2 from, ivec2 to, const std::vector<int>& lo,
             const std::vector<int>& hi) {
    Path path;
    const int width = to[1] - from[1] + 1;
    const size_t size = size_t(to[0] - from[0] + 1) * width;
    int64_t cells = 0;
    for (int i = from[0]; i <= to[0]; ++i)
      cells +=
          std::max(0, std::min(hi[i], to[1]) - std::max(lo[i], from[1]) + 1);
    if (!work_.Take(cells)) return path;
    sum_.assign(size, kInf);
    from_.assign(size, 0);
    const auto at = [&](ivec2 p) {
      return size_t(p[0] - from[0]) * width + p[1] - from[1];
    };
    sum_[0] = 0;
    for (int i = from[0]; i <= to[0]; ++i) {
      for (int j = std::max(lo[i], from[1]); j <= std::min(hi[i], to[1]); ++j) {
        double& best = sum_[at({i, j})];
        for (int k = 0; k < 9; ++k) {
          const ivec2 last = ivec2(i, j) - kMoves[k];
          if (last[0] < from[0] || last[1] < from[1]) continue;
          const double before = sum_[at(last)];
          if (before >= best) continue;
          const double sum = before + Cost(last[0] % n_, last[1] % m_, k);
          if (sum >= best) continue;
          best = sum;
          from_[at({i, j})] = k;
        }
      }
    }
    path.cost = sum_.back();
    if (path.cost == kInf) return path;
    path.lo.assign(n_ + 1, 2 * m_);
    path.hi.assign(n_ + 1, 0);
    for (ivec2 p = to; p != from;) {
      path.steps.push_back(p);
      const ivec2 last = p - kMoves[from_[at(p)]];
      for (int i = last[0]; i <= p[0]; ++i) {
        path.lo[i] = std::min(path.lo[i], last[1]);
        path.hi[i] = std::max(path.hi[i], p[1]);
      }
      p = last;
    }
    path.steps.push_back(from);
    std::reverse(path.steps.begin(), path.steps.end());
    return path;
  }

  void Between(int start0, int start1, const Path& path0, const Path& path1) {
    if (start1 - start0 < 2 * every_) return;
    const int start = (start0 + start1) / 2;
    const Path path = Solve({0, start}, {n_, start + m_}, path0.lo, path1.hi);
    if (path.cost == kInf) return;
    if (path.cost < best_.cost) best_ = path;
    Between(start0, start, path0, path);
    Between(start, start1, path, path1);
  }

  // The best path from each of these pairs to the next one, and back to the
  // first one. Infinite cost if they aren't in the same order in both outlines.
  Path Through(std::vector<ivec2> gates) {
    gates.push_back(gates[0] + ivec2(n_, m_));
    Path all;
    all.cost = 0;
    all.steps = {gates[0]};
    for (size_t k = 0; k + 1 < gates.size(); ++k) {
      if (gates[k + 1][0] <= gates[k][0] || gates[k + 1][1] <= gates[k][1])
        return {};
      const Path path =
          Solve(gates[k], gates[k + 1], std::vector<int>(n_ + 1, 0),
                std::vector<int>(n_ + 1, 2 * m_));
      all.cost += path.cost;
      if (all.cost >= best_.cost) return {};
      all.steps.insert(all.steps.end(), path.steps.begin() + 1,
                       path.steps.end());
    }
    return all;
  }

  // All points of both outlines in one move, at an even pace. The last pair is
  // left to the next move.
  void AddPairs(ivec2 from, ivec2 to, std::vector<Pair>& out) const {
    struct Stop {
      vec2 pos;
      bool isCorner;
      double at;
    };
    const auto walk = [](const Samples& s, int first, int last) {
      const int n = s.pos.size();
      std::vector<Stop> stops = {
          {s.pos[first % n], bool(s.isCorner[first % n]), 0}};
      const auto add = [&](vec2 v, bool isCorner) {
        stops.push_back(
            {v, isCorner, stops.back().at + la::length(v - stops.back().pos)});
      };
      for (int i = first; i < last; ++i) {
        for (const vec2& v : s.skipped[i % n]) add(v, true);
        add(s.pos[(i + 1) % n], s.isCorner[(i + 1) % n]);
      }
      const double length = stops.back().at;
      for (Stop& x : stops) x.at /= length > 0 ? length : 1;
      return stops;
    };
    const std::vector<Stop> stops[2] = {walk(a_, from[0], to[0]),
                                        walk(b_, from[1], to[1])};
    size_t next[2] = {0, 0};
    const auto until = [&](int s) {
      return next[s] == 0                    ? 0.0
             : next[s] + 1 < stops[s].size() ? stops[s][next[s]].at
                                             : 2.0;
    };
    for (double at = 0; at < 2; at = std::min(until(0), until(1))) {
      Pair x;
      for (const int s : {0, 1}) {
        const size_t i = next[s];
        if (until(s) <= at + 1e-9) {
          x.p[s] = stops[s][i].pos;
          x.isCorner[s] = stops[s][i].isCorner;
          ++next[s];
        } else {
          const Stop& u = stops[s][i - 1];
          const Stop& v = stops[s][i < stops[s].size() ? i : i - 1];
          x.p[s] = v.at > u.at
                       ? la::lerp(u.pos, v.pos, (at - u.at) / (v.at - u.at))
                       : u.pos;
        }
      }
      out.push_back(x);
    }
  }
};

// Leaves out what makes little difference. Corners of one outline go to those
// of the other one if their partners are this close, so there are no narrow
// strips. Points that aren't corners stay only where the sides would change by
// more than the tolerance.
void Tidy(std::vector<Pair>& pairs, double close, double tolerance) {
  const int n = pairs.size();
  std::vector<Pair> p = pairs;
  // Where one side waits at a corner, only the first and the last pair count.
  for (int i = 0; i < n; ++i)
    for (const int s : {0, 1})
      if (pairs[(i + n - 1) % n].p[s] == pairs[i].p[s] &&
          pairs[(i + 1) % n].p[s] == pairs[i].p[s])
        p[i].isCorner[s] = false;
  const auto isCorner = [](const Pair& x) {
    return x.isCorner[0] || x.isCorner[1];
  };
  std::rotate(p.begin(), std::find_if(p.begin(), p.end(), isCorner), p.end());
  std::vector<int> corners;
  for (int i = 0; i < n; ++i)
    if (isCorner(p[i])) corners.push_back(i);
  const int num = corners.size();
  std::vector<Pair> moved = p;
  std::vector<char> isGone(n, false);
  for (int k = 0; k < num && num > 3; ++k) {
    const Pair& x = p[corners[k]];
    double least = close;
    for (const int step : {num - 1, 1}) {
      const int l = (k + step) % num;
      const Pair& y = p[corners[l]];
      const int other = x.isCorner[0];
      const double d =
          std::max(la::length(x.p[0] - y.p[0]), la::length(x.p[1] - y.p[1]));
      if (x.isCorner[other] || !y.isCorner[other] || d >= least) continue;
      least = d;
      moved[corners[k]].p[other] = y.p[other];
      const int from = corners[step == 1 ? k : l];
      const int to = corners[step == 1 ? l : k];
      for (int i = (from + 1) % n; i != to; i = (i + 1) % n) isGone[i] = true;
    }
  }
  pairs.clear();
  // The point between these two that is the farthest from the line half way up
  const std::function<void(int, int)> between = [&](int i, int j) {
    const auto half = [&](int k) {
      return (moved[k % n].p[0] + moved[k % n].p[1]) / 2.0;
    };
    double most = tolerance;
    int at = -1;
    for (int k = i + 1; k < j; ++k) {
      if (isGone[k]) continue;
      const double d = Nearest({{half(i), half(j)}}, half(k)).distance;
      if (d <= most) continue;
      most = d;
      at = k;
    }
    if (at < 0) return;
    between(i, at);
    pairs.push_back(moved[at]);
    between(at, j);
  };
  for (int k = 0; k < num; ++k) {
    pairs.push_back(moved[corners[k]]);
    between(corners[k], k + 1 < num ? corners[k + 1] : n);
  }
}

// All sides of a step. cuts: lines through a profile that have no width there.
// The outline goes along them there and back.
struct Sides {
  std::vector<Band> bands;
  std::vector<std::array<vec2, 2>> cuts[2];
};

// Cuts start to open only this part of the way behind their profile. So its
// face stays whole, and the two sides of a cut share their edges there instead
// of touching each other.
constexpr double kHold = 0.1;

// From where to where the line from a pair's first point to its second one goes
vec2 Range(const Band& band, const Pair& x) {
  return {x.onCut[0] ? kHold : band.from, x.onCut[1] ? 1 - kHold : band.to};
}

// Drops pairs that are there twice, and gives both sides of each cut the same
// points. They can be in two bands.
void Align(Sides& sides, double tiny) {
  for (Band& band : sides.bands) {
    std::vector<Pair> out;
    for (size_t i = 0; i < band.pairs.size(); ++i) {
      const Pair& x = band.pairs[i];
      const Pair& y = band.pairs[(i + 1) % band.pairs.size()];
      if (la::length(x.p[0] - y.p[0]) > tiny ||
          la::length(x.p[1] - y.p[1]) > tiny)
        out.push_back(x);
    }
    band.pairs = std::move(out);
  }
  for (const int s : {0, 1}) {
    for (const auto& cut : sides.cuts[s]) {
      // All points on the cut by their distance from its start
      std::map<double, vec2> stops;
      const double length = la::length(cut[1] - cut[0]);
      const auto find = [&](vec2 v) {
        const double at = la::dot(v - cut[0], cut[1] - cut[0]) / length;
        const auto it = stops.lower_bound(at - 2 * tiny);
        return it != stops.end() && la::length(it->second - v) < 4 * tiny
                   ? it
                   : stops.end();
      };
      stops[0] = cut[0];
      stops[length] = cut[1];
      const auto isTip = [s](const Band& band) {
        return s == 0 ? band.from > 0 : band.to < 1;
      };
      for (const Band& band : sides.bands) {
        if (isTip(band)) continue;
        for (const Pair& x : band.pairs) {
          const Nearest on({{cut[0], cut[1]}}, x.p[s]);
          if (on.distance < tiny && find(on.pos) == stops.end())
            stops[la::length(on.pos - cut[0])] = on.pos;
        }
      }
      for (Band& band : sides.bands) {
        if (isTip(band)) continue;
        std::vector<Pair> out;
        for (size_t i = 0; i < band.pairs.size(); ++i) {
          Pair x = band.pairs[i];
          const Pair& y = band.pairs[(i + 1) % band.pairs.size()];
          auto at = find(x.p[s]);
          const auto end = find(y.p[s]);
          if (at == stops.end()) {
            out.push_back(x);
            continue;
          }
          const auto put = [&](Pair& z) {
            z.p[s] = at->second;
            const bool isEnd = at->first == 0 || at->first == length;
            z.onCut[s] = isEnd || z.onCut[s] == 1 ? 1 : 2;
          };
          put(x);
          const bool isAlong = end != stops.end() && end != at;
          x.isCut[s] = x.isCut[s] || isAlong;
          out.push_back(x);
          if (!isAlong) continue;
          const double from = at->first;
          const double to = end->first;
          while ((to > from ? ++at : --at) != end) {
            Pair z = x;
            z.p[1 - s] = la::lerp(x.p[1 - s], y.p[1 - s],
                                  (at->first - from) / (to - from));
            z.onCut[1 - s] = x.isCut[1 - s] ? 2 : 0;
            z.onCut[s] = 0;
            put(z);
            out.push_back(z);
          }
        }
        band.pairs = std::move(out);
      }
    }
  }
}

// Finds where the sides cross, as places in both outlines, while all cuts are
// open. All points move straight and evenly, so the outline is simple at each
// height if it is so half way up, and if no point meets an edge on the way.
// Returns false if there's no work left.
bool FindCrossings(const Sides& sides, Work& work, std::vector<vec4>& out) {
  struct Edge {
    vec2 a, b;  // the first point of the edge, at the first and the last height
    double from, to;
    int next;
    Rect box;
  };
  std::vector<Edge> e;
  double start = 0;
  double stop = 1;
  if (!sides.cuts[0].empty()) start = kHold;
  if (!sides.cuts[1].empty()) stop = 1 - kHold;
  double size = 0;
  for (const Band& band : sides.bands) {
    const int first = e.size();
    const int n = band.pairs.size();
    for (int i = 0; i < n; ++i) {
      const Pair& x = band.pairs[i];
      const vec2 range = Range(band, x);
      const auto at = [&](double t) {
        return la::lerp(x.p[0], x.p[1], (t - range[0]) / (range[1] - range[0]));
      };
      const auto part = [&](double t) { return (t - start) / (stop - start); };
      e.push_back({at(start),
                   at(stop),
                   std::max(0.0, part(band.from)),
                   std::min(1.0, part(band.to)),
                   first + (i + 1) % n,
                   {}});
      size = std::max({size, la::length(e.back().a - e[0].a),
                       la::length(e.back().b - e[0].b)});
    }
  }
  for (Edge& x : e)
    x.box = Rect(x.a, x.b).Union(Rect(e[x.next].a, e[x.next].b));
  const auto add = [&](int i, double part) {
    const Edge& x = e[i];
    const Edge& y = e[x.next];
    const vec2 p = la::lerp(x.a, y.a, part);
    const vec2 q = la::lerp(x.b, y.b, part);
    out.push_back({p.x, p.y, q.x, q.y});
  };
  // Two edges half way up
  const auto cross = [&](int i, int k) {
    const auto half = [&](int j) { return (e[j].a + e[j].b) / 2.0; };
    const vec2 p = half(i), q = half(e[i].next);
    const vec2 r = half(k), s = half(e[k].next);
    if (CCW(p, q, r, 0) * CCW(p, q, s, 0) >= 0 ||
        CCW(r, s, p, 0) * CCW(r, s, q, 0) >= 0)
      return;
    const double area = la::cross(q - p, s - r);
    add(i, la::cross(r - p, s - r) / area);
    add(k, la::cross(r - p, q - p) / area);
  };
  // Edge i and point k at any time
  const double tiny = 1e-9 * size;
  const auto meet = [&](int i, int k) {
    const Edge &x = e[i], &y = e[x.next], &z = e[k];
    const auto isSame = [](const Edge& u, const Edge& v) {
      return u.a == v.a && u.b == v.b;
    };
    if (isSame(x, z) || isSame(y, z) || isSame(x, y)) return;
    const vec2 side0 = y.a - x.a, side1 = y.b - x.b - side0;
    const vec2 to0 = z.a - x.a, to1 = z.b - x.b - to0;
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
      if (length <= tiny || at <= tiny || at >= length - tiny) continue;
      add(i, at / length);
      add(k, 0);
    }
  };
  std::vector<int> order(e.size()), active;
  std::iota(order.begin(), order.end(), 0);
  manifold::stable_sort(order.begin(), order.end(), [&](int i, int j) {
    return e[i].box.min.x < e[j].box.min.x;
  });
  for (const int k : order) {
    if (!work.Take(active.size() + 1)) return false;
    size_t num = 0;
    for (const int i : active) {
      if (e[i].box.max.x < e[k].box.min.x) continue;
      active[num++] = i;
      if (!e[i].box.DoesOverlap(e[k].box)) continue;
      cross(i, k);
      meet(i, k);
      meet(k, i);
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

  Mesher(Sides sides, const mat3x4 (&to)[2], double tolerance, double tiny)
      : to_{to[0], to[1]} {
    for (Band& band : sides.bands) Divide(band, tolerance);
    Align(sides, tiny);
    std::vector<OutEdge> outline[2];
    for (const Band& band : sides.bands) AddBand(band, outline);
    for (const int s : {0, 1}) {
      flat_.resize(pos.size());
      PolygonsIdx face;
      for (const SimplePolygon& c : OutEdgesToPolygons(flat_, outline[s])) {
        face.push_back({});
        for (const vec2& p : c) face.back().push_back({p, Vert(p, s)});
      }
      for (const ivec3& t : TriangulateIdx(face))
        s == 0 ? Add(t[0], t[2], t[1]) : Add(t[0], t[1], t[2]);
    }
  }

 private:
  struct Knot {
    double at;
    int vert;
  };
  mat3x4 to_[2];
  std::vector<vec2> flat_;
  std::map<std::array<double, 3>, int> vert_;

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
  int Vert(vec2 p, double at) {
    const auto it =
        vert_.insert({{p.x, p.y, at}, static_cast<int>(pos.size())});
    if (it.second) pos.push_back(Place(p, at));
    return it.first->second;
  }

  // Divides twisted sides along the outlines and in height, so that the
  // triangles are closer to them than the tolerance, and turn by less than 20
  // degrees from one to the next. Flat sides stay whole.
  void Divide(Band& band, double tolerance) const {
    std::vector<Pair> out;
    for (size_t i = 0; i < band.pairs.size(); ++i) {
      const Pair x = band.pairs[i];
      const Pair& y = band.pairs[(i + 1) % band.pairs.size()];
      const vec3 x0 = Place(x.p[0], 0), x1 = Place(x.p[1], 1);
      const vec3 y0 = Place(y.p[0], 0), y1 = Place(y.p[1], 1);
      const vec3 side[2] = {y0 - x0, y1 - x1};
      const vec3 up = (x1 - x0 + y1 - y0) / 2.0;
      const auto at = [&](double t) { return la::lerp(side[0], side[1], t); };
      // the distance between both diagonals of the part between these heights
      const auto gap = [&](double from, double to) {
        double most = 0;
        for (const double t : {from, (from + to) / 2, to})
          most = std::max(
              most, std::abs(la::dot(at(to) - at(from),
                                     SafeNormalize(la::cross(at(t), up)))) /
                        4);
        return most;
      };
      const int num = std::max(
          1.0, std::ceil(std::sqrt(gap(0, 1) / tolerance * la::length(at(0.5)) /
                                   la::length(up)) -
                         1e-9));
      const bool isWide =
          std::min(la::length(side[0]), la::length(side[1])) > tolerance / 10;
      std::vector<double> rows;
      const std::function<void(double, double)> split = [&](double from,
                                                            double to) {
        const double off = gap(from, to);
        const bool isTurned = isWide && off > 1e-3 * tolerance &&
                              la::angle(at(from), at(to)) > radians(20);
        if ((off <= tolerance * num && !isTurned) || to - from < 0.02) return;
        const double middle = (from + to) / 2;
        split(from, middle);
        rows.push_back(middle);
        split(middle, to);
      };
      split(0, 1);
      for (int k = 0; k < num; ++k) {
        Pair z = k == 0 ? x : Pair();
        for (const int s : {0, 1})
          z.p[s] = la::lerp(x.p[s], y.p[s], double(k) / num);
        z.rows = rows;
        out.push_back(z);
      }
    }
    band.pairs = std::move(out);
  }

  // Closes the gap between the outlines, and adds what they are at both ends.
  void AddBand(const Band& band, std::vector<OutEdge> (&outline)[2]) {
    const int n = band.pairs.size();
    std::vector<std::vector<Knot>> lines(n);
    for (int i = 0; i < n; ++i) {
      const Pair& x = band.pairs[i];
      std::vector<Knot>& line = lines[i];
      const vec2 range = Range(band, x);
      if (x.onCut[0] != 2) line.push_back({band.from, Vert(x.p[0], band.from)});
      if (x.onCut[0]) line.push_back({kHold, Vert(x.p[0], kHold)});
      const vec3 start = Place(x.p[0], range[0]);
      const vec3 stop = Place(x.p[1], range[1]);
      std::vector<double> rows = x.rows;
      const std::vector<double>& more = band.pairs[(i + n - 1) % n].rows;
      rows.insert(rows.end(), more.begin(), more.end());
      manifold::stable_sort(rows.begin(), rows.end());
      for (const double row : rows) {
        const double at = la::lerp(band.from, band.to, row);
        if (at < line.back().at + 1e-3 || at > range[1] - 1e-3) continue;
        line.push_back({at, static_cast<int>(pos.size())});
        pos.push_back(
            la::lerp(start, stop, (at - range[0]) / (range[1] - range[0])));
      }
      if (x.onCut[1]) line.push_back({1 - kHold, Vert(x.p[1], 1 - kHold)});
      if (x.onCut[1] != 2) line.push_back({band.to, Vert(x.p[1], band.to)});
    }
    for (int i = 0; i < n; ++i) {
      const Pair& x = band.pairs[i];
      const std::vector<Knot>& l = lines[i];
      const std::vector<Knot>& r = lines[(i + 1) % n];
      const double from = x.isCut[0] ? kHold : 0;
      const double to = x.isCut[1] ? 1 - kHold : 1;
      size_t left = 0, right = 0;
      while (l[left].at < from) ++left;
      while (r[right].at < from) ++right;
      while (true) {
        const auto next = [to](const std::vector<Knot>& line, size_t k) {
          return k + 1 < line.size() && line[k + 1].at <= to ? line[k + 1].at
                                                             : kInf;
        };
        const double at = std::min(next(l, left), next(r, right));
        if (at == kInf) break;
        const int v0 = l[left].vert;
        const int v1 = r[right].vert;
        const bool isLeft = next(l, left) < at + 1e-9;
        const bool isRight = next(r, right) < at + 1e-9;
        const int v2 = isRight ? r[++right].vert : v1;
        const int v3 = isLeft ? l[++left].vert : v0;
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
        const vec2 p = x.p[s];
        const vec2 q = band.pairs[(i + 1) % n].p[s];
        if (p == q || x.isCut[s]) continue;
        const int v = Vert(p, s);
        flat_.resize(pos.size());
        flat_[v] = p;
        outline[s].push_back({v, Vert(q, s)});
      }
    }
  }
};

// A profile with cuts. One through a part joins a hole with what it leads to,
// or divides the part. One outside of them is a bridge between two parts.
struct CutProfile {
  Polygons polys;
  std::vector<int> from;  // the contour that each one was before, or -1
  std::vector<std::array<vec2, 2>> cuts;
  bool hasBridge = false;

  // Cuts from v to w. Returns false if that meets an outline. whole: the
  // profile without cuts.
  bool Add(const Polygons& whole, vec2 v, vec2 w, double size) {
    const double tiny = 1e-9 * size;
    const double least = 0.02 * size;
    if (la::length(v - w) < least) return false;
    // Two cuts that end at the same point would share their edges.
    for (const auto& cut : cuts)
      for (const vec2& p : cut)
        if (std::min(la::length(p - v), la::length(p - w)) < least / 2)
          return false;
    const auto isInside = [&](double t) {
      return PointWinding(la::lerp(v, w, t), whole) > 0;
    };
    const bool isBridge = !isInside(0.5);
    if (isInside(1e-6) == isBridge || isInside(1 - 1e-6) == isBridge)
      return false;
    const vec2 v1 = la::lerp(v, w, 1e-6), w1 = la::lerp(w, v, 1e-6);
    for (const SimplePolygon& c : polys) {
      for (size_t i = 0; i < c.size(); ++i) {
        const vec2 a = c[i], b = c[(i + 1) % c.size()];
        if (Nearest({{v1, w1}}, a).distance < tiny ||
            (CCW(v1, w1, a, 0) * CCW(v1, w1, b, 0) < 0 &&
             CCW(a, b, v1, 0) * CCW(a, b, w1, 0) < 0))
          return false;
      }
    }
    const int i = Nearest(polys, w).contour;
    const int j = Nearest(polys, v).contour;
    SimplePolygon one = StartAt(polys[i], i == j ? v : w, tiny), two;
    if (i == j) {
      if (isBridge || IsHole(polys[i])) return false;
      const auto middle = one.begin() + Nearest({one}, w).edge + 1;
      two.push_back(w);
      for (auto it = middle; it != one.end(); ++it)
        if (la::length(*it - w) > tiny) two.push_back(*it);
      one.erase(middle, one.end());
      if (la::length(one.back() - w) > tiny) one.push_back(w);
      for (const SimplePolygon& c : {one, two})
        if (SignedArea(c) < 1e-3 * size * size) return false;
      polys.push_back(two);
      from.push_back(-1);
    } else {
      if (isBridge == (IsHole(polys[i]) || IsHole(polys[j]))) return false;
      two = StartAt(polys[j], v, tiny);
      one.insert(one.end(), two.begin(), two.end());
      polys.erase(polys.begin() + j);
      from.erase(from.begin() + j);
    }
    const int k = i - (i > j);
    polys[k] = one;
    from[k] = -1;
    cuts.push_back({v, w});
    hasBridge = hasBridge || isBridge;
    return true;
  }
};

// Finds sides between two profiles that don't cross. Contours that are too many
// get connected with the others by cuts: a hole with the outline around it or
// with another hole, and a part with another part. Or a hole ends at a point on
// the way. So the solid has as many holes and parts as the simpler one of the
// profiles. The cuts with the cheapest pairing are searched roughly.
class Solver {
 public:
  // isGood: whether the finished solid is good, too
  Solver(const Polygons (&profiles)[2],
         const std::function<bool(const Sides&)>& isGood)
      : in_{profiles[0], profiles[1]}, scale_(profiles), isGood_(isGood) {}

  // Returns false if there are none. If there are, isGood has seen them last.
  bool Solve() {
    int64_t left = 8000000;
    const std::vector<Symmetries> common = Figure::Common(in_);
    for (const Symmetries& symmetries : common) {
      symmetries_ = symmetries;
      for (const int s : {0, 1}) {
        center_[s].clear();
        for (const SimplePolygon& c : in_[s])
          center_[s].push_back(IsHole(c) ? Center(c, s) : vec2(kInf));
      }
      // half of the work that is left, or all of it for the last ones
      const int64_t part = &symmetries == &common.back() ? left : left / 2;
      work_.left = part;
      for (const double place : {1.0, 4.0, 16.0, 64.0, 0.25}) {
        for (const bool hasBridges : {false, true}) {
          if (hasBridges && Count(in_[0])[0] == Count(in_[1])[0]) continue;
          place_ = place;
          hasBridges_ = hasBridges;
          known_.clear();
          if (Search()) return true;
        }
      }
      left -= part - std::max<int64_t>(work_.left, 0);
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
  static constexpr size_t kNumBest = 2;  // how many choices of cuts are kept

  Polygons in_[2];
  Scale scale_;
  std::function<bool(const Sides&)> isGood_;
  Work work_;
  Symmetries symmetries_;
  double place_;  // how much the distance counts
  bool hasBridges_;
  std::vector<vec2> center_[2];  // where each hole can end in the other profile
  std::map<std::pair<int, int>, double> known_;

  // A place in the other profile that's well inside of it, and close to the
  // center of this hole. Not finite if there is none.
  vec2 Center(const SimplePolygon& hole, int s) const {
    const Polygons& other = in_[1 - s];
    const Measure measure({hole});
    const double radius = measure.length / kTwoPi;
    Rect box;
    for (const SimplePolygon& c : other)
      for (const vec2& v : c) box.Union(v);
    SimplePolygon places = {measure.center};
    const int n = 24;
    for (int i = 0; i < n * n; ++i)
      places.push_back(box.min + box.Size() * vec2(i % n + 0.5, i / n + 0.5) /
                                     static_cast<double>(n));
    vec2 best(kInf);
    double least = kInf;
    for (vec2 v : places) {
      // If the hole is symmetric, so is this place.
      for (const auto& x : symmetries_)
        if (IsImage(x[s], measure.center)) v = (v + x[1 - s](v)) / 2.0;
      if (PointWinding(v, other) <= 0) continue;
      const double room = Nearest(other, v).distance;
      const double off =
          la::length(v - measure.center) - std::min(room, radius);
      if (room < 0.05 * radius || off > least - 1e-9) continue;
      least = off;
      best = v;
    }
    return best;
  }

  // Whether a contour with this center is its own image
  bool IsImage(const Symmetry& s, vec2 center) const {
    return la::length(s(center) - center) < 0.1 * scale_.size;
  }

  bool Search() {
    State none;
    for (const int s : {0, 1}) {
      none.cut[s].polys = in_[s];
      none.cut[s].from.resize(in_[s].size());
      std::iota(none.cut[s].from.begin(), none.cut[s].from.end(), 0);
    }
    Evaluate(none);
    const auto isCheaper = [](const State& s, const State& t) {
      return s.cost < t.cost;
    };
    std::vector<State> all, last = {none};
    while (!last.empty()) {
      all.insert(all.end(), last.begin(), last.end());
      std::vector<State> next;
      for (const State& state : last)
        for (const int s : {0, 1}) Extend(state, s, next);
      std::stable_sort(next.begin(), next.end(), isCheaper);
      last.clear();
      for (const State& s : next)
        if (last.size() < kNumBest &&
            std::none_of(last.begin(), last.end(),
                         [&](const State& t) { return IsClose(s, t); }))
          last.push_back(s);
    }
    std::stable_sort(all.begin(), all.end(), isCheaper);
    size_t num = 0;
    for (const State& s : all) {
      // Those without bridges have been tried before.
      if (hasBridges_ && !s.cut[0].hasBridge && !s.cut[1].hasBridge) continue;
      if (s.cost >= kNever || num++ == kNumBest) break;
      if (Finish(s)) return true;
    }
    return false;
  }

  // Whether both have nearly the same cuts
  bool IsClose(const State& s, const State& t) const {
    for (const int k : {0, 1}) {
      const auto &a = s.cut[k].cuts, &b = t.cut[k].cuts;
      if (a.size() != b.size()) return false;
      for (size_t i = 0; i < a.size(); ++i)
        if (la::length(a[i][0] - b[i][0]) > 0.15 * scale_.size) return false;
    }
    return true;
  }

  // All ways to get closer to the same number of holes and parts with one more
  // cut in this profile
  void Extend(const State& state, int s, std::vector<State>& next) {
    const Polygons& p = in_[s];
    const ivec2 num = Count(state.cut[s].polys);
    const ivec2 other = Count(state.cut[1 - s].polys);
    const bool isSplit = num[0] < other[0];
    const bool isBridge = num[0] > other[0] && hasBridges_;
    const bool isJoin = num[1] > other[1];
    const auto attempt = [&](vec2 v, vec2 w, bool isExact) {
      if (!isExact) {
        v = Snap(p, v);
        w = Snap(p, w);
      }
      State t = state;
      if (!AddCut(t.cut[s], s, v, w)) return;
      const ivec2 now = Count(t.cut[s].polys);
      if (std::abs(now[0] - other[0]) + std::abs(now[1] - other[1]) <
              std::abs(num[0] - other[0]) + std::abs(num[1] - other[1]) &&
          Evaluate(t))
        next.push_back(t);
    };
    for (int i = 0; i < static_cast<int>(p.size()); ++i) {
      for (int j = 0; j < static_cast<int>(p.size()); ++j) {
        const bool isHole = IsHole(p[i]);
        if (i == j         ? !isSplit || isHole
            : IsHole(p[j]) ? !isJoin || (isHole && i > j)
                           : !isBridge || isHole || i > j)
          continue;
        for (const vec2& v : Places(p[j])) {
          if (i != j) attempt(v, Nearest({p[i]}, v).pos, false);
          if (i == j)
            for (const vec2& w : Across(p[j], v)) attempt(v, w, false);
          // straight across the mirror lines
          for (const auto& x : symmetries_)
            if (const Nearest w(p, x[s](v)); w.contour == i)
              attempt(v, w.pos, true);
        }
        // and along them
        for (const auto& x : symmetries_)
          for (const vec2& v : Crossings(p[j], x[s]))
            for (const vec2& w : Crossings(p[i], x[s]))
              if (i != j) attempt(v, w, true);
      }
    }
  }

  SimplePolygon Crossings(const SimplePolygon& c, const Symmetry& s) const {
    return s.Crossings(c, 1e-6 * scale_.size);
  }

  // To a corner close by
  vec2 Snap(const Polygons& polys, vec2 v) const {
    vec2 best = v;
    double least = 0.02 * scale_.size;
    for (const SimplePolygon& c : polys) {
      for (const vec2& p : c) {
        const double d = la::length(p - v);
        if (d >= least) continue;
        least = d;
        best = p;
      }
    }
    return best;
  }

  // Also makes the images of a cut, so the profile stays symmetric.
  bool AddCut(CutProfile& cut, int s, vec2 v, vec2 w) const {
    const double same = 0.02 * scale_.size;
    std::vector<std::array<vec2, 2>> lines = {{v, w}};
    for (size_t k = 0; k < lines.size() && cut.cuts.size() < 8; ++k) {
      const vec2 p = lines[k][0], q = lines[k][1];
      const auto isSame = [&](const std::array<vec2, 2>& x) {
        return (la::length(x[0] - p) < same && la::length(x[1] - q) < same) ||
               (la::length(x[1] - p) < same && la::length(x[0] - q) < same);
      };
      if (std::any_of(cut.cuts.begin(), cut.cuts.end(), isSame)) continue;
      if (!cut.Add(in_[s], p, q, scale_.size)) return false;
      for (const auto& x : symmetries_)
        lines.push_back(
            {Nearest(in_[s], x[s](p)).pos, Nearest(in_[s], x[s](q)).pos});
    }
    return true;
  }

  // Where cuts can start: some places all around, and all corners
  std::vector<vec2> Places(const SimplePolygon& c) const {
    const double part = 3 * Measure({c}).length / scale_.length;
    std::vector<vec2> out = Even(c, std::ceil(la::clamp(10 * part, 6.0, 10.0)));
    const size_t n = c.size();
    for (size_t i = 0; i < n; ++i)
      if (Turn(c[(i + n - 1) % n], c[i], c[(i + 1) % n]) > 0.6)
        out.push_back(c[i]);
    return out;
  }

  // Up to two short ways across a contour from this place
  std::vector<vec2> Across(const SimplePolygon& c, vec2 v) const {
    const int n = 60;
    const double step = Measure({c}).length / n;
    std::vector<vec2> out = Even(StartAt(c, v, 1e-9 * scale_.size), n);
    const std::vector<vec2> p = out;
    const auto distance = [&](int i) { return la::length(p[i % n] - v); };
    std::vector<int> ways;
    for (int i = 1; i < n; ++i)
      if (distance(i) <= distance(i - 1) && distance(i) <= distance(i + 1) &&
          std::min(i, n - i) * step > 1.2 * distance(i))
        ways.push_back(i);
    std::stable_sort(ways.begin(), ways.end(),
                     [&](int i, int j) { return distance(i) < distance(j); });
    out.clear();
    for (size_t i = 0; i < ways.size() && i < 2; ++i) out.push_back(p[ways[i]]);
    return out;
  }

  // Finds the cheapest partners. What is left over ends at a point. Returns
  // false if there are none.
  bool Evaluate(State& state) {
    state.cost = 0;
    state.partners.clear();
    for (const bool isHole : {false, true}) {
      std::vector<int> index[2];
      for (const int s : {0, 1})
        for (size_t i = 0; i < state.cut[s].polys.size(); ++i)
          if (IsHole(state.cut[s].polys[i]) == isHole) index[s].push_back(i);
      const size_t n = std::max(index[0].size(), index[1].size());
      for (const int s : {0, 1}) index[s].resize(n, -1);
      std::vector<std::vector<double>> cost(n, std::vector<double>(n));
      for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
          cost[i][j] = Cost(state, index[0][i], index[1][j]);
      std::vector<int> order(n);
      std::iota(order.begin(), order.end(), 0);
      for (bool isChanged = true; isChanged;) {
        isChanged = false;
        for (size_t i = 0; i < n; ++i) {
          for (size_t j = i + 1; j < n; ++j) {
            if (cost[i][order[j]] + cost[j][order[i]] >=
                cost[i][order[i]] + cost[j][order[j]] - 1e-9)
              continue;
            std::swap(order[i], order[j]);
            isChanged = true;
          }
        }
      }
      for (size_t i = 0; i < n; ++i) {
        state.partners.push_back({index[0][i], index[1][order[i]]});
        state.cost += cost[i][order[i]];
      }
    }
    return state.cost < 100 * kNever;
  }

  double Cost(const State& state, int i, int j) {
    const int index[2] = {i, j};
    int from[2];
    for (const int s : {0, 1})
      from[s] = index[s] < 0 ? -2 : state.cut[s].from[index[s]];
    const auto it = known_.find({from[0], from[1]});
    if (it != known_.end()) return it->second;
    double cost = Match(state, i, j, {}, true).cost;
    for (const int s : {0, 1}) {
      if (index[s] >= 0) continue;
      const int other = from[1 - s];
      if (!IsHole(state.cut[1 - s].polys[index[1 - s]]))
        cost = 10 * kNever;
      else if (other < 0 || !std::isfinite(center_[1 - s][other].x))
        cost = kNever;
    }
    cost = std::min(cost, 100 * kNever);
    if (from[0] != -1 && from[1] != -1) known_[{from[0], from[1]}] = cost;
    return cost;
  }

  // Pairs up two contours. One of them can be a point, where the other one
  // ends. isRough: only the cost, for comparing cuts, and faster.
  Band Match(const State& state, int i, int j, const std::vector<vec4>& avoid,
             bool isRough) {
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
        own[s] = Crossings(outline[s], x[s]);
        isOwn[s] = x[s].IsTurn() ? IsImage(x[s], Measure({outline[s]}).center)
                                 : own[s].size() == 2;
      }
      if (isOwn[0] != isOwn[1]) return {};
      if (!isOwn[0]) continue;
      if (x[0].IsTurn()) turn = &x;
      for (const int s : {0, 1})
        on[s].insert(on[s].end(), own[s].begin(), own[s].end());
    }
    Matcher matcher(outline, on, isRough, scale_, place_, avoid, work_);
    if (work_.left < 0) return {};
    if (turn)
      matcher.Through(*turn);
    else if (!on[0].empty())
      matcher.Through();
    else
      matcher.Search();
    Band band;
    band.cost = matcher.Cost();
    if (isRough || band.cost == kInf) return band;
    band = matcher.Pairs();
    if (i < 0) band.from = 0.25;
    if (j < 0) band.to = 0.75;
    return band;
  }

  // Pairs up all points. Where the sides cross, the next round goes another
  // way.
  bool Finish(const State& state) {
    std::vector<vec4> avoid;
    for (int round = 0; round < 12; ++round) {
      Sides all;
      for (const int s : {0, 1}) all.cuts[s] = state.cut[s].cuts;
      for (const ivec2& x : state.partners) {
        all.bands.push_back(Match(state, x[0], x[1], avoid, false));
        if (all.bands.back().cost == kInf) return false;
      }
      std::vector<vec4> crossings;
      for (const double part : {1.0, 0.5, 0.25, 0.125}) {
        Sides sides = all;
        for (Band& band : sides.bands)
          Tidy(band.pairs, 0.06 * part * scale_.size,
               0.01 * part * scale_.size);
        Align(sides, 1e-9 * scale_.size);
        crossings.clear();
        if (!FindCrossings(sides, work_, crossings)) return false;
        if (!crossings.empty()) continue;
        int64_t num = 0;
        for (const Band& band : sides.bands) num += band.pairs.size();
        if (!work_.Take(100 * num)) return false;
        if (isGood_(sides)) return true;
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
// Swaps edges between verts in the same plane for edges from one plane to the
// other, wherever that keeps the triangulation valid. The last bit of a vert is
// its plane, and the others are its point.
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

// The step between two profiles that are laid over each other in a view
class Overlay {
 public:
  Vec<vec3> pos;
  Vec<ivec3> tris;

  // The edges of the second profile have the multiplicity kSecondMult.
  Overlay(const std::vector<vec2>& verts, const std::vector<EdgeM>& edges,
          const View& view)
      : view_(view) {
    const double eps = InferEps({verts}, {});
    const auto region = [&](WindRule rule) {
      const OverlapResult r = RemoveOverlaps2D(verts, edges, eps, false, rule);
      return AddLoops(r.verts, r.edges);
    };
    const Loops both = region(WindRule::Both);
    const Loops only0 = region(WindRule::OnlyFirst);
    const Loops only1 = region(WindRule::OnlySecond);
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
  std::map<std::pair<double, double>, int> pointOf_;

  Loops AddLoops(const std::vector<vec2>& verts,
                 const std::vector<OutEdge>& edges) {
    Loops loops;
    for (const SimplePolygon& poly : OutEdgesToPolygons(verts, edges)) {
      loops.push_back({});
      for (const vec2& p : poly) {
        const auto it =
            pointOf_.insert({{p.x, p.y}, static_cast<int>(point_.size())});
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
    std::vector<OutEdge> out;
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
    std::map<int, int> middleOf;
    const int contourEnd = tri.contourEnd;
    const int numHalfedge = tri.halfedges.size();
    for (int edge = contourEnd; edge < numHalfedge; edge += 3) {
      int v[3];
      for (const int i : {0, 1, 2}) v[i] = tri.halfedges[edge + i].startVert;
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
        const auto it = middleOf.insert({std::min(edge + i, pair), 0});
        if (it.second)
          it.first->second =
              addMiddle((point_[v[i] / 2] + point_[end / 2]) / 2.0);
        center = it.first->second;
        ring.push_back(center);
      }
      const bool isFlat = !((v[0] ^ v[1]) & 1 || (v[0] ^ v[2]) & 1);
      if (ring.size() == 6 || (ring.size() == 3 && isFlat))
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
    for (size_t k = 0; k < profiles.size(); ++k) {
      double area = 0;
      for (const SimplePolygon& poly : profiles[k]) {
        Contour c;
        // Points at the same place share a vert, also where a pose makes a tip.
        for (const vec2& p : poly) {
          const vec3 v = poses[k] * vec4(p, 0.0, 1.0);
          if (!c.vert.empty() && v == vertPos_.back()) continue;
          c.vert.push_back(vertPos_.size());
          c.pos.push_back(p);
          vertPos_.push_back(v);
        }
        if (c.vert.empty()) continue;
        while (c.vert.size() > 1 && vertPos_.back() == vertPos_[c.vert[0]]) {
          c.vert.pop_back();
          c.pos.pop_back();
          vertPos_.pop_back();
        }
        area += SignedArea(c.pos);
        profiles_[k].push_back(std::move(c));
      }
      if (area >= 0) continue;
      // Turn over a clockwise profile.
      for (Contour& c : profiles_[k]) {
        std::reverse(c.vert.begin(), c.vert.end());
        std::reverse(c.pos.begin(), c.pos.end());
      }
    }
    Box box;
    for (const vec3& v : vertPos_) box.Union(v);
    epsilon_ = Impl().relPrecision_ * box.Scale();
  }

  size_t NumVert() const { return vertPos_.size(); }

  bool IsFinite() const {
    return all_of(vertPos_.begin(), vertPos_.end(),
                  [](const vec3& v) { return la::all(la::isfinite(v)); });
  }

  // Finds the sides of all steps.
  void MakeSteps() {
    for_each_n(autoPolicy(steps_.size(), 1), countAt(0_uz), steps_.size(),
               [&](size_t k) {
                 if (!Join(k)) Match(k);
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
    if (!solid && last - first == 1) solid = Blend(first);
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
  struct Contour {
    std::vector<int> vert;  // the index of each point's vert
    SimplePolygon pos;
  };
  using Profile = std::vector<Contour>;
  struct Step {
    // The triangles between the same points, and which way they go: 1 or -1 if
    // the profiles are seen from the front or from the back
    std::vector<ivec3> band;
    int direction = 0;
    std::shared_ptr<Impl> solid;  // with other sides
  };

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
    vec3 sum(0.0);
    int n = 0;
    for (const Contour& c : profiles_[k]) {
      for (const int v : c.vert) sum += vertPos_[v];
      n += c.vert.size();
    }
    return n == 0 ? sum : sum / static_cast<double>(n);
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
    for (const Contour& c : profiles_[k]) {
      if (c.vert.size() < 3) continue;
      polys.push_back({});
      for (size_t i = 0; i < c.vert.size(); ++i)
        polys.back().push_back({c.pos[i], c.vert[i]});
    }
    return TriangulateIdx(polys);
  }

  Polygons Outlines(size_t k) const {
    Polygons out;
    for (const Contour& c : profiles_[k]) out.push_back(c.pos);
    return out;
  }

  View ViewOf(size_t k) const {
    Rect box;
    for (const int plane : {0, 1})
      for (const Contour& c : profiles_[k + plane])
        for (const vec2& p : c.pos) box.Union(p);
    return View(poses_[k], poses_[k + 1], box.Center(), epsilon_);
  }

  // Connects the same points of two profiles, if they only differ in size and
  // place. A single point is the tip of all contours.
  bool Join(size_t k) {
    Profile a = profiles_[k];
    Profile b = profiles_[k + 1];
    if (a.empty() || b.empty()) return false;
    const bool isTip[2] = {a.size() == 1 && a[0].vert.size() == 1,
                           b.size() == 1 && b[0].vert.size() == 1};
    if (isTip[0]) a.resize(b.size(), a[0]);
    if (isTip[1]) b.resize(a.size(), b[0]);
    if (a.size() != b.size()) return false;
    const vec3 along = Center(k + 1) - Center(k);
    const double facing[2] = {Facing(k, along), Facing(k + 1, along)};
    if (facing[0] * facing[1] < 0) return false;
    const Measure p(Outlines(k)), q(Outlines(k + 1));
    std::vector<ivec3> band;
    const auto add = [&](int v0, int v1, int v2) {
      if (v0 != v1 && v1 != v2 && v2 != v0) band.push_back({v0, v1, v2});
    };
    const auto lengthSq = [&](int v0, int v1) {
      return la::length2(vertPos_[v0] - vertPos_[v1]);
    };
    for (size_t c = 0; c < a.size(); ++c) {
      const std::vector<int>& vertA = a[c].vert;
      const std::vector<int>& vertB = b[c].vert;
      const size_t n = std::max(vertA.size(), vertB.size());
      if (!isTip[0] && !isTip[1] && vertA.size() != vertB.size()) return false;
      for (size_t i = 0; i < n; ++i) {
        const int a0 = vertA[i % vertA.size()];
        const int a1 = vertA[(i + 1) % vertA.size()];
        const int b0 = vertB[i % vertB.size()];
        const int b1 = vertB[(i + 1) % vertB.size()];
        if (!isTip[0] && !isTip[1] &&
            la::length((a[c].pos[i] - p.center) / p.radius -
                       (b[c].pos[i] - q.center) / q.radius) > 1e-9)
          return false;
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
    steps_[k].direction = facing[0] + facing[1] < 0 ? -1 : 1;
    return true;
  }

  // Pairs up all points of two profiles. The step has no solid if that would
  // cross itself.
  void Match(size_t k) {
    // Always in the same order, so the way back is the same
    size_t index[2] = {k, k + 1};
    Polygons p[2];
    const auto fill = [&](int s) {
      std::vector<double> key = {0};
      for (const Contour& c : profiles_[index[s]]) {
        p[s].push_back(c.pos);
        for (const vec2& v : c.pos) key.insert(key.end(), {v.x, v.y});
      }
      key[0] = TotalSignedArea(p[s]);
      return key;
    };
    if (fill(0) > fill(1)) {
      std::swap(index[0], index[1]);
      std::swap(p[0], p[1]);
    }
    if (p[0].empty() || p[1].empty() || IsFlat(k)) return;
    // Both as large as in space, and at the same place if they are far apart
    const View view = ViewOf(k);
    mat3x4 to[2];
    for (const int s : {0, 1}) {
      const mat3x4& pose = poses_[index[s]];
      const double scale =
          std::sqrt((la::length2(pose[0]) + la::length2(pose[1])) / 2);
      vec2 size(scale);
      if (s == 1 && view.isClockwise[0] != view.isClockwise[1]) {
        // One of the poses mirrors.
        const bool isX =
            la::dot(pose[0], to[0][0]) < la::dot(pose[1], to[0][1]);
        size[isX ? 0 : 1] *= -1;
        for (SimplePolygon& c : p[s]) std::reverse(c.begin(), c.end());
      }
      for (SimplePolygon& c : p[s])
        for (vec2& v : c) v *= size;
      to[s] = {pose[0] / size.x, pose[1] / size.y, vec3(0.0), pose[3]};
    }
    const Measure measure[2] = {Measure(p[0]), Measure(p[1])};
    const vec2 offset = measure[1].center - measure[0].center;
    const double most = (measure[0].radius + measure[1].radius) / 2;
    if (la::length(offset) > most) {
      const vec2 move = offset * (1 - most / la::length(offset));
      for (SimplePolygon& c : p[1])
        for (vec2& v : c) v -= move;
      to[1][3] += to[1] * vec4(move, 0.0, 0.0);
    }
    const double size = Scale(p).size;
    std::shared_ptr<Impl> solid;
    const auto isGood = [&](const Sides& sides) {
      Mesher mesher(sides, to, 0.01 * size, 1e-9 * size);
      solid = Finish(mesher.pos, mesher.tris);
      return IsGood(*solid);
    };
    if (Solver(p, isGood).Solve()) steps_[k].solid = solid;
  }

  // Whether both profiles are in the same plane
  bool IsFlat(size_t k) const {
    const View view = ViewOf(k);
    for (const int plane : {0, 1})
      for (const Contour& c : profiles_[k + plane])
        for (const int v : c.vert)
          if (std::abs(view.Height(view.Flatten(vertPos_[v]))) > epsilon_)
            return false;
    return true;
  }

  // A step between any two profiles, seen along the direction from one to the
  // other. Where both are, it goes straight from plane to plane. Where only one
  // is, the solid ends at a height between them, which is linear from one
  // outline to the other. An outline with nothing on the other side slopes up
  // to a height on the way. So this is a height field that can't cross itself,
  // as long as the planes don't meet inside of the profiles. If they do, this
  // returns null.
  std::shared_ptr<Impl> Blend(size_t k) const {
    const View view = ViewOf(k);
    std::vector<vec2> in;
    std::vector<EdgeM> edges;
    double least = kInf;
    double most = -kInf;
    for (const int plane : {0, 1}) {
      const int mult =
          (plane == 0 ? 1 : kSecondMult) * (view.isClockwise[plane] ? -1 : 1);
      for (const Contour& c : profiles_[k + plane]) {
        const int start = in.size();
        const int n = c.vert.size();
        if (n < 3) continue;
        for (int i = 0; i < n; ++i) {
          edges.push_back({start + i, start + (i + 1) % n, mult});
          in.push_back(view.Flatten(vertPos_[c.vert[i]]));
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
 * The profiles can be of any shape. The outlines are paired by the place, the
 * direction and the length of their parts, and keep mirror lines and half turns
 * that both have. This only looks at the 2D coordinates, so to twist the solid,
 * turn the poses, and by less than 90 degrees for each step. Twisted sides are
 * divided, to be closer than 1% of the size of the profiles.
 *
 * If one profile has more holes or parts than the other one, a hole opens to
 * the side or ends at a point on the way, and a part divides. If the sides
 * would cross in any case, the step connects the profiles where they overlap,
 * seen along its direction. This is not possible if the plane of one profile
 * cuts through the other, which gives an empty Manifold with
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
