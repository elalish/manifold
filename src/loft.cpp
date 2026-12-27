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

#include <map>
#include <numeric>
#include <set>

#include "boolean2.h"
#include "impl.h"
#include "parallel.h"
#include "polygon_internal.h"

// A loft is made of steps, each from one profile to the next. There are two
// ways to make a step:
//
// Join() pairs up the contours, and closes the gap between two of them with a
// band of triangles. The cheapest pairing of their verts comes from dynamic
// programming, like in Fuchs, Kedem and Uselton, "Optimal surface
// reconstruction from planar contours" (1977). A band can cross itself.
//
// Blend() works for any two profiles. It overlays them in 2D, and makes the
// sides a height field over the places where only one of them is, like in
// Barequet and Sharir, "Piecewise-linear interpolation between polygonal
// slices" (1996). So the sides can't cross while the planes are parallel.

namespace {
using namespace manifold;
using Impl = Manifold::Impl;

struct Contour {
  std::vector<int> vert;  // the index of each point's vert
  SimplePolygon pos;
  double area = 0;
  // As a circle of the same center and size, both averaged along the edges.
  vec2 center = vec2(0.0);
  double size = 0;

  void Measure() {
    const size_t n = pos.size();
    double length = 0;
    vec2 sum(0.0);
    double sumSq = 0;
    for (size_t i = 0; i < n; ++i) {
      const vec2 a = pos[i] - pos[0];
      const vec2 b = pos[i + 1 < n ? i + 1 : 0] - pos[0];
      const double l = la::length(b - a);
      length += l;
      sum += l * (a + b) / 2.0;
      sumSq += l * (la::dot(a, a) + la::dot(a, b) + la::dot(b, b)) / 3;
      area += la::cross(a, b) / 2;
    }
    if (length > 0) {
      sum /= length;
      size = std::sqrt(std::max(0.0, sumSq / length - la::dot(sum, sum)));
    }
    center = pos[0] + sum;
    if (std::abs(area) <= kMinRelativePrecision * size * size) area = 0;
  }
};

using Profile = std::vector<Contour>;

// For each contour of a, the one of b that belongs to it. Starts with the given
// order, and swaps partners while that brings them closer.
std::vector<int> Partners(const Profile& a, const Profile& b) {
  // center and size of each contour, relative to the whole profile
  const auto relative = [](const Profile& profile) {
    vec2 center(0.0);
    double scale = 0;
    for (const Contour& c : profile) center += c.center;
    center /= static_cast<double>(profile.size());
    for (const Contour& c : profile)
      scale = std::max(scale, la::length(c.center - center) + c.size);
    std::vector<vec3> out;
    for (const Contour& c : profile)
      out.push_back(vec3(c.center - center, c.size) /
                    (scale > 0 ? scale : 1.0));
    return out;
  };
  const std::vector<vec3> p = relative(a);
  const std::vector<vec3> q = relative(b);
  const auto cost = [&](int i, int j) {
    // never a hole with an outer contour
    return la::length2(p[i] - q[j]) + (a[i].area * b[j].area < 0 ? 1e3 : 0.0);
  };
  const int n = a.size();
  std::vector<int> partner(n);
  std::iota(partner.begin(), partner.end(), 0);
  for (bool changed = true; changed;) {
    changed = false;
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j) {
        int& pi = partner[i];
        int& pj = partner[j];
        if (cost(i, pj) + cost(j, pi) <
            cost(i, pi) + cost(j, pj) - kMinRelativePrecision) {
          std::swap(pi, pj);
          changed = true;
        }
      }
    }
  }
  return partner;
}

// The points of a contour with the directions of the outline there, centered
// and scaled to size one.
std::vector<vec4> Normalized(const Contour& c, int stride) {
  std::vector<vec4> out;
  const int n = c.pos.size();
  const auto direction = [&](int i, int j) {
    const vec2 d = c.pos[j] - c.pos[i];
    const double l = la::length(d);
    return l > 0 ? d / l : vec2(0.0);
  };
  for (int i = 0; i < n; i += stride) {
    vec2 dir = direction(i > 0 ? i - 1 : n - 1, i) +
               direction(i, i + 1 < n ? i + 1 : 0);
    const double l = la::length(dir);
    if (l > 0) dir /= l;
    const vec2 p = (c.pos[i] - c.center) / (c.size > 0 ? c.size : 1.0);
    out.push_back({p.x, p.y, dir.x, dir.y});
  }
  return out;
}

// Dynamic time warping of closed contours: the steps along both of them with
// the smallest sum of squared differences.
class Warp {
 public:
  // A path from (0, start) to (n, start + m), as the range of j for each i. The
  // indices of b go around more than once.
  struct Path {
    std::vector<int> lo, hi;
    std::vector<ivec2> steps;
    double cost = std::numeric_limits<double>::infinity();
  };

  Warp(std::vector<vec4> a, std::vector<vec4> b)
      : a_(std::move(a)), b_(std::move(b)), n_(a_.size()), m_(b_.size()) {}

  // Whether the contours have the same shape
  bool IsSame() const {
    if (n_ != m_) return false;
    for (int i = 0; i < n_; ++i)
      if (Cost(i, i) > kMinRelativePrecision) return false;
    return true;
  }

  // Tries all starts. The best paths of two starts don't cross, so the path of
  // each start between them only has to be searched between theirs.
  Path Solve() {
    const Path first =
        Solve(0, std::vector<int>(n_ + 1, 0), std::vector<int>(n_ + 1, m_));
    Path last = first;
    for (int i = 0; i <= n_; ++i) {
      last.lo[i] += m_;
      last.hi[i] += m_;
    }
    Path best = first;
    Between(0, m_, first, last, best);
    return best;
  }

  // The best path with this start and between these bounds
  Path Solve(int start, const std::vector<int>& lo,
             const std::vector<int>& hi) {
    const double inf = std::numeric_limits<double>::infinity();
    enum : char { kNone = 0, kA = 1, kB = 2 };
    std::vector<size_t> row(n_ + 1, 0);
    for (int i = 0; i < n_; ++i) row[i + 1] = row[i] + hi[i] - lo[i] + 1;
    from_.assign(row[n_] + hi[n_] - lo[n_] + 1, kNone);
    for (int i = 0; i <= n_; ++i) {
      std::swap(last_, best_);
      best_.assign(hi[i] - lo[i] + 1, inf);
      for (int j = lo[i]; j <= hi[i]; ++j) {
        double& best = best_[j - lo[i]];
        char& from = from_[row[i] + j - lo[i]];
        if (i == 0 && j == start) {
          best = 0;
          continue;
        }
        const auto consider = [&](double cost, char step) {
          if (cost < best) {
            best = cost;
            from = step;
          }
        };
        if (i > 0 && j > lo[i - 1] && j - 1 <= hi[i - 1])
          consider(last_[j - 1 - lo[i - 1]], kA | kB);
        if (i > 0 && j >= lo[i - 1] && j <= hi[i - 1])
          consider(last_[j - lo[i - 1]], kA);
        if (j > lo[i]) consider(best_[j - 1 - lo[i]], kB);
        best += Cost(i, j);
      }
    }
    Path path;
    path.cost = best_[start + m_ - lo[n_]];
    path.lo.resize(n_ + 1);
    path.hi.resize(n_ + 1);
    int i = n_;
    int j = start + m_;
    path.hi[i] = j;
    while (i > 0 || j > start) {
      path.steps.push_back({i, j});
      const char from = from_[row[i] + j - lo[i]];
      if (from & kA) {
        path.lo[i] = j;
        path.hi[i - 1] = from & kB ? j - 1 : j;
      }
      if (from & kA) --i;
      if (from & kB) --j;
    }
    path.lo[0] = start;
    path.steps.push_back({0, start});
    std::reverse(path.steps.begin(), path.steps.end());
    return path;
  }

 private:
  std::vector<vec4> a_, b_;
  int n_, m_;
  std::vector<double> best_, last_;
  std::vector<char> from_;

  double Cost(int i, int j) const {
    return la::length2(a_[i < n_ ? i : 0] - b_[j % m_]);
  }

  void Between(int start0, int start1, const Path& path0, const Path& path1,
               Path& best) {
    if (start1 - start0 < 2) return;
    const int start = (start0 + start1) / 2;
    const Path path = Solve(start, path0.lo, path1.hi);
    if (path.cost < best.cost) best = path;
    Between(start0, start, path0, path, best);
    Between(start, start1, path, path1, best);
  }
};

std::vector<ivec2> Match(const Contour& a, const Contour& b) {
  const int n = a.pos.size();
  const int m = b.pos.size();
  if (Warp(Normalized(a, 1), Normalized(b, 1)).IsSame()) {
    std::vector<ivec2> steps;
    for (int i = 0; i <= n; ++i) steps.push_back({i, i});
    return steps;
  }
  // Large contours start with fewer points. Then each round doubles them, and
  // only searches close to the last path, like in Salvador and Chan, "Toward
  // accurate dynamic time warping in linear time and space" (2007).
  constexpr int kMaxPoints = 256;
  int strideA = 1;
  int strideB = 1;
  while (n > kMaxPoints * strideA) strideA *= 2;
  while (m > kMaxPoints * strideB) strideB *= 2;
  Warp::Path path =
      Warp(Normalized(a, strideA), Normalized(b, strideB)).Solve();
  while (strideA > 1 || strideB > 1) {
    const int numB = (m + strideB - 1) / strideB;
    const int stepA = strideA > 1 ? 2 : 1;
    const int stepB = strideB > 1 ? 2 : 1;
    strideA /= stepA;
    strideB /= stepB;
    const int numFineA = (n + strideA - 1) / strideA;
    const int numFineB = (m + strideB - 1) / strideB;
    const auto fineB = [&](int j) {
      return j / numB * numFineB + j % numB * stepB;
    };
    const int start = fineB(path.lo[0]);
    const int last = path.lo.size() - 1;
    std::vector<int> lo(numFineA + 1), hi(numFineA + 1);
    for (int i = 0; i <= numFineA; ++i) {
      const int before = std::max(i / stepA - 1, 0);
      const int after = std::min(i / stepA + 2, last);
      lo[i] = std::max(fineB(path.lo[before]) - 2, start);
      hi[i] = std::min(fineB(path.hi[after]) + 2, start + numFineB);
    }
    path = Warp(Normalized(a, strideA), Normalized(b, strideB))
               .Solve(start, lo, hi);
  }
  return path.steps;
}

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
    const vec3 normal[2] = {la::cross(pose0[0], pose0[1]),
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

class Lofter {
 public:
  Lofter(const std::vector<Polygons>& profiles,
         const std::vector<mat3x4>& poses)
      : poses_(poses), profiles_(profiles.size()), bands_(profiles.size() - 1) {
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
        c.Measure();
        area += c.area;
        profiles_[k].push_back(std::move(c));
      }
      if (area >= 0) continue;
      // Turn over a clockwise profile.
      for (Contour& c : profiles_[k]) {
        std::reverse(c.vert.begin(), c.vert.end());
        std::reverse(c.pos.begin(), c.pos.end());
        c.area = -c.area;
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

  // Makes the bands between all neighbors that can be joined.
  void Join() {
    const size_t numStep = bands_.size();
    isJoined_.resize(numStep);
    direction_.resize(numStep, 0);
    for_each_n(autoPolicy(NumVert(), 1e3), countAt(0_uz), numStep,
               [&](size_t k) { isJoined_[k] = Join(k); });
  }

  // Appends the solids that make up the steps between two profiles: a single
  // one if it doesn't overlap itself, or else those of each half. Returns false
  // if not even a single step works.
  bool AddSolids(size_t first, size_t last, std::vector<Manifold>& out) const {
    if (IsJoined(first, last) && AddSolid(Solid(first, last), out)) return true;
    if (last - first == 1) return AddBlend(first, out);
    const size_t middle = (first + last) / 2;
    return AddSolids(first, middle, out) && AddSolids(middle, last, out);
  }

 private:
  const std::vector<mat3x4>& poses_;
  Vec<vec3> vertPos_;
  double epsilon_;
  std::vector<Profile> profiles_;
  std::vector<std::vector<ivec3>> bands_;
  std::vector<char> isJoined_;
  std::vector<int> direction_;

  static bool AddSolid(std::shared_ptr<Impl> solid,
                       std::vector<Manifold>& out) {
    if (solid->IsOverlapping()) {
      // Parts thinner than epsilon_ may be all that overlaps.
      solid->RemoveDegenerates();
      solid->SortGeometry();
      if (solid->IsOverlapping()) return false;
    }
    AddIfNotFlat(solid, out);
    return true;
  }

  static void AddIfNotFlat(std::shared_ptr<Impl> solid,
                           std::vector<Manifold>& out) {
    using Property = Manifold::Impl::Property;
    if (solid->GetProperty(Property::Volume) >
        solid->epsilon_ * solid->GetProperty(Property::SurfaceArea))
      out.push_back(Manifold::FromImpl(solid));
  }

  // Whether the bands between two profiles can be used as a single solid
  bool IsJoined(size_t first, size_t last) const {
    int direction = 0;
    for (size_t k = first; k < last; ++k) {
      // Steps in opposite directions would cancel each other.
      if (!isJoined_[k] || direction_[k] * direction < 0) return false;
      if (direction_[k] != 0) direction = direction_[k];
    }
    // The ends of a closed loop have to be merged.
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

  // Which way a band goes with its contours closed: 1 if it's forward, -1 if
  // it's backward, or 0 if it's flat.
  int Direction(const std::vector<ivec3>& band, const Contour& a,
                const Contour& b) const {
    const vec3 origin = vertPos_[a.vert[0]];
    double volume = 0;
    double scale = 0;
    const auto add = [&](int v0, int v1, int v2) {
      const vec3 p = vertPos_[v0] - origin;
      volume +=
          la::dot(p, la::cross(vertPos_[v1] - origin, vertPos_[v2] - origin));
      scale = std::max(scale, la::maxelem(la::abs(p)));
    };
    for (const ivec3& t : band) add(t[0], t[1], t[2]);
    for (size_t i = 2; i < a.vert.size(); ++i)
      add(a.vert[0], a.vert[i], a.vert[i - 1]);
    for (size_t i = 2; i < b.vert.size(); ++i)
      add(b.vert[0], b.vert[i - 1], b.vert[i]);
    if (std::abs(volume) <= kMinRelativePrecision * scale * scale * scale)
      return 0;
    return (volume > 0) == (a.area + b.area >= 0) ? 1 : -1;
  }

  // The solid from one profile to another, with bands between caps
  std::shared_ptr<Impl> Solid(size_t first, size_t last) const {
    Vec<ivec3> tris;
    for (const ivec3& t : Cap(first)) tris.push_back({t[0], t[2], t[1]});
    for (size_t k = first; k < last; ++k)
      for (const ivec3& t : bands_[k]) tris.push_back(t);
    for (const ivec3& t : Cap(last)) tris.push_back(t);
    return Finish(vertPos_, tris);
  }

  bool Join(size_t k) {
    Profile a = profiles_[k];
    Profile b = profiles_[k + 1];
    // A single point is the tip of all contours.
    if (a.size() == 1 && a[0].vert.size() == 1) a.resize(b.size(), a[0]);
    if (b.size() == 1 && b[0].vert.size() == 1) b.resize(a.size(), b[0]);
    if (a.size() != b.size() || a.empty()) return false;
    const std::vector<int> partner = Partners(a, b);
    for (size_t i = 0; i < a.size(); ++i)
      if (a[i].area * b[partner[i]].area < 0) return false;
    std::vector<ivec3> band;
    const auto add = [&](int v0, int v1, int v2) {
      if (v0 != v1 && v1 != v2 && v2 != v0) band.push_back({v0, v1, v2});
    };
    const auto lengthSq = [&](int v0, int v1) {
      return la::length2(vertPos_[v0] - vertPos_[v1]);
    };
    for (size_t i = 0; i < a.size(); ++i) {
      band.clear();
      const std::vector<int>& vertA = a[i].vert;
      const std::vector<int>& vertB = b[partner[i]].vert;
      const std::vector<ivec2> steps = Match(a[i], b[partner[i]]);
      for (size_t s = 0; s + 1 < steps.size(); ++s) {
        const int a0 = vertA[steps[s][0] % vertA.size()];
        const int a1 = vertA[steps[s + 1][0] % vertA.size()];
        const int b0 = vertB[steps[s][1] % vertB.size()];
        const int b1 = vertB[steps[s + 1][1] % vertB.size()];
        // the shorter diagonal, or else the one of Extrude
        if (lengthSq(a0, b1) < lengthSq(a1, b0) * (1 - kMinRelativePrecision)) {
          add(a0, b1, b0);
          add(a0, a1, b1);
        } else {
          add(a0, a1, b0);
          add(a1, b1, b0);
        }
      }
      const int direction = Direction(band, a[i], b[partner[i]]);
      if (direction * direction_[k] < 0) return false;
      if (direction != 0) direction_[k] = direction;
      bands_[k].insert(bands_[k].end(), band.begin(), band.end());
    }
    return true;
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

  // A step between any two profiles, seen along the direction from one to the
  // other. Where both are, it goes straight from plane to plane. Where only one
  // is, the solid ends at a height between them, which is linear from one
  // outline to the other. An outline with nothing on the other side slopes up
  // to half the height. So this is a height field that can't cross itself, as
  // long as the planes don't meet inside of the profiles. If they do, this
  // returns false.
  bool AddBlend(size_t k, std::vector<Manifold>& out) const {
    Rect box;
    for (const int plane : {0, 1})
      for (const Contour& c : profiles_[k + plane])
        for (const vec2& p : c.pos) box.Union(p);
    const View view(poses_[k], poses_[k + 1], box.Center(), epsilon_);

    std::vector<vec2> in;
    std::vector<EdgeM> edges;
    double least = std::numeric_limits<double>::infinity();
    double most = -least;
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
    if (in.empty()) return true;
    if (!std::isfinite(most - least) || (least < -epsilon_ && most > epsilon_))
      return false;
    const std::shared_ptr<Impl> solid = Blend(in, edges, view);
    AddIfNotFlat(solid, out);
    return solid->status_ == Manifold::Error::NoError;
  }

  static std::shared_ptr<Impl> Blend(const std::vector<vec2>& in,
                                     const std::vector<EdgeM>& edges,
                                     const View& view) {
    const double eps = InferEps({in}, {});
    // Point i becomes the verts 2 * i in the first plane and 2 * i + 1 in the
    // second.
    std::vector<vec2> point;
    std::map<std::pair<double, double>, int> pointOf;
    using Loops = std::vector<std::vector<int>>;
    const auto regionOf = [&](WindRule rule) {
      const OverlapResult r = RemoveOverlaps2D(in, edges, eps, false, rule);
      Loops loops;
      for (const SimplePolygon& poly : OutEdgesToPolygons(r.verts, r.edges)) {
        loops.push_back({});
        for (const vec2& p : poly) {
          const auto it =
              pointOf.insert({{p.x, p.y}, static_cast<int>(point.size())});
          if (it.second) point.push_back(p);
          loops.back().push_back(it.first->second);
        }
      }
      return loops;
    };
    const Loops both = regionOf(WindRule::Both);
    const Loops only[2] = {regionOf(WindRule::OnlyFirst),
                           regionOf(WindRule::OnlySecond)};
    using Edges = std::set<std::pair<int, int>>;
    const auto addEdges = [](Edges& set, const Loops& loops) {
      for (const auto& loop : loops)
        for (size_t i = 0; i < loop.size(); ++i)
          set.insert({loop[i], loop[i + 1 < loop.size() ? i + 1 : 0]});
    };
    Edges edgesBoth, edgesOnly;
    addEdges(edgesBoth, both);
    for (const Loops& loops : only) addEdges(edgesOnly, loops);

    Vec<vec3> pos;
    Vec<ivec3> tris;
    for (const vec2& p : point)
      for (const double plane : {0, 1}) pos.push_back(view.Lift(p, plane));
    const auto add = [&](int v0, int v1, int v2, bool flip) {
      if (v0 != v1 && v1 != v2 && v2 != v0)
        tris.push_back(flip ? ivec3(v0, v2, v1) : ivec3(v0, v1, v2));
    };
    // The side is straight where the outlines are the same.
    for (const auto& e : edgesBoth) {
      if (edgesOnly.count({e.second, e.first})) continue;
      add(2 * e.first, 2 * e.second, 2 * e.second + 1, false);
      add(2 * e.first, 2 * e.second + 1, 2 * e.first + 1, false);
    }
    PolygonsIdx flat;
    for (const auto& loop : both) {
      flat.push_back({});
      for (const int i : loop) flat.back().push_back({point[i], 2 * i});
    }
    for (const ivec3& t : TriangulateIdx(flat)) {
      add(t[0], t[1], t[2], true);
      add(t[0] + 1, t[1] + 1, t[2] + 1, false);
    }
    for (const int plane : {0, 1}) {
      PolygonsIdx sloped;
      for (const auto& loop : only[plane]) {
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
          sloped.back().push_back({point[loop[i]], 2 * loop[i] + before});
          if (before != after)
            sloped.back().push_back({point[loop[i]], 2 * loop[i] + after});
        }
      }
      if (!sloped.empty()) AddSlopes(plane, sloped, point, view, pos, add);
    }
    return Finish(pos, tris);
  }

  // Closes a region where only one of the profiles is, with a flat face in its
  // plane, and with slopes on the other side.
  template <typename F>
  static void AddSlopes(int plane, const PolygonsIdx& polys,
                        const std::vector<vec2>& point, const View& view,
                        Vec<vec3>& pos, const F& add) {
    HalfedgeTriangulation tri = TriangulateIdxHalfedges(polys, -1, true);
    SwapFlatEdges(tri, point);
    // An edge that still connects verts in the same plane gets another vert in
    // between, away from the plane. So the solid is only in the plane where the
    // profile is.
    const int firstMiddle = pos.size();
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
              addMiddle((point[v[i] / 2] + point[end / 2]) / 2.0);
        center = it.first->second;
        ring.push_back(center);
      }
      const bool isFlat = !((v[0] ^ v[1]) & 1 || (v[0] ^ v[2]) & 1);
      if (ring.size() == 6 || (ring.size() == 3 && isFlat))
        center = addMiddle(
            (point[v[0] / 2] + point[v[1] / 2] + point[v[2] / 2]) / 3.0);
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
                   const vec2 p = middle[i] - point[h.startVert / 2];
                   const vec2 side =
                       point[h.endVert / 2] - point[h.startVert / 2];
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
      pos.push_back(
          view.Lift(middle[i], d[0] > 0 ? d[0] / (d[0] + d[1]) : 0.0));
    }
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
 * The profiles can have different numbers of verts. Contours are paired by
 * their center and size, and verts by their place and the direction of the
 * outline. This only looks at the 2D coordinates, so to twist the solid, turn
 * the poses, and by less than 90 degrees for each step.
 *
 * If the numbers of contours differ, or the sides would cross, a step connects
 * the profiles where they overlap, seen along its direction. Parts with nothing
 * on the other side end halfway. This is not possible if the plane of one
 * profile cuts through the other, which gives an empty Manifold with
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

  lofter.Join();
  std::vector<Manifold> solids;
  if (!lofter.AddSolids(0, profiles.size() - 1, solids)) return Invalid();
  if (solids.size() == 1) return solids[0];
  return BatchBoolean(solids, OpType::Add).AsOriginal();
}
}  // namespace manifold
