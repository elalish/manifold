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

#pragma once
#include <array>
#include <atomic>
#include <cstring>
#include <functional>
#include <map>
#include <utility>

#include "disjoint_sets.h"
#include "exact.h"
#include "execution_impl.h"
#include "impl.h"
#include "parallel.h"
#include "tri_dist.h"

namespace manifold {
namespace arrangement {
using Impl = Manifold::Impl;
using IntPair = std::pair<int, int>;

constexpr int kGridBits = 50;
constexpr int kInside = -1;
constexpr int kCorner = 4;

struct Plane {
  Vec3<Approx> n;
  Vec3<Approx> origin;  // A point on it.
  Vec3<Int<2>> exactN;
  Int<3> exactD;
};

// The sum of vert a of A and vert b of B, or else where an edge meets a plane
// (a, b, plane c), or where three planes meet.
struct Point {
  enum Kind { kSum, kEdge, kPlanes };
  Vec3<Approx> pos;
  int a = -1, b = -1, c = -1;
  Kind kind = kSum;
};

struct Homogeneous {
  Vec3<Int<6>> x;
  Int<6> w;
};

// A convex polygon with 3 or 4 corners, counter-clockwise seen from outside.
struct Facet {
  int n;
  std::array<int, 4> vert;
  std::array<int, 4> seg;
};

// Where a facet has its properties from: the triangle of the input that it
// comes from, or the one of an edge or vert that faces most like it.
struct Source {
  std::array<int, 4> prop = {};  // the prop vert of each corner
  int tri = -1;
  bool isMoved = false;  // It is that triangle, only moved.
};

// The corners of a facet to be.
struct Outline {
  int n;
  std::array<vec3, 4> corner;
  std::array<ivec2, 4> verts = {};  // of A and B, which each corner is a sum of
  Source source = {};
};

// A line segment shared by all facets that contain it: a facet's border, or
// where the facets f and g cross.
struct Segment {
  int p0, p1;
  int f = -1, g = -1;
};

// The part of a segment inside of a facet. The plane cut contains it.
struct Ref {
  int facet, seg;
  int p0, p1;
  int cut;
};

// Half of an edge of the arrangement, with the facet on its left.
struct Half {
  int start, end;
  int facet, seg;
  bool forward;  // Along the segment
  int next = -1;
  int loop = -1;
  int pair = -1;
  bool isInner = false;  // Known not to be on the boundary.
};

// What a part of the work adds to the lists of all points, segments and so on.
// Points and segments in here have the ids that follow those of all others.
struct Added {
  std::vector<Point> points;
  std::vector<Segment> segs;
  std::vector<Ref> refs;
  std::vector<IntPair> inserts;  // segment, point
  std::vector<IntPair> equal;    // points
};

inline Vec3<Int<1>> ToInt(vec3 v) {
  return {static_cast<int64_t>(v.x), static_cast<int64_t>(v.y),
          static_cast<int64_t>(v.z)};
}

inline Vec3<Int<2>> ExactNormal(const mat3& corner) {
  return Cross(ToInt(corner[1] - corner[0]), ToInt(corner[2] - corner[0]));
}

inline Vec3<Approx> ToApprox(vec3 v) { return {v.x, v.y, v.z}; }

inline vec3 Value(const Vec3<Approx>& v) { return {v.x.v, v.y.v, v.z.v}; }

template <int N>
Approx Rounded(const Int<N>& a) {
  const double v = ToDouble(a);
  return {v, std::abs(v) * 0x1p-50};
}

template <int N, int M>
Vec3<Int<N>> Resize(const Vec3<Int<M>>& v) {
  return {Int<N>(v.x), Int<N>(v.y), Int<N>(v.z)};
}

inline int MaxAxis(vec3 v) {
  v = la::abs(v);
  return v.x >= v.y && v.x >= v.z ? 0 : v.y >= v.z ? 1 : 2;
}

struct Target {
  vec3 normal;
  vec3 on;
  double weight = 1;
};

// Moves a point onto one plane after the other, along those before. Next is the
// one that differs most, by weight, or the one with the lowest normal of equal
// ones. They are compared as floats, so that rounding and the order of the
// planes rarely change that. Leaves out those that are almost parallel.
struct ToPlanes {
  vec3 pos;
  std::vector<vec3> axes;

  void Go(const std::vector<Target>& planes, double minAngle) {
    while (axes.size() < 3) {
      const Target* next = nullptr;
      vec3 axis;
      double length;
      std::pair<float, la::vec<float, 3>> best;
      for (const Target& plane : planes) {
        vec3 rest = plane.normal;
        for (const vec3& a : axes) rest -= la::dot(rest, a) * a;
        const double l = la::length(rest);
        const decltype(best) key(static_cast<float>(-l * plane.weight),
                                 plane.normal);
        if (!(l > minAngle) || (next && !(key < best))) continue;
        best = key;
        length = l;
        axis = rest / l;
        next = &plane;
      }
      if (!next) return;
      pos += la::dot(next->normal, next->on - pos) / length * axis;
      axes.push_back(axis);
    }
  }
};

// A reference to any function of this type. What takes it instead of a template
// parameter is only compiled once, which keeps the WASM bundle small.
template <typename F>
class FunctionRef;
template <typename R, typename... Args>
class FunctionRef<R(Args...)> {
 public:
  template <typename F>
  FunctionRef(const F& f)
      : f_(&f), call_([](const void* f, Args... args) -> R {
          return (*static_cast<const F*>(f))(args...);
        }) {}
  R operator()(Args... args) const { return call_(f_, args...); }

 private:
  const void* f_;
  R (*call_)(const void*, Args...);
};

using IntOrder = FunctionRef<bool(int, int)>;

inline void SortBy(int* begin, int* end, IntOrder isLess) {
  if (end - begin > 16) return std::partial_sort(begin, end, end, isLess);
  for (int* i = begin; i < end; ++i)
    for (int* j = i; j > begin && isLess(j[0], j[-1]); --j)
      std::swap(j[0], j[-1]);
}

inline void SortBy(std::vector<int>& items, IntOrder isLess) {
  SortBy(items.data(), items.data() + items.size(), isLess);
}

// Calls record for each box of the collider that touches the query.
inline void ForNear(const Collider& collider, const Box& query,
                    FunctionRef<void(int)> record) {
  auto each = [&record](int, int i) { record(i); };
  auto recorder = MakeSimpleRecorder(each);
  const auto get = [&query](int) -> const Box& { return query; };
  collider.Collisions(recorder, get, 1, false);
}

// For each key, the index of the first one that is equal to it.
using Key = std::array<int64_t, 3>;
inline Vec<int> FirstEqual(const Vec<Key>& key) {
  size_t size = 64;
  while (size < 2 * key.size()) size *= 2;
  // Each slot is for one key: zero, or one more than the lowest index so far.
  std::vector<std::atomic<int>> slots(size);
  const auto find = [&](size_t i) -> std::atomic<int>& {
    uint64_t hash = 0;
    for (int64_t x : key[i]) hash = hash64bit(x + hash);
    for (size_t h = hash;; ++h) {
      auto& slot = slots[h & (size - 1)];
      int old = slot;
      if (old == 0 && slot.compare_exchange_strong(old, i + 1)) return slot;
      if (key[old - 1] == key[i]) return slot;
    }
  };
  const auto policy = autoPolicy(key.size());
  for_each_n(policy, countAt(0_uz), key.size(), [&](size_t i) {
    auto& slot = find(i);
    const int id = i + 1;
    int old = slot;
    while (id < old && !slot.compare_exchange_weak(old, id)) {
    }
  });
  Vec<int> first(key.size());
  for_each_n(policy, countAt(0_uz), key.size(),
             [&](size_t i) { first[i] = find(i) - 1; });
  return first;
}

// Splits polygons where they cross and keeps the outside. Everything below
// holds without exceptions if they together are a closed surface with a solid
// behind each of them:
// - Where facets meet, only those facing an empty sector can be boundary, and
//   they come in pairs. What remains is closed.
// - Each closed surface faces one empty cell, or a false cavity. One test of a
//   point tells which.
//
// All steps run in parallel. Each makes the same lists in the same order for
// any number of threads.
class Arrangement {
 public:
  // The result gets the properties of a solid.
  Arrangement(const Impl& in, ExecutionContext::Impl* ctx)
      : in_(in), ctx_(ctx) {}
  virtual ~Arrangement() = default;

  // Leaves the result unfinished if cancelled. Where many facets cross each
  // other, the time goes with the square of their number. If this can give up,
  // it returns false and does nothing where two halves would be faster.
  bool Run(Impl& out, bool canGiveUp = false) {
    // The mean number of others near a facet, and that of its cuts by them.
    // Most sweeps have about 40 and 2.
    constexpr double kMaxNear = 64, kMaxCuts = 8;
    MakeFacets();
    if (IsStopped()) return true;
    SortFacets();
    // That keeps the two halves of the facets apart, but adds about one facet
    // for each triangle of the solid.
    const auto isFaster = [&](double num, double numApart) {
      return numApart * facets_.size() > num * in_.NumTri();
    };
    if (canGiveUp) {
      const vec2 crowd = CountNear();
      if (crowd[0] > kMaxNear && isFaster(crowd[0], crowd[1])) return false;
    }
    using A = Arrangement;
    for (const auto step : {&A::DropCovered, &A::CrossFacets, &A::CrossSegments,
                            &A::SplitSegments, &A::TraceLoops, &A::FindBorder,
                            &A::GroupHalves, &A::PairHalves, &A::Classify}) {
      if (IsStopped()) return true;
      (this->*step)();
      if (canGiveUp && step == &A::CrossFacets &&
          refs_.size() > kMaxCuts * facets_.size() &&
          isFaster(refs_.size(), CountApart()))
        return false;
    }
    if (IsStopped()) return true;
    // The output only needs the facets, their points and the halves.
    collider_ = {};
    segs_.clear();
    for (Vec<int>* list : {&order_, &same_, &chainStart_, &chainEnd_, &chain_,
                           &edgeStart_, &edgeHalf_})
      list->clear();
    Output(out);
    return true;
  }

 protected:
  // Whether to skip the rest of the work.
  virtual bool IsStopped() const { return IsCancelled(ctx_); }
  // Calls SetFacets with all polygons, on the grid.
  virtual void MakeFacets() = 0;
  // Whether a point of the grid is in the solid.
  virtual bool IsInSolid(vec3 point) const { return WindingAt(point) > 0; }
  // Can set the number of corners to zero, for facets that are not needed.
  virtual void DropCovered() {}
  // How far a corner of a facet was moved.
  virtual vec3 MoveOf(const Point&) const { return vec3(0.0); }
  // Where a point goes in the result.
  virtual vec3 WorldPoint(int p) const {
    return ToWorld(Value(points_[p].pos));
  }

  // One of 2^50 steps for half the size. Orientation tests don't mind a
  // different scale for each axis, and it keeps thin solids accurate.
  void SetGrid(vec3 halfSize) {
    for (int i : {0, 1, 2}) {
      int exponent;
      std::frexp(halfSize[i], &exponent);
      grid_[i] = halfSize[i] > 0 ? std::ldexp(1.0, exponent - kGridBits) : 1;
    }
  }

  const Impl& in_;
  vec3 grid_;
  vec3 offset_ = vec3(0.0);
  double step_ = 0;          // how far planes were moved outward
  vec3 margin_ = vec3(0.0);  // how far apart facets can be to count as near
  ExecutionContext::Impl* ctx_;

  Vec<Point> points_;
  Vec<Facet> facets_;
  Vec<Source> sources_;  // of each facet's properties
  Vec<int> count_;       // of equal polygons for each facet
  Vec<int> order_;       // facets by position
  Collider collider_;    // of the facets in that order
  Vec<Plane> planes_;
  Vec<Segment> segs_;
  Vec<Ref> refs_;
  Vec<IntPair> inserts_;  // segment, point
  Vec<IntPair> equal_;    // points
  Vec<int> same_;         // the lowest of equal points
  Vec<int> chainStart_, chainEnd_, chain_;
  Vec<Half> half_;
  Vec<int> edgeStart_, edgeHalf_;  // the halves by the lower vert of their edge
  int numLoop_ = 0;
  Vec<char> keepLoop_;

  // ------------------------------------------------------------------ Rest

  // Triangles of the input that only meet their neighbors, and only as usual,
  // need no facet. They are the rest. Those that are connected are a group,
  // which acts as one more loop, and goes to the result as it is. This needs
  // the corners of the input on the grid without a move.
  Vec<int> group_;      // of each triangle of the input, -1 with a facet.
                        // Empty if all have one.
  Vec<int> groupSize_;  // 0 if all of its triangles got a facet
  Vec<char> keepGroup_;
  Vec<int> restVert_;  // the new vert of each one of the input next to it
  struct Border {
    int halfedge;  // of the input, in a triangle with a facet
    int half;
  };
  Vec<Border> border_;  // where facets meet the rest, by halfedge
  bool hasFailed_ = false;

  bool IsRest(int tri) const { return !group_.empty() && group_[tri] >= 0; }

  vec3 InputCorner(int halfedge) const {
    const vec3 p = in_.vertPos_[in_.halfedge_.Start(halfedge)] - offset_;
    return la::apply([](double x) { return std::round(x); }, p / grid_);
  }

  // Calls f with the corners of each triangle of the rest near a box on the
  // grid.
  void ForNearRest(Box query, FunctionRef<void(const mat3&)> f) const {
    if (group_.empty()) return;
    const vec3 margin = 2.0 * grid_ + la::abs(offset_) * 0x1p-50;
    query.min = ToWorld(query.min) - margin;
    query.max = ToWorld(query.max) + margin;
    ForNear(in_.collider_, query, [&](int tri) {
      if (!IsRest(tri)) return;
      mat3 corner;
      for (int i : {0, 1, 2}) corner[i] = InputCorner(3 * tri + i);
      f(corner);
    });
  }

  // Finds the halves next to the rest. Nothing touches those edges, so each is
  // one half.
  void FindBorder() {
    if (group_.empty()) return;
    std::vector<Border> border;
    for (size_t first = 0, end; first < half_.size(); first = end) {
      const int f = half_[first].facet;
      end = first + 1;
      while (end < half_.size() && half_[end].facet == f) ++end;
      for (int i : {0, 1, 2}) {
        const int e = 3 * sources_[f].tri + i;
        if (!IsRest(in_.halfedge_.Pair(e) / 3)) continue;
        // Only the position of a corner is exact.
        const auto isAt = [&](int point, vec3 p) {
          return points_[point].kind == Point::kSum &&
                 Value(points_[point].pos) == p;
        };
        const vec3 p = InputCorner(e), q = InputCorner(NextHalfedge(e));
        size_t h = first;
        while (h < end && !(isAt(half_[h].start, p) && isAt(half_[h].end, q)))
          ++h;
        if (h == end) {
          hasFailed_ = true;
          return;
        }
        border.push_back({e, static_cast<int>(h)});
      }
    }
    border_ = Vec<Border>(border);
    manifold::stable_sort(border_.begin(), border_.end(),
                          [](const Border& a, const Border& b) {
                            return a.halfedge < b.halfedge;
                          });
  }

  // The pair of a half next to the rest stands for a halfedge of the input.
  static int RestPair(int halfedge) { return -2 - halfedge; }
  static bool IsRestPair(int pair) { return pair < -1; }

  // Continues around a vert of the input through the rest, from a halfedge that
  // ends there, to the half that starts there on the other side.
  int AroundRest(int halfedge) const {
    while (true) {
      const int e = in_.halfedge_.Pair(NextHalfedge(halfedge));
      if (!IsRest(e / 3)) {
        const auto it = std::lower_bound(
            border_.begin(), border_.end(), e,
            [](const Border& b, int e) { return b.halfedge < e; });
        if (it == border_.end() || it->halfedge != e) return -1;
        return half_[it->half].next;
      }
      halfedge = e;
    }
  }

  // The halfedge of a triangle of the input that starts at the lowest corner.
  int LowestCorner(int tri) const {
    int lowest = 3 * tri;
    for (int e : {lowest + 1, lowest + 2})
      if (InputCorner(e) < InputCorner(lowest)) lowest = e;
    return lowest;
  }

  // The order by position of two triangles of the input, from their lowest
  // corners.
  bool IsBefore(int a, int b) const {
    for (int i : {0, 1, 2}) {
      const vec3 p = InputCorner(a), q = InputCorner(b);
      if (p != q) return p < q;
      if (i == 2) break;
      a = NextHalfedge(a);
      b = NextHalfedge(b);
    }
    return a < b;
  }

  // The first halfedge of each triangle of the rest that stays. By position, so
  // that the result doesn't depend on the order of the input.
  Vec<int> SortedRest() const {
    Vec<int> order;
    for (size_t tri = 0; tri < in_.NumTri(); ++tri)
      if (IsRest(tri) && keepGroup_[group_[tri]]) order.push_back(tri);
    for_each(autoPolicy(order.size(), 1e4), order.begin(), order.end(),
             [&](int& i) { i = LowestCorner(i); });
    SortOnGrid(
        order, [&](int e) { return InputCorner(e); },
        [&](int a, int b) { return IsBefore(a, b); });
    return order;
  }

  // Sorts items by their place on the grid, and by isLess if that is about the
  // same.
  static void SortOnGrid(Vec<int>& items, FunctionRef<vec3(int)> placeOf,
                         IntOrder isLess) {
    const vec3 end(std::ldexp(1.0, kGridBits));
    Vec<IntPair> code(items.size());
    for_each_n(
        autoPolicy(items.size(), 1e3), countAt(0), items.size(), [&](int i) {
          code[i] = {static_cast<int>(
                         Collider::MortonCode(placeOf(items[i]), {-end, end})),
                     items[i]};
        });
    manifold::stable_sort(code.begin(), code.end());
    for (size_t i = 0, first = 0; i < code.size(); ++i) {
      items[i] = code[i].second;
      if (i + 1 < code.size() && code[i + 1].first == code[i].first) continue;
      SortBy(&items[first], &items[i] + 1, isLess);
      first = i + 1;
    }
  }

  // Appends the triangles of the rest that stay. Open has the halfedges of the
  // result next to them, with the halfedge of the input on the other side.
  void AddRest(Impl& out, const Vec<int>& order,
               const std::vector<IntPair>& open) {
    const int numOld = out.NumTri();
    const int num = numOld + order.size();
    // The new place of the first halfedge of each triangle of the input, as if
    // it were in the order of the input.
    Vec<int> newFirst(in_.NumTri(), -1);
    const auto policy = autoPolicy(order.size(), 1e4);
    for_each_n(policy, countAt(0), order.size(), [&](int i) {
      newFirst[order[i] / 3] = 3 * (numOld + i) + (3 - order[i] % 3) % 3;
    });
    const auto newHalfedge = [&](int e) {
      const int first = newFirst[e / 3];
      return first < 0 ? -1 : first - first % 3 + (first % 3 + e % 3) % 3;
    };
    out.halfedge_.resize(3 * num);
    out.faceNormal_.resize(num);
    out.meshRelation_.triRef.resize(num);
    const int numFacet = facets_.size();
    const bool hasProp = in_.NumProp() > 0;
    for_each_n(policy, countAt(0), order.size(), [&](int i) {
      const int tri = order[i] / 3;
      const int to = numOld + i;
      mat3 corner;
      for (int j : {0, 1, 2}) {
        const int e = 3 * tri + j;
        corner[j] = InputCorner(e);
        const int v = restVert_[in_.halfedge_.Start(e)];
        out.halfedge_.Set(newHalfedge(e), v, newHalfedge(in_.halfedge_.Pair(e)),
                          v);
      }
      const auto n = ExactNormal(corner);
      out.faceNormal_[to] =
          la::normalize(vec3(ToDouble(n.x), ToDouble(n.y), ToDouble(n.z)) *
                        (grid_.x / grid_));
      const int id = numFacet + tri;
      out.meshRelation_.triRef[to] = {0, 0, hasProp ? id : -1, id};
    });
    for (const auto& e : open) {
      const int to = newHalfedge(e.second);
      if (e.first < 0 || to < 0) {
        hasFailed_ = true;
        return;
      }
      out.halfedge_.SetPair(e.first, to);
      out.halfedge_.SetPair(to, e.first);
    }
  }

  // The triangle of the input that a triID of the result stands for.
  int SourceTri(int id) const {
    const int numFacet = facets_.size();
    return id < numFacet ? sources_[id].tri : id - numFacet;
  }

  // -------------------------------------------------------------- Parallel

  // Runs f(begin, end, part) for chunks of n items and returns the parts. The
  // chunks don't depend on the number of threads.
  template <typename Part, typename F>
  std::vector<Part> InChunks(size_t n, size_t size, F f) const {
    std::vector<Part> parts((n + size - 1) / size);
    ForParts(parts.size(), [&](size_t i) {
      f(i * size, std::min(n, (i + 1) * size), parts[i]);
    });
    return parts;
  }

  void ForParts(size_t num, FunctionRef<void(size_t)> f) const {
    for_each_n(autoPolicy(num, 1), countAt(0_uz), num, ctx_, f);
  }

  // Appends the list of each part to all, after changing each item for its new
  // place. Returns where they start.
  template <typename T, typename Part, typename Get, typename Change>
  static std::vector<int> Join(Vec<T>& all, const std::vector<Part>& parts,
                               Get get, Change change) {
    std::vector<int> start = {static_cast<int>(all.size())};
    for (const Part& part : parts)
      start.push_back(start.back() + std::invoke(get, part).size());
    all.resize_nofill(start.back());
    for_each_n(autoPolicy(all.size() - start[0]), countAt(0_uz), parts.size(),
               [&](size_t i) {
                 int next = start[i];
                 for (const T& item : std::invoke(get, parts[i]))
                   all[next++] = change(item, i);
               });
    return start;
  }

  template <typename T>
  static void Join(Vec<T>& all, const std::vector<std::vector<T>>& parts) {
    const auto same = [](const auto& x, size_t = 0) -> auto& { return x; };
    Join(all, parts, same, same);
  }

  // Runs f(i, added) for each i < n and appends everything that was added, as
  // if they had run one after the other.
  void AddAll(size_t n, size_t chunkSize, FunctionRef<void(size_t, Added&)> f) {
    const auto parts = InChunks<Added>(
        n, chunkSize, [&f](size_t begin, size_t end, Added& added) {
          for (size_t i = begin; i < end; ++i) f(i, added);
        });
    if (IsCancelled(ctx_)) return;
    const int numPoint = points_.size();
    const int numSeg = segs_.size();
    const auto pointStart = Join(points_, parts, &Added::points,
                                 [](const Point& p, size_t) { return p; });
    const auto point = [&](int p, size_t part) {
      return p < numPoint ? p : p - numPoint + pointStart[part];
    };
    const auto segStart =
        Join(segs_, parts, &Added::segs, [&](const Segment& s, size_t i) {
          return Segment{point(s.p0, i), point(s.p1, i), s.f, s.g};
        });
    const auto seg = [&](int s, size_t part) {
      return s < numSeg ? s : s - numSeg + segStart[part];
    };
    Join(refs_, parts, &Added::refs, [&](const Ref& r, size_t i) {
      return Ref{r.facet, seg(r.seg, i), point(r.p0, i), point(r.p1, i), r.cut};
    });
    Join(inserts_, parts, &Added::inserts, [&](const IntPair& p, size_t i) {
      return std::make_pair(seg(p.first, i), point(p.second, i));
    });
    Join(equal_, parts, &Added::equal, [&](const IntPair& p, size_t i) {
      return std::make_pair(point(p.first, i), point(p.second, i));
    });
  }

  int Store(const Point& p, Added& added) const {
    added.points.push_back(p);
    return points_.size() + added.points.size() - 1;
  }

  const Point& GetPoint(int p, const Added& added) const {
    const int num = points_.size();
    return p < num ? points_[p] : added.points[p - num];
  }

  void Insert(int facet, int edge, int point, Added& added) const {
    if (edge >= 0 && edge < kCorner)
      added.inserts.push_back({facets_[facet].seg[edge], point});
  }

  static void Touch(int facet, int point, Added& added) {
    added.refs.push_back({facet, -1, point, point, -1});
  }

  // Remember that two points are the same.
  static void Unite(int p, int q, Added& added) {
    if (p != q) added.equal.push_back({p, q});
  }

  // ---------------------------------------------------------------- Facets

  // Numbers different keys in the order they first occur, and returns the
  // number of each key. Calls add for those that are new.
  static Vec<int> Number(const Vec<Key>& key, FunctionRef<void(int)> add) {
    Vec<int> id = FirstEqual(key);
    int num = 0;
    for (int i = 0; i < static_cast<int>(id.size()); ++i) {
      if (id[i] == i) {
        add(i);
        id[i] = num++;
      } else {
        id[i] = id[id[i]];
      }
    }
    return id;
  }

  // Adds a polygon unless it has no area.
  static void AddOutline(const Outline& p, std::vector<Outline>& list) {
    const auto n = Normal(p);
    if (Sign(n.x) || Sign(n.y) || Sign(n.z)) list.push_back(p);
  }

  static Vec3<Int<2>> Normal(const Outline& p) {
    return Cross(ToInt(p.corner[1] - p.corner[0]),
                 ToInt(p.corner[2] - p.corner[0]));
  }

  // A way for each vert that moves the planes around it outward by one. Where
  // that can't be all of them, it is those of flat faces with several
  // triangles, since their parts would cross each other if they tilt.
  static Vec<vec3> Outward(const Impl& in, int& numTilted) {
    const auto isSame = [&](int tri0, int tri1) {
      return la::dot(in.faceNormal_[tri0], in.faceNormal_[tri1]) > 1 - 1e-9;
    };
    Vec<char> isFlat(in.NumTri(), false);
    for (size_t e = 0; e < in.halfedge_.size(); ++e)
      if (isSame(e / 3, in.halfedge_.Pair(e) / 3)) isFlat[e / 3] = true;
    std::vector<std::vector<Target>> planes(in.NumVert());
    for (size_t e = 0; e < in.halfedge_.size(); ++e) {
      const vec3 n = in.faceNormal_[e / 3];
      planes[in.halfedge_.Start(e)].push_back({n, n, isFlat[e / 3] ? 1 : 1e-3});
    }
    Vec<vec3> out(in.NumVert());
    numTilted = 0;
    for (size_t v = 0; v < in.NumVert(); ++v) {
      // Not too far at sharp corners.
      constexpr double kMax = 4;
      for (const double minAngle : {1e-3, 0.3}) {
        ToPlanes to = {in.vertNormal_[v], {}};
        to.Go(planes[v], minAngle);
        out[v] = to.pos;
        if (la::length(out[v]) <= kMax) break;
      }
      if (!(la::length(out[v]) <= kMax)) out[v] = in.vertNormal_[v];
      for (const Target& plane : planes[v])
        numTilted += std::abs(la::dot(plane.normal, out[v]) - 1) > 1e-6;
    }
    return out;
  }

  // Makes a facet of each polygon, but only one of equal ones.
  void SetFacets(const Vec<Outline>& polygon) {
    const size_t num = polygon.size();
    const auto policy = autoPolicy(num, 1e3);
    // Triangles repeat their first corner and edge to fill the fourth place.
    Vec<Key> pos(4 * num);
    for_each_n(policy, countAt(0_uz), num, [&](size_t i) {
      for (int j : {0, 1, 2, 3}) {
        const vec3& v = polygon[i].corner[j < polygon[i].n ? j : 0];
        for (int k : {0, 1, 2}) pos[4 * i + j][k] = static_cast<int64_t>(v[k]);
      }
    });
    const Vec<int> vert = Number(pos, [&](int i) {
      Point p;
      p.pos = ToApprox(polygon[i / 4].corner[i % 4]);
      p.a = polygon[i / 4].verts[i % 4][0];
      p.b = polygon[i / 4].verts[i % 4][1];
      points_.push_back(p);
    });
    pos.clear();
    Vec<Key> ends(4 * num), key(num);
    for_each_n(policy, countAt(0_uz), num, [&](size_t i) {
      const int n = polygon[i].n;
      const int* v = &vert[4 * i];
      for (int j : {0, 1, 2, 3}) {
        const int k = j < n ? j : 0;
        const auto end = std::minmax(v[k], v[(k + 1) % n]);
        ends[4 * i + j] = {end.first, end.second, 0};
      }
      const int first = std::min_element(v, v + n) - v;
      const auto corner = [&](int j) { return int64_t(v[(first + j) % n]); };
      key[i] = {corner(0), corner(1), corner(2) << 32 | (n == 4) * corner(3)};
    });
    const Vec<int> seg = Number(ends, [&](int i) {
      segs_.push_back(
          {static_cast<int>(ends[i][0]), static_cast<int>(ends[i][1])});
    });
    ends.clear();
    std::vector<int> keep;
    const Vec<int> id = Number(key, [&](int i) { keep.push_back(i); });
    key.clear();
    count_.resize(0);
    count_.resize(keep.size(), 0);
    for (const int i : id) ++count_[i];
    facets_.resize_nofill(keep.size());
    planes_.resize_nofill(keep.size());
    sources_.resize_nofill(keep.size());
    for_each_n(policy, countAt(0_uz), keep.size(), [&](size_t i) {
      const Outline& p = polygon[keep[i]];
      sources_[i] = p.source;
      facets_[i].n = p.n;
      for (int j : {0, 1, 2, 3}) {
        facets_[i].vert[j] = vert[4 * keep[i] + j];
        facets_[i].seg[j] = seg[4 * keep[i] + j];
      }
      Plane& plane = planes_[i];
      plane.exactN = Normal(p);
      plane.exactD = Dot(plane.exactN, ToInt(p.corner[0]));
      plane.n = {Rounded(plane.exactN.x), Rounded(plane.exactN.y),
                 Rounded(plane.exactN.z)};
      plane.origin = ToApprox(p.corner[0]);
    });
  }

  // ------------------------------------------------------------ Predicates

  // Ids past the facets are planes through edge i % 4 of facet i / 4, positive
  // on the facet's side and never parallel to it.
  int BorderPlane(int facet, int edge) const {
    return facets_.size() + 4 * facet + edge;
  }

  const Plane& GetPlane(int id, Plane& border) const {
    if (id < static_cast<int>(facets_.size())) return planes_[id];
    id -= facets_.size();
    const Facet& f = facets_[id / 4];
    const vec3 p = Value(points_[f.vert[id % 4]].pos);
    const vec3 q = Value(points_[f.vert[(id % 4 + 1) % f.n]].pos);
    const vec3 n = Value(planes_[id / 4].n);
    const int axis = MaxAxis(n);
    vec3 up(0.0);
    up[axis] = n[axis] > 0 ? 1 : -1;
    const vec3 m = la::cross(up, q - p);
    border.n = ToApprox(m);
    border.origin = ToApprox(p);
    border.exactN = Resize<2>(ToInt(m));
    border.exactD = Int<3>(Dot(ToInt(m), ToInt(p)));
    return border;
  }

  Homogeneous Exact(const Point& p) const {
    Homogeneous h;
    if (p.kind == Point::kSum) {
      h.x = Resize<6>(ToInt(Value(p.pos)));
      h.w = Int<6>(int64_t(1));
      return h;
    }
    Plane s0, s1, s2;
    const Plane& P = GetPlane(p.c, s0);
    if (p.kind == Point::kEdge) {
      const vec3 a = Value(points_[p.a].pos);
      const auto start = ToInt(a);
      const auto dir = ToInt(Value(points_[p.b].pos) - a);
      const auto num = P.exactD - Dot(P.exactN, start);
      const auto den = Dot(P.exactN, dir);
      const auto along = [&](const Int<1>& s, const Int<1>& d) {
        return Int<6>(s * den + d * num);
      };
      h.x = {along(start.x, dir.x), along(start.y, dir.y),
             along(start.z, dir.z)};
      h.w = Int<6>(den);
    } else {
      const Plane& Q = GetPlane(p.a, s1);
      const Plane& R = GetPlane(p.b, s2);
      const auto qr = Cross(Q.exactN, R.exactN);
      const auto rp = Cross(R.exactN, P.exactN);
      const auto pq = Cross(P.exactN, Q.exactN);
      const auto x = [&](const Int<4>& u, const Int<4>& v, const Int<4>& w) {
        return Int<6>(P.exactD * u + Q.exactD * v + R.exactD * w);
      };
      h.x = {x(qr.x, rp.x, pq.x), x(qr.y, rp.y, pq.y), x(qr.z, rp.z, pq.z)};
      h.w = Int<6>(Dot(P.exactN, qr));
    }
    if (h.w.IsNegative()) {
      const Int<6> zero(int64_t(0));
      h.w = zero - h.w;
      h.x = {zero - h.x.x, zero - h.x.y, zero - h.x.z};
    }
    return h;
  }

  // Replace a position that is worse than a few grid steps.
  void Refine(Point& p) const {
    constexpr double maxError = 64;
    if (p.pos.x.e < maxError && p.pos.y.e < maxError && p.pos.z.e < maxError)
      return;
    const Homogeneous h = Exact(p);
    const Approx w = Rounded(h.w);
    p.pos = {Rounded(h.x.x) / w, Rounded(h.x.y) / w, Rounded(h.x.z) / w};
  }

  Point EdgePoint(int p0, int p1, int plane) const {
    Point p;
    p.kind = Point::kEdge;
    std::tie(p.a, p.b) = std::minmax(p0, p1);
    p.c = plane;
    Plane s;
    const Plane& P = GetPlane(plane, s);
    const Vec3<Approx>& start = points_[p.a].pos;
    const auto dir = points_[p.b].pos - start;
    const Approx t = Dot(P.n, P.origin - start) / Dot(P.n, dir);
    p.pos = start + Vec3<Approx>{dir.x * t, dir.y * t, dir.z * t};
    Refine(p);
    return p;
  }

  Point PlanePoint(int p0, int p1, int p2) const {
    if (p0 > p1) std::swap(p0, p1);
    if (p1 > p2) std::swap(p1, p2);
    if (p0 > p1) std::swap(p0, p1);
    Point p;
    p.kind = Point::kPlanes;
    p.a = p0;
    p.b = p1;
    p.c = p2;
    Plane s0, s1, s2;
    const Plane& P = GetPlane(p0, s0);
    const Plane& Q = GetPlane(p1, s1);
    const Plane& R = GetPlane(p2, s2);
    const Approx q = Dot(Q.n, Q.origin - P.origin);
    const Approx r = Dot(R.n, R.origin - P.origin);
    const auto rp = Cross(R.n, P.n);
    const auto pq = Cross(P.n, Q.n);
    const Approx w = Dot(R.n, pq);
    p.pos = P.origin + Vec3<Approx>{(q * rp.x + r * pq.x) / w,
                                    (q * rp.y + r * pq.y) / w,
                                    (q * rp.z + r * pq.z) / w};
    Refine(p);
    return p;
  }

  static bool SameRecipe(const Point& p, const Point& q) {
    return p.kind != Point::kSum && p.kind == q.kind && p.a == q.a &&
           p.b == q.b && p.c == q.c;
  }

  // Sign of the distance from the plane to the point.
  int Side(int plane, int point) const {
    const Point& p = points_[point];
    Plane s;
    const Plane& P = GetPlane(plane, s);
    const int sign = Sign(Dot(P.n, p.pos - P.origin));
    if (sign != 0) return sign;
    if (p.kind == Point::kSum)
      return Sign(Dot(P.exactN, ToInt(Value(p.pos))) - P.exactD);
    if (p.kind == Point::kEdge && p.c == plane) return 0;
    const Homogeneous h = Exact(p);
    return Sign(Int<9>(Dot(P.exactN, h.x)) - P.exactD * h.w);
  }

  // Sign of p - q along an axis.
  int Compare(int p, int q, int axis) const {
    return p == q ? 0 : Compare(points_[p], points_[q], axis);
  }

  int Compare(const Point& P, const Point& Q, int axis) const {
    const int sign = Sign(P.pos[axis] - Q.pos[axis]);
    if (sign != 0 || SameRecipe(P, Q)) return sign;
    return Compare(Exact(P), Exact(Q), axis);
  }

  static int Compare(const Homogeneous& p, const Homogeneous& q, int axis) {
    return Sign(p.x[axis] * q.w - q.x[axis] * p.w);
  }

  // The direction of a segment from its first point to the last.
  Vec3<Approx> Direction(const Segment& s) const {
    if (s.f < 0) return points_[s.p1].pos - points_[s.p0].pos;
    return Cross(planes_[s.f].n, planes_[s.g].n);
  }

  Vec3<Int<4>> ExactDirection(const Segment& s) const {
    if (s.f < 0)
      return Resize<4>(
          ToInt(Value(points_[s.p1].pos) - Value(points_[s.p0].pos)));
    return Cross(planes_[s.f].exactN, planes_[s.g].exactN);
  }

  // The axis to sort the points of a segment by, and its direction along it.
  // Its points can be too close to each other to tell.
  int MainAxis(const Segment& s, int& flip) const {
    const auto approx = Direction(s);
    int axis = MaxAxis(Value(approx));
    int sign = Sign(approx[axis]);
    if (sign == 0) {
      const auto exact = ExactDirection(s);
      axis = MaxAxis({ToDouble(exact.x), ToDouble(exact.y), ToDouble(exact.z)});
      sign = Sign(exact[axis]);
    }
    flip = sign;
    return axis;
  }

  // ---------------------------------------------------------- Intersections

  // The points where a facet's border meets another facet's plane.
  struct Chord {
    int size = 0;
    int along = kInside;   // The edge it runs along, if any.
    int id[2] = {-1, -1};  // Not stored yet if negative.
    Point point[2];
    int edge[2];  // or kCorner
  };

  Chord GetChord(int facet, const std::array<int, 4>& side, int plane) const {
    const Facet& f = facets_[facet];
    Chord c;
    int corner[2] = {-1, -1};
    for (int i = 0; i < f.n; ++i) {
      const int j = (i + 1) % f.n;
      if (side[i] == 0) {
        corner[c.size] = i;
        c.id[c.size] = f.vert[i];
        c.point[c.size] = points_[f.vert[i]];
        c.edge[c.size++] = kCorner;
      } else if (side[i] * side[j] < 0) {
        c.point[c.size] = EdgePoint(f.vert[i], f.vert[j], plane);
        c.edge[c.size++] = i;
      }
    }
    if (corner[1] >= 0) {
      if (corner[1] == corner[0] + 1) c.along = corner[0];
      if (corner[0] == 0 && corner[1] == f.n - 1) c.along = corner[1];
    }
    if (c.size == 1) {
      c.id[1] = c.id[0];
      c.point[1] = c.point[0];
      c.edge[1] = c.edge[0];
    }
    return c;
  }

  virtual void CrossPair(int f, int g, Added& added) const {
    const int id[2] = {f, g};
    std::array<int, 4> side[2];
    for (int k : {0, 1}) {
      const Facet& F = facets_[id[k]];
      const Facet& G = facets_[id[1 - k]];
      int numPos = 0, numNeg = 0;
      for (int i = 0; i < G.n; ++i) {
        const bool isShared = std::find(F.vert.begin(), F.vert.begin() + F.n,
                                        G.vert[i]) != F.vert.begin() + F.n;
        const int s = isShared ? 0 : Side(id[k], G.vert[i]);
        side[1 - k][i] = s;
        numPos += s > 0;
        numNeg += s < 0;
      }
      if (numPos == G.n || numNeg == G.n) return;
      if (numPos + numNeg == 0) {
        CrossCoplanar(f, g, added);
        return;
      }
    }
    Chord c[2] = {GetChord(f, side[0], g), GetChord(g, side[1], f)};
    // The usual neighbors.
    if (c[0].along >= 0 && c[1].along >= 0 &&
        facets_[f].seg[c[0].along] == facets_[g].seg[c[1].along])
      return;
    if (c[0].size == 1 && c[1].size == 1 && c[0].id[0] == c[1].id[0]) return;

    Segment s = {-1, -1, f, g};
    int flip;
    const int axis = MainAxis(s, flip);
    const auto compare = [&](int k, int end, int k1, int end1) {
      if (c[k].id[end] >= 0 && c[k].id[end] == c[k1].id[end1]) return 0;
      return flip * Compare(c[k].point[end], c[k1].point[end1], axis);
    };
    for (int k : {0, 1})
      if (c[k].size == 2 && compare(k, 0, k, 1) > 0) {
        std::swap(c[k].id[0], c[k].id[1]);
        std::swap(c[k].point[0], c[k].point[1]);
        std::swap(c[k].edge[0], c[k].edge[1]);
      }
    // The overlap runs from the last start to the first end.
    const int order[2] = {compare(0, 0, 1, 0), -compare(0, 1, 1, 1)};
    const int last[2] = {order[0] >= 0 ? 0 : 1, order[1] >= 0 ? 0 : 1};
    const int length = compare(last[1], 1, last[0], 0);
    if (length < 0) return;
    const auto store = [&](int k, int end) {
      int& id = c[k].id[end];
      if (id < 0) id = Store(c[k].point[end], added);
      return id;
    };
    int point[2];
    int edge[2][2];  // end, facet
    for (int end : {0, 1}) {
      point[end] = store(last[end], end);
      if (order[end] == 0) Unite(point[end], store(1, end), added);
      edge[end][0] = order[end] >= 0 ? c[0].edge[end] : c[0].along;
      edge[end][1] = order[end] <= 0 ? c[1].edge[end] : c[1].along;
    }
    if (length == 0) {
      Unite(point[0], point[1], added);
      for (int k : {0, 1}) {
        // One of the two ends knows which edge it is.
        const int e = edge[0][k] != c[k].along ? edge[0][k] : edge[1][k];
        Insert(id[k], e, point[0], added);
        if (e != kCorner) Touch(id[k], point[0], added);
      }
      return;
    }
    for (int end : {0, 1})
      for (int k : {0, 1}) Insert(id[k], edge[end][k], point[end], added);
    s.p0 = point[0];
    s.p1 = point[1];
    const int seg = segs_.size() + added.segs.size();
    added.segs.push_back(s);
    added.refs.push_back({f, seg, s.p0, s.p1, g});
    added.refs.push_back({g, seg, s.p0, s.p1, f});
  }

  // Coplanar facets on both sides of the line of edge i of F, of which corners
  // are on that line if side is 0.
  void TouchCoplanar(int f, int i, int g, const int side[4],
                     Added& added) const {
    const Facet& F = facets_[f];
    const Facet& G = facets_[g];
    const int end[2] = {F.vert[i], F.vert[(i + 1) % F.n]};
    const auto insert = [&](int facet, int edge, int p, int q0, int q1) {
      if (p == q0 || p == q1) return;
      const int axis = MaxAxis(Value(points_[q1].pos - points_[q0].pos));
      if (Compare(p, q0, axis) == Compare(p, q1, axis)) return;
      Insert(facet, edge, p, added);
      Touch(facet, p, added);
    };
    for (int j = 0; j < G.n; ++j) {
      if (side[j] != 0) continue;
      insert(f, i, G.vert[j], end[0], end[1]);
      const int j1 = (j + 1) % G.n;
      if (side[j1] == 0)
        for (int p : end) insert(g, j, p, G.vert[j], G.vert[j1]);
    }
  }

  void CrossCoplanar(int f, int g, Added& added) const {
    const int id[2] = {f, g};
    // side[k][i][j]: of corner j of the other facet to edge i of facet k.
    int side[2][4][4];
    for (int k : {0, 1}) {
      const Facet& F = facets_[id[k]];
      const Facet& G = facets_[id[1 - k]];
      for (int i = 0; i < F.n; ++i) {
        bool isApart = true;
        bool isOver = false;
        for (int j = 0; j < G.n; ++j) {
          const bool isShared =
              G.vert[j] == F.vert[i] || G.vert[j] == F.vert[(i + 1) % F.n];
          side[k][i][j] = isShared ? 0 : Side(BorderPlane(id[k], i), G.vert[j]);
          isApart &= side[k][i][j] < 0;
          isOver |= side[k][i][j] > 0;
        }
        if (isApart) return;
        if (!isOver) {
          TouchCoplanar(id[k], i, id[1 - k], side[k][i], added);
          return;
        }
      }
    }
    int cross[4][4];
    for (auto& row : cross) std::fill(row, row + 4, -1);
    // Edge i of f with edge j of g, where they are known to cross.
    const auto crossing = [&](int i, int j) {
      if (cross[i][j] < 0)
        cross[i][j] = Store(EdgePoint(facets_[f].vert[i],
                                      facets_[f].vert[(i + 1) % facets_[f].n],
                                      BorderPlane(g, j)),
                            added);
      return cross[i][j];
    };
    const auto compare = [&](int p, int q, int axis) {
      return p == q ? 0 : Compare(GetPoint(p, added), GetPoint(q, added), axis);
    };
    for (int k : {0, 1}) {
      // Clip the edges of G to F.
      const Facet F = facets_[id[k]];
      const Facet G = facets_[id[1 - k]];
      for (int j = 0; j < G.n; ++j) {
        const int j1 = (j + 1) % G.n;
        const vec3 dir =
            Value(points_[G.vert[j1]].pos - points_[G.vert[j]].pos);
        const int axis = MaxAxis(dir);
        const int flip = dir[axis] > 0 ? 1 : -1;
        int point[2] = {G.vert[j], G.vert[j1]};
        int edgeF[2] = {kInside, kInside};
        bool isCorner[2] = {true, true};  // of G
        bool isOut = false;
        for (int i = 0; i < F.n; ++i) {
          const int s[2] = {side[k][i][j], side[k][i][j1]};
          if (s[0] < 0 && s[1] < 0) isOut = true;
          for (int end : {0, 1})
            if (s[end] == 0 && isCorner[end])
              edgeF[end] = edgeF[end] == kInside ? i : kCorner;
        }
        if (isOut) continue;
        for (int i = 0; i < F.n && !isOut; ++i) {
          const int s[2] = {side[k][i][j], side[k][i][j1]};
          for (int end : {0, 1}) {
            if (s[end] >= 0) continue;
            // This end is outside: move it to where the edge enters.
            int p, e;
            if (s[1 - end] == 0) {
              p = G.vert[end == 0 ? j1 : j];
              e = -2;  // Already known from the other end.
            } else {
              const int i1 = (i + 1) % F.n;
              if (side[1 - k][j][i] == 0) {
                p = F.vert[i];
                e = kCorner;
              } else if (side[1 - k][j][i1] == 0) {
                p = F.vert[i1];
                e = kCorner;
              } else {
                p = k == 0 ? crossing(i, j) : crossing(j, i);
                e = i;
              }
            }
            const int order =
                flip * compare(p, point[end], axis) * (end == 0 ? 1 : -1);
            if (order == 0) Unite(p, point[end], added);
            // Prefer the corner if there is a tie.
            if (order > 0 || (order == 0 && e == kCorner)) {
              point[end] = p;
              edgeF[end] = e;
              isCorner[end] = e == -2;
            }
          }
        }
        const int length = flip * compare(point[1], point[0], axis);
        if (length < 0) continue;
        if (length == 0) Unite(point[0], point[1], added);
        for (int end : {0, 1}) {
          if (edgeF[end] == -2) {
            // The far end of this edge, where it touches F.
            const int corner = point[end] == G.vert[j] ? j : j1;
            edgeF[end] = kInside;
            for (int i = 0; i < F.n; ++i)
              if (side[k][i][corner] == 0)
                edgeF[end] = edgeF[end] == kInside ? i : kCorner;
          }
          Insert(id[k], edgeF[end], point[end], added);
          if (!isCorner[end]) added.inserts.push_back({G.seg[j], point[end]});
        }
        if (length == 0) {
          Touch(id[k], point[0], added);
          continue;
        }
        if (segs_[G.seg[j]].p0 != G.vert[j]) std::swap(point[0], point[1]);
        added.refs.push_back(
            {id[k], G.seg[j], point[0], point[1], BorderPlane(id[1 - k], j)});
      }
    }
  }

  Box FacetBox(int f) const {
    Box box;
    for (int i = 0; i < facets_[f].n; ++i)
      box.Union(Value(points_[facets_[f].vert[i]].pos));
    return box;
  }

  int WidestAxis(int f) const {
    const vec3 size = FacetBox(f).Size();
    return size.x >= size.y && size.x >= size.z ? 0 : size.y >= size.z ? 1 : 2;
  }

  void SortFacets() {
    const size_t n = facets_.size();
    const auto policy = autoPolicy(n, 1e3);
    Vec<Box> box(n);
    for_each_n(policy, countAt(0_uz), n,
               [&](size_t i) { box[i] = FacetBox(i); });
    Box all;
    for (const Box& b : box) all = all.Union(b);
    Vec<IntPair> order(n);
    for_each_n(policy, countAt(0_uz), n, [&](size_t i) {
      order[i] = {static_cast<int>(Collider::MortonCode(box[i].Center(), all)),
                  static_cast<int>(i)};
    });
    manifold::stable_sort(order.begin(), order.end());
    Vec<Box> leafBox(n);
    Vec<uint32_t> morton(n);
    order_.resize_nofill(n);
    for_each_n(policy, countAt(0_uz), n, [&](size_t i) {
      leafBox[i] = box[order[i].second];
      morton[i] = order[i].first;
      order_[i] = order[i].second;
    });
    collider_ = Collider(leafBox, morton);
  }

  // Calls f with each i for which facet order_[i] is near a facet.
  void ForNearFacet(int facet, FunctionRef<void(int)> f) const {
    Box query = FacetBox(facet);
    query.min -= margin_;
    query.max += margin_;
    ForNear(collider_, query, f);
  }

  // Whether one facet is in the first half of them and the other one isn't.
  bool AreApart(size_t f, size_t g) const {
    return (f < facets_.size() / 2) != (g < facets_.size() / 2);
  }

  // The mean number of facets near a facet, from a sample of them, and of those
  // in the other half.
  vec2 CountNear() const {
    const size_t n = order_.size(), step = 1 + n / 1024;
    Vec<vec2> num((n + step - 1) / step, vec2(0.0));
    for_each_n(autoPolicy(num.size(), 64), countAt(0_uz), num.size(),
               [&](size_t i) {
                 ForNearFacet(i * step, [&](int j) {
                   num[i] += vec2(1, AreApart(i * step, order_[j]));
                 });
               });
    return std::accumulate(num.begin(), num.end(), vec2(0.0)) /
           static_cast<double>(num.size());
  }

  // The number of cuts by facets in the other half.
  size_t CountApart() const {
    const int n = facets_.size();
    return std::count_if(refs_.begin(), refs_.end(), [&](const Ref& r) {
      // The plane is that of a facet or of one of its borders.
      return r.cut >= 0 &&
             AreApart(r.facet, r.cut < n ? r.cut : (r.cut - n) / 4);
    });
  }

  void CrossFacets() {
    AddAll(facets_.size(), 32, [&](size_t i, Added& added) {
      if (facets_[order_[i]].n == 0) return;
      ForNearFacet(order_[i], [&](int j) {
        if (static_cast<int>(i) < j && facets_[order_[j]].n > 0)
          CrossPair(order_[i], order_[j], added);
      });
    });
  }

  // Split a facet's segments where they meet each other.
  void CrossRefs(const Ref& s, const Ref& t, Added& added) const {
    const auto same = [&](int p, int q) {
      return p == q || SameRecipe(points_[p], points_[q]);
    };
    const Ref* ref[2] = {&s, &t};
    int side[2][2];  // of each end of ref k to the other one's cut
    bool isShared[2][2];
    for (int k : {0, 1}) {
      const Ref& other = *ref[1 - k];
      const int p[2] = {ref[k]->p0, ref[k]->p1};
      for (int end : {0, 1}) {
        isShared[k][end] = same(p[end], other.p0) || same(p[end], other.p1);
        side[k][end] = isShared[k][end] ? 0
                       : other.seg < 0  ? 0
                                        : Side(other.cut, p[end]);
      }
      if (side[k][0] * side[k][1] > 0) return;
    }
    if (side[0][0] * side[0][1] < 0 && side[1][0] * side[1][1] < 0) {
      const int p = Store(PlanePoint(s.facet, s.cut, t.cut), added);
      added.inserts.push_back({s.seg, p});
      added.inserts.push_back({t.seg, p});
      return;
    }
    for (int k : {0, 1}) {
      // Ends of ref k on the other one.
      const Ref& other = *ref[1 - k];
      const int p[2] = {ref[k]->p0, ref[k]->p1};
      const int q[2] = {other.p0, other.p1};
      int flip;
      const int axis = other.seg < 0 ? 0 : MainAxis(segs_[other.seg], flip);
      for (int end : {0, 1}) {
        if (side[k][end] != 0) continue;
        if (isShared[k][end]) {
          Unite(p[end], q[same(p[end], q[0]) ? 0 : 1], added);
          continue;
        }
        if (other.seg < 0) continue;
        const int c0 = Compare(p[end], q[0], axis);
        const int c1 = Compare(p[end], q[1], axis);
        if (c0 == 0) {
          Unite(p[end], q[0], added);
        } else if (c1 == 0) {
          Unite(p[end], q[1], added);
        } else if (c0 != c1) {
          added.inserts.push_back({other.seg, p[end]});
        }
      }
    }
  }

  void CrossSegments() {
    Vec<IntPair> order(refs_.size());
    for_each_n(
        autoPolicy(order.size()), countAt(0_uz), order.size(),
        [&](size_t i) { order[i] = {refs_[i].facet, static_cast<int>(i)}; });
    manifold::stable_sort(order.begin(), order.end());
    const Vec<Ref> unsorted = std::move(refs_);
    refs_.resize_nofill(order.size());
    for_each_n(autoPolicy(order.size()), countAt(0_uz), order.size(),
               [&](size_t i) { refs_[i] = unsorted[order[i].second]; });
    Vec<Box> box(refs_.size());
    for_each_n(
        autoPolicy(box.size()), countAt(0_uz), box.size(), [&](size_t i) {
          const auto& p = points_[refs_[i].p0].pos;
          const auto& q = points_[refs_[i].p1].pos;
          const double e =
              2 * std::max({p.x.e, p.y.e, p.z.e, q.x.e, q.y.e, q.z.e, 1.0});
          box[i] = Box(Value(p), Value(q));
          box[i].min -= vec3(e);
          box[i].max += vec3(e);
        });
    // Sort those of each facet along its widest axis. Then each one only has to
    // be compared with the next ones, up to the first that starts behind it.
    Vec<int> sorted(refs_.size());
    for_each_n(autoPolicy(sorted.size()), countAt(0_uz), sorted.size(),
               [&](size_t begin) {
                 const int f = refs_[begin].facet;
                 if (begin > 0 && refs_[begin - 1].facet == f) return;
                 size_t end = begin;
                 for (; end < refs_.size() && refs_[end].facet == f; ++end)
                   sorted[end] = end;
                 const int axis = WidestAxis(f);
                 SortBy(&sorted[begin], &sorted[begin] + (end - begin),
                        [&](int i, int j) {
                          const double a = box[i].min[axis];
                          const double b = box[j].min[axis];
                          return a != b ? a < b : i < j;
                        });
               });
    AddAll(refs_.size(), 64, [&](size_t k, Added& added) {
      const int i = sorted[k];
      const int f = refs_[i].facet;
      const int axis = WidestAxis(f);
      for (size_t l = k + 1; l < refs_.size() && refs_[l].facet == f; ++l) {
        const int j = sorted[l];
        if (box[j].min[axis] > box[i].max[axis]) break;
        if (box[i].DoesOverlap(box[j]))
          CrossRefs(refs_[std::min(i, j)], refs_[std::max(i, j)], added);
      }
    });
  }

  // ------------------------------------------------------------ Arrangement

  // Sorts the points on each segment and finds out which are the same.
  void SplitSegments() {
    manifold::stable_sort(inserts_.begin(), inserts_.end());
    const size_t num = segs_.size();
    const auto policy = autoPolicy(num, 1e3);
    chain_.resize_nofill(2 * num + inserts_.size());
    chainStart_.resize_nofill(num + 1);
    chainEnd_.resize_nofill(num);
    for (size_t seg = 0, i = 0; seg <= num; ++seg) {
      while (i < inserts_.size() && inserts_[i].first < static_cast<int>(seg))
        ++i;
      chainStart_[seg] = 2 * seg + i;
    }
    DisjointSets sets(points_.size());
    for_each(autoPolicy(equal_.size()), equal_.begin(), equal_.end(),
             [&](const IntPair& e) { sets.unite(e.first, e.second); });
    for_each_n(policy, countAt(0_uz), num, [&](size_t seg) {
      const Segment& s = segs_[seg];
      int* const begin = chain_.data() + chainStart_[seg];
      int* end = begin;
      *end++ = s.p0;
      *end++ = s.p1;
      for (size_t i = chainStart_[seg] - 2 * seg;
           i < chainStart_[seg + 1] - 2 * (seg + 1); ++i)
        if (end[-1] != inserts_[i].second) *end++ = inserts_[i].second;
      if (end - begin > 2) {
        for (int* p = begin; p < end; ++p) *p = sets.find(*p);
        SortBy(begin, end, [](int p, int q) { return p < q; });
        end = std::unique(begin, end);
        int flip;
        const int axis = MainAxis(s, flip);
        // Points that are almost the same are compared often, and it takes
        // longer to find an exact point than to compare it.
        std::map<int, Homogeneous> exact;
        const auto exactly = [&](int p) -> const Homogeneous& {
          const auto it = exact.find(p);
          return it != exact.end()
                     ? it->second
                     : exact.emplace(p, Exact(points_[p])).first->second;
        };
        // It takes the exact numbers to see that points are equal, so remember
        // it.
        const auto compare = [&](int p, int q) {
          const Point &P = points_[p], &Q = points_[q];
          int sign = Sign(P.pos[axis] - Q.pos[axis]);
          if (sign != 0 || sets.find(p) == sets.find(q)) return sign;
          if (!SameRecipe(P, Q)) sign = Compare(exactly(p), exactly(q), axis);
          if (sign == 0) sets.unite(p, q);
          return sign;
        };
        SortBy(begin, end,
               [&](int p, int q) { return flip * compare(p, q) < 0; });
        for (int* p = begin + 1; p < end; ++p) compare(p[-1], p[0]);
      }
      chainEnd_[seg] = end - chain_.data();
    });
    // Keep the lowest, since sums are exact and come first.
    same_.resize_nofill(points_.size());
    Vec<int> lowest(points_.size(), -1);
    for (size_t p = 0; p < points_.size(); ++p) {
      int& low = lowest[sets.find(p)];
      if (low < 0) low = p;
      same_[p] = low;
    }
    for_each_n(policy, countAt(0_uz), num, [&](size_t seg) {
      int* const begin = chain_.data() + chainStart_[seg];
      int* const end = chain_.data() + chainEnd_[seg];
      for (int* p = begin; p < end; ++p) *p = same_[*p];
      chainEnd_[seg] = std::unique(begin, end) - chain_.data();
    });
  }

  // Sign of the turn from one half edge to another in their facet.
  int Turn(const Half& a, const Half& b) const {
    if (a.seg == b.seg) return 0;
    const Vec3<Approx>& n = planes_[a.facet].n;
    const int axis = MaxAxis(Value(n));
    const int flip =
        (n[axis].v > 0 ? 1 : -1) * (a.forward ? 1 : -1) * (b.forward ? 1 : -1);
    const int i = (axis + 1) % 3, j = (axis + 2) % 3;
    const Segment &s = segs_[a.seg], &t = segs_[b.seg];
    const auto da = Direction(s), db = Direction(t);
    int sign = Sign(da[i] * db[j] - da[j] * db[i]);
    if (sign == 0) {
      const auto ea = ExactDirection(s), eb = ExactDirection(t);
      sign = Sign(ea[i] * eb[j] - ea[j] * eb[i]);
    }
    return flip * sign;
  }

  struct Traced {
    std::vector<Half> half;
    int numLoop = 0;
  };

  // Trace the boundaries of the cells of each facet.
  void TraceLoops() {
    const auto parts = InChunks<Traced>(
        facets_.size(), 64, [&](size_t begin, size_t end, Traced& out) {
          size_t r =
              std::lower_bound(
                  refs_.begin(), refs_.end(), static_cast<int>(begin),
                  [](const Ref& ref, int facet) { return ref.facet < facet; }) -
              refs_.begin();
          // Most facets are triangles that nothing crosses.
          out.half.reserve(3 * (end - begin));
          for (int f = begin; f < static_cast<int>(end); ++f) {
            const size_t first = r;
            while (r < refs_.size() && refs_[r].facet == f) ++r;
            TraceFacet(f, first, r, out);
          }
        });
    std::vector<int> loopStart = {0};
    for (const Traced& t : parts)
      loopStart.push_back(loopStart.back() + t.numLoop);
    numLoop_ = loopStart.back();
    std::vector<int> halfStart = {0};
    for (const Traced& t : parts)
      halfStart.push_back(halfStart.back() + t.half.size());
    Join(half_, parts, &Traced::half, [&](Half h, size_t i) {
      h.next += halfStart[i];
      h.loop += loopStart[i];
      return h;
    });
  }

  void TraceFacet(int f, size_t firstRef, size_t endRef, Traced& out) const {
    const Facet& F = facets_[f];
    if (F.n == 0) return;
    std::vector<Half>& half = out.half;
    const int first = half.size();
    for (int i = 0; i < F.n; ++i) {
      const int seg = F.seg[i];
      const bool forward = segs_[seg].p0 == F.vert[i];
      const int begin = chainStart_[seg];
      const int size = chainEnd_[seg] - begin - 1;
      for (int k = 0; k < size; ++k) {
        const int j = forward ? begin + k : begin + size - k;
        Half h = {chain_[j], chain_[forward ? j + 1 : j - 1], f, seg, forward};
        h.next = half.size() + 1;
        half.push_back(h);
      }
    }
    const int numBorder = half.size() - first;
    half.back().next = first;

    std::vector<Half> list;
    for (size_t r = firstRef; r < endRef; ++r) {
      const Ref& ref = refs_[r];
      if (ref.seg < 0) continue;
      int k = chainStart_[ref.seg];
      const int p0 = same_[ref.p0], p1 = same_[ref.p1];
      while (chain_[k] != p0) ++k;
      for (; chain_[k] != p1; ++k)
        list.push_back({chain_[k], chain_[k + 1], f, ref.seg, true});
    }
    if (!list.empty()) {
      // Drop the pieces that are on the border or doubled.
      list.insert(list.begin(), half.begin() + first, half.end());
      const auto key = [&](int i) {
        const auto ends = std::minmax(list[i].start, list[i].end);
        return std::make_pair(ends.first, ends.second);
      };
      std::vector<int> order(list.size());
      std::iota(order.begin(), order.end(), 0);
      SortBy(order, [&](int a, int b) {
        const IntPair keyA = key(a), keyB = key(b);
        return keyA != keyB ? keyA < keyB : a < b;
      });
      for (size_t i = 0; i < order.size(); ++i) {
        if (order[i] < numBorder) continue;
        if (i > 0 && key(order[i]) == key(order[i - 1])) continue;
        half.push_back(list[order[i]]);
        Half back = half.back();
        std::swap(back.start, back.end);
        back.forward = false;
        half.push_back(back);
      }
      if (static_cast<int>(half.size()) > first + numBorder)
        Link(half, first, numBorder);
    }
    for (int h = first; h < static_cast<int>(half.size()); ++h) {
      if (half[h].loop >= 0) continue;
      for (int i = h; half[i].loop < 0; i = half[i].next)
        half[i].loop = out.numLoop;
      ++out.numLoop;
    }
  }

  // Set next for a facet with inner edges, which follow the border in pairs.
  void Link(std::vector<Half>& half, int first, int numBorder) const {
    std::vector<int> out(half.size() - first);
    std::iota(out.begin(), out.end(), first);
    std::vector<int> side(out.size());  // of the reference that each is on
    SortBy(out, [&](int a, int b) {
      return std::tie(half[a].start, a) < std::tie(half[b].start, b);
    });
    const auto isBorder = [&](int h) { return h < first + numBorder; };
    const auto reverse = [&](int h) {
      return ((h - first - numBorder) ^ 1) + first + numBorder;
    };
    for (size_t i = 0; i < out.size();) {
      size_t end = i + 1;
      while (end < out.size() && half[out[end]].start == half[out[i]].start)
        ++end;
      // Counter-clockwise from the first, which is on the border if any is.
      const Half& ref = half[out[i]];
      if (end - i > 2 || (end - i == 2 && isBorder(out[i]))) {
        for (size_t k = i + 1; k < end; ++k)
          side[out[k] - first] = Turn(ref, half[out[k]]);
        SortBy(&out[i + 1], &out[i] + (end - i), [&](int a, int b) {
          const int sideA = side[a - first], sideB = side[b - first];
          if (sideA != sideB) return sideA > sideB;
          return sideA != 0 && Turn(half[a], half[b]) > 0;
        });
      }
      if (isBorder(out[i])) {
        // The border comes in after the last one.
        const int prev = out[i] == first ? first + numBorder - 1 : out[i] - 1;
        half[prev].next = out[end - 1];
      } else {
        half[reverse(out[i])].next = out[end - 1];
      }
      for (size_t k = i + 1; k < end; ++k)
        half[reverse(out[k])].next = out[k - 1];
      i = end;
    }
  }

  // --------------------------------------------------------- Classification

  // Sign of the turn between the facets of two halves, about the edge's
  // direction of the first one's segment.
  int TurnAbout(const Half& a, const Half& b, int seg, bool forward) const {
    if (a.facet == b.facet) return 0;
    const Segment& s = segs_[seg];
    const int flip = forward ? 1 : -1;
    if (s.f == a.facet && s.g == b.facet) return flip;
    if (s.g == a.facet && s.f == b.facet) return -flip;
    const Plane& P = planes_[a.facet];
    const Plane& Q = planes_[b.facet];
    int sign = Sign(Dot(Cross(P.n, Q.n), Direction(s)));
    if (sign == 0)
      sign = Sign(Dot(Cross(P.exactN, Q.exactN), ExactDirection(s)));
    return flip * sign;
  }

  bool SameWay(const Half& a, const Half& b) const {
    const Plane& P = planes_[a.facet];
    const Plane& Q = planes_[b.facet];
    // They are parallel, so this is far from zero.
    return Sign(Dot(P.n, Q.n)) > 0;
  }

  // Groups the halves by their lower vert, then by the other one.
  void GroupHalves() {
    const size_t numPoint = points_.size();
    const auto policy = autoPolicy(half_.size());
    edgeStart_.resize(numPoint + 1, 0);
    for_each(policy, half_.begin(), half_.end(), [&](const Half& h) {
      AtomicAdd(edgeStart_[std::min(h.start, h.end) + 1], 1);
    });
    manifold::inclusive_scan(edgeStart_.begin(), edgeStart_.end(),
                             edgeStart_.begin());
    edgeHalf_.resize_nofill(half_.size());
    Vec<int> next = edgeStart_;
    for_each_n(policy, countAt(0_uz), half_.size(), [&](size_t i) {
      edgeHalf_[AtomicAdd(next[std::min(half_[i].start, half_[i].end)], 1)] = i;
    });
    for_each_n(policy, countAt(0_uz), numPoint, [&](size_t v) {
      SortBy(edgeHalf_.data() + edgeStart_[v],
             edgeHalf_.data() + edgeStart_[v + 1], [&](int a, int b) {
               return Ends(a) != Ends(b) ? Ends(a) < Ends(b) : a < b;
             });
    });
  }

  // The sum of both ends stands for the higher one, where the lower is known.
  int Ends(int h) const { return half_[h].start + half_[h].end; }

  // Calls f with the halves of each edge that has v as its lower vert.
  void ForEdges(size_t v, FunctionRef<void(int*, int)> f) {
    for (int i = edgeStart_[v]; i < edgeStart_[v + 1];) {
      const int first = i;
      while (i < edgeStart_[v + 1] &&
             Ends(edgeHalf_[i]) == Ends(edgeHalf_[first]))
        ++i;
      f(&edgeHalf_[first], i - first);
    }
  }

  // Facets at the same angle around an edge act as one. The lowest one stands
  // for all that face the same way.
  struct Sheet {
    int up = -1, down = -1;
    int numUp = 0, numDown = 0;
    int end;  // of its halves in the list
  };

  // Sorts the halves around an edge counter-clockwise, seen along the first
  // one. Halves in that direction, which are up, have their outside on the
  // counter-clockwise side, the others on the clockwise side.
  std::vector<Sheet> SheetsAround(int* list, int num) const {
    const int h0 = list[0];
    const Half first = half_[h0];
    const auto isUp = [&](int h) { return half_[h].start == first.start; };
    // Counter-clockwise order from one half to another: 1 before a half turn,
    // 0 for same or opposite, -1 after.
    const auto turn = [&](int a, int b) {
      const int sign = TurnAbout(half_[a], half_[b], first.seg, first.forward);
      return isUp(a) == isUp(b) ? sign : -sign;
    };
    const auto isSame = [&](int a, int b) {
      if (half_[a].facet == half_[b].facet) return isUp(a) == isUp(b);
      return SameWay(half_[a], half_[b]) == (isUp(a) == isUp(b));
    };
    std::vector<int> sorted = {0}, quadrant = {0};
    for (int i = 1; i < num; ++i) {
      const int t = turn(h0, list[i]);
      sorted.push_back(i);
      quadrant.push_back(t > 0 ? 1 : t < 0 ? 3 : isSame(h0, list[i]) ? 0 : 2);
    }
    const auto before = [&](int a, int b) {
      if (quadrant[a] != quadrant[b]) return quadrant[a] < quadrant[b];
      return quadrant[a] % 2 == 1 && turn(list[a], list[b]) > 0;
    };
    // The first one stays, so that it still tells what is up.
    SortBy(sorted.data() + 1, sorted.data() + num, before);

    std::vector<Sheet> sheets;
    for (int i = 0; i < num; ++i) {
      const int h = list[sorted[i]];
      if (i == 0 || before(sorted[i - 1], sorted[i])) sheets.push_back({});
      Sheet& s = sheets.back();
      int& lowest = isUp(h) ? s.up : s.down;
      (isUp(h) ? s.numUp : s.numDown) += count_[half_[h].facet];
      if (lowest < 0 || half_[h].facet < half_[lowest].facet) lowest = h;
      s.end = i + 1;
    }
    for (int& i : sorted) i = list[i];
    std::copy(sorted.begin(), sorted.end(), list);
    return sheets;
  }

  void PairAround(int* list, int num) {
    for (int i = 0; i < num; ++i) half_[list[i]].isInner = true;
    if (num == 1) return;
    const std::vector<Sheet> sheets = SheetsAround(list, num);
    // Between a sheet where a solid ends and the next one where a solid starts
    // can be the outside. All others face something solid.
    for (size_t i = 0; i < sheets.size(); ++i) {
      const Sheet& s = sheets[i];
      const Sheet& t = sheets[(i + 1) % sheets.size()];
      if (s.down >= 0 || t.up >= 0) continue;
      half_[s.up].pair = t.down;
      half_[t.down].pair = s.up;
      half_[s.up].isInner = half_[t.down].isInner = false;
    }
  }

  // Sets the pair of each half that can be on the boundary.
  virtual void PairHalves() {
    for_each_n(
        autoPolicy(half_.size()), countAt(0_uz), points_.size(), [&](size_t v) {
          ForEdges(v, [&](int* list, int num) { PairAround(list, num); });
        });
  }

  vec3 ToWorld(vec3 p) const { return p * grid_ + offset_; }
  vec3 WorldNormal(int f) const {
    return la::normalize(Value(planes_[f].n) * (grid_.x / grid_));
  }

  // Whether the ray up from the origin leaves (1) or enters (-1) a solid
  // through this triangle.
  static int CrossingAbove(const Vec3<Int<1>> v[3]) {
    int side = 0;
    for (int i : {0, 1, 2}) {
      const auto& a = v[i];
      const auto& b = v[(i + 1) % 3];
      // Ties go as if the point were a bit further in x, and less so in y.
      int sign = Sign(a.x * b.y - a.y * b.x);
      if (sign == 0) sign = Sign(a.y - b.y);
      if (sign == 0) sign = Sign(b.x - a.x);
      if (sign == 0 || sign == -side) return 0;
      side = sign;
    }
    return Sign(Dot(Cross(v[0], v[1]), v[2])) == side ? side : 0;
  }

  // Which side of the triangle abc the point d is on.
  static int Orient(vec3 a, vec3 b, vec3 c, vec3 d) {
    b -= a;
    c -= a;
    d -= a;
    const int sign = Sign(Dot(Cross(ToApprox(b), ToApprox(c)), ToApprox(d)));
    return sign != 0 ? sign : Sign(Dot(Cross(ToInt(b), ToInt(c)), ToInt(d)));
  }

  // Whether an edge of one triangle goes through the other one, if they are not
  // in one plane. Side tells on which side of the other one's plane each corner
  // is. Leaves out a corner that they share, if any.
  static bool DoCross(const mat3 tri[2], const ivec3 side[2],
                      ivec2 shared = ivec2(-1)) {
    for (int k : {0, 1})
      for (int i : {0, 1, 2}) {
        // If this edge is in the plane, other edges tell.
        const int j = (i + 1) % 3;
        if (side[k][i] == side[k][j] || i == shared[k] || j == shared[k])
          continue;
        const mat3& t = tri[1 - k];
        bool hasPos = false, hasNeg = false;
        for (int l : {0, 1, 2}) {
          const int turn = Orient(tri[k][i], tri[k][j], t[l], t[(l + 1) % 3]);
          hasPos |= turn > 0;
          hasNeg |= turn < 0;
        }
        if (!hasPos || !hasNeg) return true;
      }
    return false;
  }

  // Which side of the line from a to b the point c is on, all in a facet: 1 is
  // on its left.
  int Side(int f, int a, int b, int c) const {
    const vec3 n = Value(planes_[f].n);
    const int axis = MaxAxis(n), i = (axis + 1) % 3, j = (axis + 2) % 3;
    const Point &A = points_[a], &B = points_[b], &C = points_[c];
    const auto ab = B.pos - A.pos, ac = C.pos - A.pos;
    int sign = Sign(ab[i] * ac[j] - ab[j] * ac[i]);
    if (sign == 0) {
      const Homogeneous p = Exact(A), q = Exact(B), r = Exact(C);
      const auto minor = [i, j](const Homogeneous& s, const Homogeneous& t) {
        return s.x[i] * t.x[j] - s.x[j] * t.x[i];
      };
      sign = Sign(minor(p, q) * r.w + minor(q, r) * p.w + minor(r, p) * q.w);
    }
    return n[axis] > 0 ? sign : -sign;
  }

  // Whether another edge of its facet passes a half on the right, given that
  // they are next to each other and don't cross.
  bool IsBehind(const Half& other, const Half& h) const {
    const vec3 start = Value(points_[h.start].pos);
    const vec3 along = Value(points_[h.end].pos) - start;
    const auto at = [&](int p) {
      return la::dot(Value(points_[p].pos) - start, along);
    };
    int a = other.start, b = other.end;
    if (at(a) > at(b)) std::swap(a, b);
    // Where only one of them starts or ends tells, unless they meet there.
    const int first = at(a) > 0 ? Side(h.facet, h.start, h.end, a)
                                : -Side(h.facet, a, b, h.start);
    const int last = at(b) < at(h.end) ? Side(h.facet, h.start, h.end, b)
                                       : -Side(h.facet, a, b, h.end);
    return first + last < 0;
  }

  // Far enough for the errors of approximate points and normals not to matter.
  static constexpr double kDistance = 1024;

  // Finds a point of the grid outside of a facet, next to the middle of a half.
  // Nothing is between them, so that it is in the same cell. Returns whether
  // there is room for one.
  bool PointOutside(int h, vec3& p) const {
    const int f = half_[h].facet;
    const vec3 start = Value(points_[half_[h].start].pos);
    const vec3 along = Value(points_[half_[h].end].pos) - start;
    const vec3 n = Value(planes_[f].n);
    // Step onto the facet, but not past another edge.
    const vec3 middle = start + along / 2.0;
    const vec3 in = kDistance * la::normalize(la::cross(n, along));
    const auto isNear = [&](int i) {
      const Half& other = half_[i];
      if (std::minmax(other.start, other.end) ==
          std::minmax(half_[h].start, half_[h].end))
        return false;
      const vec3 from = Value(points_[other.start].pos);
      vec3 x, y;
      EdgeEdgeDist(x, y, middle, 2.0 * in, from,
                   Value(points_[other.end].pos) - from);
      return la::length(x - y) < kDistance / 4 && !IsBehind(other, half_[h]);
    };
    for (int i = h - 1; i >= 0 && half_[i].facet == f; --i)
      if (isNear(i)) return false;
    for (int i = h + 1; i < static_cast<int>(half_.size()); ++i) {
      if (half_[i].facet != f) break;
      if (isNear(i)) return false;
    }
    // From there go straight along an axis, halfway to what is next. A fixed
    // distance could end up behind it where the edge is sharp.
    const int axis = MaxAxis(n), u = (axis + 1) % 3, v = (axis + 2) % 3;
    const int up = n[axis] > 0 ? 1 : -1;
    for (int i : {0, 1, 2}) p[i] = std::round(middle[i] + in[i]);
    // Where that line meets a plane, as a fraction.
    const auto height = [&](const Plane& plane) {
      const auto at = ToInt(p);
      return plane.exactD - plane.exactN[u] * at[u] - plane.exactN[v] * at[v];
    };
    const Int<3> heightF = height(planes_[f]);
    const Int<2>& scaleF = planes_[f].exactN[axis];
    const double base = std::round(ToDouble(heightF) / ToDouble(scaleF));
    double room = 2 * kDistance;
    p[axis] = base + up * room;
    Box query(p, p);
    query.min[axis] = std::min(base, p[axis]) - 2;
    query.max[axis] = std::max(base, p[axis]) + 2;
    // Does the line meet a facet?
    const auto isHit = [&](const auto& corner, int n) {
      bool hasPos = false, hasNeg = false;
      for (int j = 0; j < n; ++j) {
        const auto a = ToInt(corner[j] - p);
        const auto b = ToInt(corner[(j + 1) % n] - p);
        const int turn = Sign(a[u] * b[v] - a[v] * b[u]);
        hasPos |= turn > 0;
        hasNeg |= turn < 0;
      }
      return !(hasPos && hasNeg);
    };
    const auto limit = [&](const Plane& plane) {
      const Int<3> heightG = height(plane);
      const Int<2>& scaleG = plane.exactN[axis];
      const int above = Sign(heightG * scaleF - heightF * scaleG) *
                        Sign(scaleF) * Sign(scaleG) * up;
      if (Sign(scaleG) == 0)
        room = 0;
      else if (above > 0)
        room =
            std::min(room, up * (ToDouble(heightG) / ToDouble(scaleG) - base));
    };
    ForNear(collider_, query, [&](int i) {
      const int g = order_[i];
      if (g == f || facets_[g].n == 0) return;
      const Facet& G = facets_[g];
      mat3x4 corner;
      for (int j = 0; j < G.n; ++j) corner[j] = Value(points_[G.vert[j]].pos);
      if (isHit(corner, G.n)) limit(planes_[g]);
    });
    ForNearRest(query, [&](const mat3& corner) {
      if (!isHit(corner, 3)) return;
      Plane plane;
      plane.exactN = ExactNormal(corner);
      plane.exactD = Dot(plane.exactN, ToInt(corner[0]));
      limit(plane);
    });
    // The planes are exact here, so that a few steps are enough.
    p[axis] = base + up * std::floor(room / 2);
    return room >= 8;
  }

  // How often the surface winds around a point of the grid that is not on it,
  // if all facets are triangles. It counts those above.
  int WindingAt(vec3 point) const {
    Box query(point, point);
    query.max.z = std::numeric_limits<double>::infinity();
    int winding = 0;
    ForNear(collider_, query, [&](int i) {
      const int f = order_[i];
      Vec3<Int<1>> v[3];
      for (int j : {0, 1, 2})
        v[j] = ToInt(Value(points_[facets_[f].vert[j]].pos) - point);
      winding += count_[f] * CrossingAbove(v);
    });
    ForNearRest(query, [&](const mat3& corner) {
      Vec3<Int<1>> v[3];
      for (int j : {0, 1, 2}) v[j] = ToInt(corner[j] - point);
      winding += CrossingAbove(v);
    });
    return winding;
  }

  // Calls test(set, half, point) for each set of halves, with a point outside
  // of the half's facet and next to it. It takes the longest one that has room
  // for a point. Without any, the cells are too thin to matter. Halves of set
  // -1 are left out.
  void TestSets(FunctionRef<int(const Half&)> setOf,
                FunctionRef<void(int, const Half&, vec3)> test) const {
    const auto length = [&](int h) {
      return la::distance(Value(points_[half_[h].end].pos),
                          Value(points_[half_[h].start].pos));
    };
    using Samples = std::vector<IntPair>;  // set, half
    Vec<IntPair> samples;
    Join(samples,
         InChunks<Samples>(
             half_.size(), 4096, [&](size_t begin, size_t end, Samples& out) {
               for (int h = begin; h < static_cast<int>(end); ++h) {
                 const int set = setOf(half_[h]);
                 if (set >= 0 && length(h) > 16 * kDistance)
                   out.push_back({set, h});
               }
             }));
    manifold::stable_sort(samples.begin(), samples.end());
    Vec<int> first;  // of each set
    Vec<int> order(samples.size());
    for (int i = 0; i < static_cast<int>(order.size()); ++i) {
      order[i] = samples[i].second;
      if (i == 0 || samples[i].first != samples[i - 1].first)
        first.push_back(i);
    }
    first.push_back(order.size());
    const auto isWorse = [&](int a, int b) {
      const double lengthA = length(a), lengthB = length(b);
      return lengthA != lengthB ? lengthA < lengthB : a > b;
    };
    for_each_n(autoPolicy(first.size(), 2), countAt(0_uz), first.size() - 1,
               ctx_, [&](size_t i) {
                 int* const begin = order.data() + first[i];
                 int* end = order.data() + first[i + 1];
                 const IntOrder isLess = isWorse;
                 std::make_heap(begin, end, isLess);
                 for (; begin < end; std::pop_heap(begin, end--, isLess)) {
                   vec3 p;
                   if (!PointOutside(*begin, p)) continue;
                   test(samples[first[i]].first, half_[*begin], p);
                   return;
                 }
               });
  }

  // Finds out which loops are on the boundary.
  virtual void Classify() {
    const auto policy = autoPolicy(half_.size());
    DisjointSets sets(numLoop_);
    for_each(policy, half_.begin(), half_.end(), [&](const Half& h) {
      if (h.pair >= 0) sets.unite(h.loop, half_[h.pair].loop);
    });
    std::vector<std::atomic<bool>> isInner(numLoop_);  // by set
    for_each(policy, half_.begin(), half_.end(), [&](const Half& h) {
      if (h.isInner) isInner[sets.find(h.loop)] = true;
    });
    // For each surface left, test a point next to it.
    Vec<char> keepSet(numLoop_, false);
    TestSets(
        [&](const Half& h) {
          const int set = sets.find(h.loop);
          return h.pair >= 0 && !isInner[set] ? set : -1;
        },
        [&](int set, const Half&, vec3 p) { keepSet[set] = !IsInSolid(p); });
    keepLoop_.resize_nofill(numLoop_);
    for_each_n(autoPolicy(numLoop_), countAt(0), numLoop_,
               [&](int i) { keepLoop_[i] = keepSet[sets.find(i)]; });
  }

  // ---------------------------------------------------------------- Output

  // Whether there are normals for a facet, which only triangles that were moved
  // keep.
  bool HasNormals(int f) const {
    return sources_[f].isMoved &&
           Impl::TriHasNormals(in_.meshRelation_, sources_[f].tri);
  }

  // Gives each point of the surface the properties of the point of the input
  // that came there. Each triangle is part of a facet, where they are linear.
  void AddProperties(Impl& out) const {
    const size_t numProp = in_.NumProp();
    out.numProp_ = numProp;
    out.properties_.resize_nofill(numProp * out.halfedge_.size());
    for_each_n(autoPolicy(out.halfedge_.size(), 1e3), countAt(0_uz),
               out.halfedge_.size(), [&](size_t e) {
                 out.halfedge_.SetProp(e, e);
                 if (!out.halfedge_.Valid(e)) return;
                 const int f = out.meshRelation_.triRef[e / 3].triID;
                 const Source& source = sources_[f];
                 int at[3];
                 const vec2 weight = Locate(
                     f, out.vertPos_[out.halfedge_.Start(e)], out.epsilon_, at);
                 const bool isNormal =
                     Impl::TriHasNormals(in_.meshRelation_, source.tri);
                 const bool isTurned =
                     la::dot(WorldNormal(f), in_.faceNormal_[source.tri]) < 0;
                 for (size_t i = 0; i < numProp; ++i) {
                   double x[3];
                   for (int j : {0, 1, 2})
                     x[j] = in_.properties_[numProp * source.prop[at[j]] + i];
                   double value = x[0] + weight[0] * (x[1] - x[0]) +
                                  weight[1] * (x[2] - x[0]);
                   if (isNormal && i < 3)
                     value = !source.isMoved ? 0 : isTurned ? -value : value;
                   out.properties_[numProp * e + i] = value;
                 }
               });
    out.DedupePropVerts();
  }

  // Finds a point of a facet from three of its corners: it is at the first plus
  // the weights times the way to the others.
  vec2 Locate(int f, vec3 p, double tolerance, int at[3]) const {
    const Facet& F = facets_[f];
    const auto corner = [&](int i) { return ToWorld(UnmovedSum(F.vert[i])); };
    for (int i = 0; i < F.n; ++i) {
      at[0] = at[1] = at[2] = i;
      if (la::length(p - corner(i)) <= tolerance) return vec2(0.0);
    }
    for (int i = 0; i < F.n; ++i) {
      // The facet on the other side of an edge has to get the same.
      std::tie(at[0], at[1]) = std::make_pair(i, (i + 1) % F.n);
      if (F.vert[at[0]] > F.vert[at[1]]) std::swap(at[0], at[1]);
      const vec3 d = p - corner(at[0]), along = corner(at[1]) - corner(at[0]);
      const double length = la::length(along);
      if (length > tolerance &&
          la::length(la::cross(along, d)) <= tolerance * length)
        return {la::clamp(la::dot(d, along) / la::dot(along, along), 0.0, 1.0),
                0};
    }
    at[0] = 0;
    at[1] = 1;
    at[2] = F.n - 1;
    const vec3 d = p - corner(0);
    const vec3 s = corner(at[1]) - corner(0), t = corner(at[2]) - corner(0);
    const vec3 n = la::cross(s, t);
    const double n2 = la::dot(n, n);
    if (n2 == 0) return vec2(0.0);
    return vec2(la::dot(la::cross(d, t), n), la::dot(la::cross(s, d), n)) / n2;
  }

  // Undoes the move of a corner of a facet.
  vec3 UnmovedSum(int p) const {
    const Point& P = points_[p];
    return Value(P.pos) - MoveOf(P);
  }

  // A plane without the moves.
  Target UnmovedPlane(int id) const {
    const int num = facets_.size();
    const Facet& F = facets_[id < num ? id : (id - num) / 4];
    Outline p = {3};
    for (int i : {0, 1, 2}) p.corner[i] = UnmovedSum(F.vert[i]);
    const auto exact = Normal(p);
    vec3 n(ToDouble(exact.x), ToDouble(exact.y), ToDouble(exact.z));
    int on = 0;
    if (id >= num) {
      Plane border;
      n = Value(GetPlane(id, border).n);
      on = (id - num) % 4;
    } else if (n == vec3(0.0)) {
      // A thin facet can have no area without the moves.
      n = Value(planes_[id].n);
    }
    return {la::normalize(n * (grid_.x / grid_)),
            ToWorld(UnmovedSum(F.vert[on]))};
  }

  // The planes that a point was made from.
  std::vector<Target> UnmovedPlanes(int point) const {
    const Point& p = points_[point];
    if (p.kind == Point::kSum) {
      const vec3 sum = ToWorld(UnmovedSum(point));
      return {{{1, 0, 0}, sum}, {{0, 1, 0}, sum}, {{0, 0, 1}, sum}};
    }
    if (p.kind == Point::kPlanes)
      return {UnmovedPlane(p.a), UnmovedPlane(p.b), UnmovedPlane(p.c)};
    const vec3 start = ToWorld(UnmovedSum(p.a));
    const vec3 along = la::normalize(ToWorld(UnmovedSum(p.b)) - start);
    vec3 other(0.0);
    other[(MaxAxis(along) + 1) % 3] = 1;
    const vec3 side = la::normalize(la::cross(along, other));
    return {UnmovedPlane(p.c), {side, start}, {la::cross(along, side), start}};
  }

  // Undoes the moves: puts each vert back on the planes of the facets
  // around it. If those leave it a choice, the point that it was made from
  // tells where.
  void MoveBack(Impl& out, const std::vector<int>& point) const {
    Vec<int> vertEdge(out.NumVert(), -1);
    for (size_t e = 0; e < out.halfedge_.size(); ++e)
      if (out.halfedge_.Valid(e)) vertEdge[out.halfedge_.Start(e)] = e;
    for_each_n(autoPolicy(out.NumVert(), 1e3), countAt(0_uz), out.NumVert(),
               [&](size_t v) {
                 if (vertEdge[v] < 0) return;
                 std::vector<Target> planes;
                 out.ForVert(vertEdge[v], [&](int e) {
                   planes.push_back(
                       UnmovedPlane(out.meshRelation_.triRef[e / 3].triID));
                 });
                 ToPlanes to = {out.vertPos_[v], {}};
                 to.Go(planes, 0.01);
                 if (point[v] >= 0) to.Go(UnmovedPlanes(point[v]), 0.01);
                 out.vertPos_[v] = to.pos;
               });
    out.CalculateBBox();
  }

  // Makes a mesh of the loops that are left. Each triangle knows its facet by
  // the triID. Returns the point that each vert is from.
  std::vector<int> MakeMesh(Impl& out) {
    const int numHalf = half_.size();
    const auto keep = [&](int h) { return keepLoop_[half_[h].loop]; };
    // Drop edges inside of a facet.
    const auto isFlat = [&](int h) {
      return !IsRestPair(half_[h].pair) &&
             half_[half_[h].pair].facet == half_[h].facet;
    };
    // Two halves can make a loop that has no area, where something touches the
    // middle of a facet with an edge. Connect what is on both sides of it
    // instead. That can leave another such loop.
    const auto after = [&](int h) {
      for (h = half_[h].next; isFlat(h);) h = half_[half_[h].pair].next;
      return h;
    };
    for (bool isDone = false; !isDone;) {
      isDone = true;
      for (int h = 0; h < numHalf; ++h) {
        if (!keep(h) || isFlat(h)) continue;
        const int g = after(h);
        if (after(g) != h) continue;
        const int p = half_[h].pair, q = half_[g].pair;
        if (IsRestPair(p) || IsRestPair(q)) {
          hasFailed_ = true;
          return {};
        }
        half_[p].pair = q;
        half_[q].pair = p;
        half_[h].pair = g;
        half_[g].pair = h;
        isDone = false;
      }
    }
    // The halves around a vert, linked through their pairs, share one vert. But
    // a face must not have a vert twice, since its triangles could then connect
    // it to itself. So where a facet comes back, continue with a copy.
    Vec<int> vert(numHalf, -1);
    std::vector<int> point;  // of each vert
    Vec<int> lastVert(facets_.size(), -1);
    struct Copies {
      int first, last;  // verts
      int facet;
    };
    std::vector<Copies> copies;
    if (!group_.empty()) restVert_ = Vec<int>(in_.NumVert(), -1);
    for (int start = 0; start < numHalf; ++start) {
      if (!keep(start) || isFlat(start) || vert[start] >= 0) continue;
      const int first = out.vertPos_.size();
      int v = first - 1;
      int h = start;
      bool isNextToRest = false;
      do {
        const bool isNewFace = !isFlat(h);
        const int pair = half_[h].pair;
        if (IsRestPair(pair)) {
          const int e = -2 - pair;
          int& restVert = restVert_[in_.halfedge_.End(e)];
          h = AroundRest(e);
          // The rest has one vert here, so there must be no other.
          if (h < 0 || (restVert >= 0 && restVert != first)) {
            hasFailed_ = true;
            return {};
          }
          restVert = first;
          isNextToRest = true;
        } else {
          h = half_[pair].next;
        }
        int& last = lastVert[half_[h].facet];
        if (v < first || (isNewFace && last == v)) {
          out.vertPos_.push_back(WorldPoint(half_[h].start));
          point.push_back(half_[h].start);
          ++v;
        }
        last = v;
        vert[h] = v;
      } while (h != start);
      if (v > first && isNextToRest) {
        hasFailed_ = true;
        return {};
      }
      if (v > first) copies.push_back({first, v, half_[start].facet});
    }
    lastVert.clear();
    // The verts that only have triangles of the rest around them.
    Vec<int> restOrder;
    if (!group_.empty()) restOrder = SortedRest();
    for (int e : restOrder)
      for (int i = 0; i < 3; ++i, e = NextHalfedge(e)) {
        const int old = in_.halfedge_.Start(e);
        if (restVert_[old] >= 0) continue;
        restVert_[old] = out.vertPos_.size();
        out.vertPos_.push_back(in_.vertPos_[old]);
      }
    std::vector<IntPair> open;  // new halfedge, halfedge of the rest
    Vec<int> faceEdge;
    Vec<Halfedge> faceHalfedge;
    Vec<TriRef> halfedgeRef;
    faceHalfedge.reserve(numHalf);
    halfedgeRef.reserve(numHalf);
    const bool hasProp = in_.NumProp() > 0;
    const auto addEdge = [&](int v0, int v1, int pair, int facet) {
      faceHalfedge.push_back({v0, v1, pair, v0});
      // Facets with properties must not merge.
      halfedgeRef.push_back(
          {hasProp && HasNormals(facet), 0, hasProp ? facet : -1, facet});
      return static_cast<int>(faceHalfedge.size()) - 1;
    };
    const auto addFace = [&](int begin, int facet) {
      faceEdge.push_back(begin);
      out.faceNormal_.push_back(WorldNormal(facet));
    };
    const auto end = [&](int h) { return vert[half_[h].next]; };
    Vec<int> new2old, old2new(numHalf, -1);
    for (int h = 0; h < numHalf;) {
      const int f = half_[h].facet;
      const int begin = faceHalfedge.size();
      for (; h < numHalf && half_[h].facet == f; ++h) {
        if (!keep(h) || isFlat(h)) continue;
        old2new[h] = addEdge(vert[h], end(h), -1, f);
        new2old.push_back(h);
      }
      if (static_cast<int>(faceHalfedge.size()) > begin) addFace(begin, f);
    }
    // Two halves that have different copies get a face without area in between.
    std::map<IntPair, int> between;  // edges from copy to copy
    for (const int h : new2old) {
      const int k = half_[h].pair;
      if (IsRestPair(k)) {
        open.push_back({old2new[h], -2 - k});
        continue;
      }
      const int facet = half_[h].facet;
      if (vert[h] == end(k) && vert[k] == end(h)) {
        faceHalfedge[old2new[h]].pairedHalfedge = old2new[k];
      } else if (h < k) {
        const int begin = faceHalfedge.size();
        const auto connect = [&](int half, int next) {
          const int e = addEdge(end(half), vert[half], old2new[half], facet);
          faceHalfedge[old2new[half]].pairedHalfedge = e;
          if (vert[half] != next)
            between[{vert[half], next}] = addEdge(vert[half], next, -1, facet);
        };
        connect(h, end(k));
        connect(k, end(h));
        addFace(begin, facet);
      }
    }
    // More than two copies leave a gap in the middle.
    for (const Copies& c : copies)
      for (int v = c.first + 1; v < c.last; ++v) {
        addFace(faceHalfedge.size(), c.facet);
        const int corner[4] = {c.first, v + 1, v, c.first};
        for (int i : {0, 1, 2})
          between[{corner[i], corner[i + 1]}] =
              addEdge(corner[i], corner[i + 1], -1, c.facet);
      }
    for (const auto& e : between)
      faceHalfedge[e.second].pairedHalfedge =
          between.at({e.first.second, e.first.first});
    faceEdge.push_back(faceHalfedge.size());
    if (faceHalfedge.empty()) return point;
    half_.clear();
    vert.clear();
    new2old.clear();
    old2new.clear();
    out.CalculateBBox();
    Vec<int> newHalfedge = out.Face2Tri(faceEdge, faceHalfedge, halfedgeRef);
    if (group_.empty()) return point;
    faceEdge.clear();
    faceHalfedge.clear();
    halfedgeRef.clear();
    if (IsCancelled(ctx_)) return point;
    for (IntPair& e : open) e.first = newHalfedge[e.first];
    newHalfedge.clear();
    AddRest(out, restOrder, open);
    restVert_.clear();
    border_.clear();
    return point;
  }

  virtual void Output(Impl& out) {
    std::vector<int> point = MakeMesh(out);
    if (out.IsEmpty()) return;
    out.meshRelation_.originalID = 0;
    out.meshRelation_.meshIDtransform[0] = {0};
    out.meshRelation_.meshIDtransform[1] = {0, la::identity, false, true};
    Vec<vec3> pos = out.vertPos_;
    // Merges what the moves pulled apart.
    out.epsilon_ = std::max(out.epsilon_, 8 * step_);
    out.RemoveDegenerates();
    // That can add verts, at the places of others.
    const int numVert = pos.size();
    for (int v = numVert; v < static_cast<int>(out.NumVert()); ++v)
      pos.push_back(std::isfinite(out.vertPos_[v].x) ? out.vertPos_[v]
                                                     : vec3(0.0));
    if (static_cast<int>(pos.size()) > numVert) {
      Vec<Key> key(pos.size());
      // Adding zero makes negative zeros positive.
      for (size_t v = 0; v < pos.size(); ++v)
        for (int i : {0, 1, 2}) {
          const double x = pos[v][i] + 0.0;
          std::memcpy(&key[v][i], &x, sizeof(x));
        }
      const Vec<int> first = FirstEqual(key);
      for (size_t v = numVert; v < pos.size(); ++v)
        point.push_back(first[v] < numVert ? point[first[v]] : -1);
    }
    if (step_ > 0) {
      MoveBack(out, point);
      // Verts that the moves pulled apart can meet again only now.
      const auto isShort = [&](size_t e) {
        return out.halfedge_.Valid(e) &&
               la::distance(out.vertPos_[out.halfedge_.Start(e)],
                            out.vertPos_[out.halfedge_.End(e)]) < out.epsilon_;
      };
      if (std::any_of(countAt(0_uz), countAt(out.halfedge_.size()), isShort))
        out.RemoveDegenerates();
    }
    const bool hasProp = in_.NumProp() > 0;
    out.RemoveFolds(hasProp);
    if (hasProp) AddProperties(out);
    out.RemoveUnreferencedVerts();
    out.SortGeometry();
    // An erosion must not merge them either.
    const Vec<TriRef> facetRef = out.meshRelation_.triRef;
    out.InitializeOriginal(0);
    for (size_t tri = 0; tri < facetRef.size(); ++tri)
      out.meshRelation_.triRef[tri].faceID = facetRef[tri].faceID;
    out.SetFaceAndVertNormals();
  }
};

// For surfaces that wind around each point a whole number of times, even a
// negative one where they are inside out. Keeps the boundary of the space where
// that number is positive.
//
// Around each edge, the order of the facets tells how the winding changes from
// one side of each to the next. That connects all pieces that meet, so a single
// point test for each connected part of the surface gives the winding on both
// sides of all of its pieces. A piece stays if the winding is positive behind
// it and not in front of it. Around an edge, each such piece ends a solid
// sector that another one starts, so they come in pairs, and what is left is
// closed.
class WindingArrangement : public Arrangement {
 public:
  using Arrangement::Arrangement;

 private:
  // The winding in front of the loop b minus that in front of a.
  struct Relation {
    int a, b;
    int difference;
  };
  // What is next to a half, by its place in edgeHalf_.
  struct Change {
    int front;     // the winding, relative to what is before the first sheet
    int gain = 0;  // from there to behind the facet, or 0 if another facet in
                   // the same place stands for it
  };
  Vec<Change> change_;
  Vec<Relation> relations_;

  // Finds how the winding changes around each edge.
  void PairHalves() override {
    change_.resize(half_.size());
    using Part = std::vector<Relation>;
    const auto around = [&](int* list, int num, Part& out) {
      int winding = 0;
      int i = 0;
      Change* const change = &change_[list - edgeHalf_.data()];
      for (const Sheet& s : SheetsAround(list, num)) {
        const int before = winding;
        winding += s.numDown - s.numUp;
        for (; i < s.end; ++i) {
          const bool isUp = half_[list[i]].start == half_[list[0]].start;
          change[i].front = isUp ? winding : before;
          if (list[i] == s.up || list[i] == s.down)
            change[i].gain = (isUp ? before : winding) - change[i].front;
          if (i > 0)
            out.push_back({half_[list[i - 1]].loop, half_[list[i]].loop,
                           change[i].front - change[i - 1].front});
        }
      }
    };
    Join(relations_, InChunks<Part>(points_.size(), 1024,
                                    [&](size_t begin, size_t end, Part& out) {
                                      for (size_t v = begin; v < end; ++v)
                                        ForEdges(v, [&](int* list, int num) {
                                          around(list, num, out);
                                        });
                                    }));
    // The groups of the rest come after the loops.
    for (const Border& b : border_)
      relations_.push_back({half_[b.half].loop, numLoop_ + GroupAcross(b), 0});
  }

  int GroupAcross(const Border& b) const {
    return group_[in_.halfedge_.Pair(b.halfedge) / 3];
  }

  void Classify() override {
    // Most relations are between neighbors with the same winding. Only those
    // left need a union-find that also knows the difference to the parent.
    const int numGroup = groupSize_.size(), num = numLoop_ + numGroup;
    DisjointSets sets(num);
    for_each(autoPolicy(relations_.size()), relations_.begin(),
             relations_.end(), [&](const Relation& r) {
               if (r.difference == 0) sets.unite(r.a, r.b);
             });
    std::vector<std::pair<int, int>> parent(num);
    for (int i = 0; i < num; ++i) parent[i] = {i, 0};
    const auto find = [&](int loop) {
      int root = sets.find(loop), difference = 0;
      const int start = root;
      for (; parent[root].first != root; root = parent[root].first)
        difference += parent[root].second;
      int rest = difference;
      for (int i = start; i != root;) {
        const auto old = parent[i];
        parent[i] = {root, rest};
        rest -= old.second;
        i = old.first;
      }
      return std::make_pair(root, difference);
    };
    for (const Relation& r : relations_) {
      if (r.difference == 0) continue;
      const auto a = find(r.a), b = find(r.b);
      if (a.first != b.first)
        parent[b.first] = {a.first, a.second + r.difference - b.second};
    }
    std::vector<std::pair<int, int>> loop(num);
    for (int i = 0; i < num; ++i) loop[i] = find(i);
    DEBUG_ASSERT(std::all_of(relations_.begin(), relations_.end(),
                             [&](const Relation& r) {
                               const auto &a = loop[r.a], &b = loop[r.b];
                               return a.first == b.first &&
                                      b.second - a.second == r.difference;
                             }),
                 logicErr, "the windings around two edges disagree!");

    // Without a test, a part is too thin to matter, and all of it goes.
    constexpr int kUnknown = std::numeric_limits<int>::min() / 2;
    Vec<int> winding(num, kUnknown);
    TestSets([&](const Half& h) { return loop[h.loop].first; },
             [&](int set, const Half& h, vec3 p) {
               winding[set] = WindingAt(p) - loop[h.loop].second;
             });
    if (IsStopped()) return;
    // A group is only tested where it has facets. With all of them there would
    // be more to try.
    keepGroup_.resize(numGroup, false);
    for (int i = 0; i < numGroup; ++i) {
      const auto& l = loop[numLoop_ + i];
      if (groupSize_[i] > 0 && winding[l.first] == kUnknown) hasFailed_ = true;
      keepGroup_[i] = winding[l.first] + l.second == 0;
    }
    if (hasFailed_) return;

    // Pair what stays around each edge: a solid sector starts at a half that is
    // down, and ends at the next one, which is up.
    const auto keep = [&](const int* h) {
      const Change& change = change_[h - edgeHalf_.data()];
      const auto& l = loop[half_[*h].loop];
      const int front = winding[l.first] + l.second;
      return front <= 0 && front + change.gain > 0;
    };
    for_each_n(autoPolicy(half_.size()), countAt(0_uz), points_.size(),
               [&](size_t v) {
                 ForEdges(v, [&](int* list, int num) {
                   int last = -1;
                   for (int i = 0; i < 2 * num; ++i) {
                     const int h = list[i % num];
                     if (!keep(list + i % num)) continue;
                     const bool isUp = half_[h].start == half_[list[0]].start;
                     if (isUp && last >= 0) {
                       half_[h].pair = last;
                       half_[last].pair = h;
                     }
                     last = isUp ? -1 : h;
                   }
                 });
               });
    for (const Border& b : border_) {
      int& pair = half_[b.half].pair;
      if (pair != -1) {
        // Something else has this edge too.
        hasFailed_ = true;
        return;
      }
      if (keepGroup_[GroupAcross(b)])
        pair = RestPair(in_.halfedge_.Pair(b.halfedge));
    }
    change_.clear();
    relations_.clear();
    keepLoop_.resize(numLoop_, false);
    for (const Half& h : half_)
      if (h.pair != -1) keepLoop_[h.loop] = true;
    DEBUG_ASSERT(std::all_of(half_.begin(), half_.end(),
                             [&](const Half& h) {
                               return !keepLoop_[h.loop] || h.pair != -1;
                             }),
                 logicErr, "a piece that stays has an open edge!");
  }
};
}  // namespace arrangement
}  // namespace manifold
