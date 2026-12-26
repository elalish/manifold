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

// The boundary of the sum of two solids is made of a facet of one plus a vert
// of the other, or of two edges, where both touch the same supporting plane:
// the reduced convolution. This makes all of those facets, splits them where
// they cross, and keeps what is on the boundary.
//
// The operands are rounded to a common grid, far below their precision, so that
// every sum of two verts is an integer point and every decision can be exact.
// Everything below then holds without exceptions:
// - The inner side of a facet is solid, since the triangles next to its vert or
//   edges sweep it.
// - So where facets meet, only those facing an empty sector can be boundary,
//   and they come in pairs. What remains is closed.
// - Each closed surface faces one empty cell, or a false cavity where A and B
//   touch elsewhere. One contact test tells which.
//
// What just touches would leave a gap when rounding pulls it apart. So as in a
// Boolean, the verts of A, B or both first move outward, by a quarter of the
// precision in all, and the result moves back.
//
// All steps run in parallel. Each makes the same lists in the same order for
// any number of threads.

namespace {
using namespace manifold;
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

// Where a facet has its properties from: the triangle of A that it comes from,
// or the one of an edge or vert that faces most like it.
struct Source {
  std::array<int, 4> prop = {};  // the prop vert of each corner
  int tri = -1;
  bool isMoved = false;  // It is that triangle, only moved.
};

// The corners of a facet to be.
struct Polygon {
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

struct Operand {
  struct Edge {
    int a, b;    // ends
    int o0, o1;  // the other verts of the two triangles
    int halfedge;
    bool isConvex;
  };
  Vec<vec3> pos;      // integers
  Vec<vec3> move;     // how much of pos is not in the input
  double margin = 4;  // that covers moves and rounding
  Vec<ivec3> tri;
  Vec<Edge> edge;
  Vec<int> vertEdge;  // a halfedge that starts at each vert
  Vec<int> part;      // one vert of the connected part of each vert
  Vec<int> partVert;  // those verts
  vec3 offset;
  vec3 grid;
  double max = 0;
  // Whether only facets that face outward count. Otherwise the surface is a
  // sheet with two sides.
  bool isSolid = false;
};

Vec3<Int<1>> ToInt(vec3 v) {
  return {static_cast<int64_t>(v.x), static_cast<int64_t>(v.y),
          static_cast<int64_t>(v.z)};
}

Vec3<Approx> ToApprox(vec3 v) { return {v.x, v.y, v.z}; }

vec3 Value(const Vec3<Approx>& v) { return {v.x.v, v.y.v, v.z.v}; }

template <int N>
Approx Rounded(const Int<N>& a) {
  const double v = ToDouble(a);
  return {v, std::abs(v) * 0x1p-50};
}

template <int N, int M>
Vec3<Int<N>> Resize(const Vec3<Int<M>>& v) {
  return {Int<N>(v.x), Int<N>(v.y), Int<N>(v.z)};
}

int MaxAxis(vec3 v) {
  v = la::abs(v);
  return v.x >= v.y && v.x >= v.z ? 0 : v.y >= v.z ? 1 : 2;
}

struct Target {
  vec3 normal;
  vec3 on;
  double weight = 1;
};

// Moves a point onto one plane after the other, along those before. Next is the
// one that differs most, by weight. Leaves out those that are almost parallel.
struct ToPlanes {
  vec3 pos;
  std::vector<vec3> axes;

  void Go(const std::vector<Target>& planes, double minAngle) {
    while (axes.size() < 3) {
      const Target* next = nullptr;
      vec3 axis;
      double length, most = 0;
      for (const Target& plane : planes) {
        vec3 rest = plane.normal;
        for (const vec3& a : axes) rest -= la::dot(rest, a) * a;
        const double l = la::length(rest);
        if (!(l > minAngle && l * plane.weight > most)) continue;
        most = l * plane.weight;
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

void SortBy(int* begin, int* end, IntOrder isLess) {
  if (end - begin > 16) return std::partial_sort(begin, end, end, isLess);
  for (int* i = begin; i < end; ++i)
    for (int* j = i; j > begin && isLess(j[0], j[-1]); --j)
      std::swap(j[0], j[-1]);
}

void SortBy(std::vector<int>& items, IntOrder isLess) {
  SortBy(items.data(), items.data() + items.size(), isLess);
}

// Calls record for each box of the collider that touches the query.
void ForNear(const Collider& collider, const Box& query,
             FunctionRef<void(int)> record) {
  auto each = [&record](int, int i) { record(i); };
  auto recorder = MakeSimpleRecorder(each);
  const auto get = [&query](int) -> const Box& { return query; };
  collider.Collisions(recorder, get, 1, false);
}

// For each key, the index of the first one that is equal to it.
using Key = std::array<int64_t, 3>;
Vec<int> FirstEqual(const Vec<Key>& key) {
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

// Breaks ties: B is thought to be turned about this axis by an infinitesimal
// angle. Any direction not related to the input will do.
const vec3 kTurn(7919, 5501, 3271);

class Convolution {
 public:
  // The sum of A and B, or the sweep of B over the surface of A.
  Convolution(const Impl& a, const Impl& b, bool isSweep,
              ExecutionContext::Impl* ctx)
      : a_(a), b_(b), isSweep_(isSweep), ctx_(ctx) {
    // Orientation tests don't mind a different scale for each axis, and it
    // keeps thin solids accurate.
    step_ = std::min(a.relPrecision_, b.relPrecision_) *
            (a.bBox_.Scale() + b.bBox_.Scale()) / 4;
    const vec3 size = (a.bBox_.Size() + b.bBox_.Size()) / 2.0 + 2 * step_;
    for (int i : {0, 1, 2}) {
      int exponent;
      std::frexp(size[i], &exponent);
      grid_[i] = size[i] > 0 ? std::ldexp(1.0, exponent - kGridBits) : 1;
    }
    offset_ = vec3(0.0);
    // Faces that tilt cross others, so move what has fewer of them. If they are
    // equal, both move by half, to keep the sum of a solid and itself
    // symmetric.
    int numTiltedA, numTiltedB;
    Vec<vec3> moveA = Outward(a, numTiltedA);
    Vec<vec3> moveB = Outward(b, numTiltedB);
    const double share = isSweep || numTiltedA > numTiltedB ? 0
                         : numTiltedA < numTiltedB          ? 1
                                                            : 0.5;
    for (vec3& v : moveA) v *= share * step_;
    for (vec3& v : moveB) v *= (1 - share) * step_;
    A_ = Load(a, moveA);
    B_ = Load(b, moveB);
  }

  // Whether an operand is free of self-intersections and winds once around its
  // inside. Then only facets that face outward can be on the boundary.
  bool IsSolid(const Operand& P, const Impl& impl) {
    Vec<Polygon> polygon;
    for (const ivec3& t : P.tri)
      polygon.push_back({3, {P.pos[t[0]], P.pos[t[1]], P.pos[t[2]]}});
    SetFacets(polygon);
    SortFacets();
    CrossFacets();
    const bool isSimple = facets_.size() == P.tri.size() && refs_.empty();
    // This was only about the operand.
    points_.clear();
    segs_.clear();
    refs_.clear();
    inserts_.clear();
    equal_.clear();
    if (!isSimple) return false;
    std::vector<double> volume(P.part.size());
    for (const ivec3& t : P.tri)
      volume[P.part[t[0]]] +=
          la::dot(la::cross(P.pos[t[0]], P.pos[t[1]]), P.pos[t[2]]);
    for (int v : P.partVert) {
      const int outside = Winding(P, impl, P.pos[v], v);
      if (outside != (volume[v] > 0 ? 0 : 1)) return false;
    }
    return true;
  }

  void Run(Impl& out) {
    A_.isSolid = !isSweep_ && IsSolid(A_, a_);
    B_.isSolid = IsSolid(B_, b_);
    using C = Convolution;
    for (const auto step :
         {&C::MakeFacets, &C::SortFacets, &C::DropCovered, &C::CrossFacets,
          &C::CrossSegments, &C::SplitSegments, &C::TraceLoops, &C::PairHalves,
          &C::Classify}) {
      if (IsCancelled(ctx_)) return;
      (this->*step)();
    }
    if (IsCancelled(ctx_)) return;
    Output(out);
  }

 private:
  const Impl &a_, &b_;
  Operand A_, B_;
  vec3 grid_;
  bool isSweep_;
  ExecutionContext::Impl* ctx_;
  vec3 offset_;
  double step_;  // how far the planes of A and B move outward together

  Vec<Point> points_;
  Vec<Facet> facets_;
  Vec<Source> sources_;  // of each facet's properties
  Vec<Plane> planes_;
  Vec<int> order_;     // facets by position
  Vec<Box> leafBox_;   // of the facets in that order
  Collider collider_;  // of the facets in that order
  Vec<Segment> segs_;
  Vec<Ref> refs_;
  Vec<IntPair> inserts_;  // segment, point
  Vec<IntPair> equal_;    // points
  Vec<int> same_;         // the lowest of equal points
  Vec<int> chainStart_, chainEnd_, chain_;
  Vec<Half> half_;
  int numLoop_ = 0;
  Vec<char> keepLoop_;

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

  Operand Load(const Impl& in, const Vec<vec3>& outward) {
    Operand out;
    const vec3 middle = in.bBox_.Center();
    const vec3 size = in.bBox_.Size();
    const vec3 center =
        la::apply([](double x) { return std::round(x); }, middle / grid_) *
        grid_;
    offset_ += center;
    out.offset = center;
    out.grid = grid_;
    for (size_t vert = 0; vert < in.NumVert(); ++vert) {
      const vec3 v = in.vertPos_[vert];
      vec3 p, move;
      for (int i : {0, 1, 2})
        // Too small for the grid would leave a point, which sweeps nothing.
        p[i] = size[i] < 2 * grid_[i]
                   ? (v[i] > middle[i]) - (v[i] < middle[i])
                   : std::round((v[i] - center[i]) / grid_[i]);
      for (int i : {0, 1, 2}) move[i] = std::round(outward[vert][i] / grid_[i]);
      p += move;
      out.pos.push_back(p);
      out.move.push_back(move);
      out.margin = std::max(out.margin, 4 + la::maxelem(la::abs(move)));
      out.max = std::max(out.max, la::maxelem(la::abs(p)));
    }
    for (size_t t = 0; t < in.NumTri(); ++t)
      out.tri.push_back({in.halfedge_.Start(3 * t),
                         in.halfedge_.Start(3 * t + 1),
                         in.halfedge_.Start(3 * t + 2)});
    DisjointSets parts(in.NumVert());
    out.vertEdge.resize(in.NumVert());
    for (int e = 0; e < static_cast<int>(in.halfedge_.size()); ++e) {
      out.vertEdge[in.halfedge_.Start(e)] = e;
      if (!in.halfedge_.IsForward(e)) continue;
      parts.unite(in.halfedge_.Start(e), in.halfedge_.End(e));
      out.edge.push_back({in.halfedge_.Start(e), in.halfedge_.End(e),
                          in.halfedge_.End(NextHalfedge(e)),
                          in.halfedge_.End(NextHalfedge(in.halfedge_.Pair(e))),
                          e, true});
      auto& edge = out.edge.back();
      const vec3 a = out.pos[edge.a];
      edge.isConvex = Sign(Dot(Cross(ToInt(out.pos[edge.b] - a),
                                     ToInt(out.pos[edge.o0] - a)),
                               ToInt(out.pos[edge.o1] - a))) < 0;
    }
    for (int v = 0; v < static_cast<int>(in.NumVert()); ++v) {
      out.part.push_back(parts.find(v));
      if (out.part[v] == v) out.partVert.push_back(v);
    }
    return out;
  }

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
  static void AddPolygon(const Polygon& p, std::vector<Polygon>& list) {
    const auto n = Normal(p);
    if (Sign(n.x) || Sign(n.y) || Sign(n.z)) list.push_back(p);
  }

  static Vec3<Int<2>> Normal(const Polygon& p) {
    return Cross(ToInt(p.corner[1] - p.corner[0]),
                 ToInt(p.corner[2] - p.corner[0]));
  }

  // Makes a facet of each polygon, but only one of equal ones.
  void SetFacets(const Vec<Polygon>& polygon) {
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
    std::vector<int> keep;
    Number(key, [&](int i) { keep.push_back(i); });
    facets_.resize_nofill(keep.size());
    planes_.resize_nofill(keep.size());
    sources_.resize_nofill(keep.size());
    for_each_n(policy, countAt(0_uz), keep.size(), [&](size_t i) {
      const Polygon& p = polygon[keep[i]];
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

  // The one of two halfedges of A whose triangle faces more like a polygon. The
  // sweep has the space outside of A's surface on its inside.
  int Closer(const Polygon& p, int edge0, int edge1) const {
    const vec3 n =
        (isSweep_ ? -1.0 : 1.0) *
        la::cross(p.corner[1] - p.corner[0], p.corner[2] - p.corner[0]) / grid_;
    return la::dot(n, a_.faceNormal_[edge1 / 3]) >
                   la::dot(n, a_.faceNormal_[edge0 / 3])
               ? edge1
               : edge0;
  }

  // Some facets of A plus verts of B, or the other way around.
  void AddFacetVert(bool isFacetOfA, size_t begin, size_t end,
                    std::vector<Polygon>& out) const {
    const Operand& P = isFacetOfA ? A_ : B_;
    const Operand& Q = isFacetOfA ? B_ : A_;
    const vec3 turn = isFacetOfA ? kTurn : -kTurn;
    std::vector<double> dot(Q.pos.size());
    std::vector<char> flags(Q.pos.size());
    enum { kNotMax = 1, kNotMin = 2, kHasLower = 4, kHasHigher = 8 };
    for (size_t tri = begin; tri < end; ++tri) {
      const ivec3& t = P.tri[tri];
      const vec3 e0 = P.pos[t[1]] - P.pos[t[0]];
      const vec3 e1 = P.pos[t[2]] - P.pos[t[0]];
      const vec3 n = la::cross(e0, e1);
      const auto exactN = Cross(ToInt(e0), ToInt(e1));
      if (!Sign(exactN.x) && !Sign(exactN.y) && !Sign(exactN.z)) continue;
      // The normal itself has an error relative to the edges, not to n.
      const double maxN = la::maxelem(la::abs(e0)) * la::maxelem(la::abs(e1));
      const double error = maxN * Q.max * 0x1p-46;
      for (size_t i = 0; i < Q.pos.size(); ++i) {
        dot[i] = la::dot(n, Q.pos[i]);
        flags[i] = 0;
      }
      for (const auto& e : Q.edge) {
        const double diff = dot[e.b] - dot[e.a];
        int sign = diff > error ? 1 : diff < -error ? -1 : 0;
        bool isTie = false;
        if (sign == 0) {
          const auto d = ToInt(Q.pos[e.b] - Q.pos[e.a]);
          sign = Sign(Dot(exactN, d));
          if (sign == 0) {
            isTie = true;
            sign = Sign(Dot(Cross(d, exactN), ToInt(turn)));
          }
        }
        if (sign == 0) continue;
        const int low = sign > 0 ? e.a : e.b;
        const int high = sign > 0 ? e.b : e.a;
        flags[low] |= isTie ? kNotMax : kNotMax | kHasHigher;
        flags[high] |= isTie ? kNotMin : kNotMin | kHasLower;
      }
      const auto add = [&](int vert, std::array<int, 3> order) {
        Polygon p = {3, {}};
        for (int j : {0, 1, 2}) {
          p.corner[j] = P.pos[t[order[j]]] + Q.pos[vert];
          p.verts[j] = {t[order[j]], vert};
          if (!isFacetOfA) std::swap(p.verts[j][0], p.verts[j][1]);
        }
        if (a_.NumProp() > 0) {
          if (isFacetOfA) {
            p.source.tri = tri;
            p.source.isMoved = true;
            for (int j : {0, 1, 2})
              p.source.prop[j] = a_.halfedge_.Prop(3 * tri + order[j]);
          } else {
            int edge = A_.vertEdge[vert];
            a_.ForVert(edge, [&](int e) { edge = Closer(p, edge, e); });
            p.source.tri = edge / 3;
            p.source.prop.fill(a_.halfedge_.Prop(edge));
          }
        }
        AddPolygon(p, out);
      };
      for (size_t i = 0; i < Q.pos.size(); ++i) {
        // A sheet needs something below the vert to sweep.
        if (!(flags[i] & kNotMax) && (P.isSolid || (flags[i] & kHasLower)))
          add(i, {0, 1, 2});
        if (!P.isSolid && !(flags[i] & kNotMin) && (flags[i] & kHasHigher))
          add(i, {0, 2, 1});
      }
    }
  }

  // Vectors along each edge and to its neighbors, by coordinate.
  struct EdgeVectors {
    std::vector<double> vec[9];
    double max = 0, maxO = 0;

    EdgeVectors(const Operand& P) {
      for (const auto& e : P.edge) {
        const vec3 a = P.pos[e.a];
        const vec3 v[3] = {P.pos[e.b] - a, P.pos[e.o0] - a, P.pos[e.o1] - a};
        for (int i = 0; i < 9; ++i) vec[i].push_back(v[i / 3][i % 3]);
        max = std::max(max, la::maxelem(la::abs(v[0])));
        for (int i : {1, 2}) maxO = std::max(maxO, la::maxelem(la::abs(v[i])));
      }
    }
  };

  // Some edges of A plus those of B.
  void AddEdgeEdge(const EdgeVectors& vectorsB, size_t begin, size_t end,
                   std::vector<Polygon>& out) const {
    const size_t numB = B_.edge.size();
    const auto& vec = vectorsB.vec;
    const double maxB = vectorsB.max, maxOB = vectorsB.maxO;
    std::vector<char> maybe(numB);
    for (size_t i = begin; i < end; ++i) {
      const auto& e = A_.edge[i];
      if (A_.isSolid && !e.isConvex) continue;
      const vec3 a = A_.pos[e.a];
      const vec3 da = A_.pos[e.b] - a;
      const vec3 oa[2] = {A_.pos[e.o0] - a, A_.pos[e.o1] - a};
      const double maxA = la::maxelem(la::abs(da));
      const double maxOA =
          std::max(la::maxelem(la::abs(oa[0])), la::maxelem(la::abs(oa[1])));
      if (maxA == 0) continue;
      // Leave out most pairs without checking each number.
      const double error = maxA * maxB * std::max(maxOA, maxOB) * 0x1p-46;
      for (size_t j = 0; j < numB; ++j) {
        const double x = da.y * vec[2][j] - da.z * vec[1][j];
        const double y = da.z * vec[0][j] - da.x * vec[2][j];
        const double z = da.x * vec[1][j] - da.y * vec[0][j];
        const double a0 = x * oa[0].x + y * oa[0].y + z * oa[0].z;
        const double a1 = x * oa[1].x + y * oa[1].y + z * oa[1].z;
        const double b0 = x * vec[3][j] + y * vec[4][j] + z * vec[5][j];
        const double b1 = x * vec[6][j] + y * vec[7][j] + z * vec[8][j];
        const double lowA = a0 < a1 ? a0 : a1, highA = a0 < a1 ? a1 : a0;
        const double lowB = b0 < b1 ? b0 : b1, highB = b0 < b1 ? b1 : b0;
        const double low = lowA < lowB ? lowA : lowB;
        const double high = highA < highB ? highB : highA;
        maybe[j] = (low >= -error) | (high <= error);
      }
      for (size_t j = 0; j < numB; ++j) {
        if (!maybe[j]) continue;
        const auto& g = B_.edge[j];
        if (B_.isSolid && !g.isConvex) continue;
        const vec3 b = B_.pos[g.a];
        const vec3 db = B_.pos[g.b] - b;
        const vec3 ob[2] = {B_.pos[g.o0] - b, B_.pos[g.o1] - b};
        const vec3 n = la::cross(da, db);
        const double scale = maxA * la::maxelem(la::abs(db)) * 0x1p-46;
        // All four neighbors have to be on the same side.
        int side = 0;
        bool isStrict = false;
        const auto agrees = [&](vec3 o, double maxO, bool isA) {
          const double dot = la::dot(n, o);
          int sign = std::abs(dot) > scale * maxO ? (dot > 0 ? 1 : -1) : 0;
          if (sign == 0) {
            const auto dA = ToInt(da), dB = ToInt(db), dO = ToInt(o);
            sign = Sign(Dot(Cross(dA, dB), dO));
            if (sign != 0) {
              isStrict = true;
            } else if (isA) {
              const auto turned = Cross(ToInt(kTurn), dB);
              sign = Sign(Dot(Cross(Resize<2>(dA), turned), dO));
            } else {
              const auto turned = Cross(dA, ToInt(kTurn));
              sign = Sign(Dot(Cross(turned, Resize<2>(dB)), dO));
            }
          } else {
            isStrict = true;
          }
          if (sign == 0) return true;
          if (side == 0) side = sign;
          return side == sign;
        };
        if (!agrees(oa[0], maxOA, true) || !agrees(oa[1], maxOA, true))
          continue;
        const double maxOB =
            std::max(la::maxelem(la::abs(ob[0])), la::maxelem(la::abs(ob[1])));
        if (!agrees(ob[0], maxOB, false) || !agrees(ob[1], maxOB, false))
          continue;
        if (!isStrict) continue;
        Polygon p = {4,
                     {a + b, a + da + b, a + da + b + db, a + b + db},
                     {{{e.a, g.a}, {e.b, g.a}, {e.b, g.b}, {e.a, g.b}}}};
        if (side > 0) {
          std::swap(p.corner[1], p.corner[3]);
          std::swap(p.verts[1], p.verts[3]);
        }
        if (a_.NumProp() > 0) {
          const auto& halfedge = a_.halfedge_;
          const int edge = Closer(p, e.halfedge, halfedge.Pair(e.halfedge));
          int propA = halfedge.Prop(edge), propB = halfedge.PropEnd(edge);
          if (edge != e.halfedge) std::swap(propA, propB);
          p.source.tri = edge / 3;
          p.source.prop = {propA, propB, propB, propA};
          if (side > 0) std::swap(p.source.prop[1], p.source.prop[3]);
        }
        AddPolygon(p, out);
      }
    }
  }

  void MakeFacets() {
    Vec<Polygon> polygon;
    using Part = std::vector<Polygon>;
    const auto add = [&](size_t n, size_t work, auto f) {
      Join(polygon, InChunks<Part>(n, 1 + 2000 / (64 + work), f));
    };
    add(A_.tri.size(), B_.edge.size(), [&](size_t begin, size_t end, Part& p) {
      AddFacetVert(true, begin, end, p);
    });
    add(B_.tri.size(), A_.edge.size(), [&](size_t begin, size_t end, Part& p) {
      AddFacetVert(false, begin, end, p);
    });
    const EdgeVectors vectorsB(B_);
    add(A_.edge.size(), B_.edge.size(), [&](size_t begin, size_t end, Part& p) {
      AddEdgeEdge(vectorsB, begin, end, p);
    });
    if (!IsCancelled(ctx_)) SetFacets(polygon);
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
    const Homogeneous h = Exact(P);
    const Homogeneous k = Exact(Q);
    return Sign(h.x[axis] * k.w - k.x[axis] * h.w);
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

  void CrossPair(int f, int g, Added& added) const {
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

  void SortFacets() {
    const size_t n = facets_.size();
    const auto policy = autoPolicy(n, 1e3);
    Vec<Box> box(n, Box());
    for_each_n(policy, countAt(0_uz), n, [&](size_t i) {
      for (int j = 0; j < facets_[i].n; ++j)
        box[i].Union(Value(points_[facets_[i].vert[j]].pos));
    });
    Box all;
    for (const Box& b : box) all = all.Union(b);
    Vec<IntPair> order(n);
    for_each_n(policy, countAt(0_uz), n, [&](size_t i) {
      order[i] = {static_cast<int>(Collider::MortonCode(box[i].Center(), all)),
                  static_cast<int>(i)};
    });
    manifold::stable_sort(order.begin(), order.end());
    Vec<uint32_t> morton(n);
    leafBox_.resize_nofill(n);
    order_.resize_nofill(n);
    for_each_n(policy, countAt(0_uz), n, [&](size_t i) {
      leafBox_[i] = box[order[i].second];
      morton[i] = order[i].first;
      order_[i] = order[i].second;
    });
    collider_ = Collider(leafBox_, morton);
  }

  // Drops facets that are inside of the sum for sure. Those deep inside meet by
  // far the most others, so this only tries where there are many.
  void DropCovered() {
    constexpr size_t kMany = 256;
    InChunks<size_t>(
        order_.size(), 16, [&](size_t begin, size_t end, size_t& last) {
          size_t num = 0;
          ForNear(collider_, std::as_const(leafBox_)[(begin + end) / 2],
                  [&num](int) { ++num; });
          if (num < kMany) return;
          for (size_t i = begin; i < end; ++i) {
            Facet& F = facets_[order_[i]];
            const auto corner = [&](int k) {
              return Value(points_[F.vert[k]].pos);
            };
            bool isCovered = true;
            for (int k = 2; k < F.n && isCovered; ++k)
              isCovered = IsCovered({corner(0), corner(k - 1), corner(k)}, 0,
                                    num, last);
            if (isCovered) F.n = 0;
          }
        });
  }

  // Whether one operand covers a triangle after moving it by a vert of the
  // other one, or else covers its parts in different places. The last vert that
  // did often does again.
  bool IsCovered(const std::array<vec3, 3>& tri, int numSplit, size_t numTry,
                 size_t& last) const {
    const size_t numA = A_.pos.size();
    const size_t numVert = numA + (isSweep_ ? 0 : B_.pos.size());
    const bool isRounded = numSplit > 0;
    for (size_t i = 0; i < std::min(numTry, numVert); ++i) {
      const size_t vert = (last + i * 7919) % numVert;
      if (vert < numA ? IsInside(tri, isRounded, A_.pos[vert], B_, b_)
                      : IsInside(tri, isRounded, B_.pos[vert - numA], A_, a_)) {
        last = vert;
        return true;
      }
    }
    if (numSplit == 8) return false;
    std::array<vec3, 3> middle;  // of the edge across from each corner
    for (int i : {0, 1, 2})
      for (int j : {0, 1, 2})
        middle[i][j] =
            std::round((tri[(i + 1) % 3][j] + tri[(i + 2) % 3][j]) / 2);
    if (!IsCovered(middle, numSplit + 1, numTry, last)) return false;
    for (int i : {0, 1, 2})
      if (!IsCovered({tri[i], middle[(i + 2) % 3], middle[(i + 1) % 3]},
                     numSplit + 1, numTry, last))
        return false;
    return true;
  }

  void CrossFacets() {
    AddAll(order_.size(), 32, [&](size_t i, Added& added) {
      if (facets_[order_[i]].n == 0) return;
      ForNear(collider_, std::as_const(leafBox_)[i], [&](int j) {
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
    AddAll(refs_.size(), 64, [&](size_t i, Added& added) {
      for (size_t j = i + 1;
           j < refs_.size() && refs_[j].facet == refs_[i].facet; ++j)
        if (box[i].DoesOverlap(box[j])) CrossRefs(refs_[i], refs_[j], added);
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
      chainEnd_[seg] = end - chain_.data();
      if (end - begin == 2) return;
      int flip;
      const int axis = MainAxis(s, flip);
      SortBy(begin, end,
             [&](int p, int q) { return flip * Compare(p, q, axis) < 0; });
      for (int* p = begin + 1; p < end; ++p)
        if (Compare(p[-1], p[0], axis) == 0) sets.unite(p[-1], p[0]);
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

  void PairHalves() {
    // Group by the lower vert, then by the other one.
    const size_t numPoint = points_.size();
    const auto policy = autoPolicy(half_.size());
    Vec<int> begin(numPoint + 1, 0);
    for_each(policy, half_.begin(), half_.end(), [&](const Half& h) {
      AtomicAdd(begin[std::min(h.start, h.end) + 1], 1);
    });
    manifold::inclusive_scan(begin.begin(), begin.end(), begin.begin());
    Vec<int> order(half_.size());
    Vec<int> next = begin;
    for_each_n(policy, countAt(0_uz), half_.size(), [&](size_t i) {
      order[AtomicAdd(next[std::min(half_[i].start, half_[i].end)], 1)] = i;
    });
    // The sum of both ends stands for the other one.
    const auto ends = [&](int h) { return half_[h].start + half_[h].end; };
    for_each_n(policy, countAt(0_uz), numPoint, [&](size_t v) {
      SortBy(order.data() + begin[v], order.data() + begin[v + 1],
             [&](int a, int b) {
               return ends(a) != ends(b) ? ends(a) < ends(b) : a < b;
             });
      for (int i = begin[v]; i < begin[v + 1];) {
        const int first = i;
        while (i < begin[v + 1] && ends(order[i]) == ends(order[first])) ++i;
        PairAround(&order[first], i - first);
      }
    });
  }

  // The halves around one edge.
  void PairAround(const int* list, int num) {
    if (num == 1) {
      half_[list[0]].isInner = true;
      return;
    }
    // Look along the first half. Halves in that direction have their outside
    // on the counter-clockwise side, the others on the clockwise side.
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
    if (sorted.size() > 2) SortBy(sorted, before);

    // Facets at the same angle act as one, seen from both sides.
    struct Sheet {
      int half;
      bool hasUp, hasDown;
    };
    std::vector<Sheet> sheets;
    for (size_t i = 0; i < sorted.size(); ++i) {
      const int h = list[sorted[i]];
      const bool isNew = i == 0 || before(sorted[i - 1], sorted[i]);
      if (isNew) sheets.push_back({h, false, false});
      Sheet& s = sheets.back();
      (isUp(h) ? s.hasUp : s.hasDown) = true;
      if (h != s.half) {
        // The lowest facet stands for all.
        const int drop = half_[h].facet < half_[s.half].facet ? s.half : h;
        half_[drop].isInner = true;
        s.half = drop == h ? s.half : h;
      }
    }
    for (size_t i = 0; i < sheets.size(); ++i) {
      const Sheet& s = sheets[i];
      const Sheet& t = sheets[(i + 1) % sheets.size()];
      const bool isOpenS = s.hasUp && !s.hasDown;
      const bool isOpenT = t.hasDown && !t.hasUp;
      if (isOpenS && isOpenT) {
        half_[s.half].pair = t.half;
        half_[t.half].pair = s.half;
      } else {
        // Something solid is between them.
        if (s.hasUp) half_[s.half].isInner = true;
        if (t.hasDown) half_[t.half].isInner = true;
      }
    }
  }

  vec3 ToWorld(vec3 p) const { return p * grid_ + offset_; }
  vec3 WorldPoint(int p) const { return ToWorld(Value(points_[p].pos)); }
  vec3 WorldNormal(int f) const {
    return la::normalize(Value(planes_[f].n) * (grid_.x / grid_));
  }

  // Which side of the triangle abc the point d is on.
  static int Orient(vec3 a, vec3 b, vec3 c, vec3 d) {
    b -= a;
    c -= a;
    d -= a;
    const int sign = Sign(Dot(Cross(ToApprox(b), ToApprox(c)), ToApprox(d)));
    return sign != 0 ? sign : Sign(Dot(Cross(ToInt(b), ToInt(c)), ToInt(d)));
  }

  // Whether two triangles on the grid touch.
  static bool DoTouch(const std::array<vec3, 3>& a,
                      const std::array<vec3, 3>& b) {
    const std::array<vec3, 3>* tri[2] = {&a, &b};
    int side[2][3];  // of the corners to the other one's plane
    for (int k : {0, 1}) {
      const auto& t = *tri[1 - k];
      for (int i : {0, 1, 2})
        side[k][i] = Orient(t[0], t[1], t[2], (*tri[k])[i]);
      if (std::abs(side[k][0] + side[k][1] + side[k][2]) == 3) return false;
    }
    for (int k : {0, 1})
      for (int i : {0, 1, 2}) {
        // Does this edge go through the other triangle? If it is in its plane,
        // other edges tell.
        const int j = (i + 1) % 3;
        if (side[k][i] == side[k][j]) continue;
        const auto& t = *tri[1 - k];
        bool hasPos = false, hasNeg = false;
        for (int l : {0, 1, 2}) {
          const int turn =
              Orient((*tri[k])[i], (*tri[k])[j], t[l], t[(l + 1) % 3]);
          hasPos |= turn > 0;
          hasNeg |= turn < 0;
        }
        if (!hasPos || !hasNeg) return true;
      }
    return false;
  }

  // Whether test is true for a triangle of an operand that is near this one.
  using Triangle = std::array<vec3, 3>;
  bool AnyNear(const Triangle& tri, double distance, const Operand& P,
               const Impl& impl,
               FunctionRef<bool(const Triangle&, const Triangle&)> test) const {
    Box query;
    for (const vec3& v : tri) query.Union(v * grid_ + P.offset);
    query.min -= (distance + P.margin) * grid_;
    query.max += (distance + P.margin) * grid_;
    bool isTrue = false;
    ForNear(impl.collider_, query, [&](int i) {
      const ivec3& t = P.tri[i];
      isTrue = isTrue || test(tri, {P.pos[t[0]], P.pos[t[1]], P.pos[t[2]]});
    });
    return isTrue;
  }

  // Whether a triangle is inside of an operand that is moved, without touching
  // its surface. If its corners are rounded, it has to be far enough from there
  // for that not to matter.
  bool IsInside(std::array<vec3, 3> tri, bool isRounded, vec3 move,
                const Operand& P, const Impl& impl) const {
    constexpr double kFar = 1 << 16;
    Box box;
    for (vec3& v : tri) {
      v -= move;
      box.Union(v * grid_ + P.offset);
    }
    if (!impl.bBox_.Contains(box)) return false;
    const auto isNear = [&](const std::array<vec3, 3>& a,
                            const std::array<vec3, 3>& b) {
      if (isRounded) return DistanceTriangleTriangleSquared(a, b) < kFar * kFar;
      // One in the same plane can be on the surface without crossing an edge.
      const auto inPlane = [&b](const vec3& v) {
        return Orient(b[0], b[1], b[2], v) == 0;
      };
      return DoTouch(a, b) || std::all_of(a.begin(), a.end(), inPlane);
    };
    return !AnyNear(tri, isRounded ? kFar : 0, P, impl, isNear) &&
           IsInside(P, impl, tri[0]);
  }

  // Whether the point p of the grid is in the sum: the mirrored B placed at p
  // touches A.
  bool IsInSum(vec3 p) const {
    bool doTouch = false;
    const vec3 margin = (A_.margin + B_.margin) * grid_;
    const vec3 center = p * grid_ + A_.offset + B_.offset;
    const Box box(center - b_.bBox_.max - margin,
                  center - b_.bBox_.min + margin);
    ForNear(a_.collider_, box, [&](int i) {
      const ivec3& t = A_.tri[i];
      doTouch = doTouch ||
                AnyNear({p - A_.pos[t[0]], p - A_.pos[t[1]], p - A_.pos[t[2]]},
                        0, B_, b_, &DoTouch);
    });
    if (doTouch) return true;
    // Otherwise one can still contain a part of the other.
    if (!isSweep_)
      for (int v : B_.partVert)
        if (IsInside(A_, a_, p - B_.pos[v])) return true;
    for (int v : A_.partVert)
      if (IsInside(B_, b_, p - A_.pos[v])) return true;
    return false;
  }

  // How often an operand winds around a point of the grid, by an exact count of
  // the triangles above it. PointWinding would take what is closer than epsilon
  // for a tie. Leaves out the part of the vert own.
  static int Winding(const Operand& P, const Impl& impl, vec3 point,
                     int own = -1) {
    const vec3 grid = P.grid;
    const vec3 world = point * grid + P.offset;
    Box query(world - P.margin * grid, world + P.margin * grid);
    query.max.z = std::numeric_limits<double>::infinity();
    int winding = 0;
    ForNear(impl.collider_, query, [&](int tri) {
      if (P.part[P.tri[tri][0]] == own) return;
      Vec3<Int<1>> v[3];
      for (int i : {0, 1, 2}) v[i] = ToInt(P.pos[P.tri[tri][i]] - point);
      int side = 0;
      for (int i : {0, 1, 2}) {
        const auto& a = v[i];
        const auto& b = v[(i + 1) % 3];
        // Ties go as if the point were a bit further in x, and less so in y.
        int sign = Sign(a.x * b.y - a.y * b.x);
        if (sign == 0) sign = Sign(a.y - b.y);
        if (sign == 0) sign = Sign(b.x - a.x);
        if (sign == 0 || sign == -side) return;
        side = sign;
      }
      const int above = Sign(Dot(Cross(v[0], v[1]), v[2]));
      if (above == side) winding += side;
    });
    return winding;
  }

  static bool IsInside(const Operand& P, const Impl& impl, vec3 point) {
    return Winding(P, impl, point) > 0;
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
    ForNear(collider_, query, [&](int i) {
      const int g = order_[i];
      if (g == f || facets_[g].n == 0) return;
      // Does the line meet it?
      bool hasPos = false, hasNeg = false;
      const Facet& G = facets_[g];
      for (int j = 0; j < G.n; ++j) {
        const auto a = ToInt(Value(points_[G.vert[j]].pos) - p);
        const auto b = ToInt(Value(points_[G.vert[(j + 1) % G.n]].pos) - p);
        const int turn = Sign(a[u] * b[v] - a[v] * b[u]);
        hasPos |= turn > 0;
        hasNeg |= turn < 0;
      }
      if (hasPos && hasNeg) return;
      const Int<3> heightG = height(planes_[g]);
      const Int<2>& scaleG = planes_[g].exactN[axis];
      const int above = Sign(heightG * scaleF - heightF * scaleG) *
                        Sign(scaleF) * Sign(scaleG) * up;
      if (Sign(scaleG) == 0)
        room = 0;
      else if (above > 0)
        room =
            std::min(room, up * (ToDouble(heightG) / ToDouble(scaleG) - base));
    });
    // The planes are exact here, so that a few steps are enough.
    p[axis] = base + up * std::floor(room / 2);
    return room >= 8;
  }

  void Classify() {
    const auto policy = autoPolicy(half_.size());
    DisjointSets sets(numLoop_);
    for_each(policy, half_.begin(), half_.end(), [&](const Half& h) {
      if (h.pair >= 0) sets.unite(h.loop, half_[h.pair].loop);
    });
    std::vector<std::atomic<bool>> isInner(numLoop_);  // by set
    for_each(policy, half_.begin(), half_.end(), [&](const Half& h) {
      if (h.isInner) isInner[sets.find(h.loop)] = true;
    });
    // For each surface left, test a point next to it, by the longest edge that
    // has one.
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
                 const int set = sets.find(half_[h].loop);
                 if (half_[h].pair >= 0 && !isInner[set] &&
                     length(h) > 16 * kDistance)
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
    // Without such a point, the cell is too thin to matter.
    Vec<char> keepSet(numLoop_, false);
    for_each_n(autoPolicy(first.size(), 2), countAt(0_uz), first.size() - 1,
               ctx_, [&](size_t i) {
                 int* const begin = order.data() + first[i];
                 int* end = order.data() + first[i + 1];
                 const IntOrder isLess = isWorse;
                 std::make_heap(begin, end, isLess);
                 for (; begin < end; std::pop_heap(begin, end--, isLess)) {
                   vec3 p;
                   if (!PointOutside(*begin, p)) continue;
                   keepSet[samples[first[i]].first] = !IsInSum(p);
                   return;
                 }
               });
    keepLoop_.resize_nofill(numLoop_);
    for_each_n(autoPolicy(numLoop_), countAt(0), numLoop_,
               [&](int i) { keepLoop_[i] = keepSet[sets.find(i)]; });
  }

  // ---------------------------------------------------------------- Output

  // Whether A has normals for a facet, which it only has for its own triangles.
  bool HasNormals(int f) const {
    return sources_[f].isMoved &&
           Impl::TriHasNormals(a_.meshRelation_, sources_[f].tri);
  }

  // Gives each point of the surface the properties of the point of A that B had
  // moved there. Each triangle is part of a facet, where they are linear.
  void AddProperties(Impl& out) const {
    const size_t numProp = a_.NumProp();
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
                     Impl::TriHasNormals(a_.meshRelation_, source.tri);
                 const bool isTurned =
                     la::dot(WorldNormal(f), a_.faceNormal_[source.tri]) < 0;
                 for (size_t i = 0; i < numProp; ++i) {
                   double x[3];
                   for (int j : {0, 1, 2})
                     x[j] = a_.properties_[numProp * source.prop[at[j]] + i];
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
    return Value(P.pos) - A_.move[P.a] - B_.move[P.b];
  }

  // A plane without the moves.
  Target UnmovedPlane(int id) const {
    const int num = facets_.size();
    const Facet& F = facets_[id < num ? id : (id - num) / 4];
    Polygon p = {3};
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

  void Output(Impl& out) {
    const int numHalf = half_.size();
    const auto keep = [&](int h) { return keepLoop_[half_[h].loop]; };
    // Drop edges inside of a facet.
    const auto isFlat = [&](int h) {
      return half_[half_[h].pair].facet == half_[h].facet;
    };
    // The halves around a vert, linked through their pairs, share one vert. But
    // a face must not have a vert twice, since its triangles could then connect
    // it to itself. So where a facet comes back, continue with a copy.
    std::vector<int> vert(numHalf, -1);
    std::vector<int> point;  // of each vert
    std::vector<int> lastVert(facets_.size(), -1);
    struct Copies {
      int first, last;  // verts
      int facet;
    };
    std::vector<Copies> copies;
    for (int start = 0; start < numHalf; ++start) {
      if (!keep(start) || isFlat(start) || vert[start] >= 0) continue;
      const int first = out.vertPos_.size();
      int v = first - 1;
      int h = start;
      do {
        const bool isNewFace = !isFlat(h);
        h = half_[half_[h].pair].next;
        int& last = lastVert[half_[h].facet];
        if (v < first || (isNewFace && last == v)) {
          out.vertPos_.push_back(WorldPoint(half_[h].start));
          point.push_back(half_[h].start);
          ++v;
        }
        last = v;
        vert[h] = v;
      } while (h != start);
      if (v > first) copies.push_back({first, v, half_[start].facet});
    }
    Vec<int> faceEdge;
    Vec<Halfedge> faceHalfedge;
    Vec<TriRef> halfedgeRef;
    const bool hasProp = a_.NumProp() > 0;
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
    std::vector<int> new2old, old2new(numHalf, -1);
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
    if (faceHalfedge.empty()) return;
    out.CalculateBBox();
    out.Face2Tri(faceEdge, faceHalfedge, halfedgeRef);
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
    MoveBack(out, point);
    // Verts that the moves pulled apart can meet again only now.
    const auto isShort = [&](size_t e) {
      return out.halfedge_.Valid(e) &&
             la::distance(out.vertPos_[out.halfedge_.Start(e)],
                          out.vertPos_[out.halfedge_.End(e)]) < out.epsilon_;
    };
    if (std::any_of(countAt(0_uz), countAt(out.halfedge_.size()), isShort))
      out.RemoveDegenerates();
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
}  // namespace

namespace manifold {

/**
 * Makes this the minkowski sum of two solids that are not empty, or the sweep
 * of b over the surface of a. Leaves it unfinished if cancelled.
 */
void Manifold::Impl::Convolve(const Impl& a, const Impl& b, bool isSweep,
                              ExecutionContext::Impl* ctx) {
  Convolution(a, b, isSweep, ctx).Run(*this);
}
}  // namespace manifold
