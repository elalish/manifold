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

#include "arrangement.h"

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
// All steps run in parallel. Each makes the same lists in the same order for
// any number of threads.

namespace {
using namespace manifold;
using namespace manifold::arrangement;

struct Operand {
  struct Edge {
    int a, b;    // ends
    int o0, o1;  // the other verts of the two triangles
    int halfedge;
    bool isConvex;
  };
  std::vector<vec3> pos;  // integers
  std::vector<ivec3> tri;
  std::vector<Edge> edge;
  std::vector<int> vertEdge;  // a halfedge that starts at each vert
  vec3 offset;
  vec3 grid;
  double max = 0;
  // Whether only facets that face outward count. Otherwise the surface is a
  // sheet with two sides.
  bool isSolid = false;
};

// Breaks ties: B is thought to be turned about this axis by an infinitesimal
// angle. Any direction not related to the input will do.
const vec3 kTurn(7919, 5501, 3271);

class Convolution : public Arrangement {
 public:
  // The sum of A and B, or the sweep of B over the surface of A.
  Convolution(const Impl& a, const Impl& b, bool isSweep,
              ExecutionContext::Impl* ctx)
      : Arrangement(a, ctx), a_(a), b_(b), isSweep_(isSweep) {
    SetGrid((a.bBox_.Size() + b.bBox_.Size()) / 2.0);
    A_ = Load(a);
    B_ = Load(b);
  }

  // Whether an operand is free of self-intersections and winds once around its
  // inside. Then only facets that face outward can be on the boundary.
  bool IsSolid(const Operand& P, const Impl& impl) const {
    Convolution own(*this);
    Vec<Polygon> polygon;
    for (const ivec3& t : P.tri)
      polygon.push_back({3, {P.pos[t[0]], P.pos[t[1]], P.pos[t[2]]}});
    own.SetFacets(polygon);
    if (own.facets_.size() != P.tri.size()) return false;
    own.MakeCollider();
    own.CrossFacets();
    if (!own.refs_.empty()) return false;
    const std::vector<int> part = PartOfVert(impl);
    std::map<int, double> volume;
    for (const ivec3& t : P.tri)
      volume[part[t[0]]] +=
          la::dot(la::cross(P.pos[t[0]], P.pos[t[1]]), P.pos[t[2]]);
    for (const auto& v : volume) {
      const int outside = Winding(P, impl, P.pos[v.first], [&](int tri) {
        return part[P.tri[tri][0]] != v.first;
      });
      if (outside != (v.second > 0 ? 0 : 1)) return false;
    }
    return true;
  }

  static std::vector<int> PartOfVert(const Impl& m) {
    DisjointSets sets(m.NumVert());
    for (size_t e = 0; e < m.halfedge_.size(); ++e)
      if (m.halfedge_.IsForward(e))
        sets.unite(m.halfedge_.Start(e), m.halfedge_.End(e));
    std::vector<int> part(m.NumVert());
    for (size_t v = 0; v < part.size(); ++v) part[v] = sets.find(v);
    return part;
  }

 private:
  const Impl &a_, &b_;
  Operand A_, B_;
  bool isSweep_;

  Operand Load(const Impl& in) {
    Operand out;
    const vec3 middle = in.bBox_.Center();
    const vec3 size = in.bBox_.Size();
    const vec3 center =
        la::apply([](double x) { return std::round(x); }, middle / grid_) *
        grid_;
    offset_ += center;
    out.offset = center;
    out.grid = grid_;
    for (const vec3& v : in.vertPos_) {
      vec3 p;
      for (int i : {0, 1, 2})
        // Too small for the grid would leave a point, which sweeps nothing.
        p[i] = size[i] < 2 * grid_[i]
                   ? (v[i] > middle[i]) - (v[i] < middle[i])
                   : std::round((v[i] - center[i]) / grid_[i]);
      out.pos.push_back(p);
      out.max = std::max(out.max, la::maxelem(la::abs(p)));
    }
    for (size_t t = 0; t < in.NumTri(); ++t)
      out.tri.push_back({in.halfedge_.Start(3 * t),
                         in.halfedge_.Start(3 * t + 1),
                         in.halfedge_.Start(3 * t + 2)});
    out.vertEdge.resize(in.NumVert());
    for (int e = 0; e < static_cast<int>(in.halfedge_.size()); ++e) {
      out.vertEdge[in.halfedge_.Start(e)] = e;
      if (!in.halfedge_.IsForward(e)) continue;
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
    return out;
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
        for (int j : {0, 1, 2}) p.corner[j] = P.pos[t[order[j]]] + Q.pos[vert];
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
        Polygon p = {4, {a + b, a + da + b, a + da + b + db, a + b + db}};
        if (side > 0) std::swap(p.corner[1], p.corner[3]);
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

  void MakeFacets() override {
    A_.isSolid = !isSweep_ && IsSolid(A_, a_);
    B_.isSolid = IsSolid(B_, b_);
    partVertA_ = PartVerts(a_);
    partVertB_ = PartVerts(b_);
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

  // Whether the point p of the grid is in the sum: the mirrored B placed at p
  // touches A.
  bool IsInSolid(vec3 p) const override {
    bool doTouch = false;
    const vec3 margin = 4.0 * grid_;
    const auto world = [&](vec3 v, const Operand& P) {
      return v * grid_ + P.offset;
    };
    auto recordA = [&](int, int i) {
      if (doTouch) return;
      std::array<vec3, 3> a, mirrored;
      Box query;
      for (int k : {0, 1, 2}) {
        a[k] = A_.pos[A_.tri[i][k]];
        mirrored[k] = p - a[k];
        query.Union(world(mirrored[k], B_));
      }
      query.min -= margin;
      query.max += margin;
      auto recordB = [&](int, int j) {
        const ivec3& t = B_.tri[j];
        doTouch = doTouch ||
                  DoTouch(mirrored, {B_.pos[t[0]], B_.pos[t[1]], B_.pos[t[2]]});
      };
      auto recorder = MakeSimpleRecorder(recordB);
      b_.collider_.Collisions(recorder, [&](int) { return query; }, 1, false);
    };
    auto recorder = MakeSimpleRecorder(recordA);
    const vec3 center = world(p, A_) + B_.offset;
    const Box box(center - b_.bBox_.max - margin,
                  center - b_.bBox_.min + margin);
    a_.collider_.Collisions(recorder, [&](int) { return box; }, 1, false);
    if (doTouch) return true;
    // Otherwise one can still contain a part of the other.
    if (!isSweep_)
      for (int v : partVertB_)
        if (IsInside(A_, a_, p - B_.pos[v])) return true;
    for (int v : partVertA_)
      if (IsInside(B_, b_, p - A_.pos[v])) return true;
    return false;
  }

  // How often an operand winds around a point of the grid, by an exact count of
  // the triangles above it. PointWinding would take what is closer than epsilon
  // for a tie.
  template <typename F>
  static int Winding(const Operand& P, const Impl& impl, vec3 point, F useTri) {
    const vec3 grid = P.grid;
    const vec3 world = point * grid + P.offset;
    Box query(world - 4.0 * grid, world + 4.0 * grid);
    query.max.z = std::numeric_limits<double>::infinity();
    int winding = 0;
    auto record = [&](int, int tri) {
      if (!useTri(tri)) return;
      Vec3<Int<1>> v[3];
      for (int i : {0, 1, 2}) v[i] = ToInt(P.pos[P.tri[tri][i]] - point);
      winding += CrossingAbove(v);
    };
    auto recorder = MakeSimpleRecorder(record);
    impl.collider_.Collisions(recorder, [&](int) { return query; }, 1, false);
    return winding;
  }

  static bool IsInside(const Operand& P, const Impl& impl, vec3 point) {
    return Winding(P, impl, point, [](int) { return true; }) > 0;
  }

  std::vector<int> partVertA_, partVertB_;

  static std::vector<int> PartVerts(const Impl& m) {
    const std::vector<int> part = PartOfVert(m);
    std::vector<int> verts;
    for (size_t v = 0; v < part.size(); ++v)
      if (part[v] == static_cast<int>(v)) verts.push_back(v);
    return verts;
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
