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
// What just touches would leave a gap when rounding pulls it apart. So as in a
// Boolean, the verts of A, B or both first move outward, by a quarter of the
// precision in all, and the result moves back.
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
  std::vector<vec3> pos;   // integers
  std::vector<vec3> move;  // how much of pos is not in the input
  double margin = 4;       // that covers moves and rounding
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
    step_ = std::min(a.relPrecision_, b.relPrecision_) *
            (a.bBox_.Scale() + b.bBox_.Scale()) / 4;
    SetGrid((a.bBox_.Size() + b.bBox_.Size()) / 2.0 + 2 * step_);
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
  bool IsSolid(const Operand& P, const Impl& impl) const {
    Convolution own(*this);
    Vec<Polygon> polygon;
    for (const ivec3& t : P.tri)
      polygon.push_back({3, {P.pos[t[0]], P.pos[t[1]], P.pos[t[2]]}});
    own.SetFacets(polygon);
    if (own.facets_.size() != P.tri.size()) return false;
    own.SortFacets();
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

  vec3 MoveOf(const Point& sum) const override {
    return A_.move[sum.a] + B_.move[sum.b];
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

  // Drops facets that are inside of the sum for sure. Those deep inside meet by
  // far the most others, so this only tries where there are many.
  void DropCovered() override {
    constexpr size_t kMany = 256;
    InChunks<size_t>(
        order_.size(), 16, [&](size_t begin, size_t end, size_t& last) {
          size_t num = 0;
          ForNear(order_[(begin + end) / 2], [&num](int) { ++num; });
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
  template <typename F>
  bool AnyNear(const std::array<vec3, 3>& tri, double distance,
               const Operand& P, const Impl& impl, F test) const {
    Box query;
    for (const vec3& v : tri) query.Union(v * grid_ + P.offset);
    query.min -= (distance + P.margin) * grid_;
    query.max += (distance + P.margin) * grid_;
    bool isTrue = false;
    auto record = [&](int, int i) {
      const ivec3& t = P.tri[i];
      isTrue = isTrue || test(tri, {P.pos[t[0]], P.pos[t[1]], P.pos[t[2]]});
    };
    auto recorder = MakeSimpleRecorder(record);
    impl.collider_.Collisions(recorder, [&](int) { return query; }, 1, false);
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
  bool IsInSolid(vec3 p) const override {
    bool doTouch = false;
    auto record = [&](int, int i) {
      const ivec3& t = A_.tri[i];
      doTouch = doTouch ||
                AnyNear({p - A_.pos[t[0]], p - A_.pos[t[1]], p - A_.pos[t[2]]},
                        0, B_, b_, DoTouch);
    };
    auto recorder = MakeSimpleRecorder(record);
    const vec3 margin = (A_.margin + B_.margin) * grid_;
    const vec3 center = p * grid_ + A_.offset + B_.offset;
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
    Box query(world - P.margin * grid, world + P.margin * grid);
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
