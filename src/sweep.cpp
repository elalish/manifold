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
#include "boolean3.h"

// Between two poses each triangle sweeps a prism, which is split into three
// tetrahedra. Some enter new space, and the others leave it. The surface of the
// first pose and of all that enter is closed, and winds around a point as often
// as the solid gets there. Most of it cancels: what is left are the first and
// last pose, and the silhouettes in between.
//
// All verts are rounded to a common grid first, so every decision is exact.
// They also move outward by a quarter of the precision, so that no gap stays
// where the path passes right beside itself. The result moves back.

namespace {
using namespace manifold;
using namespace manifold::arrangement;

class PathSweep : public Arrangement {
 public:
  PathSweep(const Impl& in, const std::vector<mat3x4>& path,
            ExecutionContext::Impl* ctx, bool isMoved)
      : Arrangement(in, ctx),
        numVert_(in.NumVert()),
        numTri_(in.NumTri()),
        numStep_(path.size() - 1),
        pos_(path.size() * numVert_),
        move_(pos_.size()) {
    canCancel_ = true;
    const auto policy = autoPolicy(pos_.size());
    for_each_n(policy, countAt(0_uz), pos_.size(), [&](size_t i) {
      pos_[i] = path[i / numVert_] * vec4(in.vertPos_[i % numVert_], 1.0);
    });
    Box box;
    for (const vec3& p : pos_) box.Union(p);
    step_ = isMoved ? in.relPrecision_ * box.Scale() / 4 : 0;
    SetGrid(box.Size() / 2.0 + 4 * step_);
    const auto round = [](double x) { return std::round(x); };
    offset_ = la::apply(round, box.Center() / grid_) * grid_;
    int numTilted;
    const Vec<vec3> outward = Outward(in, numTilted);
    for_each_n(policy, countAt(0_uz), pos_.size(), [&](size_t i) {
      const vec3 move = mat3(path[i / numVert_]) * outward[i % numVert_];
      move_[i] = la::apply(round, step_ * move / grid_);
      pos_[i] = la::apply(round, (pos_[i] - offset_) / grid_) + move_[i];
    });
  }

 private:
  size_t numVert_, numTri_, numStep_;
  Vec<vec3> pos_;   // of each vert in each pose, integers
  Vec<vec3> move_;  // how much of it is not in the input

  vec3 MoveOf(const Point& p) const override { return move_[p.a]; }

  // A triangle with its verts in ascending order, so that neighbors split the
  // side they share in the same way.
  struct Sorted {
    int tri;
    int v[3];
    int start[3];   // the halfedge that starts at each vert
    int side[3];    // those between verts 0 and 1, 1 and 2, 0 and 2
    bool isTurned;  // Sorting turned it over.
  };

  Sorted Sort(int tri) const {
    Sorted s;
    s.tri = tri;
    int* e = s.start;
    for (int i : {0, 1, 2}) e[i] = 3 * tri + i;
    const auto vert = [&](int edge) { return in_.halfedge_.Start(edge); };
    s.isTurned = (vert(e[0]) > vert(e[1])) ^ (vert(e[1]) > vert(e[2])) ^
                 (vert(e[0]) > vert(e[2]));
    SortBy(e, e + 3, [&](int a, int b) { return vert(a) < vert(b); });
    for (int i : {0, 1, 2}) s.v[i] = vert(e[i]);
    // Of two corners, the side starts at the one before the other.
    const auto between = [](int a, int b) {
      return NextHalfedge(a) == b ? a : b;
    };
    s.side[0] = between(e[0], e[1]);
    s.side[1] = between(e[1], e[2]);
    s.side[2] = between(e[0], e[2]);
    return s;
  }

  void MakeFacets() override {
    // The tetrahedra of the sorted verts a, that move to b.
    enum { a0, a1, a2, b0, b1, b2 };
    constexpr int kTet[3][4] = {
        {a0, a1, a2, b2}, {a0, a1, b1, b2}, {a0, b0, b1, b2}};
    // The two that have the lower and upper half of each side of the prism.
    constexpr int kSide[3][2] = {{1, 2}, {0, 1}, {0, 2}};
    const auto vert = [&](size_t step, const Sorted& s, int i) -> int {
      return (step + i / 3) * numVert_ + s.v[i % 3];
    };
    const auto prop = [&](const Sorted& s, int i) {
      return in_.halfedge_.Prop(s.start[i % 3]);
    };
    const size_t numPrism = numStep_ * numTri_;
    Vec<char> enters(3 * numPrism);
    for_each_n(autoPolicy(numPrism, 1e3), countAt(0_uz), numPrism, ctx_,
               [&](size_t i) {
                 const Sorted s = Sort(i % numTri_);
                 for (int k : {0, 1, 2}) {
                   vec3 p[4];
                   for (int j : {0, 1, 2, 3})
                     p[j] = pos_[vert(i / numTri_, s, kTet[k][j])];
                   const int sign = Orient(p[0], p[1], p[2], p[3]);
                   enters[3 * i + k] = sign == (s.isTurned ^ (k == 1) ? -1 : 1);
                 }
               });
    if (IsCancelled(ctx_)) return;

    // The faces between a tetrahedron that enters and one that doesn't.
    using Part = std::vector<Outline>;
    Vec<Outline> polygon;
    const auto isIn = [&](size_t step, size_t tri, int k) -> bool {
      return enters[3 * (step * numTri_ + tri) + k];
    };
    const auto parts = InChunks<Part>(
        numPrism, 1024, [&](size_t begin, size_t end, Part& out) {
          for (size_t i = begin; i < end; ++i) {
            const size_t step = i / numTri_, tri = i % numTri_;
            if (!isIn(step, tri, 0) && !isIn(step, tri, 1) &&
                !isIn(step, tri, 2))
              continue;
            const Sorted s = Sort(tri);
            // The first three corners face away from the fourth if the
            // tetrahedron is positive.
            const auto add = [&](int k, int p, int q, int r) {
              if (!isIn(step, tri, k)) return;
              if (s.isTurned ^ (k == 1)) std::swap(q, r);
              Outline facet = {3};
              facet.source.tri = s.tri;
              const int corner[3] = {p, q, r};
              for (int j : {0, 1, 2}) {
                const int v = vert(step, s, corner[j]);
                facet.corner[j] = pos_[v];
                facet.verts[j] = {v, 0};
                facet.source.prop[j] = prop(s, corner[j]);
              }
              AddOutline(facet, out);
            };
            const auto side = [&](int i, bool isUpper) {
              const int pair = in_.halfedge_.Pair(s.side[i]);
              const Sorted t = Sort(pair / 3);
              const int j = std::find(t.side, t.side + 3, pair) - t.side;
              return isIn(step, t.tri, kSide[j][isUpper]);
            };
            // (p0, p1, p2, p3) has the outward faces (p0, p2, p1),
            // (p0, p1, p3), (p1, p2, p3) and (p0, p3, p2).
            if (step > 0 && !isIn(step - 1, tri, 2)) add(0, a0, a2, a1);
            if (!isIn(step, tri, 1)) add(0, a0, a1, b2);
            if (!side(1, false)) add(0, a1, a2, b2);
            if (!side(2, false)) add(0, a0, b2, a2);

            if (!side(0, false)) add(1, a0, b1, a1);
            if (!isIn(step, tri, 0)) add(1, a0, a1, b2);
            if (!side(1, true)) add(1, a1, b1, b2);
            if (!isIn(step, tri, 2)) add(1, a0, b2, b1);

            if (!side(0, true)) add(2, a0, b1, b0);
            if (!side(2, true)) add(2, a0, b0, b2);
            if (step + 1 == numStep_ || !isIn(step + 1, tri, 0))
              add(2, b0, b1, b2);
            if (!isIn(step, tri, 1)) add(2, a0, b2, b1);
          }
        });
    if (IsCancelled(ctx_)) return;
    // The first pose, where nothing enters from it.
    Part first;
    for (size_t tri = 0; tri < numTri_; ++tri) {
      if (numStep_ > 0 && isIn(0, tri, 0)) continue;
      Outline p = {3, {}};
      p.source.tri = tri;
      for (int i : {0, 1, 2}) {
        const int v = in_.halfedge_.Start(3 * tri + i);
        p.corner[i] = pos_[v];
        p.verts[i] = {v, 0};
        p.source.prop[i] = in_.halfedge_.Prop(3 * tri + i);
      }
      if (numStep_ == 0) {
        const auto start = p.corner.begin();
        const auto turn = std::min_element(start, start + 3) - start;
        const auto rotate = [turn](auto& a) {
          std::rotate(a.begin(), a.begin() + turn, a.begin() + 3);
        };
        rotate(p.corner);
        rotate(p.verts);
        rotate(p.source.prop);
      }
      AddOutline(p, first);
    }
    // All ids follow from the order of the facets, and what is equal goes by
    // id. With one pose they are in order of position, starting from the lowest
    // corner, so that the order of the input changes neither positions nor
    // numbering. It does choose the properties of equal triangles: those of the
    // first.
    if (numStep_ == 0)
      manifold::stable_sort(first.begin(), first.end(),
                            [](const Outline& a, const Outline& b) {
                              return a.corner < b.corner;
                            });
    Join(polygon, std::vector<Part>{first});
    Join(polygon, parts);
    SetFacets(polygon);
  }

  // Counts the facets above the point.
  int Winding(vec3 point) const override {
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
    return winding;
  }

  // It is negative where the solid is inside out. Leave that out as well.
  bool IsInSolid(vec3 point) const override { return Winding(point) != 0; }
};
}  // namespace

namespace manifold {

/**
 * The space that this solid, which is not empty, passes through.
 */
Manifold::Impl Manifold::Impl::Sweep(const std::vector<mat3x4>& path,
                                     ExecutionContext::Impl* ctx,
                                     bool isMoved) const {
  // Most paths are below this. Above it, the parts and their union are faster.
  constexpr double kMaxNear = 64;
  Impl sweep;
  sweep.relPrecision_ = relPrecision_;
  // The move sets the tolerance otherwise.
  if (!isMoved) sweep.epsilon_ = epsilon_;
  if (PathSweep(*this, path, ctx, isMoved)
          .Run(sweep, path.size() > 2
                          ? kMaxNear
                          : std::numeric_limits<double>::infinity()))
    return sweep;
  // A solid that turns in place has all of its poses in one spot. Then what is
  // hidden inside has to go before there is too much of it.
  const auto middle = path.begin() + path.size() / 2;
  Impl half[2];
  for_each_n(ExecutionPolicy::Par, countAt(0), 2, [&](int i) {
    half[i] = i == 0 ? Sweep({path.begin(), middle + 1}, ctx)
                     : Sweep({middle, path.end()}, ctx);
  });
  // Both count their faces from zero, and equal numbers would let them merge.
  if (NumProp() > 0) {
    int numFace = 0;
    for (const TriRef& ref : half[0].meshRelation_.triRef)
      numFace = std::max(numFace, ref.faceID + 1);
    for (TriRef& ref : half[1].meshRelation_.triRef) ref.faceID += numFace;
  }
  return Boolean3(half[0], half[1], OpType::Add, ctx).Result(OpType::Add);
}
}  // namespace manifold
