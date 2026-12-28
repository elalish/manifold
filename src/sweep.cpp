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

// All poses in one list. The verts of each are at its size times its number.
struct SweepPath {
  VecView<const vec3> pos;
  VecView<const vec3> outward;  // the way of each vert that Outward() gives
};

class PathSweep : public Arrangement {
 public:
  using Arrangement::Outward;

  PathSweep(const Impl& in, const SweepPath& path, ExecutionContext::Impl* ctx)
      : Arrangement(in, ctx),
        numVert_(in.NumVert()),
        numTri_(in.NumTri()),
        numStep_(path.pos.size() / numVert_ - 1),
        pos_(path.pos.size()),
        move_(pos_.size()) {
    canCancel_ = true;
    Box box;
    for (const vec3& p : path.pos) box.Union(p);
    step_ = in.relPrecision_ * box.Scale() / 4;
    SetGrid(box.Size() / 2.0 + 4 * step_);
    const auto round = [](double x) { return std::round(x); };
    offset_ = la::apply(round, box.Center() / grid_) * grid_;
    for_each_n(
        autoPolicy(pos_.size()), countAt(0_uz), pos_.size(), [&](size_t i) {
          move_[i] = la::apply(round, step_ * path.outward[i] / grid_);
          pos_[i] =
              la::apply(round, (path.pos[i] - offset_) / grid_) + move_[i];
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
      AddOutline(p, first);
    }
    Join(polygon, std::vector<Part>{first});
    Join(polygon, parts);
    SetFacets(polygon);
  }

  // Counts the facets above the point.
  bool IsInSolid(vec3 point) const override {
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
    // It is negative where the solid is inside out. Leave that out as well.
    return winding != 0;
  }
};

Impl SweepAlong(const Impl& in, const SweepPath& path,
                ExecutionContext::Impl* ctx) {
  // Most paths are below this. Above it, the parts and their union are faster.
  constexpr double kMaxNear = 64;
  const size_t numVert = in.NumVert();
  const size_t numPose = path.pos.size() / numVert;
  Impl sweep;
  sweep.relPrecision_ = in.relPrecision_;
  if (PathSweep(in, path, ctx)
          .Run(sweep, numPose > 2 ? kMaxNear
                                  : std::numeric_limits<double>::infinity()))
    return sweep;
  // A solid that turns in place has all of its poses in one spot. Then what is
  // hidden inside has to go before there is too much of it.
  const size_t middle = numPose / 2;
  Impl half[2];
  for_each_n(ExecutionPolicy::Par, countAt(0), 2, [&](int i) {
    const size_t begin = i == 0 ? 0 : middle * numVert;
    const size_t end = i == 0 ? (middle + 1) * numVert : path.pos.size();
    half[i] = SweepAlong(in,
                         {path.pos.view(begin, end - begin),
                          path.outward.view(begin, end - begin)},
                         ctx);
  });
  // Both count their faces from zero, and equal numbers would let them merge.
  if (in.NumProp() > 0) {
    int numFace = 0;
    for (const TriRef& ref : half[0].meshRelation_.triRef)
      numFace = std::max(numFace, ref.faceID + 1);
    for (TriRef& ref : half[1].meshRelation_.triRef) ref.faceID += numFace;
  }
  return Boolean3(half[0], half[1], OpType::Add, ctx).Result(OpType::Add);
}
}  // namespace

namespace manifold {

/**
 * The space that this solid, which is not empty, passes through.
 */
Manifold::Impl Manifold::Impl::Sweep(const std::vector<mat3x4>& path,
                                     ExecutionContext::Impl* ctx) const {
  const size_t numVert = NumVert();
  int numTilted;
  const Vec<vec3> outward = PathSweep::Outward(*this, numTilted);
  Vec<vec3> pos(path.size() * numVert), out(pos.size());
  for_each_n(autoPolicy(pos.size()), countAt(0_uz), pos.size(), [&](size_t i) {
    const size_t step = i / numVert;
    pos[i] = path[step] * vec4(vertPos_[i % numVert], 1.0);
    mat3 turn(path[step]);
    // At both ends, a flat solid also moves along its normal, so that a loop
    // closes.
    if ((step == 0 || step == path.size() - 1) && turn[2] == vec3(0.0))
      turn[2] = SafeNormalize(la::cross(turn[0], turn[1]));
    out[i] = turn * outward[i % numVert];
  });
  return SweepAlong(*this, {pos, out}, ctx);
}

/**
 * The same, but warpFunc gives the poses, at times from zero to one.
 */
Manifold::Impl Manifold::Impl::Sweep(
    int numSteps, std::function<void(VecView<vec3>, double)> warpFunc,
    ExecutionContext::Impl* ctx) const {
  const size_t numVert = NumVert();
  Impl pose = *this;
  Vec<vec3> pos((numSteps + 1_uz) * numVert), out(pos.size());
  for (int step = 0; step <= numSteps; ++step) {
    if (IsCancelled(ctx)) return pose;
    const double time = static_cast<double>(step) / numSteps;
    pose.vertPos_ = vertPos_;
    warpFunc(pose.vertPos_, time);
    Box box;
    for (const vec3& p : pose.vertPos_) box.Union(p);
    // Rounding can turn a flat pose over, but its volume stays tiny.
    constexpr double kFlat = 1e-12;
    const bool isFinite = pose.IsFinite();
    if (!isFinite ||
        pose.GetProperty(Property::Volume) <
            -kFlat * box.Scale() * pose.GetProperty(Property::SurfaceArea)) {
      pose.MakeEmpty(isFinite ? Error::InvalidConstruction
                              : Error::NonFiniteVertex);
      return pose;
    }
    pose.SetFaceAndVertNormals();
    int numTilted;
    const Vec<vec3> outward = PathSweep::Outward(pose, numTilted);
    std::copy(pose.vertPos_.begin(), pose.vertPos_.end(),
              pos.begin() + step * numVert);
    std::copy(outward.begin(), outward.end(), out.begin() + step * numVert);
  }
  return SweepAlong(*this, {pos, out}, ctx);
}
}  // namespace manifold
