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
// Where a function turns parts of the solid inside out, those also take space
// when they leave it. So then all of the tetrahedra count.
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
  bool canFold = false;         // whether parts can be inside out
};

class PathSweep : public WindingArrangement {
 public:
  using Arrangement::Outward;

  PathSweep(const Impl& in, const SweepPath& path, double thickness,
            ExecutionContext::Impl* ctx)
      : WindingArrangement(in, ctx),
        numVert_(in.NumVert()),
        numTri_(in.NumTri()),
        numStep_(path.pos.size() / numVert_ - 1),
        canFold_(path.canFold),
        pos_(path.pos.size()),
        move_(pos_.size()),
        diagonal_(numStep_ * in.halfedge_.size()) {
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
    ChooseDiagonals(thickness);
  }

 private:
  size_t numVert_, numTri_, numStep_;
  bool canFold_;
  Vec<vec3> pos_;   // of each vert in each pose, integers
  Vec<vec3> move_;  // how much of it is not in the input
  // How to split the side that each halfedge sweeps in each step: from the
  // first place of its start to the last place of its end, or the other way.
  static constexpr int kIsFirst = 1, kIsAny = 2;  // any if both ways are fine
  static constexpr int kNumTet = 4;  // tetrahedra for each step of a triangle
  Vec<char> diagonal_;

  vec3 MoveOf(const Point& p) const override { return move_[p.a]; }

  // Where a face turns about a line inside of it, one end of an edge moves out
  // and the other one in. The side that it sweeps crosses itself, and one of
  // its diagonals is outside of the solid in both poses. Take the other one, or
  // the wedge in between would count as space that the solid passes through.
  void ChooseDiagonals(double thickness) {
    const size_t numEdge = in_.halfedge_.size();
    // Moves within the precision don't turn a face.
    const double noise = 4 * step_;
    // After a large turn, both diagonals can be outside of a thin solid.
    const double minCos = cosd(20);
    // The wedges at both sides of a thin plate are the smallest if they are one
    // and the same, which they often are if both sides choose by number.
    const double maxOut = 10 * thickness;
    for_each_n(
        autoPolicy(diagonal_.size(), 1e4), countAt(0_uz), diagonal_.size(),
        ctx_, [&](size_t i) {
          const int edge = i % numEdge, pair = in_.halfedge_.Pair(edge);
          if (edge > pair) return;
          const size_t from = i / numEdge * numVert_, to = from + numVert_;
          const int a = in_.halfedge_.Start(edge),
                    b = in_.halfedge_.Start(pair);
          const vec3 moveA = grid_ * (pos_[to + a] - pos_[from + a]);
          const vec3 moveB = grid_ * (pos_[to + b] - pos_[from + b]);
          // How much more the first end moves out of the faces that turn
          double out = 0;
          const auto addFace = [&](int tri) {
            vec3 n[2];
            for (int k : {0, 1}) {
              vec3 p[3];
              for (int j : {0, 1, 2})
                p[j] = pos_[(k == 0 ? from : to) +
                            in_.halfedge_.Start(3 * tri + j)];
              n[k] = la::cross(grid_ * (p[1] - p[0]), grid_ * (p[2] - p[0]));
            }
            const vec3 mid = n[0] + n[1];
            const double outA = la::dot(moveA, mid), outB = la::dot(moveB, mid);
            if ((outA < 0) == (outB < 0)) return;
            const double length = la::length(mid);
            if (std::min(std::abs(outA), std::abs(outB)) > noise * length &&
                la::dot(n[0], n[1]) >
                    minCos * la::length(n[0]) * la::length(n[1]) &&
                std::abs(outA - outB) < maxOut * length)
              out += (outA - outB) / length;
          };
          if (la::length2(moveA - moveB) > noise * noise) {
            addFace(edge / 3);
            addFace(pair / 3);
          }
          const bool isFirst = out != 0 ? out > 0 : a < b;
          const int any = out == 0 ? kIsAny : 0;
          diagonal_[i] = static_cast<char>(any | (isFirst ? kIsFirst : 0));
          diagonal_[i - edge + pair] =
              static_cast<char>(any | (isFirst ? 0 : kIsFirst));
        });
  }

  // A triangle with its verts in the order that splits the sides of its prism:
  // each from the first place of the earlier vert to the last place of the
  // later one. If they go in a circle, the side of verts 0 and 2 is the other
  // way around. That is one where both ways are fine, if there is any.
  struct Sorted {
    int tri;
    int v[3];
    int start[3];   // the halfedge that starts at each vert
    int side[3];    // those between verts 0 and 1, 1 and 2, 0 and 2
    bool isTurned;  // Sorting turned it over.
    bool isCircle;
  };

  Sorted Sort(size_t step, int tri) const {
    Sorted s;
    s.tri = tri;
    int* e = s.start;
    const char* side = &diagonal_[step * in_.halfedge_.size() + 3 * tri];
    const auto isFirst = [side](int i) { return (side[i] & kIsFirst) != 0; };
    s.isCircle = isFirst(0) == isFirst(1) && isFirst(1) == isFirst(2);
    int rank[3];
    if (s.isCircle) {
      const int last = side[0] & kIsAny ? 0 : side[1] & kIsAny ? 1 : 2;
      rank[last] = isFirst(0) ? 2 : 0;
      rank[Next3(last)] = 2 - rank[last];
      rank[Prev3(last)] = 1;
    } else {
      // The number of verts that come before
      for (int i : {0, 1, 2}) rank[i] = !isFirst(i) + isFirst(Prev3(i));
    }
    s.isTurned =
        (rank[0] > rank[1]) ^ (rank[1] > rank[2]) ^ (rank[0] > rank[2]);
    for (int i : {0, 1, 2}) e[rank[i]] = 3 * tri + i;
    for (int i : {0, 1, 2}) s.v[i] = in_.halfedge_.Start(e[i]);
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
    // The tetrahedra of the sorted verts a, that move to b. The last one is
    // only there in a circle, and turns the diagonal between verts 0 and 2
    // around.
    enum { a0, a1, a2, b0, b1, b2 };
    constexpr int kTet[kNumTet][4] = {
        {a0, a1, a2, b2}, {a0, a1, b1, b2}, {a0, b0, b1, b2}, {a0, a2, b0, b2}};
    // The two that have the lower and upper half of each side of the prism.
    constexpr int kSide[3][2] = {{1, 2}, {0, 1}, {0, 2}};
    const auto vert = [&](size_t step, const Sorted& s, int i) -> int {
      return (step + i / 3) * numVert_ + s.v[i % 3];
    };
    const auto prop = [&](const Sorted& s, int i) {
      return in_.halfedge_.Prop(s.start[i % 3]);
    };
    const size_t numPrism = numStep_ * numTri_;
    // 1 for those that enter new space, -1 for those that leave it, and 0 for
    // those that don't count.
    Vec<signed char> way(kNumTet * numPrism);
    for_each_n(autoPolicy(numPrism, 1e3), countAt(0_uz), numPrism, ctx_,
               [&](size_t i) {
                 const Sorted s = Sort(i / numTri_, i % numTri_);
                 way[kNumTet * i + 3] = 0;
                 for (int k = 0; k < (s.isCircle ? 4 : 3); ++k) {
                   vec3 p[4];
                   for (int j : {0, 1, 2, 3})
                     p[j] = pos_[vert(i / numTri_, s, kTet[k][j])];
                   const int sign = Orient(p[0], p[1], p[2], p[3]);
                   const int w = s.isTurned ^ (k == 1) ? -sign : sign;
                   way[kNumTet * i + k] = canFold_ || w > 0 ? w : 0;
                 }
               });
    if (IsCancelled(ctx_)) return;

    // The faces between two that don't go the same way.
    using Part = std::vector<Outline>;
    Vec<Outline> polygon;
    const auto wayOf = [&](size_t step, size_t tri, int k) -> int {
      return way[kNumTet * (step * numTri_ + tri) + k];
    };
    const auto parts = InChunks<Part>(
        numPrism, 1024, [&](size_t begin, size_t end, Part& out) {
          for (size_t i = begin; i < end; ++i) {
            const size_t step = i / numTri_, tri = i % numTri_;
            int own[kNumTet];
            for (int k = 0; k < kNumTet; ++k) own[k] = wayOf(step, tri, k);
            if (std::all_of(own, own + kNumTet, [](int w) { return w == 0; }))
              continue;
            const Sorted s = Sort(step, tri);
            // The first three corners face away from the fourth if the
            // tetrahedron is positive.
            const auto add = [&](int k, int other, int p, int q, int r) {
              if (own[k] == 0 || own[k] == other) return;
              if (s.isTurned ^ (k == 1) ^ (own[k] < 0)) std::swap(q, r);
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
              const Sorted t = Sort(step, pair / 3);
              const int j = std::find(t.side, t.side + 3, pair) - t.side;
              return wayOf(step, t.tri,
                           t.isCircle && j == 2 ? 3 : kSide[j][isUpper]);
            };
            // (p0, p1, p2, p3) has the outward faces (p0, p2, p1),
            // (p0, p1, p3), (p1, p2, p3) and (p0, p3, p2). The first pose is
            // there as well, and cancels those that enter from it.
            add(0, step > 0 ? wayOf(step - 1, tri, 2) : 1, a0, a2, a1);
            add(0, own[1], a0, a1, b2);
            add(0, side(1, false), a1, a2, b2);
            add(0, s.isCircle ? own[3] : side(2, false), a0, b2, a2);

            add(1, side(0, false), a0, b1, a1);
            add(1, own[0], a0, a1, b2);
            add(1, side(1, true), a1, b1, b2);
            add(1, own[2], a0, b2, b1);

            add(2, side(0, true), a0, b1, b0);
            add(2, s.isCircle ? own[3] : side(2, true), a0, b0, b2);
            add(2, step + 1 < numStep_ ? wayOf(step + 1, tri, 0) : 0, b0, b1,
                b2);
            add(2, own[1], a0, b2, b1);

            if (!s.isCircle) continue;
            add(3, side(2, false), a0, b0, a2);
            add(3, own[0], a0, a2, b2);
            add(3, side(2, true), a2, b0, b2);
            add(3, own[2], a0, b2, b0);
          }
        });
    if (IsCancelled(ctx_)) return;
    // The first pose, where nothing enters from it.
    Part first;
    for (size_t tri = 0; tri < numTri_; ++tri) {
      if (numStep_ > 0 && wayOf(0, tri, 0) > 0) continue;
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
};

// Where a flat face folds over within its plane, its triangles face both ways.
// Turns the normals of the smaller part, so that all of it moves the same way.
void TurnFolds(Impl& pose, const Impl& in) {
  const size_t numTri = in.NumTri();
  const auto dot = [](const Impl& solid, int a, int b) {
    return la::dot(solid.faceNormal_[a], solid.faceNormal_[b]);
  };
  constexpr double kSame = 1 - 1e-9;
  DisjointSets faces(numTri);
  for (size_t e = 0; e < in.halfedge_.size(); ++e) {
    const int a = e / 3, b = in.halfedge_.Pair(e) / 3;
    if (dot(in, a, b) > kSame && std::abs(dot(pose, a, b)) > kSame)
      faces.unite(a, b);
  }
  std::vector<double> area(numTri, 0.0);  // by face, along its first normal
  std::vector<char> isTurned(numTri);
  for (size_t tri = 0; tri < numTri; ++tri) {
    const int face = faces.find(tri);
    vec3 v[3];
    for (int i : {0, 1, 2})
      v[i] = pose.vertPos_[in.halfedge_.Start(3 * tri + i)];
    area[face] +=
        la::dot(la::cross(v[1] - v[0], v[2] - v[0]), pose.faceNormal_[face]);
    isTurned[tri] = dot(pose, tri, face) < 0;
  }
  for (size_t tri = 0; tri < numTri; ++tri)
    if (isTurned[tri] != (area[faces.find(tri)] < 0))
      pose.faceNormal_[tri] = -pose.faceNormal_[tri];
}

// How thick a pose is on average, which is exactly zero if it's flat.
double Thickness(const Impl& in, VecView<const vec3> pos) {
  constexpr double kFlat = 1e-12;
  double volume = 0, area = 0, size = 0;
  for (size_t tri = 0; tri < in.NumTri(); ++tri) {
    vec3 v[3];
    for (int i : {0, 1, 2})
      v[i] = pos[in.halfedge_.Start(3 * tri + i)] - pos[0];
    volume += la::dot(v[0], la::cross(v[1], v[2]));
    area += la::length(la::cross(v[1] - v[0], v[2] - v[0]));
    size = std::max(size, la::length(v[0]));
  }
  volume = std::abs(volume);
  return volume <= kFlat * size * area ? 0 : volume / area * 2 / 3;
}

Impl SweepAlong(const Impl& in, const SweepPath& path,
                ExecutionContext::Impl* ctx) {
  const size_t numVert = in.NumVert();
  const size_t numPose = path.pos.size() / numVert;
  // Two parts that meet in a flat pose have no thickness to hide the rounding
  // between them, and pieces of it could stay inside. So they share a step.
  const double thickness =
      Thickness(in, path.pos.view(numPose / 2 * numVert, numVert));
  const size_t shared = thickness == 0 ? 1 : 0;
  Impl sweep;
  sweep.relPrecision_ = in.relPrecision_;
  if (PathSweep(in, path, thickness, ctx).Run(sweep, numPose > 2 + shared))
    return sweep;
  // A solid that turns in place has all of its poses in one spot, and so has
  // the inside of a tight bend. Then what is hidden has to go before there is
  // too much of it, so the parts and their union are faster.
  const size_t middle = (numPose - shared) / 2;
  Impl half[2];
  for_each_n(ExecutionPolicy::Par, countAt(0), 2, [&](int i) {
    const size_t begin = i == 0 ? 0 : middle * numVert;
    const size_t end =
        i == 0 ? (middle + 1 + shared) * numVert : path.pos.size();
    half[i] = SweepAlong(in,
                         {path.pos.view(begin, end - begin),
                          path.outward.view(begin, end - begin), path.canFold},
                         ctx);
  });
  // Both count their faces from zero, and equal numbers would let them merge.
  if (in.NumProp() > 0) {
    int numFace = 0;
    for (const TriRef& ref : half[0].meshRelation_.triRef)
      numFace = std::max(numFace, ref.faceID + 1);
    for (TriRef& ref : half[1].meshRelation_.triRef) ref.faceID += numFace;
  }
  Impl whole = Boolean3(half[0], half[1], OpType::Add, ctx).Result(OpType::Add);
  // They can also lie on each other where they meet.
  if (!IsCancelled(ctx) && whole.RemoveFolds(in.NumProp() > 0)) {
    whole.RemoveUnreferencedVerts();
    whole.SortGeometry();
  }
  return whole;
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
    TurnFolds(pose, *this);
    int numTilted;
    const Vec<vec3> outward = PathSweep::Outward(pose, numTilted);
    std::copy(pose.vertPos_.begin(), pose.vertPos_.end(),
              pos.begin() + step * numVert);
    std::copy(outward.begin(), outward.end(), out.begin() + step * numVert);
  }
  return SweepAlong(*this, {pos, out, true}, ctx);
}
}  // namespace manifold
