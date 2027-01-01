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
#include "manifold/polygon.h"

// Between two poses each triangle sweeps a prism, which is split into three
// tetrahedra. Some enter new space, and the others leave it. The surface of the
// first pose and of all that enter is closed, and winds around a point as often
// as the solid gets there. Most of it cancels: what is left are the first and
// last pose, and the silhouettes in between.
//
// Where a function turns parts of the solid inside out, those also take space
// when they leave it. So then all of the tetrahedra count.
//
// A cross-section is a flat solid. If its outline changes, triangles inside can
// fold over beyond it. But all that its top passes through has a closed surface
// too: the two poses, and the sides that the outline sweeps. So only those are
// there, with the sign that the step has if it goes forward or backward. If it
// does both, or could cancel out parts of others, it becomes a solid first.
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
  // Only for cross-sections: what they are, and the verts of all of their
  // points, at the bottom and then on top.
  const Polygons* sections = nullptr;
  VecView<const int> vertOf = {};
  // Each step is 1 if it goes forward, and -1 if backward. If it could cancel
  // out parts of others, it is 0, and there are up to two solids for it.
  VecView<const int> ways = {};
  const Impl* solids = nullptr;

  size_t NumSolid() const { return solids ? 2 * ways.size() : 0; }
  SweepPath Part(size_t numVert, size_t firstPose, size_t numPose) const {
    SweepPath part = *this;
    part.pos = pos.view(firstPose * numVert, numPose * numVert);
    part.outward = outward.view(firstPose * numVert, numPose * numVert);
    if (sections) {
      part.sections += firstPose;
      part.ways = ways.view(firstPose, numPose - 1);
      if (solids) part.solids += 2 * firstPose;
    }
    return part;
  }
};

// Whether a triangle is on top of a cross-section that is a solid from 0 to 1,
// or at its bottom.
bool IsAt(const Impl& solid, size_t tri, double z) {
  bool isAt = true;
  for (int i : {0, 1, 2})
    isAt &= solid.vertPos_[solid.halfedge_.Start(3 * tri + i)].z == z;
  return isAt;
}
bool IsTop(const Impl& solid, size_t tri) { return IsAt(solid, tri, 1); }

// Whether the side of an outline between two points, that move from a and b to
// a1 and b1, bends along the line from a to b1, and not from b to a1. This is
// the shorter one, and the same if a and b are swapped.
bool BendsFromFirst(vec3 a, vec3 b, vec3 a1, vec3 b1) {
  const double first = la::length2(b1 - a), second = la::length2(a1 - b);
  if (std::abs(first - second) > 1e-12 * (first + second))
    return first < second;
  return a == b ? a1 < b1 : a < b;
}

class PathSweep : public WindingArrangement {
 public:
  using Arrangement::Outward;

  PathSweep(const Impl& in, const SweepPath& path, double thickness,
            ExecutionContext::Impl* ctx)
      : WindingArrangement(in, ctx),
        numVert_(in.NumVert()),
        numTri_(in.NumTri()),
        numStep_(path.pos.size() / numVert_ - 1),
        path_(path) {
    Vec<vec3> pos(path.pos), outward(path.outward);
    for (size_t i = 0; i < path.NumSolid(); ++i) {
      const Impl& solid = path.solids[i];
      if (solid.IsEmpty()) continue;
      int numTilted;
      const Vec<vec3> out = Outward(solid, numTilted);
      for (const vec3& p : solid.vertPos_) pos.push_back(p);
      for (const vec3& p : out) outward.push_back(p);
    }
    pos_.resize(pos.size());
    move_.resize(pos.size());
    Box box;
    for (const vec3& p : path.pos) box.Union(p);
    step_ = in.relPrecision_ * box.Scale() / 4;
    SetGrid(box.Size() / 2.0 + 4 * step_);
    const auto round = [](double x) { return std::round(x); };
    offset_ = la::apply(round, box.Center() / grid_) * grid_;
    for_each_n(
        autoPolicy(pos_.size()), countAt(0_uz), pos_.size(), [&](size_t i) {
          move_[i] = la::apply(round, step_ * outward[i] / grid_);
          pos_[i] = la::apply(round, (pos[i] - offset_) / grid_) + move_[i];
        });
    if (!path.sections) ChooseDiagonals(thickness);
  }

 private:
  size_t numVert_, numTri_, numStep_;
  SweepPath path_;
  // Of each vert in each pose, and then of the solids for steps, as integers.
  Vec<vec3> pos_;
  Vec<vec3> move_;  // how much of it is not in the input
  // How to split the side that each halfedge sweeps in each step: from the
  // first place of its start to the last place of its end, or the other way.
  static constexpr int kIsFirst = 1, kIsAny = 2;  // any if both ways are fine
  static constexpr int kNumTet = 4;  // tetrahedra for each step of a triangle
  Vec<char> diagonal_;

  vec3 MoveOf(const Point& p) const override { return move_[p.a]; }

  bool IsAtStart(int facet) const override {
    const Facet& f = facets_[facet];
    return std::all_of(f.vert.begin(), f.vert.begin() + f.n, [&](int p) {
      return points_[p].a < static_cast<int>(numVert_);
    });
  }

  // How a step of cross-sections counts, or 0 before and after the path
  int WayOf(size_t step) const {
    return step < path_.ways.size() ? path_.ways[step] : 0;
  }

  // Adds a triangle of a solid, whose verts begin at one of those in pos_.
  void AddTri(const Impl& solid, int tri, size_t firstVert,
              std::vector<Outline>& out) const {
    Outline p = {3, {}};
    p.source.tri = tri;
    for (int i : {0, 1, 2}) {
      const int v = firstVert + solid.halfedge_.Start(3 * tri + i);
      p.corner[i] = pos_[v];
      p.verts[i] = {v, 0};
      p.source.prop[i] = solid.halfedge_.Prop(3 * tri + i);
    }
    AddOutline(p, out);
  }

  // Adds the faces at the poses, but not with the triangles of the solid, since
  // those of the longest outline can fold over in others. Where the moves give
  // the solid a thickness, which is at both ends, it is there as well, if it
  // isn't inside of the step that is next to it.
  void AddPoses(std::vector<Outline>& out) const {
    for (size_t pose = 0; pose <= numStep_; ++pose) {
      int num = WayOf(pose - 1) - WayOf(pose);
      const vec3* const pos = &pos_[pose * numVert_];
      const bool isSolid =
          num <= 0 &&
          pos[path_.vertOf[0]] != pos[path_.vertOf[path_.vertOf.size() / 2]];
      if (num == 0 && !isSolid) continue;
      num += isSolid;
      const std::vector<ivec3> tris = Triangulate(path_.sections[pose]);
      std::vector<vec2> point;
      for (const SimplePolygon& poly : path_.sections[pose])
        point.insert(point.end(), poly.begin(), poly.end());
      const auto vert = [&](int v, bool isTop) {
        return pose * numVert_ + path_.vertOf[v + isTop * point.size()];
      };
      const auto isTurned = [&](const ivec3& t) {
        return la::cross(point[t[1]] - point[t[0]], point[t[2]] - point[t[0]]) <
               0;
      };
      vec3 up(0.0);
      for (const ivec3& t : tris) {
        const vec3 p = pos_[vert(t[0], true)];
        const vec3 n = la::cross((pos_[vert(t[1], true)] - p) * grid_,
                                 (pos_[vert(t[2], true)] - p) * grid_);
        up += isTurned(t) ? -n : n;
      }
      up = SafeNormalize(up) * 8.0 * la::maxelem(grid_);

      // Where outlines cross, triangles lie on each other the other way around,
      // and rounding could leave a film between them. So those move out by a
      // few units of the grid, with sides around them.
      const auto add = [&](ivec3 t, bool isTop, int way) {
        const bool isMoved = isTurned(t);
        const auto round = [](double x) { return std::round(x); };
        const vec3 move = la::apply(round, up * double(way) / grid_);
        if (way < 0) std::swap(t[1], t[2]);
        const auto corner = [&](Outline& p, int i, int k, bool isOut) {
          const int v = vert(t[k % 3], isTop);
          p.corner[i] = pos_[v] + (isOut ? move : vec3(0.0));
          p.verts[i] = {v, 0};
        };
        Outline p = {3, {}};
        for (int i : {0, 1, 2}) corner(p, i, i, isMoved);
        AddOutline(p, out);
        for (int i = 0; i < 3 && isMoved; ++i) {
          Outline side = {4, {}};
          corner(side, 0, i, false);
          corner(side, 1, i + 1, false);
          corner(side, 2, i + 1, true);
          corner(side, 3, i, true);
          AddOutline(side, out);
        }
      };
      for (const ivec3& t : tris) {
        for (int i = 0; i < std::abs(num); ++i) add(t, true, num > 0 ? 1 : -1);
        if (isSolid) add(t, false, -1);
      }
      for (size_t tri = 0; tri < numTri_ && isSolid; ++tri)
        if (!IsAt(in_, tri, 0) && !IsTop(in_, tri))
          AddTri(in_, tri, pose * numVert_, out);
    }
  }

  // Adds what the outline at a triangle on top passes through in a step.
  void AddSides(size_t step, size_t tri, std::vector<Outline>& out) const {
    const int way = WayOf(step);
    if (way == 0 || !IsTop(in_, tri)) return;
    for (size_t e = 3 * tri; e < 3 * tri + 3; ++e) {
      if (IsTop(in_, in_.halfedge_.Pair(e) / 3)) continue;
      int a = step * numVert_ + in_.halfedge_.Start(e);
      int b = step * numVert_ + in_.halfedge_.End(e);
      if (way < 0) std::swap(a, b);
      const int a1 = a + numVert_, b1 = b + numVert_;
      const auto add = [&](ivec3 v) {
        Outline p = {3, {}};
        for (int i : {0, 1, 2}) {
          p.corner[i] = pos_[v[i]];
          p.verts[i] = {v[i], 0};
        }
        AddOutline(p, out);
      };
      const bool isFirst = BendsFromFirst(path_.pos[a], path_.pos[b],
                                          path_.pos[a1], path_.pos[b1]);
      add({a, b, isFirst ? b1 : a1});
      add({b1, a1, isFirst ? a : b});
    }
  }

  // Where a face turns about a line inside of it, one end of an edge moves out
  // and the other one in. The side that it sweeps crosses itself, and one of
  // its diagonals is outside of the solid in both poses. Take the other one, or
  // the wedge in between would count as space that the solid passes through.
  void ChooseDiagonals(double thickness) {
    const size_t numEdge = in_.halfedge_.size();
    diagonal_.resize(numStep_ * numEdge);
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

  void MakeSections() {
    using Part = std::vector<Outline>;
    Part first;
    AddPoses(first);
    size_t firstVert = path_.pos.size();
    for (size_t i = 0; i < path_.NumSolid(); ++i) {
      const Impl& solid = path_.solids[i];
      for (size_t tri = 0; tri < solid.NumTri(); ++tri)
        AddTri(solid, tri, firstVert, first);
      firstVert += solid.NumVert();
    }
    const auto parts = InChunks<Part>(
        numStep_ * numTri_, 1024, [&](size_t begin, size_t end, Part& out) {
          for (size_t i = begin; i < end; ++i)
            AddSides(i / numTri_, i % numTri_, out);
        });
    if (IsCancelled(ctx_)) return;
    Vec<Outline> polygon;
    Join(polygon, std::vector<Part>{first});
    Join(polygon, parts);
    SetFacets(polygon);
  }

  void MakeFacets() override {
    if (path_.sections) return MakeSections();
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
                   way[kNumTet * i + k] = path_.canFold || w > 0 ? w : 0;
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
    for (size_t tri = 0; tri < numTri_; ++tri)
      if (numStep_ == 0 || wayOf(0, tri, 0) <= 0) AddTri(in_, tri, 0, first);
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
  const bool canSplit = numPose > 2 + shared;
  Impl sweep;
  sweep.relPrecision_ = in.relPrecision_;
  if (PathSweep(in, path, thickness, ctx).Run(sweep, canSplit)) return sweep;
  // A solid that turns in place has all of its poses in one spot, and so has
  // the inside of a tight bend. Then what is hidden has to go before there is
  // too much of it, so the parts and their union are faster.
  const size_t middle = (numPose - shared) / 2;
  Impl half[2];
  for_each_n(ExecutionPolicy::Par, countAt(0), 2, [&](int i) {
    const size_t begin = i == 0 ? 0 : middle;
    const size_t end = i == 0 ? middle + 1 + shared : numPose;
    half[i] = SweepAlong(in, path.Part(numVert, begin, end - begin), ctx);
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
  if (!IsCancelled(ctx) && whole.RemoveFolds()) {
    whole.RemoveUnreferencedVerts();
    whole.SortGeometry();
  }
  return whole;
}

// How a step between two cross-sections counts. If both are the same, it is
// part of the path. If not, each that isn't 0 is a solid of its own. For all
// poses, points are the verts of the solid in 2D, and pos is where they are.
// Each step has a box.
ivec2 WaysOf(size_t step, const Impl& solid, VecView<const vec2> points,
             VecView<const vec3> pos, VecView<const Box> box,
             const std::vector<mat3x4>& path) {
  constexpr double kTiny = 1e-11;
  const size_t num = solid.NumVert();
  const auto from = points.view(step * num, num);
  const auto to = points.view((step + 1) * num, num);
  const auto start = pos.view(step * num, num);
  const auto end = pos.view((step + 1) * num, num);

  // Whether a pose has points in front of the plane of another one, or behind.
  const auto side = [&](size_t pose, size_t other) {
    const mat3x4& plane = path[other];
    const vec3 n = la::cross(plane[0], plane[1]);
    ivec2 is(0);
    for (const vec3& p : pos.view(pose * num, num)) {
      const double h = la::dot(n, p - plane[3]);
      const double tiny = kTiny * la::length(n) * la::length(p - plane[3]);
      is[0] |= h > tiny;
      is[1] |= h < -tiny;
    }
    return is;
  };
  const ivec2 next = side(step + 1, step), last = side(step, step + 1);
  const bool isForward = next[0] || last[1], isBackward = next[1] || last[0];
  if (isForward && isBackward) return {1, -1};
  const int way = isBackward ? -1 : 1;

  Rect size;
  for (const vec2 p : points.view(step * num, 2 * num)) size.Union(p);
  const double minArea = -kTiny * la::length2(size.Size());
  const double length = la::length(box[step].Size());
  const double minVolume = -kTiny * length * length * length;
  // Whether any of the three tetrahedra of a triangle on top is inside out. The
  // first and the last one have a side in one of the poses, so only the areas
  // matter there.
  const auto isFolded = [&](size_t tri) {
    if (!IsTop(solid, tri)) return false;
    ivec3 v;
    for (int i : {0, 1, 2}) v[i] = solid.halfedge_.Start(3 * tri + i);
    while (v[0] > std::min(v[1], v[2])) v = {v[1], v[2], v[0]};
    const int a = v[0], b = v[1], c = v[2], second = std::min(b, c);
    if (la::cross(from[b] - from[a], from[c] - from[a]) < minArea ||
        la::cross(to[b] - to[a], to[c] - to[a]) < minArea)
      return true;
    const double volume =
        la::dot(start[second] - start[a],
                la::cross(end[c] - start[a], end[b] - start[a]));
    return (isBackward ? -volume : volume) < minVolume;
  };
  bool canCancel = false;
  for (size_t tri = 0; tri < solid.NumTri(); ++tri) canCancel |= isFolded(tri);
  // The sides of the outline can bend the other way than those of tetrahedra,
  // and take away what is between both.
  for (size_t e = 0; e < solid.halfedge_.size(); ++e) {
    if (canCancel) break;
    if (!IsTop(solid, e / 3) || IsTop(solid, solid.halfedge_.Pair(e) / 3))
      continue;
    const int a = solid.halfedge_.Start(e), b = solid.halfedge_.End(e);
    const bool isFirst = BendsFromFirst(start[a], start[b], end[a], end[b]);
    if (isFirst == (a < b)) continue;
    const double volume = la::dot(
        start[b] - start[a], la::cross(end[a] - start[a], end[b] - start[a]));
    canCancel = (isFirst == isForward ? volume : -volume) < minVolume;
  }
  if (!canCancel) return {way, way};

  // An outline can turn inside out on its way, which would take something from
  // other steps at the same place.
  for (size_t i = 0; i < box.size(); ++i) {
    if (i == step || !box[step].DoesOverlap(box[i])) continue;
    const ivec2 before = side(i, step) + side(i + 1, step);
    const ivec2 after = side(i, step + 1) + side(i + 1, step + 1);
    if (before[isBackward] && after[!isBackward]) return {way, 0};
  }
  return {way, way};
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

/**
 * The space that an outline passes through while it changes. All cross-sections
 * have the same numbers of points, which move in straight lines.
 */
Manifold::Impl Manifold::Impl::Sweep(const std::vector<Polygons>& crossSections,
                                     const std::vector<mat3x4>& path,
                                     ExecutionContext::Impl* ctx) {
  // The longest outline has all holes and gaps open, so it gives the best
  // triangles.
  size_t longest = 0;
  double maxLength = -1;
  for (size_t step = 0; step < path.size(); ++step) {
    double length = 0;
    for (const SimplePolygon& poly : crossSections[step])
      for (size_t i = 0; i < poly.size(); ++i)
        length += la::distance(poly[i], poly[(i + 1) % poly.size()]);
    if (length > maxLength) longest = step;
    maxLength = std::max(maxLength, length);
  }
  // The same as Extrude() makes, but with the number of each vert as a
  // property, so that sorting doesn't lose it.
  Impl solid;
  for (const double z : {0, 1})
    for (const SimplePolygon& poly : crossSections[longest])
      for (const vec2 p : poly) {
        solid.properties_.push_back(solid.vertPos_.size());
        solid.vertPos_.push_back({p, z});
      }
  solid.numProp_ = 1;
  const int num = solid.NumVert() / 2;
  Vec<ivec3> triVerts;
  int first = 0;
  for (const SimplePolygon& poly : crossSections[longest]) {
    const int n = poly.size();
    for (int i = 0; i < n && n > 2; ++i) {
      const int v = first + i, last = first + (i + n - 1) % n;
      triVerts.push_back({v + num, last + num, v});
      triVerts.push_back({last + num, last, v});
    }
    first += n;
  }
  for (const ivec3& t : Triangulate(crossSections[longest])) {
    triVerts.push_back({t[0], t[2], t[1]});
    triVerts.push_back(t + num);
  }
  solid.CreateHalfedges(triVerts);
  // Outlines that cross can give the same edge twice.
  solid.CleanupTopology();
  solid.RemoveUnreferencedVerts();
  solid.CalculateBBox();
  solid.SortGeometry();
  if (solid.IsEmpty()) return {};
  const int numVert = solid.NumVert();
  Vec<int> origin(numVert, 0), vertOf(2 * num, 0);
  for (size_t e = 0; e < solid.halfedge_.size(); ++e) {
    const int v = solid.halfedge_.Start(e);
    origin[v] = solid.properties_[solid.halfedge_.Prop(e)];
    vertOf[origin[v]] = v;
    solid.halfedge_.SetProp(e, v);
  }
  solid.numProp_ = 0;
  solid.properties_.clear();
  solid.SetFaceAndVertNormals();

  Impl section = solid;
  Vec<vec3> outward;
  Vec<vec2> outline, points(path.size() * numVert);
  Vec<vec3> pos(points.size()), out(points.size());
  Vec<Box> box(path.size() - 1, Box());
  for (size_t step = 0; step < path.size(); ++step) {
    const mat3x4& pose = path[step];
    outline.clear();
    for (const SimplePolygon& poly : crossSections[step])
      for (const vec2 p : poly) outline.push_back(p);
    for (int v = 0; v < numVert; ++v) {
      const size_t i = step * numVert + v;
      points[i] = outline[origin[v] % num];
      pos[i] = pose * vec4(points[i], 0.0, 1.0);
      section.vertPos_[v] = vec3(points[i], solid.vertPos_[v].z);
      if (step > 0) box[step - 1].Union(pos[i]);
      if (step < box.size()) box[step].Union(pos[i]);
    }
    if (step == 0 || crossSections[step] != crossSections[step - 1]) {
      section.SetFaceAndVertNormals();
      TurnFolds(section, solid);
      int numTilted;
      outward = PathSweep::Outward(section, numTilted);
    }
    // At both ends it also moves along its normal, so that a loop closes.
    const vec3 up = step == 0 || step == path.size() - 1
                        ? SafeNormalize(la::cross(pose[0], pose[1]))
                        : vec3(0.0);
    for (int v = 0; v < numVert; ++v) {
      const vec3 way = outward[vertOf[origin[v]]];
      out[step * numVert + v] = way.x * pose[0] + way.y * pose[1] +
                                (solid.vertPos_[v].z == 1 ? up : -up);
    }
  }
  Vec<int> ways(box.size(), 0);
  std::vector<Impl> solids(2 * ways.size());
  SweepPath sweep = {pos, out, false, crossSections.data(), vertOf, ways};
  for_each_n(ExecutionPolicy::Par, countAt(0_uz), ways.size(),
             [&](size_t step) {
               const ivec2 way = WaysOf(step, solid, points, pos, box, path);
               if (way[0] == way[1]) {
                 ways[step] = way[0];
                 return;
               }
               for (int i : {0, 1}) {
                 if (way[i] == 0) continue;
                 SweepPath alone = sweep.Part(numVert, step, 2);
                 alone.ways = {&way[i], 1};
                 solids[2 * step + i] = SweepAlong(solid, alone, ctx);
               }
             });
  sweep.solids = solids.data();
  return SweepAlong(solid, sweep, ctx);
}
}  // namespace manifold
