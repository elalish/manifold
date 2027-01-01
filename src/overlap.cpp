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

// The surface of a solid can cross itself. It is still closed, so it winds a
// whole number of times around each point that is not on it. This keeps the
// boundary of the space where that number is positive. WindingArrangement does
// that, and this adds what touches only up to rounding.

namespace {
using namespace manifold;
using namespace manifold::arrangement;

vec3 Round(vec3 v) {
  return la::apply([](double x) { return std::round(x); }, v);
}

// A triangle of the input, on the grid.
struct GridTri {
  int tri;
  ivec3 vert;
  mat3 corner;
  Vec3<Approx> normal;

  // Exact if the triangle is so thin that rounding would turn it. So it has an
  // area if seen along the largest component, which the tests below rely on.
  void SetNormal() {
    normal =
        Cross(ToApprox(corner[1] - corner[0]), ToApprox(corner[2] - corner[0]));
    const double error = std::max({normal.x.e, normal.y.e, normal.z.e});
    if (la::maxelem(la::abs(Value(normal))) > 1024 * error) return;
    const auto n = ExactNormal(corner);
    normal = {Rounded(n.x), Rounded(n.y), Rounded(n.z)};
  }

  // Whether it has no area at all.
  bool IsCollapsed() const { return Value(normal) == vec3(0.0); }

  // Which side of the plane a point is on.
  int Side(vec3 p) const {
    p -= corner[0];
    const int sign = Sign(Dot(normal, ToApprox(p)));
    return sign != 0 ? sign : Sign(Dot(ExactNormal(corner), ToInt(p)));
  }
};

// Which side of the line from a to b the point c is on.
int Turn(vec2 a, vec2 b, vec2 c) {
  const vec2 s = b - a, t = c - a;
  const int sign = Sign(Approx(s.x) * Approx(t.y) - Approx(s.y) * Approx(t.x));
  if (sign != 0) return sign;
  using I = Int<1>;
  const I sx(int64_t(s.x)), sy(int64_t(s.y)), tx(int64_t(t.x)),
      ty(int64_t(t.y));
  return Sign(sx * ty - sy * tx);
}

// Whether two triangles in one plane are apart, except for a corner that they
// share. Then a line along an edge is between them, with no more than that on
// it. Shared has the place of that corner in each, or -1.
bool AreApartInPlane(const GridTri& f, const GridTri& g, ivec2 shared) {
  const int axis = MaxAxis(Value(f.normal));
  const int u = (axis + 1) % 3, v = (axis + 2) % 3;
  mat2x3 at[2];
  for (int i : {0, 1, 2}) {
    at[0][i] = {f.corner[i][u], f.corner[i][v]};
    at[1][i] = {g.corner[i][u], g.corner[i][v]};
  }
  for (int k : {0, 1})
    for (int i : {0, 1, 2}) {
      const vec2 a = at[k][i], b = at[k][(i + 1) % 3];
      const int along = std::abs(b.x - a.x) > std::abs(b.y - a.y) ? 0 : 1;
      const int side = Turn(a, b, at[k][(i + 2) % 3]);
      bool isBetween = true;
      double low = INFINITY, high = -INFINITY;  // of the other one on the line
      for (const vec2& p : at[1 - k]) {
        const int turn = Turn(a, b, p);
        isBetween &= turn != side;
        if (turn != 0) continue;
        low = std::min(low, p[along]);
        high = std::max(high, p[along]);
      }
      if (!isBetween) continue;
      low = std::max(low, std::min(a[along], b[along]));
      high = std::min(high, std::max(a[along], b[along]));
      if (low > high) return true;
      if (shared[k] >= 0 && low == high && low == at[k][shared[k]][along])
        return true;
    }
  return false;
}

class Overlaps : public WindingArrangement {
 public:
  // Moves the planes of the solid by step while this works, so that it and its
  // holes grow. Stops if it finds a gap or a film that is thinner than maxGap.
  Overlaps(const Impl& in, double step, double maxGap, bool canRest,
           ExecutionContext::Impl* ctx)
      : WindingArrangement(in, ctx),
        maxGap_(maxGap),
        canRest_(canRest && step == 0) {
    step_ = step;
    SetGrid(in.bBox_.Size() / 2.0 + 4 * step);
    offset_ = Round(in.bBox_.Center() / grid_) * grid_;
    margin_ = maxGap / grid_;
    if (step > 0 || maxGap > 0) FindHoles();
    if (step == 0) return;
    int numTilted;
    const Vec<vec3> outward = Outward(in, numTilted);
    // Holes grow further, so that they reach through a face that they touch.
    move_.resize(in.NumVert());
    for (size_t v = 0; v < move_.size(); ++v)
      move_[v] = Round((isHole_[v] ? -3 : 1) * step * outward[v] / grid_);
  }

  // Whether this found nothing to change.
  bool IsClean() const { return isClean_; }
  bool HasGap() const { return hasGap_; }
  // Whether it needs all facets after all.
  bool HasFailed() const { return hasFailed_; }

 private:
  const double maxGap_;
  const bool canRest_;
  static constexpr double kMaxUsed = 0.15;  // of all, to look for the rest
  Vec<char> isHole_;    // whether a vert is of a part that is inside out
  Vec<vec3> move_;      // of each vert, in grid steps, if any
  size_t numUsed_ = 0;  // triangles of the input that are not of the rest
  bool isClean_ = false;
  mutable std::atomic<bool> hasGap_{false};

  void FindHoles() {
    DisjointSets parts(in_.NumVert());
    for_each_n(autoPolicy(in_.halfedge_.size()), countAt(0_uz),
               in_.halfedge_.size(), [&](size_t e) {
                 parts.unite(in_.halfedge_.Start(e), in_.halfedge_.End(e));
               });
    std::vector<double> volume(in_.NumVert(), 0.0);
    for (size_t tri = 0; tri < in_.NumTri(); ++tri) {
      // From a vert of the part, so that the sign is right for tiny ones, too.
      const int part = parts.find(in_.halfedge_.Start(3 * tri));
      vec3 v[3];
      for (int i : {0, 1, 2})
        v[i] =
            in_.vertPos_[in_.halfedge_.Start(3 * tri + i)] - in_.vertPos_[part];
      volume[part] += la::dot(v[0], la::cross(v[1], v[2]));
    }
    isHole_.resize(in_.NumVert());
    for (size_t v = 0; v < isHole_.size(); ++v)
      isHole_[v] = volume[parts.find(v)] < 0;
  }

  vec3 MoveOf(const Point& p) const override {
    return move_.empty() ? vec3(0.0) : move_[p.a];
  }

  GridTri GetTri(int tri) const {
    GridTri t;
    t.tri = tri;
    for (int i : {0, 1, 2}) {
      t.vert[i] = in_.halfedge_.Start(3 * tri + i);
      t.corner[i] = InputCorner(3 * tri + i);
    }
    t.SetNormal();
    return t;
  }

  void ForNearTri(const GridTri& f, FunctionRef<void(int)> record) const {
    const vec3 margin = maxGap_ + 2.0 * grid_;
    Box query;
    for (int v : f.vert) query.Union(in_.vertPos_[v]);
    query.min -= margin;
    query.max += margin;
    ForNear(in_.collider_, query, record);
  }

  // Whether two triangles only meet as neighbors do: not at all, at one vert,
  // or at the edge that connects them.
  bool MeetAsNeighbors(const GridTri& f, const GridTri& g) const {
    ivec2 shared(-1);
    ivec3 isShared[2];
    for (int i : {0, 1, 2})
      for (int j : {0, 1, 2})
        if (f.vert[i] == g.vert[j]) {
          shared = {i, j};
          isShared[0][i] = isShared[1][j] = 1;
        }
    const int numShared = la::sum(isShared[0]);
    if (numShared == 3) return false;
    if (numShared == 2) {
      // Others can have the same two ends.
      bool isPair = false;
      for (int i : {0, 1, 2})
        isPair |= in_.halfedge_.Pair(3 * f.tri + i) / 3 == g.tri;
      if (!isPair) return false;
    }
    const mat3 corner[2] = {f.corner, g.corner};
    ivec3 side[2];  // of the corners to the other one's plane
    for (int k : {0, 1}) {
      for (int i : {0, 1, 2})
        if (!isShared[k][i]) side[k][i] = (k == 0 ? g : f).Side(corner[k][i]);
      if (std::abs(la::sum(side[k])) == 3 - numShared) return true;
    }
    // In one plane, neighbors that face the same way don't lie on each other.
    if (numShared == 2) return la::dot(Value(f.normal), Value(g.normal)) > 0;
    return side[0] == ivec3(0) ? AreApartInPlane(f, g, shared)
                               : !DoCross(corner, side, shared);
  }

  // Whether so many triangles touch others that looking for the rest takes
  // longer than it saves. Tells from about 1,000 of them, which it picks by
  // position, for any order of the input.
  bool HasLittleRest() const {
    constexpr size_t kNumSample = 1000;
    const size_t numTri = in_.NumTri();
    if (numTri < 10 * kNumSample) return false;
    std::atomic<int> numSample{0}, numUsed{0};
    for_each_n(autoPolicy(numTri, 1e3), countAt(0), numTri, ctx_, [&](int tri) {
      vec3 sum(0.0);
      for (int i : {0, 1, 2}) sum += InputCorner(3 * tri + i);
      uint64_t hash = 0;
      for (int i : {0, 1, 2})
        hash = hash64bit(static_cast<int64_t>(sum[i]) + hash);
      if (hash % numTri >= kNumSample) return;
      const GridTri f = GetTri(tri);
      if (f.IsCollapsed()) return;
      bool isUsed = false;
      ForNearTri(f, [&](int other) {
        if (isUsed || other == tri) return;
        const GridTri g = GetTri(other);
        isUsed = !g.IsCollapsed() && !MeetAsNeighbors(f, g);
      });
      ++numSample;
      if (isUsed) ++numUsed;
    });
    return kMaxUsed * numSample < numUsed;
  }

  // Finds the triangles that need no facet. If one of the rest had anything
  // unusual at one of its verts, a piece of what is next to it could end there.
  // So all triangles around such a vert get a facet.
  void FindRest() {
    if (HasLittleRest() || IsStopped()) return;
    const size_t numTri = in_.NumTri();
    std::vector<std::atomic<bool>> isUsed(numTri), isHot(in_.NumVert());
    constexpr auto relaxed = std::memory_order_relaxed;
    const auto set = [](std::atomic<bool>& x) {
      if (!x.load(std::memory_order_relaxed))
        x.store(true, std::memory_order_relaxed);
    };
    for_each_n(autoPolicy(numTri, 1e3), countAt(0), numTri, ctx_, [&](int tri) {
      if (hasGap_.load(relaxed)) return;
      const GridTri f = GetTri(tri);
      if (f.IsCollapsed()) {
        // This one gets no facet either, but its neighbors need theirs.
        for (int v : f.vert) set(isHot[v]);
        return;
      }
      ForNearTri(f, [&](int other) {
        if (other <= tri || hasGap_.load(relaxed)) return;
        const GridTri g = GetTri(other);
        if (g.IsCollapsed()) return;
        // CrossPair only looks at facets, and one way round.
        if (maxGap_ > 0 && (IsGap(f, g) || IsGap(g, f))) hasGap_ = true;
        if (MeetAsNeighbors(f, g)) return;
        set(isUsed[tri]);
        set(isUsed[other]);
        for (int v : f.vert)
          if (la::any(la::equal(g.vert, v))) set(isHot[v]);
      });
    });
    if (IsStopped()) return;
    for_each_n(autoPolicy(numTri, 1e4), countAt(0), numTri, [&](int tri) {
      for (int i : {0, 1, 2})
        if (isHot[in_.halfedge_.Start(3 * tri + i)].load(relaxed))
          set(isUsed[tri]);
    });

    DisjointSets sets(numTri);
    for_each_n(autoPolicy(numTri, 1e4), countAt(0), 3 * numTri, [&](int e) {
      const int pair = in_.halfedge_.Pair(e);
      if (e < pair && !isUsed[e / 3] && !isUsed[pair / 3])
        sets.unite(e / 3, pair / 3);
    });
    group_.resize(numTri, -1);
    // One test tells whether to keep a group. That needs a facet with a long
    // edge.
    std::vector<std::pair<double, int>> longest;
    for (size_t tri = 0; tri < numTri; ++tri) {
      if (isUsed[tri]) continue;
      const int root = sets.find(tri);
      if (group_[root] < 0) {
        group_[root] = longest.size();
        longest.push_back({-1, -1});
        groupSize_.push_back(0);
      }
      const int group = group_[tri] = group_[root];
      ++groupSize_[group];
      mat3 corner;
      for (int i : {0, 1, 2}) corner[i] = InputCorner(3 * tri + i);
      double length = 0;
      for (int i : {0, 1, 2})
        length = std::max(length, la::distance(corner[i], corner[(i + 1) % 3]));
      // By position if there is a tie, for any order of the input.
      auto& best = longest[group];
      if (length > best.first ||
          (length == best.first &&
           IsBefore(LowestCorner(tri), LowestCorner(best.second))))
        best = {length, static_cast<int>(tri)};
    }
    numUsed_ = numTri;
    for (size_t i = 0; i < longest.size(); ++i) {
      group_[longest[i].second] = -1;
      numUsed_ -= --groupSize_[i];
    }
    if (numUsed_ == numTri) {
      group_.clear();
      groupSize_.clear();
    }
  }

  // All ids follow from the order of the facets. By position, the result hardly
  // depends on the order of the input.
  Vec<Outline> SortedByPosition(const Vec<Outline>& polygon) const {
    // Verts that are the same on the grid can still differ.
    const auto isLess = [&](int a, int b) {
      const Outline &p = polygon[a], &q = polygon[b];
      if (p.corner != q.corner) return p.corner < q.corner;
      for (int i : {0, 1, 2}) {
        const vec3 v = in_.vertPos_[p.verts[i][0]];
        const vec3 w = in_.vertPos_[q.verts[i][0]];
        if (v != w) return v < w;
      }
      return a < b;
    };
    Vec<int> order(polygon.size());
    sequence(order.begin(), order.end());
    SortOnGrid(order, [&](int i) { return polygon[i].corner[0]; }, isLess);
    Vec<Outline> sorted(polygon.size());
    for_each_n(autoPolicy(polygon.size(), 1e3), countAt(0), polygon.size(),
               [&](int i) { sorted[i] = polygon[order[i]]; });
    return sorted;
  }

  void MakeFacets() override {
    numUsed_ = in_.NumTri();
    if (canRest_) FindRest();
    if (IsStopped()) return;
    using Part = std::vector<Outline>;
    Vec<Outline> polygon;
    Join(polygon,
         InChunks<Part>(
             in_.NumTri(), 1024, [&](size_t begin, size_t end, Part& out) {
               for (size_t tri = begin; tri < end; ++tri) {
                 if (IsRest(tri)) continue;
                 Outline p = {3};
                 p.source.tri = tri;
                 vec3 corner[3];
                 for (int i : {0, 1, 2}) {
                   const int v = in_.halfedge_.Start(3 * tri + i);
                   corner[i] = Round((in_.vertPos_[v] - offset_) / grid_);
                   if (!move_.empty()) corner[i] += move_[v];
                 }
                 // Start at the lowest corner, for the order below.
                 int first = 0;
                 for (int i : {1, 2})
                   if (corner[i] < corner[first]) first = i;
                 for (int i : {0, 1, 2}) {
                   const int k = (first + i) % 3;
                   p.corner[i] = corner[k];
                   p.verts[i] = {in_.halfedge_.Start(3 * tri + k), 0};
                 }
                 AddOutline(p, out);
               }
             }));
    if (IsCancelled(ctx_)) return;
    // Frees the unsorted ones.
    polygon = SortedByPosition(polygon);
    SetFacets(polygon);
  }

  // A vert of the input stays where it is, without rounding it to the grid.
  vec3 WorldPoint(int p) const override {
    return step_ == 0 && points_[p].kind == Point::kSum
               ? in_.vertPos_[points_[p].a]
               : Arrangement::WorldPoint(p);
  }

  void CrossPair(int f, int g, Added& added) const override {
    if (hasGap_) return;
    if (maxGap_ > 0 && IsGap(f, g)) hasGap_ = true;
    Arrangement::CrossPair(f, g, added);
  }

  bool IsStopped() const override {
    return hasGap_ || hasFailed_ || IsCancelled(ctx_);
  }

  vec3 NormalOf(const GridTri& t) const {
    return la::normalize(Value(t.normal) * (grid_.x / grid_));
  }

  bool IsGap(const GridTri& f, const GridTri& g) const {
    return IsGap(NormalOf(f), NormalOf(g), f.corner, g.corner,
                 isHole_[f.vert[0]] || isHole_[g.vert[0]],
                 [&](int i) { return f.Side(g.corner[i]); });
  }

  bool IsGap(int f, int g) const {
    mat3 corner[2];
    for (int i : {0, 1, 2}) {
      corner[0][i] = Value(points_[facets_[f].vert[i]].pos);
      corner[1][i] = Value(points_[facets_[g].vert[i]].pos);
    }
    return IsGap(WorldNormal(f), WorldNormal(g), corner[0], corner[1],
                 isHole_[points_[facets_[f].vert[0]].a] ||
                     isHole_[points_[facets_[g].vert[0]].a],
                 [&](int i) { return Side(f, facets_[g].vert[i]); });
  }

  // Whether two facets face each other across a narrow gap, or a hole leaves
  // only a thin film between them.
  // sideOf tells on which side of f a corner of g is.
  bool IsGap(vec3 normalF, vec3 normalG, const mat3& f, const mat3& g,
             bool hasHole, FunctionRef<int(int)> sideOf) const {
    // Less than 60 degrees from facing each other. Others that touch cross.
    constexpr double kFacing = -0.5;
    if (la::dot(normalF, normalG) > kFacing) return false;
    mat3 corner[2];
    for (int i : {0, 1, 2}) {
      corner[0][i] = f[i] * grid_;
      corner[1][i] = g[i] * grid_;
    }
    // How far a triangle reaches along a direction, from a point.
    const auto reach = [&](int k, vec3 from, vec3 direction) {
      double most = -std::numeric_limits<double>::infinity();
      for (const vec3& c : corner[k])
        most = std::max(most, la::dot(c - from, direction));
      return most;
    };
    bool isClose = false;
    for (int k : {0, 1}) {
      const auto& c = corner[k];
      const vec3 up = k == 0 ? normalF : normalG;
      isClose |=
          reach(1 - k, c[0], up) < maxGap_ && reach(1 - k, c[0], -up) < maxGap_;
      for (int i : {0, 1, 2}) {
        const vec3 in = la::cross(up, c[(i + 1) % 3] - c[i]);
        if (reach(1 - k, c[i], la::normalize(in)) < maxGap_) return false;
      }
    }
    const int side = hasHole ? -1 : 1;
    return isClose &&
           (sideOf(0) == side || sideOf(1) == side || sideOf(2) == side);
  }

  void Output(Impl& out) override {
    // All of the rest is next to a facet, so that it needs no check.
    isClean_ = facets_.size() == numUsed_ && refs_.empty() &&
               inserts_.empty() &&
               std::all_of(keepLoop_.begin(), keepLoop_.end(),
                           [](char keep) { return keep; });
    if (isClean_) return;
    // Faces can have detail below the precision, which the triangulation would
    // fold. So it gets the error of their corners instead, 64 grid steps.
    const double precision = out.relPrecision_;
    out.relPrecision_ = std::min(precision, 0x1p-44);
    const std::vector<int> point = MakeMesh(out);
    out.relPrecision_ = precision;
    if (hasFailed_ || out.IsEmpty() || IsCancelled(ctx_)) return;
    out.CalculateBBox();
    // The triangle of the input that one of the result is a part of. Until the
    // end, the triID is its facet.
    const auto& triRef = in_.meshRelation_.triRef;
    const auto source = [&](const TriRef& r) { return SourceTri(r.triID); };
    for (TriRef& r : out.meshRelation_.triRef) r = {0, -1, source(r), r.triID};
    CreateProperties(out, in_, Impl(), false, ctx_);
    if (IsCancelled(ctx_)) return;
    out.meshRelation_.meshIDtransform = in_.meshRelation_.meshIDtransform;
    for (TriRef& r : out.meshRelation_.triRef) {
      const TriRef& old = triRef[source(r)];
      r = {old.meshID, old.originalID, old.faceID, r.triID};
    }
    if (step_ > 0) MoveBack(out, point);
    out.RemoveDegenerates();
    out.RemoveFolds(true);
    for (TriRef& r : out.meshRelation_.triRef)
      r.triID = triRef[source(r)].triID;
    out.SetFaceAndVertNormals();
    out.RemoveUnreferencedVerts();
    out.SortGeometry(ctx_);
    out.IncrementMeshIDs();
  }
};

// Whether two neighboring triangles lie on each other.
bool HasFold(const Manifold::Impl& in) {
  return !all_of(autoPolicy(in.halfedge_.size()), countAt(0_uz),
                 countAt(in.halfedge_.size()), [&in](size_t e) {
                   return la::dot(in.faceNormal_[e / 3],
                                  in.faceNormal_[in.halfedge_.Pair(e) / 3]) >
                          -1 + 1e-9;
                 });
}
}  // namespace

namespace manifold {

/**
 * The space that the surface of this solid winds around a positive number of
 * times. Leaves it unfinished if cancelled.
 */
Manifold::Impl Manifold::Impl::RemoveOverlaps(
    ExecutionContext::Impl* ctx) const {
  if (IsEmpty()) return *this;
  bool hasGap = false;
  const auto run = [ctx, &hasGap](const Impl& in, double step, double maxGap) {
    for (const bool canRest : {true, false}) {
      Impl out;
      out.relPrecision_ = in.relPrecision_;
      Overlaps overlaps(in, step, maxGap, canRest, ctx);
      overlaps.Run(out);
      if (overlaps.HasFailed() && !IsCancelled(ctx)) continue;
      hasGap = overlaps.HasGap();
      if (overlaps.IsClean()) return in;
      return out;
    }
    return in;
  };
  // As in a sweep, a quarter of the precision.
  const double step = relPrecision_ * bBox_.Scale() / 4;
  Impl in, out = run(*this, 0, 2 * step);
  // Where faces touch, rounding left a gap or a film between them. Close it by
  // moving them. That gives sheets without a volume one too, so remove those
  // then. Where several solids and holes meet, it takes a second time, since
  // the first only moves each of them by itself.
  for (const bool isFirst : {true, false}) {
    if (!hasGap || IsCancelled(ctx)) break;
    in = run(isFirst ? *this : in, step, 0);
    if (in.IsEmpty() || IsCancelled(ctx)) return in;
    out = run(in, 0, isFirst ? 2 * step : 0);
  }
  // Few folds are left. The two sides of a film that is thinner than the
  // rounding can lie on each other only now, so that they cancel.
  return IsCancelled(ctx) || !HasFold(out) ? out : run(out, 0, 0);
}
}  // namespace manifold
