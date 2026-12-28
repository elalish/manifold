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
// boundary of the space where that number is positive.
//
// The surface is split where it crosses itself, with exact decisions on a grid.
// Then no pairing or point test has to guess:
// - Around each edge, the order of the facets tells how the winding changes
//   from one side of each to the next. That connects all pieces that meet, so
//   a single point test for each connected part of the surface gives the
//   winding on both sides of all of its pieces.
// - A piece stays if the winding is positive behind it and not in front of it.
//   Around an edge, each such piece ends a solid sector that another one
//   starts, so they come in pairs, and what is left is closed.

namespace {
using namespace manifold;
using namespace manifold::arrangement;

vec3 Round(vec3 v) {
  return la::apply([](double x) { return std::round(x); }, v);
}

class Overlaps : public Arrangement {
 public:
  // Moves the planes of the solid by step while this works, so that it and its
  // holes grow. Stops if it finds a gap or a film that is thinner than maxGap.
  Overlaps(const Impl& in, double step, double maxGap,
           ExecutionContext::Impl* ctx)
      : Arrangement(in, ctx), maxGap_(maxGap), move_(in.NumVert(), vec3(0.0)) {
    step_ = step;
    SetGrid(in.bBox_.Size() / 2.0 + 4 * step);
    offset_ = Round(in.bBox_.Center() / grid_) * grid_;
    margin_ = maxGap / grid_;
    if (step > 0 || maxGap > 0) FindHoles();
    if (step == 0) return;
    int numTilted;
    const Vec<vec3> outward = Outward(in, numTilted);
    // Holes grow further, so that they reach through a face that they touch.
    for (size_t v = 0; v < move_.size(); ++v)
      move_[v] = Round((isHole_[v] ? -3 : 1) * step * outward[v] / grid_);
  }

  // Whether this found nothing to change.
  bool IsClean() const { return isClean_; }
  bool HasGap() const { return hasGap_; }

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
  const double maxGap_;
  Vec<char> isHole_;  // whether a vert is of a part that is inside out
  Vec<vec3> move_;    // of each vert, in grid steps
  Vec<Change> change_;
  Vec<Relation> relations_;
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

  vec3 MoveOf(const Point& p) const override { return move_[p.a]; }

  // All ids follow from the order of the facets. By position, the result hardly
  // depends on the order of the input.
  Vec<Outline> SortedByPosition(const Vec<Outline>& polygon) const {
    const size_t num = polygon.size();
    const auto policy = autoPolicy(num, 1e3);
    const vec3 end(std::ldexp(1.0, kGridBits));
    Vec<IntPair> code(num);
    for_each_n(policy, countAt(0), num, [&](int i) {
      code[i] = {Collider::MortonCode(polygon[i].corner[0], {-end, end}), i};
    });
    manifold::stable_sort(code.begin(), code.end());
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
    std::vector<int> order;
    order.reserve(num);
    for (size_t i = 0, first = 0; i < num; ++i) {
      order.push_back(code[i].second);
      if (i + 1 < num && code[i + 1].first == code[i].first) continue;
      SortBy(&order[first], &order[i] + 1, isLess);
      first = i + 1;
    }
    Vec<Outline> sorted(num);
    for_each_n(policy, countAt(0), num,
               [&](int i) { sorted[i] = polygon[order[i]]; });
    return sorted;
  }

  void MakeFacets() override {
    using Part = std::vector<Outline>;
    Vec<Outline> polygon;
    Join(polygon,
         InChunks<Part>(
             in_.NumTri(), 1024, [&](size_t begin, size_t end, Part& out) {
               for (size_t tri = begin; tri < end; ++tri) {
                 Outline p = {3};
                 p.source.tri = tri;
                 vec3 corner[3];
                 for (int i : {0, 1, 2}) {
                   const int v = in_.halfedge_.Start(3 * tri + i);
                   corner[i] =
                       Round((in_.vertPos_[v] - offset_) / grid_) + move_[v];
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
    if (!IsCancelled(ctx_)) SetFacets(SortedByPosition(polygon));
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

  bool IsStopped() const override { return hasGap_ || IsCancelled(ctx_); }

  // Whether two facets face each other across a narrow gap, or a hole leaves
  // only a thin film between them.
  bool IsGap(int f, int g) const {
    // Less than 60 degrees from facing each other. Others that touch cross.
    constexpr double kFacing = -0.5;
    if (la::dot(WorldNormal(f), WorldNormal(g)) > kFacing) return false;
    const int facet[2] = {f, g};
    vec3 corner[2][3];
    for (int k : {0, 1})
      for (int i : {0, 1, 2})
        corner[k][i] = Value(points_[facets_[facet[k]].vert[i]].pos) * grid_;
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
      const vec3 up = WorldNormal(facet[k]);
      isClose |=
          reach(1 - k, c[0], up) < maxGap_ && reach(1 - k, c[0], -up) < maxGap_;
      for (int i : {0, 1, 2}) {
        const vec3 in = la::cross(up, c[(i + 1) % 3] - c[i]);
        if (reach(1 - k, c[i], la::normalize(in)) < maxGap_) return false;
      }
    }
    const int side = isHole_[points_[facets_[f].vert[0]].a] ||
                             isHole_[points_[facets_[g].vert[0]].a]
                         ? -1
                         : 1;
    return isClose && std::any_of(&facets_[g].vert[0], &facets_[g].vert[3],
                                  [&](int v) { return Side(f, v) == side; });
  }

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
  }

  void Classify() override {
    // Most relations are between neighbors with the same winding. Only those
    // left need a union-find that also knows the difference to the parent.
    DisjointSets sets(numLoop_);
    for_each(autoPolicy(relations_.size()), relations_.begin(),
             relations_.end(), [&](const Relation& r) {
               if (r.difference == 0) sets.unite(r.a, r.b);
             });
    std::vector<std::pair<int, int>> parent(numLoop_);
    for (int i = 0; i < numLoop_; ++i) parent[i] = {i, 0};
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
    std::vector<std::pair<int, int>> loop(numLoop_);
    for (int i = 0; i < numLoop_; ++i) loop[i] = find(i);
    DEBUG_ASSERT(std::all_of(relations_.begin(), relations_.end(),
                             [&](const Relation& r) {
                               const auto &a = loop[r.a], &b = loop[r.b];
                               return a.first == b.first &&
                                      b.second - a.second == r.difference;
                             }),
                 logicErr, "the windings around two edges disagree!");

    // Without a test, a part is too thin to matter, and all of it goes.
    constexpr int kUnknown = std::numeric_limits<int>::min() / 2;
    Vec<int> winding(numLoop_, kUnknown);
    TestSets([&](const Half& h) { return loop[h.loop].first; },
             [&](int set, const Half& h, vec3 p) {
               winding[set] = WindingAt(p) - loop[h.loop].second;
             });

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
    keepLoop_.resize(numLoop_, false);
    for (const Half& h : half_)
      if (h.pair >= 0) keepLoop_[h.loop] = true;
    DEBUG_ASSERT(std::all_of(half_.begin(), half_.end(),
                             [&](const Half& h) {
                               return !keepLoop_[h.loop] || h.pair >= 0;
                             }),
                 logicErr, "a piece that stays has an open edge!");
    isClean_ = facets_.size() == in_.NumTri() && refs_.empty() &&
               inserts_.empty() &&
               std::all_of(keepLoop_.begin(), keepLoop_.end(),
                           [](char keep) { return keep; });
  }

  void Output(Impl& out) override {
    if (isClean_) return;
    // Faces can have detail below the precision, which the triangulation would
    // fold. So it gets the error of their corners instead, 64 grid steps.
    const double precision = out.relPrecision_;
    out.relPrecision_ = std::min(precision, 0x1p-44);
    const std::vector<int> point = MakeMesh(out);
    out.relPrecision_ = precision;
    if (out.IsEmpty()) return;
    out.CalculateBBox();
    // The triangle of the input that one of the result is a part of. Until the
    // end, the triID is its facet.
    const auto& triRef = in_.meshRelation_.triRef;
    const auto source = [&](const TriRef& r) { return sources_[r.triID].tri; };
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
  // One more than the cosine between their normals: within 0.003 degrees.
  constexpr double kOpposite = 1e-9;
  return !all_of(autoPolicy(in.halfedge_.size()), countAt(0_uz),
                 countAt(in.halfedge_.size()), [&in](size_t e) {
                   return la::dot(in.faceNormal_[e / 3],
                                  in.faceNormal_[in.halfedge_.Pair(e) / 3]) >
                          kOpposite - 1;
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
    Impl out;
    out.relPrecision_ = in.relPrecision_;
    Overlaps overlaps(in, step, maxGap, ctx);
    overlaps.Run(out);
    hasGap = overlaps.HasGap();
    if (overlaps.IsClean()) return in;
    return out;
  };
  // As in a sweep, a quarter of the precision.
  const double step = relPrecision_ * bBox_.Scale() / 4;
  Impl in, out = run(*this, 0, 2 * step);
  // Where faces touch, rounding left a gap or a film between them. Close it by
  // moving them. That gives sheets without a volume one too, so remove those
  // then. Where several solids and holes meet, it takes a second time, since
  // the first only moves each of them by itself.
  for (const bool isFirst : {true, false}) {
    if (!hasGap) break;
    in = run(isFirst ? *this : in, step, 0);
    if (in.IsEmpty() || IsCancelled(ctx)) return in;
    out = run(in, 0, isFirst ? 2 * step : 0);
  }
  // The two sides of a film that is thinner than the rounding now lie on each
  // other, so they cancel.
  return IsCancelled(ctx) || !HasFold(out) ? out : run(out, 0, 0);
}
}  // namespace manifold
