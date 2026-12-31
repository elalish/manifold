// Copyright 2026 The Manifold Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <vector>

#include "boolean2.h"
#include "boolean2_strips.h"
#include "exact.h"
#include "parallel.h"
#include "vec.h"

// The arrangement of a set of edges in the plane, with exact decisions.
//
// The vertices are rounded to a grid of integers, fine enough that the largest
// coordinates stay as they are. From there on no decision is rounded:
// - Two edges cross, touch or overlap by the signs of four cross products of
//   grid vectors.
// - A point on an edge is a grid point or the crossing of two edges. Its place
//   along the edge is a fraction of two cross products, so two such points
//   compare by one product of each with the other.
// - The edges around a point sort by the turn between their directions, which
//   are grid vectors.
// Each of these first tries doubles and only uses wide integers when the sign
// is in doubt. Since they are exact, each pair of edges can be decided by
// itself, in any order, and the results agree.
//
// The winding number changes by an edge's multiplicity from its right to its
// left. So the order of the edges around each point gives the winding of every
// sector of every point that is connected to it, from one known sector. The
// lowest point of each connected part, in the order of x, then y, has nothing
// of its part left of it or below it. The winding there comes from a walk
// that sums the multiplicities of the input edges it crosses: along a level
// line between two grid rows from the far left to just left of the point,
// then straight up to it. The parts come in the order of x, so each strip of
// the edge search keeps how far its walk has come.
namespace {
using namespace manifold;

// The largest coordinate has this many bits, so that a double holds it.
constexpr int kGridBits = 53;
// More than the error of a place along an edge, as a double.
constexpr double kPlaceError = 0x1p-48;
// Grid steps. The first arrangement looks for features this much further
// apart than the cleanup's length, which is more than its rounded lengths and
// the rounded positions of the crossings are off by.
constexpr double kNearMargin = 64;

inline Int<2> Cross(IVec a, IVec b) {
  return Int<1>(a.x) * Int<1>(b.y) - Int<1>(a.y) * Int<1>(b.x);
}

// The sign of the cross product, and the product itself, rounded.
inline int CrossSign(IVec a, IVec b, double& det) {
  const double l = static_cast<double>(a.x) * static_cast<double>(b.y);
  const double r = static_cast<double>(a.y) * static_cast<double>(b.x);
  det = l - r;
  const double bound = (std::abs(l) + std::abs(r)) * 0x1p-50;
  if (det > bound) return 1;
  if (det < -bound) return -1;
  return Sign(Cross(a, b));
}

inline int CrossSign(IVec a, IVec b) {
  double det;
  return CrossSign(a, b, det);
}

// From the lower point to the higher, in the order of their ids.
struct Edge {
  int a, b;
  int mult;
};

// A point on an edge, with its place from 0 to 1 along it.
struct Insert {
  int edge;
  int point;
  double t;
};

// A piece of an edge between two points next to each other on it.
struct Piece {
  int u, v;
  int mult;
  int edge;  // one that it is part of, for its direction
};

struct Fraction {
  Int<2> num, den;
};

bool Fill(WindRule rule, int w) {
  switch (rule) {
    case WindRule::Add:
      return w > 0;
    case WindRule::Intersect:
      return w > 1;
    case WindRule::EvenOdd:
      return (w & 1) != 0;
    case WindRule::NonZero:
      return w != 0;
  }
  return false;
}

class Arrangement2D {
 public:
  // With a `length` above zero, also sets isNear_.
  OverlapResult Run(const std::vector<vec2>& vertsIn,
                    const std::vector<EdgeM>& edgesIn, WindRule rule,
                    double length = 0) {
    OverlapResult out;
    SetPoints(vertsIn, out, length);
    SetEdges(edgesIn, out.inputVert2Grid);
    DEBUG_ASSERT(Closes(), logicErr, "the edges do not close");
    if (edges_.empty()) return out;
    if (length > 0) near_ = std::ldexp(length, shift_) + kNearMargin;
    // The ends of an edge no longer than near_ are near each other. Then the
    // search needs no margin to learn that something is.
    isNear_ = near_ > 0 &&
              std::any_of(edges_.begin(), edges_.end(), [&](const Edge& e) {
                const vec2 d = ToVec2(grid_[e.b] - grid_[e.a]);
                return la::dot(d, d) <= near_ * near_;
              });
    SetStrips(isNear_ ? 0 : near_);
    CrossEdges();
    SplitEdges();
    if (SortAround()) {
      CrossAtEnds();
      SplitEdges();
      SortAround();
    }
    SetPositions();
    if (near_ > 0 && !isNear_) FindNearAround();
    Wind();
    cost_.stripsCut = strips_.numCut;
    out.cost = cost_;
    out.verts.reserve(NumPoints());
    for (int c = numGrid_; c < NumPoints(); ++c)
      out.verts.push_back(
          {std::ldexp(at_[c].x, -shift_), std::ldexp(at_[c].y, -shift_)});
    std::vector<int>& id = id_;
    id.resize(NumPoints());
    std::iota(id.begin(), id.end(), 0);
    // If nothing is near, the points are further than the length from each
    // other. Then no two of them round to one position, if the length is more
    // grid steps than the rounding moves them, and a grid step is no less
    // than the least double.
    if (isNear_ || near_ < 2 * kNearMargin || shift_ > 1074) {
      UniteEqualPositions(out.verts, id);
    } else {
      DEBUG_ASSERT(PositionsDiffer(out.verts), logicErr,
                   "two points share a position");
    }
    out.edges.reserve(pieces_.size());
    for (size_t i = 0; i < pieces_.size(); ++i) {
      const Piece& p = pieces_[i];
      const int u = id[p.u], v = id[p.v];
      if (u == v) continue;
      const bool right = Fill(rule, right_[i]);
      const bool left = Fill(rule, right_[i] + p.mult);
      if (left && !right) out.edges.push_back({u, v, 1});
      if (right && !left) out.edges.push_back({v, u, 1});
    }
    return out;
  }

  // All pieces of the arrangement that Run made, between its output's vertices.
  std::vector<WoundEdge> Pieces() const {
    std::vector<WoundEdge> out;
    // Run stops before the pieces then, and these are from another one.
    if (edges_.empty()) return out;
    out.reserve(pieces_.size());
    for (size_t i = 0; i < pieces_.size(); ++i) {
      const int u = id_[pieces_[i].u], v = id_[pieces_[i].v];
      if (u != v) out.push_back({u, v, pieces_[i].mult, right_[i]});
    }
    return out;
  }

  // Whether the arrangement that Run made may have a point within the length
  // of another point, or of a piece that it is not an end of. It has none if
  // this is false.
  bool IsNear() const { return isNear_; }
  const OverlapResult::Cost& Cost() const { return cost_; }

  // Frees each scratch buffer of the steps that a run made large. So small
  // runs do not allocate them again, and a large run leaves only the
  // arrangement's own buffers behind.
  void ReleaseLarge() {
    const auto release = [](auto& v) {
      if (v.capacity() > 4096) std::decay_t<decltype(v)>().swap(v);
    };
    release(keys_);
    release(cut_);
    release(isDone_);
    release(stack_);
    release(id_);
  }

  // Joins what is nearer than the length in the output of an arrangement: a
  // point within it of another point becomes that point, and an edge within
  // it of a point goes through that point. No point moves further than the
  // length, so a row of points that are each near the next does not become
  // one point. Returns whether anything changed.
  bool Snap(std::vector<vec2>& verts, std::vector<EdgeM>& edges,
            double length) {
    OverlapResult out;
    SetPoints(verts, out, length);
    const std::vector<int>& id = out.inputVert2Grid;
    near_ = std::ldexp(length, shift_);
    // Two points of the output that round to one grid point are joined.
    bool changed = false;
    std::vector<int> first(numGrid_, -1);
    for (const EdgeM& e : edges) {
      for (const int v : {e.v0, e.v1}) {
        if (first[id[v]] < 0) first[id[v]] = v;
        changed |= first[id[v]] != v;
      }
    }
    SetEdges(edges, id);
    // Equal and opposite edges were summed.
    changed |= edges_.size() != edges.size();
    const double near2 = near_ * near_;
    // The first three edges at each point. A point of no edge has none.
    std::vector<std::array<int, 3>> owner(numGrid_, {-1, -1, -1});
    for (size_t i = 0; i < edges_.size(); ++i)
      for (const int p : {edges_[i].a, edges_[i].b})
        for (int& o : owner[p]) {
          if (o >= 0) continue;
          o = i;
          break;
        }
    // A point of an edge stays where it is unless such a point with a lower
    // id that stays is within near_ of it: it becomes the lowest such point.
    // So the points that stay are further than near_ from each other, and no
    // point moves further than near_. A row of points that are each within
    // near_ of the next does not become one point: about every second one
    // stays.
    std::vector<int> to(numGrid_);
    std::iota(to.begin(), to.end(), 0);
    // The points that stay and are no more than `reach` behind in x, by
    // height. Few of them are within `reach` of a point in y too. They come
    // in the order of x, and leave in it. A point with no later point within
    // `reach` of it in x is not among them: nothing can become it.
    std::multimap<int64_t, int> staying;
    std::vector<std::multimap<int64_t, int>::iterator> stayed;
    size_t numLeft = 0;
    const int64_t reach = static_cast<int64_t>(std::ceil(near_));
    for (int p = 0, next = 0; p < numGrid_; ++p) {
      if (owner[p][0] < 0) continue;
      const IVec at = grid_[p];
      for (; numLeft < stayed.size() &&
             grid_[stayed[numLeft]->second].x < at.x - reach;
           ++numLeft)
        staying.erase(stayed[numLeft]);
      for (auto q = staying.lower_bound(at.y - reach);
           q != staying.end() && q->first <= at.y + reach; ++q) {
        const vec2 d = ToVec2(at - grid_[q->second]);
        if (la::dot(d, d) <= near2) to[p] = std::min(to[p], q->second);
      }
      changed |= to[p] != p;
      // The next point of an edge.
      for (next = std::max(next, p + 1); next < numGrid_ && owner[next][0] < 0;
           ++next) {
      }
      if (to[p] == p && next < numGrid_ && grid_[next].x <= at.x + reach)
        stayed.push_back(staying.insert({at.y, p}));
    }
    // Each edge with the points that stay within twice near_ of it. A point
    // comes up with every edge that ends at it and shares no end with the
    // edge, and counts with the first of those only, which is within twice
    // near_ of the edge too. So the list holds a point once for an edge, and
    // no pair for every two points or edges that are near each other, which
    // can be most pairs. At most two edges at a point share an end with an
    // edge that does not end there, so the first three edges at each point
    // are enough.
    std::vector<std::pair<int, int>> beside;
    const auto addBeside = [&](int i, int p) {
      const Edge& e = edges_[i];
      double place;
      if (to[p] == p && p != e.a && p != e.b &&
          Distance2(grid_[e.a], grid_[e.b], grid_[p], place) <= 4 * near2)
        beside.push_back({i, p});
    };
    const auto addEnds = [&](int i, int j) {
      for (const int p : {edges_[j].a, edges_[j].b}) {
        const std::array<int, 3>& o = owner[p];
        const int first = !SharedEnd(i, o[0])                ? o[0]
                          : o[1] >= 0 && !SharedEnd(i, o[1]) ? o[1]
                                                             : o[2];
        if (first == j) addBeside(i, p);
      }
    };
    // Only an edge whose ends became two points can go through a point, and
    // only an edge at a point that stays brings that point up. Where many
    // points became one, these are few, and the strips hold them alone.
    std::vector<int> kept;
    for (size_t i = 0; i < edges_.size(); ++i) {
      const Edge& e = edges_[i];
      if (to[e.a] != to[e.b] || to[e.a] == e.a || to[e.b] == e.b)
        kept.push_back(i);
    }
    // An edge moves by near_ at most, so a point within near_ of where it
    // goes is within twice near_ of where it is. The pairs are every two edges
    // that share no end and are within twice near_ of each other. As in
    // CrossEdges, the search steps over edges that share an end, so many edges
    // at one point cost a step each.
    SetStrips(2 * near_, &kept);
    SetRunsOfEnds();
    for (size_t strip = 0; strip < strips_.NumStrip(); ++strip)
      strips_.ForPairs(
          strip,
          [&](int i, int j) {
            addEnds(i, j);
            addEnds(j, i);
          },
          [&](int i, int j) {
            ++cost_.snapSeen;
            return SharedEnd(i, j);
          });
    // A point whose only edges go to the two ends of an edge is in no pair
    // with it: the corner of a triangle, which may be near the side across.
    // The edges are in the order of their ends.
    for (int p = 0; p < numGrid_; ++p) {
      const std::array<int, 3>& o = owner[p];
      if (o[1] < 0 || o[2] >= 0) continue;
      const auto other = [&](int i) {
        return edges_[i].a == p ? edges_[i].b : edges_[i].a;
      };
      const std::pair<int, int> ends = std::minmax(other(o[0]), other(o[1]));
      const auto across =
          std::lower_bound(edges_.begin(), edges_.end(), ends,
                           [](const Edge& e, const std::pair<int, int>& ends) {
                             return std::make_pair(e.a, e.b) < ends;
                           });
      if (across != edges_.end() &&
          std::make_pair(across->a, across->b) == ends)
        addBeside(across - edges_.begin(), p);
    }
    cost_.snapKept = beside.size();
    manifold::stable_sort(beside.begin(), beside.end());
    // An edge now runs between the points that its ends became, which is
    // within near_ of where it was. It goes through each point that stays
    // within near_ of it. Such a point is further than near_ from both ends,
    // so it is inside the edge, and the edge does not run back on itself.
    for (const auto& [i, p] : beside) {
      const int a = to[edges_[i].a], b = to[edges_[i].b];
      double place;
      if (a != b && p != a && p != b &&
          Distance2(grid_[a], grid_[b], grid_[p], place) <= near2)
        inserts_.push_back({i, p, place});
    }
    if (!changed && inserts_.empty()) return false;
    manifold::stable_sort(
        inserts_.begin(), inserts_.end(), [](const Insert& p, const Insert& q) {
          return p.edge != q.edge ? p.edge < q.edge : p.t < q.t;
        });
    edges.clear();
    auto insert = inserts_.begin();
    for (size_t i = 0; i < edges_.size(); ++i) {
      int last = to[edges_[i].a];
      const auto add = [&](int point) {
        const int next = to[point];
        if (next != last) edges.push_back({last, next, edges_[i].mult});
        last = next;
      };
      for (; insert != inserts_.end() && insert->edge == static_cast<int>(i);
           ++insert)
        add(insert->point);
      add(edges_[i].b);
    }
    verts = std::move(out.verts);
    return true;
  }

 private:
  int shift_ = 0;  // a coordinate times 2^shift_ is in grid steps
  int numGrid_ = 0;
  std::vector<IVec> grid_;  // the grid points, in order of x, then y
  std::vector<Edge> edges_;
  Strips strips_;      // of the edges
  int64_t reach_ = 0;  // half of what SetStrips looks within, or more
  // The edges that cross at each point after the grid points.
  std::vector<std::pair<int, int>> crossings_;
  std::vector<Insert> inserts_;      // sorted by edge, then along it
  std::vector<size_t> insertStart_;  // of each edge, in inserts_
  std::vector<int> same_;            // the lowest of the points equal to each
  std::vector<Piece> pieces_;
  // The halves of the pieces around each point, counter-clockwise from down.
  // Half 2 i leaves pieces_[i].u, and half 2 i + 1 leaves its v.
  std::vector<int> around_;
  std::vector<int> aroundStart_;
  std::vector<int> right_;  // the winding to the right of each piece
  std::vector<vec2> at_;    // where each point is, in grid steps, rounded
  // Features nearer than this many grid steps are looked for, if above zero.
  double near_ = 0;
  bool isNear_ = false;
  OverlapResult::Cost cost_;
  // A grid point and the input vertex it is from.
  struct Key {
    IVec at;
    int vert;
  };
  // What one step uses and no other reads. Kept between runs while small:
  // see ReleaseLarge.
  std::vector<Key> keys_;
  std::vector<Piece> cut_;
  std::vector<char> isDone_;
  std::vector<int> stack_, id_;

  int NumPoints() const { return numGrid_ + crossings_.size(); }

  // Starts anew, with the buffers of the run before: what this does not
  // empty, the steps size and fill before they read it. The grid is no finer
  // than for a largest coordinate of `length`, so the length is at most 2^53
  // grid steps.
  void SetPoints(const std::vector<vec2>& in, OverlapResult& out,
                 double length) {
    grid_.clear();
    edges_.clear();
    crossings_.clear();
    inserts_.clear();
    near_ = 0;
    isNear_ = false;
    cost_ = {};
    double size = length;
    for (const vec2& v : in)
      size = std::max({size, std::abs(v.x), std::abs(v.y)});
    int exponent;
    std::frexp(size, &exponent);
    shift_ = kGridBits - exponent;
    // Two factors, since 2^shift_ can be more than a double holds. The
    // products round only what is far below one grid step.
    const double scale0 = std::ldexp(1.0, shift_ / 2);
    const double scale1 = std::ldexp(1.0, shift_ - shift_ / 2);
    std::vector<Key>& keys = keys_;
    keys.resize(in.size());
    for_each_n(autoPolicy(in.size(), 1e4), countAt(0_uz), in.size(),
               [&](size_t i) {
                 const vec2 at = in[i] * scale0 * scale1;
                 keys[i] = {{static_cast<int64_t>(std::rint(at.x)),
                             static_cast<int64_t>(std::rint(at.y))},
                            static_cast<int>(i)};
               });
    // The last terms only choose which of the equal ones stands for them.
    SortRuns(keys, [&](const Key& p, const Key& q) {
      if (p.at.x != q.at.x) return p.at.x < q.at.x;
      if (p.at.y != q.at.y) return p.at.y < q.at.y;
      const int i = p.vert, j = q.vert;
      if (in[i].x != in[j].x) return in[i].x < in[j].x;
      if (in[i].y != in[j].y) return in[i].y < in[j].y;
      const int si = 2 * std::signbit(in[i].x) + std::signbit(in[i].y);
      const int sj = 2 * std::signbit(in[j].x) + std::signbit(in[j].y);
      return si != sj ? si < sj : i < j;
    });
    out.inputVert2Grid.resize(in.size());
    grid_.reserve(in.size());
    out.verts.reserve(in.size());
    for (const Key& key : keys) {
      if (grid_.empty() || grid_.back().x != key.at.x ||
          grid_.back().y != key.at.y) {
        grid_.push_back(key.at);
        out.verts.push_back(in[key.vert]);
      }
      out.inputVert2Grid[key.vert] = grid_.size() - 1;
    }
    numGrid_ = grid_.size();
  }

  void SetEdges(const std::vector<EdgeM>& in, const std::vector<int>& id) {
    edges_.reserve(in.size());
    for (const EdgeM& e : in) {
      const int a = id[e.v0], b = id[e.v1];
      if (a < b) edges_.push_back({a, b, e.mult});
      if (a > b) edges_.push_back({b, a, -e.mult});
    }
    SortRuns(edges_, [](const Edge& e, const Edge& f) {
      return e.a != f.a ? e.a < f.a : e.b < f.b;
    });
    size_t num = 0;
    for (size_t i = 0; i < edges_.size();) {
      Edge sum = edges_[i++];
      for (; i < edges_.size() && edges_[i].a == sum.a && edges_[i].b == sum.b;
           ++i)
        sum.mult += edges_[i].mult;
      if (sum.mult != 0) edges_[num++] = sum;
    }
    edges_.resize(num);
  }

  // Whether as much goes into each grid point as leaves it.
  bool Closes() const {
    std::vector<int> sum(numGrid_, 0);
    for (const Edge& e : edges_) {
      sum[e.a] += e.mult;
      sum[e.b] -= e.mult;
    }
    return std::all_of(sum.begin(), sum.end(), [](int s) { return s == 0; });
  }

  static vec2 ToVec2(IVec p) {
    return {static_cast<double>(p.x), static_cast<double>(p.y)};
  }

  // The strips of the edges, which are in the order of where they start. Their
  // pairs hold every two edges that are within `within` of each other. With
  // `only`, the strips hold those edges alone, which are in order too.
  void SetStrips(double within, const std::vector<int>* only = nullptr) {
    reach_ = static_cast<int64_t>(std::ceil(within / 2)) + 1;
    strips_.Build(only ? only->size() : edges_.size(),
                  [this, only](size_t item, int64_t y0, int64_t y1) {
                    const int edge = only ? (*only)[item] : item;
                    return SegmentSpan(grid_[edges_[edge].a],
                                       grid_[edges_[edge].b], edge, reach_, y0,
                                       y1);
                  });
  }

  // The square of the distance from c to the edge from a to b, and the place
  // along the edge of its nearest point. Both are rounded.
  static double Distance2(IVec a, IVec b, IVec c, double& place) {
    const vec2 ab = ToVec2(b - a), ac = ToVec2(c - a);
    place = std::min(1.0, std::max(0.0, la::dot(ab, ac) / la::dot(ab, ab)));
    const vec2 off = ac - place * ab;
    return la::dot(off, off);
  }

  // Whether the grid point is within near_ of the edge, and not on it.
  bool IsNearEdge(const Edge& e, int point) const {
    const IVec a = grid_[e.a], b = grid_[e.b], p = grid_[point];
    double place;
    if (Distance2(a, b, p, place) > near_ * near_) return false;
    // Ids follow the order along any line.
    return CrossSign(b - a, p - a) != 0 || point < e.a || point > e.b;
  }

  // The place of the grid point p along the edge.
  double PlaceOf(const Edge& e, int p) const {
    const IVec a = grid_[e.a], b = grid_[e.b], q = grid_[p];
    return a.x != b.x
               ? static_cast<double>(q.x - a.x) / static_cast<double>(b.x - a.x)
               : static_cast<double>(q.y - a.y) /
                     static_cast<double>(b.y - a.y);
  }

  // The place along the edge of a point of it, as an exact fraction.
  Fraction ExactPlace(int edge, int point) const {
    const Edge& e = edges_[edge];
    const IVec a = grid_[e.a], b = grid_[e.b];
    if (point < numGrid_) {
      const IVec q = grid_[point];
      return a.x != b.x ? Fraction{Int<2>(q.x - a.x), Int<2>(b.x - a.x)}
                        : Fraction{Int<2>(q.y - a.y), Int<2>(b.y - a.y)};
    }
    const std::pair<int, int>& crossing = crossings_[point - numGrid_];
    const Edge& f =
        edges_[crossing.first == edge ? crossing.second : crossing.first];
    const IVec c = grid_[f.a], d = grid_[f.b];
    return {Cross(c - a, d - c), Cross(b - a, d - c)};
  }

  static int Compare(const Fraction& x, const Fraction& y) {
    return Sign(x.num * y.den - y.num * x.den) * Sign(x.den) * Sign(y.den);
  }

  // The sign of the place of p minus that of q, along the edge of both.
  int ComparePlace(const Insert& p, const Insert& q) const {
    if (p.point == q.point) return 0;
    if (p.t < q.t - kPlaceError) return -1;
    if (p.t > q.t + kPlaceError) return 1;
    return Compare(ExactPlace(p.edge, p.point), ExactPlace(q.edge, q.point));
  }

  struct Found {
    std::vector<std::pair<int, int>> crossings;
    std::vector<Insert> inserts;  // a point below zero is one of crossings
    bool isNear = false;  // an end of an edge is near another edge, not on it
    size_t numSeen = 0;   // pairs
  };

  // Which end of edge j is an end of edge i too: 1 for its first, 2 for its
  // last, 0 for neither.
  int SharedEnd(int i, int j) const {
    const Edge &e = edges_[i], &f = edges_[j];
    return f.a == e.a || f.a == e.b ? 1 : f.b == e.a || f.b == e.b ? 2 : 0;
  }

  // Lets the pair search step over edges with the same end.
  void SetRunsOfEnds() {
    strips_.SetRuns([this](int edge) {
      return std::array<int, 2>{edges_[edge].a, edges_[edge].b};
    });
  }

  // For two edges that share no end.
  void CrossPair(int i, int j, Found& found) const {
    const Edge &e = edges_[i], &f = edges_[j];
    const IVec a = grid_[e.a], b = grid_[e.b], c = grid_[f.a], d = grid_[f.b];
    // Whether a point is within near_ of an edge's line, from the cross
    // product, which is its distance from that line times the edge's length.
    const auto isNearLine = [&](double cross, IVec along) {
      const vec2 v = ToVec2(along);
      return cross * cross <= near_ * near_ * la::dot(v, v);
    };
    double crossA = 0, crossB = 0, crossC = 0, crossD = 0;
    const auto findNear = [&]() {
      // With no length nothing is near. The distance of a point that is not
      // on an edge can round to zero.
      if (near_ == 0) return;
      found.isNear = found.isNear ||
                     (isNearLine(crossC, b - a) && IsNearEdge(e, f.a)) ||
                     (isNearLine(crossD, b - a) && IsNearEdge(e, f.b)) ||
                     (isNearLine(crossA, d - c) && IsNearEdge(f, e.a)) ||
                     (isNearLine(crossB, d - c) && IsNearEdge(f, e.b));
    };
    const int sideC = CrossSign(b - a, c - a, crossC);
    const int sideD = CrossSign(b - a, d - a, crossD);
    // If one edge is on one side of the other's line, then they are as far
    // apart as the nearer of its ends is from that line, or farther.
    if (sideC * sideD > 0) {
      if (isNearLine(std::min(std::abs(crossC), std::abs(crossD)), b - a))
        findNear();
      return;
    }
    const int sideA = CrossSign(d - c, a - c, crossA);
    const int sideB = CrossSign(d - c, b - c, crossB);
    if (sideA * sideB > 0) {
      if (isNearLine(std::min(std::abs(crossA), std::abs(crossB)), d - c))
        findNear();
      return;
    }
    findNear();
    if (sideC * sideD < 0 && sideA * sideB < 0) {
      const int point = -1 - static_cast<int>(found.crossings.size());
      found.crossings.push_back({i, j});
      const IVec ab = b - a, cd = d - c;
      const double den = ToDouble(Cross(ab, cd));
      found.inserts.push_back({i, point, ToDouble(Cross(c - a, cd)) / den});
      found.inserts.push_back({j, point, ToDouble(Cross(c - a, ab)) / den});
      return;
    }
    // An end of one on the other. Ids follow the order along any line.
    if (sideC == 0 && e.a < f.a && f.a < e.b)
      found.inserts.push_back({i, f.a, PlaceOf(e, f.a)});
    if (sideD == 0 && e.a < f.b && f.b < e.b)
      found.inserts.push_back({i, f.b, PlaceOf(e, f.b)});
    if (sideA == 0 && f.a < e.a && e.a < f.b)
      found.inserts.push_back({j, e.a, PlaceOf(f, e.a)});
    if (sideB == 0 && f.a < e.b && e.b < f.b)
      found.inserts.push_back({j, e.b, PlaceOf(f, e.b)});
  }

  // Two edges that share an end meet nowhere else, unless they leave it the
  // same way. Then the far end of the shorter one is inside the longer one.
  // No pair holds the two, so SortAround finds two pieces that leave a point
  // the same way, and this adds those far ends. Such edges share their first
  // end or their last, since ids follow the order along any line. This sorts
  // the edges by their first end, then by direction, then by id, which is by
  // length. Edges that leave a point the same way are few, and each two of
  // them make an insert, as they would as a pair.
  //
  // The edges must close: as much goes into each point as leaves it. Then
  // two edges that share only their last end need no look. Let q be the first
  // end of the shorter one, inside the longer one from s. An edge from q to
  // any point but s and the shared end is in a pair with the longer one, which
  // adds q. Without one, an edge from s to q balances q, and that shares its
  // first end with the longer one.
  void CrossAtEnds() {
    const int numEdge = edges_.size();
    std::vector<int> order(numEdge);
    std::iota(order.begin(), order.end(), 0);
    const auto turn = [&](int i, int j) {
      return CrossSign(grid_[edges_[i].b] - grid_[edges_[i].a],
                       grid_[edges_[j].b] - grid_[edges_[j].a]);
    };
    std::sort(order.begin(), order.end(), [&](int i, int j) {
      if (edges_[i].a != edges_[j].a) return edges_[i].a < edges_[j].a;
      const int t = turn(i, j);
      return t != 0 ? t > 0 : i < j;
    });
    for (int k = 0; k < numEdge; ++k) {
      const Edge& e = edges_[order[k]];
      for (int l = k + 1; l < numEdge && edges_[order[l]].a == e.a &&
                          turn(order[k], order[l]) == 0;
           ++l)
        inserts_.push_back({order[l], e.b, PlaceOf(edges_[order[l]], e.b)});
    }
    std::stable_sort(
        inserts_.begin(), inserts_.end(),
        [](const Insert& p, const Insert& q) { return p.edge < q.edge; });
    insertStart_.assign(numEdge + 1, 0);
    for (const Insert& insert : inserts_) ++insertStart_[insert.edge + 1];
    for (int e = 0; e < numEdge; ++e) insertStart_[e + 1] += insertStart_[e];
  }

  void CrossEdges() {
    const size_t chunk = 1024;  // spans
    const size_t numEdge = edges_.size();
    const std::vector<size_t>& stripStart = strips_.start;
    std::vector<Found> parts(strips_.spans.size() / chunk + 1);
    SetRunsOfEnds();
    // Each part is the strips that start in one chunk of the spans, so the
    // order of the pairs depends only on the edges. Edges that share an end
    // are no pair: see CrossAtEnds.
    for_each_n(autoPolicy(numEdge, 1024), countAt(0_uz), parts.size(),
               [&](size_t part) {
                 const auto stripAt = [&](size_t span) {
                   return std::lower_bound(stripStart.begin(),
                                           stripStart.end() - 1, span) -
                          stripStart.begin();
                 };
                 const size_t last = stripAt((part + 1) * chunk);
                 size_t numSeen = 0;
                 for (size_t strip = stripAt(part * chunk); strip < last;
                      ++strip)
                   strips_.ForPairs(
                       strip,
                       [&](int i, int j) {
                         CrossPair(std::min(i, j), std::max(i, j), parts[part]);
                       },
                       [&](int i, int j) {
                         ++numSeen;
                         return SharedEnd(i, j);
                       });
                 parts[part].numSeen = numSeen;
               });
    // Groups the inserts by edge. While they are counted and placed, entry
    // e + 1 of insertStart_ is where the next one of edge e goes, which ends
    // as the start of edge e + 1.
    std::vector<size_t>& start = insertStart_;
    start.assign(numEdge + 2, 0);
    for (size_t part = 0; part < parts.size(); ++part) {
      const Found& found = parts[part];
      isNear_ |= found.isNear;
      cost_.pairsSeen += found.numSeen;
      crossings_.insert(crossings_.end(), found.crossings.begin(),
                        found.crossings.end());
      for (const Insert& insert : found.inserts) ++start[insert.edge + 2];
    }
    for (size_t e = 1; e <= numEdge; ++e) start[e + 1] += start[e];
    inserts_.resize(start[numEdge + 1]);
    int first = numGrid_;  // the id of the part's first crossing
    for (const Found& found : parts) {
      for (Insert insert : found.inserts) {
        if (insert.point < 0) insert.point = first - 1 - insert.point;
        inserts_[start[insert.edge + 1]++] = insert;
      }
      first += found.crossings.size();
    }
    start.pop_back();
  }

  // The lowest of the set that p is in.
  static int Find(std::vector<int>& lowest, int p) {
    while (lowest[p] != p) p = lowest[p] = lowest[lowest[p]];
    return p;
  }

  // Sorts the points along each edge, finds the equal ones, and cuts the
  // edges.
  void SplitEdges() {
    const std::vector<size_t>& start = insertStart_;
    for_each_n(autoPolicy(edges_.size(), 1024), countAt(0_uz), edges_.size(),
               [&](size_t e) {
                 std::sort(inserts_.begin() + start[e],
                           inserts_.begin() + start[e + 1],
                           [&](const Insert& p, const Insert& q) {
                             return ComparePlace(p, q) < 0;
                           });
               });
    same_.resize(NumPoints());
    std::iota(same_.begin(), same_.end(), 0);
    for (size_t i = 1; i < inserts_.size(); ++i) {
      const Insert &p = inserts_[i - 1], &q = inserts_[i];
      if (p.edge != q.edge || ComparePlace(p, q) != 0) continue;
      const int x = Find(same_, p.point), y = Find(same_, q.point);
      same_[std::max(x, y)] = std::min(x, y);
    }
    for (int p = 0; p < NumPoints(); ++p) same_[p] = Find(same_, p);

    // An edge with no point on it is one piece. These are in order as the
    // edges are, and no two are equal. The pieces of the other edges are
    // sorted and merged with them.
    std::vector<Piece>& all = pieces_;
    std::vector<Piece>& cut = cut_;
    cut.clear();
    all.clear();
    all.reserve(edges_.size() + inserts_.size());
    cut.reserve(2 * inserts_.size());
    for (size_t e = 0; e < edges_.size(); ++e) {
      const int edge = e;
      int last = edges_[e].a;
      std::vector<Piece>& to = start[e] == start[e + 1] ? all : cut;
      for (size_t i = start[e]; i < start[e + 1]; ++i) {
        const int next = same_[inserts_[i].point];
        if (next == last) continue;
        to.push_back({last, next, edges_[e].mult, edge});
        last = next;
      }
      to.push_back({last, edges_[e].b, edges_[e].mult, edge});
    }
    if (cut.empty()) return;
    const auto less = [](const Piece& p, const Piece& q) {
      if (p.u != q.u) return p.u < q.u;
      return p.v != q.v ? p.v < q.v : p.edge < q.edge;
    };
    SortRuns(cut, less);
    // From the back, so that the pieces before the first one of `cut` stay.
    size_t whole = all.size(), rest = cut.size(), to = whole + rest;
    all.resize(to);
    while (rest > 0)
      all[--to] = whole > 0 && less(cut[rest - 1], all[whole - 1])
                      ? all[--whole]
                      : cut[--rest];
    // Pieces of edges that overlap are equal, and their multiplicities add.
    // A sum of zero stays, so that the pieces cover every edge.
    // Equal pieces are in the order of their edges, and the first one stays.
    // The pieces that stayed differ.
    size_t num = whole > 0 ? whole - 1 : 0;
    for (size_t i = num; i < all.size();) {
      Piece sum = all[i++];
      for (; i < all.size() && all[i].u == sum.u && all[i].v == sum.v; ++i)
        sum.mult += all[i].mult;
      all[num++] = sum;
    }
    all.resize(num);
  }

  IVec Direction(int half) const {
    const Edge& e = edges_[pieces_[half / 2].edge];
    return half & 1 ? grid_[e.a] - grid_[e.b] : grid_[e.b] - grid_[e.a];
  }

  // Counter-clockwise, starting after straight down. Sets `same` if the two
  // have one direction.
  bool IsBefore(int half0, int half1, std::atomic<bool>& same) const {
    // An edge goes from its lower end to its higher, in the order of x, then
    // y. So an even half points right or straight up, and an odd one left or
    // straight down. Two halves of one kind are less than half a turn apart,
    // so the sign of their cross product orders them.
    if ((half0 ^ half1) & 1) return half1 & 1;
    const int turn = CrossSign(Direction(half0), Direction(half1));
    if (turn == 0) same.store(true, std::memory_order_relaxed);
    return turn != 0 ? turn > 0 : half0 < half1;
  }

  int Start(int half) const {
    const Piece& p = pieces_[half / 2];
    return half & 1 ? p.v : p.u;
  }

  // Returns whether two pieces leave a point the same way. Then they overlap,
  // which only the pieces of edges that share an end do: see CrossAtEnds.
  bool SortAround() {
    std::atomic<bool> same(false);
    const int numHalf = 2 * pieces_.size();
    aroundStart_.assign(NumPoints() + 1, 0);
    for (int h = 0; h < numHalf; ++h) ++aroundStart_[Start(h) + 1];
    for (int p = 0; p < NumPoints(); ++p)
      aroundStart_[p + 1] += aroundStart_[p];
    around_.resize(numHalf);
    std::vector<int> next(aroundStart_.begin(), aroundStart_.end() - 1);
    for (int h = 0; h < numHalf; ++h) around_[next[Start(h)]++] = h;
    for_each_n(
        autoPolicy(NumPoints(), 1024), countAt(0), NumPoints(), [&](int p) {
          const auto begin = around_.begin() + aroundStart_[p];
          const auto end = around_.begin() + aroundStart_[p + 1];
          if (end - begin == 2) {
            if (IsBefore(begin[1], begin[0], same))
              std::swap(begin[0], begin[1]);
          } else {
            std::sort(begin, end,
                      [&](int g, int h) { return IsBefore(g, h, same); });
          }
        });
    return same;
  }

  // Sets isNear_ if a piece is shorter than near_, or if two pieces that
  // leave a point next to each other are so close in direction that the end
  // of the shorter one is within near_ of the other one.
  //
  // With the ends that CrossPair tests, this finds every point q within near_
  // of a piece that it is not an end of. Let g be the piece's edge.
  // - If q is on g, a piece of g between q and that piece is short.
  // - If q is an end of an edge that shares no end with g, CrossPair tests it
  //   against g.
  // - If q is an end of an edge e whose other end z is an end of g, no pair
  //   holds the two. If they are at a right angle or wider, e is shorter than
  //   near_, and so is its piece at z. If not, the shorter of e and g times
  //   the sine of their angle is at most near_. Its piece at z is no longer,
  //   and the next piece around z towards the other edge is no further from
  //   it in direction. So that pair of pieces is found here.
  // - Otherwise q is a crossing on an edge e. If e does not meet g, the two
  //   are nearest at an end of one of them, which CrossPair tests. If they
  //   meet at z, then e's piece from z towards q is no longer than from z to
  //   q, and the next piece around z towards g is no further from e in
  //   direction than g is. So that pair of pieces is found here.
  //
  // At a point of two pieces only the first one's length is tested. If a short
  // piece is second at both of its ends, then the edges there are a pair, or
  // two sides of a triangle, and either shows it. This needs edges that close.
  void FindNearAround() {
    std::atomic<bool> isNear(false);
    for_each_n(
        autoPolicy(NumPoints(), 1024), countAt(0), NumPoints(), [&](int p) {
          const int num = aroundStart_[p + 1] - aroundStart_[p];
          const int* halves = around_.data() + aroundStart_[p];
          const auto length2 = [&](int half) {
            const vec2 d = at_[Start(half ^ 1)] - at_[p];
            return la::dot(d, d);
          };
          // Two halves are next to each other both ways, which is one pair.
          for (int i = 0; i < (num == 2 ? 1 : num); ++i) {
            const int g = halves[i], h = halves[i + 1 < num ? i + 1 : 0];
            const vec2 d0 = ToVec2(Direction(g)), d1 = ToVec2(Direction(h));
            const double l0 = length2(g);
            bool found = l0 <= near_ * near_;
            if (!found && g != h && la::dot(d0, d1) > 0) {
              const double cross = la::cross(d0, d1);
              found = std::min(l0, length2(h)) * cross * cross <=
                      near_ * near_ * la::dot(d0, d0) * la::dot(d1, d1);
            }
            if (found) isNear.store(true, std::memory_order_relaxed);
          }
        });
    isNear_ = isNear;
  }

  // How the winding changes across a half, going counter-clockwise.
  int Gain(int half) const {
    return half & 1 ? -pieces_[half / 2].mult : pieces_[half / 2].mult;
  }

  // In a strip: how far a walk along the level line just below the strip has
  // come from the far left, and the winding there.
  struct Front {
    int64_t x = std::numeric_limits<int64_t>::min();
    int winding = 0;
  };

  // The winding just below and left of a grid point that no edge passes
  // through or ends at from the left, as the lowest point of a part is. The
  // walk goes along the level line half a row below the point's strip, where
  // no grid point is, to just left of the point's x, and from there straight
  // up. The winding grows by an edge's multiplicity where the walk crosses the
  // edge from its right to its left. All the edges that it crosses have spans
  // in the strip between where the front was and the point. The points of a
  // strip must come in the order of x.
  int WindingBelow(int point, std::vector<Front>& fronts) {
    const int64_t kMin = std::numeric_limits<int64_t>::min();
    const IVec p = grid_[point];
    const int64_t strip = strips_.StripOf(p.y);
    Front& front = fronts[strip];
    // The first row of the strip, and twice the height of the level line.
    const int64_t row = strips_.Row(strip);
    const int64_t level = 2 * row - 1;
    int up = 0;
    // The walk crosses no edge that starts at the point's x or right of it,
    // and a span starts at most reach_ left of the edge's part in its strip.
    const int64_t to = p.x - reach_ - 1;
    cost_.walkSeen +=
        strips_.ForReaching(strip, front.x, to, [&](const Span& span) {
          // The walk meets no edge that is all below the level line, or that
          // has no point below the point's row.
          if (span.top - reach_ < row || span.bottom + reach_ >= p.y) return;
          const Edge& e = edges_[span.id];
          const IVec a = grid_[e.a], b = grid_[e.b], d = b - a;
          // An edge that is all between the level line and the point's row.
          if (span.bottom + reach_ >= row && span.top - reach_ < p.y) {
            if (a.x < p.x && p.x <= b.x) up += e.mult;
            return;
          }
          ++cost_.walkTested;
          // Which side of the edge the level line at x is on: 1 for left.
          const auto side = [&](int64_t x) {
            return CrossSign(d, {2 * (x - a.x), level - 2 * a.y});
          };
          const int here = side(p.x);
          if ((2 * a.y < level) != (2 * b.y < level)) {
            // The edge crosses the level line. It does so left of x if the line
            // at x is on its right and it rises, or on its left and it falls.
            const int rises = d.y > 0 ? 1 : -1;
            if (here == -rises && (front.x == kMin || side(front.x) != -rises))
              front.winding -= rises * e.mult;
          }
          // The way up crosses an edge that passes left to right between the
          // level line and the point, just left of the point's x. An edge that
          // meets the level line at that x is above it there if it falls.
          if (a.x < p.x && p.x <= b.x && CrossSign(d, p - a) > 0 &&
              (here < 0 || (here == 0 && d.y < 0)))
            up += e.mult;
        });
    front.x = p.x;
    return front.winding + up;
  }

  void Wind() {
    right_.assign(pieces_.size(), 0);
    std::vector<char>& isDone = isDone_;
    isDone.assign(NumPoints(), 0);
    std::vector<int>& stack = stack_;
    stack.clear();
    size_t numLeft = 2 * pieces_.size();  // halves whose points are not done
    // Sets the winding next to each piece around the point, given that of
    // the sector before the first half.
    const auto setAround = [&](int point, int winding) {
      numLeft -= aroundStart_[point + 1] - aroundStart_[point];
      for (int i = aroundStart_[point]; i < aroundStart_[point + 1]; ++i) {
        const int half = around_[i];
        const int gain = Gain(half);
        // A half that leaves v has the piece's right after it.
        right_[half / 2] = half & 1 ? winding + gain : winding;
        winding += gain;
        const int other = Start(half ^ 1);
        if (!isDone[other]) {
          isDone[other] = 1;
          stack.push_back(half ^ 1);
        }
      }
    };
    // Winds the part of a point, its lowest, given the winding below it.
    const auto windPart = [&](int first, int below) {
      isDone[first] = 1;
      setAround(first, below);
      while (!stack.empty()) {
        const int known = stack.back();
        stack.pop_back();
        const int point = Start(known);
        // Back from the known half to the sector before the first.
        int winding = right_[known / 2];
        if (known & 1) winding -= Gain(known);
        for (int i = aroundStart_[point]; around_[i] != known; ++i)
          winding -= Gain(around_[i]);
        setAround(point, winding);
      }
    };
    // Nothing is left of the lowest point of all, so the winding below it is
    // zero. Most input is one part, which is all wound after this.
    int first = 0;
    while (aroundStart_[first] == aroundStart_[first + 1]) ++first;
    windPart(first, 0);
    if (numLeft == 0) return;
    // The lowest point of each other part has nothing of its own part on its
    // left or below it, and no other part goes through it.
    strips_.SetWider();
    std::vector<Front> fronts(strips_.NumStrip());
    for (++first; first < numGrid_; ++first) {
      if (isDone[first] || aroundStart_[first] == aroundStart_[first + 1])
        continue;
      windPart(first, WindingBelow(first, fronts));
    }
  }

  // The crossing is a + ab num / den. Takes the whole grid steps out of the
  // quotient with integers, so that only the fraction comes from a rounded
  // division. The two conversions and the division round about ten times, so
  // the result is within 12 * 2^-53 of the exact value, relative to it. It is
  // not always the nearest double.
  static double Quotient(int64_t a, int64_t ab, Int<2> num, Int<2> den) {
    if (den.IsNegative()) {
      num = Int<2>(0) - num;
      den = Int<2>(0) - den;
    }
    const Int<3> top = Int<1>(a) * den + Int<1>(ab) * num;
    const double d = ToDouble(den);
    const int64_t whole = static_cast<int64_t>(std::rint(ToDouble(top) / d));
    return static_cast<double>(whole) + ToDouble(top - Int<1>(whole) * den) / d;
  }

  // A crossing can round to the double of another point. Gives each point
  // whose position another point has the lowest id of them, so that no two
  // ids of the output share a position. Snap joins such points too, but no
  // Snap follows an arrangement without a cleanup, or the cleanup's second
  // arrangement.
  void UniteEqualPositions(const std::vector<vec2>& verts,
                           std::vector<int>& id) const {
    // Grid points differ from each other, so each set has a crossing.
    std::vector<int> order;
    for (int c = numGrid_; c < NumPoints(); ++c)
      if (same_[c] == c) order.push_back(c);
    manifold::stable_sort(order.begin(), order.end(), [&](int i, int j) {
      return verts[i].x != verts[j].x ? verts[i].x < verts[j].x
                                      : verts[i].y < verts[j].y;
    });
    for (size_t i = 0; i < order.size();) {
      const vec2 at = verts[order[i]];
      int lowest = order[i];
      // A grid point with this position rounds to this place on the grid.
      const IVec place = {
          static_cast<int64_t>(std::rint(std::ldexp(at.x, shift_))),
          static_cast<int64_t>(std::rint(std::ldexp(at.y, shift_)))};
      const auto found = std::lower_bound(
          grid_.begin(), grid_.end(), place,
          [](IVec p, IVec q) { return p.x != q.x ? p.x < q.x : p.y < q.y; });
      if (found != grid_.end() && found->x == place.x && found->y == place.y &&
          verts[found - grid_.begin()] == at)
        lowest = found - grid_.begin();
      for (; i < order.size() && verts[order[i]] == at; ++i)
        id[order[i]] = lowest;
    }
  }

  // Whether no two points that pieces end at share a position.
  bool PositionsDiffer(const std::vector<vec2>& verts) const {
    std::vector<int> id(NumPoints());
    std::iota(id.begin(), id.end(), 0);
    UniteEqualPositions(verts, id);
    for (int p = numGrid_; p < NumPoints(); ++p)
      if (id[p] != p && aroundStart_[id[p]] != aroundStart_[id[p] + 1])
        return false;
    return true;
  }

  void SetPositions() {
    at_.resize(NumPoints());
    for_each_n(
        autoPolicy(NumPoints(), 1024), countAt(0), NumPoints(), [&](int p) {
          if (p < numGrid_) {
            at_[p] = ToVec2(grid_[p]);
            return;
          }
          const std::pair<int, int>& crossing = crossings_[p - numGrid_];
          const Edge &e = edges_[crossing.first], &f = edges_[crossing.second];
          const IVec a = grid_[e.a], b = grid_[e.b];
          const IVec c = grid_[f.a], d = grid_[f.b];
          const Int<2> num = Cross(c - a, d - c), den = Cross(b - a, d - c);
          at_[p] = {Quotient(a.x, b.x - a.x, num, den),
                    Quotient(a.y, b.y - a.y, num, den)};
        });
  }
};
}  // namespace

namespace manifold {

OverlapResult Arrange2D(const std::vector<vec2>& verts,
                        const std::vector<EdgeM>& edges, WindRule rule) {
  return Arrangement2D().Run(verts, edges, rule);
}

OverlapResult ArrangeAndClean2D(const std::vector<vec2>& verts,
                                const std::vector<EdgeM>& edges, WindRule rule,
                                double length, bool* joined) {
  if (!std::isfinite(length)) {
    if (joined) *joined = false;
    return {};
  }
  if (length < 0) {
    double scale = 0;
    for (const vec2& v : verts)
      scale = std::max({scale, std::abs(v.x), std::abs(v.y)});
    length = CleanupLength(scale);
  }
  // One arrangement after the other, in the same buffers, which are those of
  // the call before: a call takes the arrangement that the last call left and
  // leaves its own. A call on another thread at the same time finds none and
  // makes one. So most buffers stay as large as the largest call so far
  // needed. Five scratch buffers are freed when over 4096 entries: see
  // ReleaseLarge.
  // With MANIFOLD_NO_THREADS the lock does nothing, as for the partition cache
  // of the subdivision, and calls from two threads at once are not safe.
  static Mutex keptLock;
  static std::unique_ptr<Arrangement2D> kept;
  std::unique_ptr<Arrangement2D> arrangement;
  {
    std::lock_guard<Mutex> guard(keptLock);
    arrangement = std::move(kept);
  }
  if (!arrangement) arrangement = std::make_unique<Arrangement2D>();
  OverlapResult out = arrangement->Run(verts, edges, rule, length);
  OverlapResult::Cost cost = out.cost;
  const bool snapped =
      arrangement->IsNear() && arrangement->Snap(out.verts, out.edges, length);
  cost.snapSeen = arrangement->Cost().snapSeen;
  cost.snapKept = arrangement->Cost().snapKept;
  if (snapped) out = arrangement->Run(out.verts, out.edges, WindRule::Add);
  arrangement->ReleaseLarge();
  {
    std::lock_guard<Mutex> guard(keptLock);
    std::swap(kept, arrangement);
  }
  out.cost = cost;
  if (joined) *joined = snapped;
  return out;
}

Windings2D ArrangeWindings2D(const std::vector<vec2>& verts,
                             const std::vector<EdgeM>& edges, double length) {
  Arrangement2D arrangement;
  Windings2D out;
  out.verts = arrangement.Run(verts, edges, WindRule::Add, length).verts;
  out.edges = arrangement.Pieces();
  if (!arrangement.IsNear()) return out;
  std::vector<EdgeM> pieces;
  for (const WoundEdge& e : out.edges) pieces.push_back({e.v0, e.v1, e.mult});
  if (!arrangement.Snap(out.verts, pieces, length)) return out;
  out.verts = arrangement.Run(out.verts, pieces, WindRule::Add).verts;
  out.edges = arrangement.Pieces();
  return out;
}

}  // namespace manifold
