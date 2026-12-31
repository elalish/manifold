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

#pragma once

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <vector>

#include "polygon_internal.h"
#include "utils.h"

namespace manifold {

/**
 * Adds up products without any rounding, as in Shewchuk, "Adaptive Precision
 * Floating-Point Arithmetic and Fast Robust Geometric Predicates", 1997.
 */
class ExactSum {
 public:
  void AddProduct(double x, double y) {
    const auto high = [](double v) {
      const double t = v * 0x8000001p0;
      return t - (t - v);
    };
    const double xh = high(x), xl = x - xh, yh = high(y), yl = y - yh;
    const double p = x * y;
    Add(((xh * yh - p) + xh * yl + xl * yh) + xl * yl);
    Add(p);
  }

  int Sign() const { return n_ == 0 ? 0 : part_[n_ - 1] > 0 ? 1 : -1; }

 private:
  // Each is above all bits of those before.
  double part_[16] = {};
  int n_ = 0;

  void Add(double x) {
    int n = 0;
    for (int i = 0; i < n_; ++i) {
      const double s = x + part_[i];
      const double t = s - x;
      const double rest = (x - (s - t)) + (part_[i] - t);
      if (rest != 0) part_[n++] = rest;
      x = s;
    }
    if (x != 0) part_[n++] = x;
    n_ = n;
  }
};

// The exact sign of the sum of products of two numbers each.
inline int SignOfSum(std::initializer_list<vec2> products) {
  ExactSum sum;
  for (const vec2 p : products) sum.AddProduct(p.x, p.y);
  return sum.Sign();
}

// The exact sign of the area of a triangle: positive if it is
// counter-clockwise. A bound of the rounding error almost always decides.
inline int ExactCCW(vec2 a, vec2 b, vec2 c) {
  const double left = (a.x - c.x) * (b.y - c.y);
  const double right = (a.y - c.y) * (b.x - c.x);
  const double det = left - right;
  const double bound = 4e-16 * (std::abs(left) + std::abs(right));
  if (det > bound) return 1;
  if (det < -bound) return -1;
  if (a == b || b == c || c == a) return 0;
  if ((a.x == b.x && b.x == c.x) || (a.y == b.y && b.y == c.y)) return 0;
  return SignOfSum({{a.x, b.y},
                    {-a.y, b.x},
                    {b.x, c.y},
                    {-b.y, c.x},
                    {c.x, a.y},
                    {-c.y, a.x}});
}

// Whether b is closer to a than c is, exactly.
inline bool IsCloser(vec2 a, vec2 b, vec2 c) {
  const double ab = la::length2(b - a), ac = la::length2(c - a);
  if (std::abs(ab - ac) > 2e-15 * (ab + ac)) return ab < ac;
  return SignOfSum({{b.x, b.x},
                    {b.y, b.y},
                    {-c.x, c.x},
                    {-c.y, c.y},
                    {-2 * a.x, b.x},
                    {-2 * a.y, b.y},
                    {2 * a.x, c.x},
                    {2 * a.y, c.y}}) < 0;
}

/**
 * Triangles of three halfedges in a row. Only what pairs up all halfedges
 * again can change them, so no geometric test can open the mesh.
 */
struct TriMesh {
  std::vector<int> start;
  std::vector<int> pair;
  int size = 0;

  static int Next(int h) { return h % 3 == 2 ? h - 2 : h + 1; }
  static int Prev(int h) { return h % 3 == 0 ? h + 2 : h - 1; }
  int End(int h) const { return start[Next(h)]; }
  int Apex(int h) const { return start[Prev(h)]; }
  // The next halfedge with the same start, counter-clockwise.
  int Turn(int h) const { return pair[Prev(h)]; }

  int AddTriangle(int a, int b, int c) {
    const int h = size;
    size += 3;
    if (start.size() < static_cast<size_t>(size)) {
      start.resize(2 * size);
      pair.resize(2 * size);
    }
    start[h] = a;
    start[h + 1] = b;
    start[h + 2] = c;
    return h;
  }

  void Pair(int a, int b) {
    pair[a] = b;
    pair[b] = a;
  }
};

/**
 * Triangulates all contours at once:
 *
 * 1. Sweep() makes a triangulation of all verts.
 * 2. AddEdges() puts the edges of the contours into it.
 * 3. FindWinding() counts from outside how often each triangle is inside.
 * 4. AddOutput() copies those inside. Their borders pair up with the contours.
 * 5. CutCorners() and Improve() make the edges shorter.
 *
 * If contours overlap, or touch themselves, AddLoops() splits them into simple
 * loops, and does this for each of those and its holes.
 *
 * Which edges cross and what is inside is decided by exact signs, as in Lévy,
 * "Exact predicates, exact constructions and combinatorics for mesh CSG", 2024.
 * Unlike there, no verts are added where contours cross, which they do by about
 * epsilon. One of the two edges is bent to go through the end of the other. The
 * thin triangle between the old and the new path is part of the output.
 *
 * The output is closed for any input: every step keeps each halfedge paired up
 * or on a list of those to pair up. What remains at last are loops of edges
 * between equal positions.
 */
class Triangulator {
 public:
  HalfedgeTriangulation Triangulate(const PolygonsIdx& polys, double epsilon) {
    ZoneScoped;
    epsilon_ = epsilon;
    if (AddCorners(polys) && AddContours()) {
      CloseZeroEdges();
      if (hasInner_) RemoveInnerVerts();
      CutCorners(/*isShort=*/false);
      Improve();
      CutCorners(/*isShort=*/true);
    } else {
      AddFans();
    }
    return Result();
  }

  double GetPrecision() const { return epsilon_; }

 private:
  static constexpr int kNone = -1;
  static constexpr int kInf = -1;
  static constexpr double kInfinity = std::numeric_limits<double>::infinity();

  // Part of a contour, from one corner to another.
  struct Edge {
    int start, end;
    int contour;  // its first corner
    int outer;    // The output halfedge on its other side, or ~contour edge.
    int next;     // of those along the same halfedge of all_
    int after;    // the next part of the same edge of the contour
    bool isCut;   // There is only one the other way, and both sides are inside.
  };
  // Part of a contour that doesn't touch itself.
  struct Loop {
    int begin, end;  // in order_
    int contour;
    int group;
    double area;
    Rect box;
    vec2 inside;  // a point, if it is a hole
  };
  // What all sorting uses, as each other type or order would add code.
  struct Key {
    double x, y;
    int i;
    bool operator<(const Key& b) const {
      return x != b.x ? x < b.x : y != b.y ? y < b.y : i < b.i;
    }
  };
  // An edge around the area that a new edge has cleared.
  struct Side {
    int start;
    int pair;
    int edge;
    int twin;  // The other side of the same edge, if both are in the area.
  };

  double epsilon_ = -1;
  // Of each corner of the contours, in the order of the input.
  std::vector<vec2> pos_;
  std::vector<int> idx_;
  std::vector<int> next_;
  std::vector<int> vert_;
  // Verts are the different positions, sorted by x and then y.
  std::vector<vec2> vertPos_;
  std::vector<int> corner_;     // one of its corners
  std::vector<char> isShared_;  // by corners with different indices
  std::vector<int> from_;       // a halfedge that starts there
  std::vector<int> verts_;      // the ones in use

  // The first ones are those of the contours, by their first corner.
  std::vector<Edge> edges_;
  bool isStrict_;  // Give up if the contours are not epsilon-valid.
  // The triangulation of all verts in use. What is outside of their convex hull
  // has the vert kInf at infinity, so these triangles cover a sphere.
  TriMesh all_;
  std::vector<int> edge_;     // the first one along each halfedge
  std::vector<int> winding_;  // of each triangle
  int lowest_, highest_;

  // The output has corners as verts. A pair below zero is ~contour edge.
  TriMesh out_;
  std::vector<int> contourPair_;
  std::vector<int> outTri_;     // of each triangle in all_
  std::vector<int> outCorner_;  // of each halfedge's start, if it is shared
  std::vector<int> zeroEdges_;  // Halfedges between equal positions.
  bool hasInner_;               // There can be verts inside.

  // Reused between calls, like all of the above.
  std::vector<int> todo_, toAdd_, left_, right_, cut_, loop_;
  std::vector<int> order_, groups_;
  std::vector<Loop> loops_;
  std::vector<Key> keys_;
  std::vector<Edge> old_;
  std::vector<Side> sides_;
  std::vector<char> isDone_, numQueued_;

  int CCW(int a, int b, int c) const {
    return ExactCCW(vertPos_[a], vertPos_[b], vertPos_[c]);
  }
  int OutCCW(int a, int b, int c) const {
    return ExactCCW(pos_[a], pos_[b], pos_[c]);
  }

  void PairOut(int a, int b) {
    (a < 0 ? contourPair_[~a] : out_.pair[a]) = b;
    (b < 0 ? contourPair_[~b] : out_.pair[b]) = a;
  }

  // So small that ExactCCW() would lose bits of the products.
  static double Flush(double x) { return std::abs(x) < 1e-140 ? 0 : x; }

  // Returns false if positions are not finite, or too large to multiply.
  bool AddCorners(const PolygonsIdx& polys) {
    pos_.clear();
    idx_.clear();
    next_.clear();
    double scale = 0;
    bool isValid = true;
    for (const SimplePolygonIdx& poly : polys) {
      if (poly.empty()) continue;
      const int first = static_cast<int>(pos_.size());
      for (const PolyVert& v : poly) {
        const double size = std::max(std::abs(v.pos.x), std::abs(v.pos.y));
        // False for any NaN.
        isValid =
            isValid && std::abs(v.pos.x) < 1e100 && std::abs(v.pos.y) < 1e100;
        scale = std::max(scale, size);
        pos_.push_back({Flush(v.pos.x), Flush(v.pos.y)});
        idx_.push_back(v.idx);
        next_.push_back(static_cast<int>(pos_.size()));
      }
      next_.back() = first;
    }
    if (epsilon_ < 0) epsilon_ = scale * kMinRelativePrecision;
    Clear();
    if (isValid) SortVerts();
    return isValid;
  }

  void Clear() {
    const int num = static_cast<int>(pos_.size());
    edges_.clear();
    for (int i = 0, first = 0; i < num; ++i) {
      edges_.push_back({i, next_[i], first, ~i, kNone, kNone, false});
      if (next_[i] == first) first = i + 1;
    }
    // Edges from an index to itself stay paired up with themselves.
    contourPair_.resize(num);
    for (int i = 0; i < num; ++i) contourPair_[i] = ~i;
    out_.size = 0;
    zeroEdges_.clear();
    hasInner_ = false;
  }

  void SortVerts() {
    const int num = static_cast<int>(pos_.size());
    keys_.clear();
    for (int i = 0; i < num; ++i) keys_.push_back({pos_[i].x, pos_[i].y, i});
    std::sort(keys_.begin(), keys_.end());
    vert_.resize(num);
    vertPos_.clear();
    corner_.clear();
    isShared_.clear();
    verts_.clear();
    for (const Key& key : keys_) {
      const int c = key.i;
      if (vertPos_.empty() || vertPos_.back() != pos_[c]) {
        verts_.push_back(static_cast<int>(vertPos_.size()));
        vertPos_.push_back(pos_[c]);
        corner_.push_back(c);
        isShared_.push_back(false);
      } else if (idx_[corner_.back()] != idx_[c]) {
        isShared_.back() = true;
      }
      vert_[c] = verts_.back();
    }
    from_.resize(vertPos_.size());
  }

  // Triangulates all contours together. This is enough if none of them touches
  // itself. Otherwise parts give fewer triangles, but epsilon can make them
  // turn some around. Then all together are used after all. If contours cross,
  // that may only be edges that cancel out.
  bool AddContours() {
    if (verts_.size() < 2) return true;
    const int num = static_cast<int>(pos_.size());
    const auto addAll = [&]() {
      isStrict_ = true;
      loop_.resize(num);
      for (int i = 0; i < num; ++i) loop_[i] = i;
    };
    addAll();
    Sweep();
    const bool isValid = AddEdges();
    bool isRight = false;
    if (isValid) {
      FindWinding();
      if (IsSimple()) {
        AddOutput();
        return true;
      }
      isRight = IsWithin(0, 1);
    } else {
      Clear();
      if (CancelOpposites() && BendEdges()) {
        if (loop_.empty()) return true;
        FindWinding();
        if (IsWithin(0, 1)) {
          AddOutput();
          return true;
        }
      }
      Clear();
    }
    isStrict_ = false;
    if (AddParts(isValid) && !(isRight && IsTurned())) return true;
    if (!isRight) return false;
    Clear();
    addAll();
    if (!BendEdges()) return false;
    FindWinding();
    AddOutput();
    return true;
  }

  bool AreOpposite(int a, int b) const {
    return vert_[edges_[a].start] == vert_[edges_[b].end] &&
           vert_[edges_[a].end] == vert_[edges_[b].start];
  }

  // Takes edges with another one straight back out of loop_, since nothing is
  // between them. These may go through others: a piece of an area shares such
  // edges with the next, and a hole can be in both. Returns whether there are
  // any.
  bool CancelOpposites() {
    keys_.clear();
    for (const int e : loop_) {
      const double a = vert_[edges_[e].start], b = vert_[edges_[e].end];
      if (a != b) keys_.push_back({std::min(a, b), std::max(a, b), e});
    }
    std::sort(keys_.begin(), keys_.end());
    loop_.clear();
    for (const Key& key : keys_) {
      if (!loop_.empty() && AreOpposite(loop_.back(), key.i)) {
        Join(edges_[loop_.back()].outer, edges_[key.i].outer);
        loop_.pop_back();
      } else {
        loop_.push_back(key.i);
      }
    }
    return loop_.size() < keys_.size();
  }

  // If the contours cross, each one is bent on its own, as the others would
  // only disturb it.
  bool AddParts(bool isValid) {
    const int num = static_cast<int>(pos_.size());
    isDone_.assign(num, false);
    bool hasOuter = false, hasHole = false;
    double area = 0;
    for (int c = 0; c < num; ++c) {
      const int first = edges_[c].contour;
      area += la::cross(pos_[c] - pos_[first], pos_[next_[c]] - pos_[first]);
      if (next_[c] != first) continue;
      (area > 0 ? hasOuter : hasHole) = true;
      area = 0;
    }
    for (int c = 0; c < num && !isValid;) {
      const int first = c;
      loop_.clear();
      do {
        loop_.push_back(c++);
      } while (next_[c - 1] != first);
      if (!BendEdges()) return false;
      if (verts_.size() < 2) continue;
      FindWinding();
      if (!(hasOuter && hasHole) && IsSimple()) {
        AddOutput();
        isDone_[first] = true;
      }
    }
    return AddLoops();
  }

  // Splits the contours that are not done into loops that don't touch
  // themselves. Triangulates holes together with the smallest loop around them
  // if that works, and all others on their own.
  bool AddLoops() {
    std::vector<Loop>& loops = loops_;
    std::vector<Loop> cuts;  // An edge to a hole and back.
    std::vector<int>&order = order_, &path = loop_;
    loops.clear();
    order.clear();
    // Where each vert is in path, and the last of its loops.
    std::vector<int>&at = left_, &loopAt = right_;
    at.assign(vertPos_.size(), kNone);
    loopAt.assign(vertPos_.size(), kNone);
    path.clear();
    const auto start = [&](int e) { return pos_[edges_[e].start]; };
    const auto end = [&](int e) { return pos_[edges_[e].end]; };
    const auto addLoop = [&](int begin) {
      const int first = static_cast<int>(order.size());
      for (size_t i = begin; i < path.size(); ++i) order.push_back(path[i]);
      path.resize(begin);
      const int num = static_cast<int>(order.size()) - first;
      Loop loop = {first,
                   first + num,
                   edges_[order[first]].contour,
                   static_cast<int>(loops.size()),
                   0,
                   Rect(),
                   vec2()};
      const vec2 origin = start(order[first]);
      for (int i = first; i < loop.end; ++i) {
        const int e = order[i];
        const int v = vert_[edges_[e].start];
        at[v] = kNone;
        if (num > 2) loopAt[v] = loop.group;
        loop.box.Union(start(e));
        loop.area += la::cross(start(e) - origin, end(e) - origin);
      }
      if (num > 2) {
        loops.push_back(loop);
      } else if (num == 2 && edges_[order[first]].isCut) {
        cuts.push_back(loop);
      } else if (num == 2) {
        Join(edges_[order[first]].outer, edges_[order[first + 1]].outer);
      }
    };
    std::vector<int>& kept = todo_;
    kept.clear();
    for (size_t c = 0; c < pos_.size(); ++c) {
      if (isDone_[edges_[c].contour]) continue;
      // What goes along an edge and straight back cancels out first.
      for (int e = static_cast<int>(c); e >= 0; e = edges_[e].after) {
        if (vert_[edges_[e].start] == vert_[edges_[e].end]) continue;
        if (!kept.empty() && AreOpposite(kept.back(), e)) {
          Join(edges_[kept.back()].outer, edges_[e].outer);
          kept.pop_back();
        } else {
          kept.push_back(e);
        }
      }
      if (next_[c] > static_cast<int>(c)) continue;
      for (const int e : kept) {
        int& i = at[vert_[edges_[e].start]];
        if (i >= 0) addLoop(i);
        i = static_cast<int>(path.size());
        path.push_back(e);
      }
      if (!path.empty()) addLoop(0);
      kept.clear();
    }
    // In the middle of the widest part at the height of the center of mass, so
    // that thin parts don't matter.
    const auto pointInside = [&](const Loop& loop) {
      const vec2 origin = start(order[loop.begin]);
      double y = 0;
      for (int i = loop.begin; i < loop.end; ++i) {
        const vec2 a = start(order[i]) - origin, b = end(order[i]) - origin;
        y += la::cross(a, b) * (a.y + b.y);
      }
      y = origin.y + y / (3 * loop.area);
      keys_.clear();
      for (int i = loop.begin; i < loop.end; ++i) {
        const vec2 a = start(order[i]), b = end(order[i]);
        if ((a.y <= y) == (b.y <= y)) continue;
        keys_.push_back({a.x + (b.x - a.x) * ((y - a.y) / (b.y - a.y)), 0, 0});
      }
      std::sort(keys_.begin(), keys_.end());
      double x = kInfinity, widest = -1;
      for (size_t i = 0; i + 1 < keys_.size(); i += 2) {
        const double width = keys_[i + 1].x - keys_[i].x;
        if (width <= widest) continue;
        widest = width;
        x = keys_[i].x + width / 2;
      }
      return vec2(x, y);
    };
    const auto isInside = [&](vec2 p, const Loop& loop) {
      int winding = 0;
      for (int i = loop.begin; i < loop.end; ++i) {
        const vec2 a = start(order[i]), b = end(order[i]);
        if ((a.y <= p.y) == (b.y <= p.y)) continue;
        const int side = ExactCCW(a, b, p);
        if (a.y <= p.y ? side > 0 : side < 0) winding += side;
      }
      return winding != 0;
    };
    // Puts each hole into the smallest loop around it.
    for (Loop& hole : loops) {
      if (hole.area < 0) hole.inside = pointInside(hole);
    }
    keys_.clear();
    for (const Loop& loop : loops) {
      if (loop.area > 0) keys_.push_back({loop.area, 0, loop.group});
    }
    std::sort(keys_.begin(), keys_.end());
    for (Loop& hole : loops) {
      // About twice the area that epsilon can change. Those that are much
      // thinner don't matter.
      const double error = 4 * epsilon_ * la::sum(hole.box.Size());
      if (-hole.area <= error / 4) continue;
      const auto isAround = [&](const Key& key) {
        const Loop& loop = loops[key.i];
        return key.x + error > -hole.area && loop.box.Contains(hole.inside) &&
               isInside(hole.inside, loop);
      };
      const auto around = std::find_if(keys_.begin(), keys_.end(), isAround);
      if (around != keys_.end()) hole.group = around->i;
    }
    // They only help between two borders of the same area.
    for (Loop& cut : cuts) {
      const Edge &a = edges_[order[cut.begin]], &b = edges_[order[cut.end - 1]];
      const int i = loopAt[vert_[a.start]], j = loopAt[vert_[b.start]];
      if (i >= 0 && j >= 0 && loops[i].group == loops[j].group) {
        cut.group = loops[i].group;
        loops.push_back(cut);
      } else {
        Join(a.outer, b.outer);
      }
    }
    std::vector<int>& groups = groups_;
    keys_.clear();
    for (size_t i = 0; i < loops.size(); ++i)
      keys_.push_back(
          {static_cast<double>(loops[i].group), 0, static_cast<int>(i)});
    std::sort(keys_.begin(), keys_.end());
    groups.clear();
    for (const Key& key : keys_) groups.push_back(key.i);
    // Gives up if more than maxTurned would be inside out.
    const auto addGroup = [&](size_t first, size_t last, double maxTurned) {
      loop_.clear();
      for (size_t i = first; i < last; ++i) {
        const Loop& loop = loops[groups[i]];
        for (int j = loop.begin; j < loop.end; ++j) loop_.push_back(order[j]);
      }
      const int outSize = out_.size;
      const size_t numEdge = edges_.size();
      old_.clear();
      for (const int e : loop_) old_.push_back(edges_[e]);
      if (BendEdges()) {
        FindWinding();
        if (maxTurned == kInfinity ||
            (IsWithin(-1, 1) && TurnedArea(outSize) <= maxTurned)) {
          AddOutput();
          return true;
        }
      }
      out_.size = outSize;
      edges_.resize(numEdge);
      for (size_t i = 0; i < old_.size(); ++i) edges_[loop_[i]] = old_[i];
      return false;
    };
    for (size_t first = 0, last; first < loops.size(); first = last) {
      double holeArea = 0;
      for (last = first; last < loops.size(); ++last) {
        const Loop& loop = loops[groups[last]];
        if (loop.group != loops[groups[first]].group) break;
        holeArea += std::max(0.0, -loop.area);
      }
      if (last - first > 1 && addGroup(first, last, holeArea)) continue;
      for (size_t i = first; i < last; ++i) {
        if (!addGroup(i, i + 1, kInfinity)) return false;
      }
    }
    return true;
  }

  // Puts the edges in loop_ into a triangulation of their verts, and bends
  // those that cross others.
  bool BendEdges() {
    keys_.clear();
    for (const int e : loop_) {
      const int c = edges_[e].start;
      keys_.push_back({static_cast<double>(vert_[c]), 0, c});
    }
    std::sort(keys_.begin(), keys_.end());
    verts_.clear();
    for (const Key& key : keys_) {
      const int v = vert_[key.i];
      if (verts_.empty() || verts_.back() != v) verts_.push_back(v);
      corner_[v] = key.i;
    }
    if (verts_.size() < 2) return true;
    Sweep();
    return AddEdges();
  }

  // Adds the verts from left to right. Each one is outside of the convex hull
  // of those before, and sees the last of them.
  void Sweep() {
    all_.size = 0;
    const int v0 = verts_[0], v1 = verts_[1];
    const int a = all_.AddTriangle(v0, v1, kInf);
    const int b = all_.AddTriangle(v1, v0, kInf);
    all_.Pair(a, b);
    all_.Pair(a + 1, b + 2);
    all_.Pair(a + 2, b + 1);
    from_[v0] = a;
    from_[v1] = a + 1;
    for (size_t i = 2; i < verts_.size(); ++i) {
      const int v = verts_[i];
      // Go both ways along the hull from the last vert, and replace kInf by
      // the new one behind each edge that it sees. At least one stays.
      int right = from_[verts_[i - 1]];
      int left = all_.pair[right];
      while (right / 3 != left / 3 &&
             CCW(all_.start[right], all_.Apex(right), v) < 0) {
        const int h = TriMesh::Next(right);
        all_.start[h] = v;
        right = all_.pair[h];
      }
      while (right / 3 != left / 3 &&
             CCW(all_.Apex(left), all_.End(left), v) < 0) {
        all_.start[left] = v;
        left = all_.Turn(left);
      }
      const int toV = all_.pair[left];
      const int fromV = all_.pair[right];
      const int c = all_.AddTriangle(v, all_.End(left), kInf);
      const int d = all_.AddTriangle(all_.start[right], v, kInf);
      if (toV == right) {
        all_.Pair(c, d);
      } else {
        all_.Pair(c, toV);
        all_.Pair(d, fromV);
      }
      all_.Pair(c + 1, left);
      all_.Pair(c + 2, d + 1);
      all_.Pair(d + 2, right);
      from_[v] = d + 1;
    }
    edge_.assign(all_.size, kNone);
  }

  // Puts the edges that start at the corners in loop_ into all_, together with
  // those that they bend. Returns false if it gives up.
  bool AddEdges() {
    // One edge of each block comes first, in an order that jumps far, as
    // neighbors in a row could clear the same large area again and again. Its
    // place in the block changes, or all of them could be on the same side of
    // nested contours.
    constexpr int kBlock = 16;
    const auto pick = [&](int block) {
      return kBlock * block +
             static_cast<int>(static_cast<uint32_t>(block) * 2654435769u >> 28);
    };
    const int num = static_cast<int>(loop_.size());
    const int numBlock = num / kBlock;
    int step = 1;
    while (step < numBlock) step *= 2;
    for (; step > 0; step /= 2) {
      for (int i = step - 1; i < numBlock; i += 2 * step) {
        if (!AddEdge(loop_[pick(i)])) return false;
      }
    }
    for (int i = 0; i < num; ++i) {
      const int block = i / kBlock;
      if (block < numBlock && i == pick(block)) continue;
      if (!AddEdge(loop_[i])) return false;
    }
    return true;
  }

  // Only hostile input has more.
  size_t MaxEdges() const { return 8 * pos_.size() + 1000; }

  bool AddEdge(int corner) {
    toAdd_.clear();
    toAdd_.push_back(corner);
    while (!toAdd_.empty()) {
      const int e = toAdd_.back();
      toAdd_.pop_back();
      if (!InsertEdge(e) || edges_.size() > MaxEdges()) return false;
    }
    return true;
  }

  bool InsertEdge(int e) {
    int a = vert_[edges_[e].start], b = vert_[edges_[e].end];
    if (a == b) return true;
    // Look around both ends, as one of them can have very many triangles.
    int h = from_[a], other = from_[b];
    do {
      if (all_.End(h) == b) {
        Link(e, h);
        return true;
      }
      if (all_.End(other) == a) {
        Link(e, all_.pair[other]);
        return true;
      }
      h = all_.Turn(h);
      other = all_.Turn(other);
    } while (h != from_[a] && other != from_[b]);
    const bool isReversed = h != from_[a];
    if (isReversed) std::swap(a, b);
    const int first = h = from_[a];

    // Find the triangle at a through which b is seen.
    const auto sideOf = [&](int v) { return v == kInf ? 0 : CCW(a, b, v); };
    int side = sideOf(all_.End(h));
    while (true) {
      const int v = all_.End(h);
      if (side == 0 && v != kInf && (v > a) == (b > a)) {
        Bend(e, v);
        return true;
      }
      const int nextSide = sideOf(all_.Apex(h));
      if (side < 0 && nextSide > 0) break;
      side = nextSide;
      h = all_.Turn(h);
      if (h == first) return false;
    }

    // Collect what is between a and b, and the edges to the left and right.
    cut_ = {h / 3};
    right_ = {h};
    left_ = {TriMesh::Prev(h)};
    h = TriMesh::Next(h);
    while (true) {
      const int p = all_.pair[h];
      if (edge_[h] >= 0 || edge_[p] >= 0) return Cross(e, h);
      const int v = all_.Apex(p);
      if (v == kInf || static_cast<int>(cut_.size()) > all_.size) return false;
      cut_.push_back(p / 3);
      side = v == b ? 0 : CCW(a, b, v);
      if (side == 0 && v != b) {
        Bend(e, v);
        return true;
      }
      if (side >= 0) left_.push_back(TriMesh::Prev(p));
      if (side <= 0) right_.push_back(TriMesh::Next(p));
      if (v == b) break;
      h = side > 0 ? TriMesh::Next(p) : TriMesh::Prev(p);
    }

    // Triangulate both sides again.
    sides_.clear();
    const auto addSide = [&](int h) {
      const int i = static_cast<int>(sides_.size());
      const int p = all_.pair[h];
      sides_.push_back({all_.start[h], p, edge_[h], kNone});
      if (all_.pair[p] < 0) {
        const int twin = -2 - all_.pair[p];
        sides_[i].twin = twin;
        sides_[twin].twin = i;
      }
      all_.pair[h] = -2 - i;
    };
    for (size_t i = 0; i < right_.size(); ++i) addSide(right_[i]);
    for (size_t i = left_.size(); i-- > 0;) addSide(left_[i]);
    const int toA = FillSide(0, right_.size(), b);
    const int toB = FillSide(right_.size(), sides_.size(), a);
    if (toA < 0 || toB < 0) return false;
    all_.Pair(toA, toB);
    Link(e, isReversed ? toA : toB);
    return true;
  }

  void Link(int e, int h) {
    edges_[e].next = edge_[h];
    edge_[h] = e;
  }

  // Triangulates the area to the left of the sides from begin to end, closed by
  // the edge from the vert last to the first one. Returns that halfedge. All
  // verts are seen from that edge, so one pass cuts off all corners.
  int FillSide(int begin, int end, int last) {
    const auto place = [&](int h, int i) {
      const Side s = sides_[i];
      all_.start[h] = s.start;
      edge_[h] = s.edge;
      from_[s.start] = h;
      if (s.twin >= 0) {
        sides_[s.twin].pair = h;
        sides_[s.twin].twin = kNone;
      } else {
        all_.Pair(h, s.pair);
      }
    };
    std::vector<int>& open = todo_;
    open.clear();
    for (int i = begin; i < end; ++i) {
      const int v = i + 1 < end ? sides_[i + 1].start : last;
      open.push_back(i);
      while (open.size() > 1) {
        const int s1 = open.back(), s0 = open[open.size() - 2];
        if (CCW(sides_[s0].start, sides_[s1].start, v) <= 0) break;
        const int h = 3 * cut_.back();
        cut_.pop_back();
        place(h, s0);
        place(h + 1, s1);
        all_.start[h + 2] = v;
        edge_[h + 2] = kNone;
        from_[v] = h + 2;
        open.pop_back();
        sides_[s0] = {sides_[s0].start, h + 2, kNone, kNone};
      }
    }
    return open.size() == 1 ? sides_[begin].pair : kNone;
  }

  // Lets an edge go through the vert v. The triangle between the old and the
  // new path is part of the output.
  void Bend(int e, int v) {
    const Edge old = edges_[e];
    const int via = corner_[v];
    const int t = out_.AddTriangle(old.start, old.end, via);
    PairOut(t, old.outer);
    const int last = static_cast<int>(edges_.size());
    toAdd_.push_back(e);
    toAdd_.push_back(last);
    edges_[e] = {old.start, via, old.contour, t + 2, kNone, last, false};
    edges_.push_back(
        {via, old.end, old.contour, t + 1, kNone, old.after, false});
    hasInner_ = true;
  }

  // The edge crosses the halfedge h, which has others. The end of either that
  // is closest to the other bends that one. Both parts have to be shorter than
  // the edge was, so this ends. That holds for at least one of the four, as two
  // opposite sides of a convex quad are shorter than its diagonals together.
  bool Cross(int e, int h) {
    const int ends[2][2] = {{vert_[edges_[e].start], vert_[edges_[e].end]},
                            {all_.start[h], all_.End(h)}};
    double closest = kInfinity;
    int bent = 0, via = kNone;
    for (const int i : {0, 1}) {
      const vec2 a = vertPos_[ends[i][0]], b = vertPos_[ends[i][1]];
      const double length = la::length(b - a);
      for (const int v : ends[1 - i]) {
        const vec2 p = vertPos_[v];
        const double distance = std::abs(la::cross(b - a, p - a)) / length;
        if (distance < closest && IsCloser(a, p, b) && IsCloser(b, p, a)) {
          closest = distance;
          bent = i;
          via = v;
        }
      }
    }
    if (via < 0 || (isStrict_ && closest > 2 * epsilon_)) return false;
    if (bent == 0) {
      Bend(e, via);
      return true;
    }
    toAdd_.push_back(e);
    for (const int side : {h, all_.pair[h]}) {
      int other = edge_[side];
      edge_[side] = kNone;
      while (other >= 0) {
        const int next = edges_[other].next;
        Bend(other, via);
        other = next;
      }
    }
    return true;
  }

  // Crossing an edge of the contours changes the winding number by one.
  void FindWinding() {
    const int kUnknown = std::numeric_limits<int>::min();
    winding_.assign(all_.size / 3, kUnknown);
    lowest_ = 0;
    highest_ = 0;
    const auto count = [&](int h) {
      int n = 0;
      for (int e = edge_[h]; e >= 0; e = edges_[e].next) ++n;
      return n;
    };
    // The last triangle is at infinity.
    todo_.clear();
    todo_.push_back(all_.size / 3 - 1);
    winding_.back() = 0;
    while (!todo_.empty()) {
      const int tri = todo_.back();
      todo_.pop_back();
      for (int h = 3 * tri; h < 3 * tri + 3; ++h) {
        const int p = all_.pair[h];
        if (winding_[p / 3] != kUnknown) continue;
        const int winding = winding_[tri] - count(h) + count(p);
        lowest_ = std::min(lowest_, winding);
        highest_ = std::max(highest_, winding);
        winding_[p / 3] = winding;
        todo_.push_back(p / 3);
      }
    }
    for (int h = 0; h < all_.size; ++h) {
      if (!IsTouching(h) || winding_[h / 3] <= 0) continue;
      Edge &a = edges_[edge_[h]], &b = edges_[edge_[all_.pair[h]]];
      a.isCut = b.isCut = a.next < 0 && b.next < 0;
    }
  }

  // Whether each contour is the border of what is inside, or of what is inside
  // out, and nothing else.
  bool IsSimple() {
    if (lowest_ < -1 || highest_ > 1) return false;
    constexpr int kUnknown = 2;
    std::vector<int>& inside = todo_;
    inside.assign(pos_.size(), kUnknown);
    for (int h = 0; h < all_.size; ++h) {
      if (edge_[h] < 0) continue;
      const Edge& e = edges_[edge_[h]];
      const int winding = winding_[h / 3];
      if (e.next >= 0 ||
          (inside[e.contour] != kUnknown && inside[e.contour] != winding))
        return false;
      inside[e.contour] = winding;
      if (IsTouching(h) &&
          (!e.isCut || e.contour == edges_[edge_[all_.pair[h]]].contour))
        return false;
    }
    return true;
  }

  // Whether there are edges in both directions.
  bool IsTouching(int h) const {
    return edge_[h] >= 0 && edge_[all_.pair[h]] >= 0;
  }

  // Whether all winding numbers are between low and high, but for a few where
  // it is thin.
  bool IsWithin(int low, int high) const {
    if (highest_ - lowest_ > 8) return false;
    for (int h = 0; h < all_.size; h += 3) {
      const int winding = winding_[h / 3];
      if ((winding < low || winding > high) &&
          manifold::CCW(vertPos_[all_.start[h]], vertPos_[all_.start[h + 1]],
                        vertPos_[all_.start[h + 2]], 4 * epsilon_) != 0)
        return false;
    }
    return true;
  }

  // Whether any triangle of the output is.
  bool IsTurned() const {
    for (int h = 0; h < out_.size; h += 3) {
      if (manifold::CCW(pos_[out_.start[h]], pos_[out_.start[h + 1]],
                        pos_[out_.start[h + 2]], 4 * epsilon_) < 0)
        return true;
    }
    return false;
  }

  // Twice the area of what would be inside out.
  double TurnedArea(int outBegin) const {
    double area = 0;
    for (int h = outBegin; h < out_.size; h += 3) {
      const vec2 v = pos_[out_.start[h]];
      area += std::max(0.0, la::cross(pos_[out_.start[h + 2]] - v,
                                      pos_[out_.start[h + 1]] - v));
    }
    for (int h = 0; h < all_.size; h += 3) {
      const int winding = winding_[h / 3];
      if (winding >= 0) continue;
      const vec2 v = vertPos_[all_.start[h]];
      area -= winding * la::cross(vertPos_[all_.start[h + 1]] - v,
                                  vertPos_[all_.start[h + 2]] - v);
    }
    return area;
  }

  // Copies the triangles inside, and those with a negative winding number
  // turned around, as often as they are there.
  void AddOutput() {
    if (outTri_.size() < winding_.size()) outTri_.resize(winding_.size());
    if (outCorner_.size() < edge_.size()) outCorner_.resize(edge_.size());
    for (int level = lowest_; level <= highest_; ++level) {
      if (level == 0) continue;
      const bool isTurned = level < 0;
      const auto isIn = [&](int h) {
        const int winding = winding_[h / 3];
        return isTurned ? winding <= level : winding >= level;
      };
      const auto edgeAt = [&](int h) -> int& {
        return edge_[isTurned ? all_.pair[h] : h];
      };
      // Of the triangles inside.
      const auto isBorder = [&](int h) {
        return !isIn(all_.pair[h]) || IsTouching(h);
      };
      // Between two borders all triangles at a vert have the same corner.
      for (const int v : verts_) {
        if (!isShared_[v]) continue;
        int h = from_[v];
        while (!isIn(h) || !isBorder(h)) {
          h = all_.Turn(h);
          if (h == from_[v]) break;
        }
        const int first = h;
        int corner = corner_[v];
        do {
          if (isIn(h) && isBorder(h)) {
            const Edge& e = edges_[edgeAt(h)];
            corner = isTurned ? e.end : e.start;
          }
          outCorner_[h] = corner;
          h = all_.Turn(h);
        } while (h != first);
      }
      const auto cornerAt = [&](int h) {
        const int v = all_.start[h];
        return isShared_[v] ? outCorner_[h] : corner_[v];
      };
      for (int h = 0; h < all_.size; h += 3) {
        if (!isIn(h)) continue;
        const int a = cornerAt(h), b = cornerAt(h + 1), c = cornerAt(h + 2);
        outTri_[h / 3] =
            isTurned ? out_.AddTriangle(a, c, b) : out_.AddTriangle(a, b, c);
      }
      const auto outHalfedge = [&](int h) {
        return outTri_[h / 3] + (isTurned ? 2 - h % 3 : h % 3);
      };
      const auto joinBorder = [&](int h) {
        int& e = edgeAt(h);
        Join(outHalfedge(h), edges_[e].outer);
        e = edges_[e].next;
      };
      for (int h = 0; h < all_.size; ++h) {
        const int p = all_.pair[h];
        if (p < h) continue;
        const bool isInH = isIn(h), isInP = isIn(p);
        if (isInH && isInP && !isBorder(h)) {
          out_.Pair(outHalfedge(h), outHalfedge(p));
        } else {
          if (isInH) joinBorder(h);
          if (isInP) joinBorder(p);
        }
      }
    }
    // The other edges cancel out with those in the opposite direction.
    for (int h = 0; h < all_.size; ++h) {
      if (edge_[h] < 0 || all_.pair[h] < h) continue;
      int a = edge_[h], b = edge_[all_.pair[h]];
      while (a >= 0) {
        Join(edges_[a].outer, edges_[b].outer);
        a = edges_[a].next;
        b = edges_[b].next;
      }
    }
  }

  // Pairs up two output halfedges with the same positions in opposite
  // directions. Where their indices differ, this adds triangles without area.
  void Join(int a, int b) {
    const auto start = [&](int h) { return h < 0 ? next_[~h] : out_.start[h]; };
    const auto end = [&](int h) { return h < 0 ? ~h : out_.End(h); };
    const int a0 = start(a), a1 = end(a), b0 = start(b), b1 = end(b);
    if (idx_[a0] != idx_[b1]) {
      const int t = out_.AddTriangle(a1, a0, b1);
      zeroEdges_.push_back(t + 1);
      PairOut(t, a);
      a = t + 2;
    }
    if (idx_[a1] != idx_[b0]) {
      const int t = out_.AddTriangle(b1, b0, a1);
      zeroEdges_.push_back(t + 1);
      PairOut(t + 2, a);
      a = t;
    }
    PairOut(a, b);
  }

  // The halfedges between equal positions form loops, which this fills.
  void CloseZeroEdges() {
    for (size_t c = 0; c < pos_.size(); ++c) {
      if (vert_[c] == vert_[next_[c]] && idx_[c] != idx_[next_[c]])
        zeroEdges_.push_back(~static_cast<int>(c));
    }
    if (zeroEdges_.empty()) return;
    const auto start = [&](int h) { return h < 0 ? next_[~h] : out_.start[h]; };
    const auto end = [&](int h) { return h < 0 ? ~h : out_.End(h); };
    keys_.clear();
    for (const int h : zeroEdges_)
      keys_.push_back({static_cast<double>(idx_[start(h)]),
                       static_cast<double>(vert_[start(h)]), h});
    std::sort(keys_.begin(), keys_.end());
    for (size_t i = 0; i < keys_.size(); ++i) zeroEdges_[i] = keys_[i].i;
    isDone_.assign(zeroEdges_.size(), false);
    // Takes a halfedge that isn't used yet from a corner, or from another one
    // with the same index. That can also have others at different positions.
    const auto take = [&](int corner) {
      const auto isBefore = [&](int h, int c) {
        const int s = start(h);
        return idx_[s] != idx_[c] ? idx_[s] < idx_[c] : vert_[s] < vert_[c];
      };
      size_t i = std::lower_bound(zeroEdges_.begin(), zeroEdges_.end(), corner,
                                  isBefore) -
                 zeroEdges_.begin();
      while (isDone_[i]) ++i;
      isDone_[i] = true;
      return zeroEdges_[i];
    };
    for (size_t i = 0; i < zeroEdges_.size(); ++i) {
      if (isDone_[i]) continue;
      isDone_[i] = true;
      int last = zeroEdges_[i];
      const int first = start(last);
      int at = end(last);
      while (true) {
        const int h = take(at);
        const int to = end(h);
        if (idx_[to] == idx_[first]) {
          PairOut(last, h);
          break;
        }
        const int t = out_.AddTriangle(first, to, at);
        PairOut(t + 1, h);
        PairOut(t + 2, last);
        last = t;
        at = to;
      }
    }
  }

  // Replaces the edge between two output triangles by the other diagonal. This
  // moves the edges at Prev(h) and Prev(pair[h]), while the other two stay.
  void Flip(int h) {
    const int p = out_.pair[h];
    const int hp = TriMesh::Prev(h), pp = TriMesh::Prev(p);
    const int hOut = out_.pair[hp], pOut = out_.pair[pp];
    out_.start[h] = out_.start[pp];
    out_.start[p] = out_.start[hp];
    PairOut(h, pOut);
    PairOut(p, hOut);
    PairOut(hp, pp);
  }

  // A vert that an edge was bent through can have triangles all around that
  // don't belong to its contour. This takes it out of them.
  void RemoveInnerVerts() {
    isDone_.assign(out_.size, false);
    for (int h : contourPair_) {
      for (; h >= 0 && !isDone_[h]; h = out_.Turn(h)) isDone_[h] = true;
    }
    std::vector<int>& around = todo_;
    for (int first = 0; first < out_.size; ++first) {
      if (isDone_[first] || out_.start[first] == kNone) continue;
      around.clear();
      double area = 0;
      for (int h = first; !isDone_[h]; h = out_.Turn(h)) {
        isDone_[h] = true;
        around.push_back(h);
        const vec2 v = pos_[out_.start[h]];
        area += la::cross(pos_[out_.End(h)] - v, pos_[out_.Apex(h)] - v);
      }
      const int sign = area < 0 ? -1 : 1;
      // Others can be turned by as much as those that are there.
      double tolerance = 2 * epsilon_;
      for (const int h : around) {
        const vec2 v = pos_[out_.start[h]];
        const vec2 a = pos_[out_.End(h)] - v, b = pos_[out_.Apex(h)] - v;
        const double turned = -sign * la::cross(a, b);
        if (turned > 0) {
          const double longest = la::max(la::dot(a, a), la::dot(b, b));
          tolerance = std::max(tolerance, 2 * turned / std::sqrt(longest));
        }
      }
      const auto isThin = [&](int a, int b, int c) {
        return manifold::CCW(pos_[a], pos_[b], pos_[c], tolerance) * sign >= 0;
      };
      // Cut off corners around it, thin ones only if there are no others.
      bool canBeThin = false;
      for (size_t i = 0; around.size() > 3; ++i) {
        if (i >= around.size()) {
          if (canBeThin) break;
          canBeThin = true;
          i = 0;
        }
        const int h = around[i], p = out_.pair[h];
        const int a = out_.start[h], b = out_.start[p];
        const int c = out_.Apex(h), d = out_.Apex(p);
        if (!isThin(c, a, d) ||
            (canBeThin ? !isThin(d, b, c) || idx_[c] == idx_[d]
                       : OutCCW(d, b, c) * sign <= 0))
          continue;
        Flip(h);
        isDone_[h] = isDone_[TriMesh::Prev(p)];
        isDone_[p] = isDone_[TriMesh::Prev(h)];
        around.erase(around.begin() + i);
        i = i > 1 ? i - 2 : static_cast<size_t>(-1);
      }
      if (around.size() == 2) {
        const int a = TriMesh::Next(around[0]), b = TriMesh::Next(around[1]);
        if (out_.pair[a] != b) PairOut(out_.pair[a], out_.pair[b]);
      } else if (around.size() == 3 &&
                 isThin(out_.End(around[0]), out_.End(around[1]),
                        out_.End(around[2]))) {
        const int t = out_.AddTriangle(out_.End(around[0]), out_.End(around[1]),
                                       out_.End(around[2]));
        for (const int i : {0, 1, 2}) {
          const int h = TriMesh::Next(around[i]);
          PairOut(t + i, out_.pair[h]);
          isDone_.push_back(isDone_[h]);
        }
      } else {
        continue;
      }
      for (const int h : around) {
        for (const int i : {0, 1, 2}) out_.start[h - h % 3 + i] = kNone;
      }
    }
  }

  // Cuts off every other corner of each contour, and again of what remains, if
  // that replaces longer edges. Flips alone would leave long thin triangles
  // from one side to the other where contours are smooth.
  //
  // Or only cuts off the starts of edges shorter than epsilon. Collapsing these
  // keeps more properties together if one of their verts has no other
  // triangles.
  void CutCorners(bool isShort) {
    const int num = static_cast<int>(pos_.size());
    const auto isSkipped = [&](int a, int b) {
      return isShort && la::length2(pos_[b] - pos_[a]) > epsilon_ * epsilon_;
    };
    // The neighbors of a corner that is gone go to the end, so that others come
    // first. Only the last entry of each corner counts.
    std::vector<int>& queue = toAdd_;
    queue.clear();
    numQueued_.assign(num, 0);
    const auto add = [&](int c) {
      queue.push_back(c);
      ++numQueued_[c];
    };
    for (int c = 0; c < num; ++c) {
      if (!isSkipped(c, next_[c])) add(c);
    }
    if (queue.empty()) return;
    // What remains of the contours, and the halfedges to the next corners.
    std::vector<int>& next = loop_;
    std::vector<int>& prev = cut_;
    std::vector<int>& edge = left_;
    next = next_;
    edge = contourPair_;
    prev.resize(num);
    for (int c = 0; c < num; ++c) prev[next[c]] = c;
    for (size_t i = 0; i < queue.size(); ++i) {
      const int c = queue[i];
      if (--numQueued_[c] > 0) continue;
      const int a = prev[c], b = next[c];
      if (next[b] == a || isSkipped(c, b) ||
          !CutCorner(edge[a], edge[c], isShort))
        continue;
      next[a] = b;
      prev[b] = a;
      add(a);
      add(b);
    }
  }

  // Replaces the triangles between two halfedges, to a vert and from it, by one
  // with both of them and others behind that. Then in is the edge between.
  bool CutCorner(int& in, int out, bool isShort) {
    if (in < 0 || out < 0) return false;
    // For a new edge from a to c.
    const auto isLeft = [&](int a, int b, int c) {
      if (!isShort) return OutCCW(a, b, c) > 0;
      return idx_[a] != idx_[c] &&
             manifold::CCW(pos_[a], pos_[b], pos_[c], epsilon_) >= 0;
    };
    const int v = out_.start[out], a = out_.start[in], b = out_.End(out);
    if (!isLeft(a, v, b)) return false;
    std::vector<int>& around = todo_;
    around.clear();
    double longest = 0;
    for (int h = out;; h = out_.Turn(h)) {
      around.push_back(h);
      if (TriMesh::Prev(h) == in) break;
      if (out_.Turn(h) < 0 || around.size() > 100) return false;
      longest = std::max(longest, la::length2(pos_[out_.Apex(h)] - pos_[v]));
    }
    if (!isShort && around.size() > 1 &&
        4 * la::length2(pos_[b] - pos_[a]) >= longest)
      return false;
    for (size_t i = 1; i < around.size();) {
      const int h = around[i], p = out_.pair[h];
      const int c = out_.Apex(h), d = out_.Apex(p);
      if (!isLeft(d, out_.start[p], c) || !isLeft(c, v, d)) {
        ++i;
        continue;
      }
      Flip(h);
      around.erase(around.begin() + i);
      if (i > 1) --i;
    }
    in = TriMesh::Prev(around.back());
    if (around.size() > 1) return false;
    in = out_.pair[TriMesh::Next(out)];
    return true;
  }

  // Flips edges as long as that makes them shorter, so this ends.
  void Improve() {
    todo_.clear();
    for (int first = 0; first < out_.size; ++first) {
      if (out_.start[first] == kNone || out_.pair[first] < first) continue;
      todo_.push_back(first);
      while (!todo_.empty()) {
        const int h = todo_.back();
        todo_.pop_back();
        const int p = out_.pair[h];
        if (p < 0) continue;
        const int a = out_.start[h], b = out_.start[p];
        const int c = out_.Apex(h), d = out_.Apex(p);
        if (la::length2(pos_[d] - pos_[c]) >= la::length2(pos_[b] - pos_[a]))
          continue;
        const int side = OutCCW(d, b, c);
        if (side == 0 || side != OutCCW(c, a, d)) continue;
        Flip(h);
        for (const int i : {h, TriMesh::Next(h), p, TriMesh::Next(p)})
          todo_.push_back(i);
      }
    }
  }

  // Closed for any input, but without any regard to positions.
  void AddFans() {
    Clear();
    int last = kNone;
    for (size_t c = 0; c < pos_.size(); ++c) {
      const int first = edges_[c].contour, from = static_cast<int>(c);
      const int to = next_[c];
      if (idx_[from] == idx_[to]) continue;
      if (idx_[from] == idx_[first]) {
        last = ~from;
      } else if (idx_[to] == idx_[first]) {
        PairOut(last, ~from);
      } else {
        const int t = out_.AddTriangle(first, from, to);
        PairOut(t, last);
        PairOut(t + 1, ~from);
        last = t + 2;
      }
    }
  }

  HalfedgeTriangulation Result() {
    HalfedgeTriangulation result;
    const int numCorner = static_cast<int>(pos_.size());
    int num = numCorner;
    if (outTri_.size() * 3 < static_cast<size_t>(out_.size))
      outTri_.resize(out_.size / 3);
    for (int h = 0; h < out_.size; h += 3) {
      outTri_[h / 3] = num;
      if (out_.start[h] != kNone) num += 3;
    }
    const auto toResult = [&](int h) {
      return h < 0 ? ~h : outTri_[h / 3] + h % 3;
    };
    result.halfedges.reserve(num);
    result.contourEnd = numCorner;
    for (int i = 0; i < numCorner; ++i) {
      result.halfedges.push_back(
          {idx_[next_[i]], idx_[i], toResult(contourPair_[i]), -1});
    }
    for (int h = 0; h < out_.size; ++h) {
      if (out_.start[h] == kNone) continue;
      result.halfedges.push_back(
          {idx_[out_.start[h]], idx_[out_.End(h)], toResult(out_.pair[h]), -1});
    }
    return result;
  }
};
}  // namespace manifold
