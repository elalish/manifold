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
//
// Sweep-line arrangement and winding for the Boolean2 pipeline, after J.R.
// Smith, "Robustness in geometric algorithms" (2009), ch. 6-8. SweepWinding
// runs two lexicographic sweeps: an arrangement pass that discovers crossings
// and emits a true arrangement, then a winding pass that emits the retained
// boundary. Smith's 7.6.2 block rule drives both: at each event p it splits
// every status edge bracketing p through p, collapsing a dense near-concurrence
// to one shared vertex and forcing any sub-eps residual crossing onto it.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <utility>
#include <vector>

#include "boolean2.h"
#include "manifold/optional_assert.h"
#include "shared.h"

namespace manifold {

namespace {

// Lexicographic (x then y) order on exact vec2 coordinates.
struct LexLess {
  bool operator()(const vec2& a, const vec2& b) const {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
  }
};
constexpr LexLess kLexLess{};

// Enclose Interpolate's rounded y result, including its fallback to l.y.
// For clamped x, finite lambda lies in [0, 1] from l or [-1, 0] from r.
// Rounded multiply/add are monotonic, so values at 0 and +/-1 bound both forms.
std::pair<double, double> InterpolatedYBounds(vec2 l, vec2 r) {
  if (!(std::isfinite(l.x) && std::isfinite(l.y) && std::isfinite(r.x) &&
        std::isfinite(r.y))) {
    return {-std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity()};
  }
  const double dy = r.y - l.y;
  double lo = std::min(l.y, r.y), hi = std::max(l.y, r.y);
  if (std::isfinite(dy)) {
    lo = std::min(lo,
                  std::min(l.y + std::min(0.0, dy), r.y + std::min(0.0, -dy)));
    hi = std::max(hi,
                  std::max(l.y + std::max(0.0, dy), r.y + std::max(0.0, -dy)));
  }
  return {lo, hi};
}

// Table 7.1 (p.107): y-value of a non-vertical segment at abscissa xP, via the
// shared interpolation kernel (shared.h; lambda measured from the nearer
// endpoint, 8.5).
double YAtX(const vec2& l, const vec2& r, double xP) {
  const double y = Interpolate(vec3(l, 0.0), vec3(r, 0.0), xP).x;
#if defined(MANIFOLD_ASSERT) && defined(MANIFOLD_DEBUG)
  const auto [ymin, ymax] = InterpolatedYBounds(l, r);
  DEBUG_ASSERT(ymin <= y && y <= ymax, logicErr,
               "Interpolated y is outside its conservative bounds");
#endif
  return y;
}

// Table 7.2 (p.108): the crossing point on the common x-range, via the shared
// intersection kernel (shared.h). Contract: A=(xL,yAL)->(xR,yAR),
// B=(xL,yBL)->(xR,yBR) with yAL <= yBL and yBR <= yAR, at least one strict; the
// result lies in both bounding boxes (8.5 eqs 8.18/8.19).
vec2 Interpolate2(double xL, double yAL, double yBL, double xR, double yAR,
                  double yBR) {
  const vec4 q = Intersect(vec3(xL, yAL, 0.0), vec3(xR, yAR, 0.0),
                           vec3(xL, yBL, 0.0), vec3(xR, yBR, 0.0));
  return {q.x, q.y};
}

// 6.5 vertex-on-edge-interior test, exact equality only.
bool OnInterior(const vec2& v, const vec2& a, const vec2& b) {
  const vec2& lo = kLexLess(a, b) ? a : b;
  const vec2& hi = kLexLess(a, b) ? b : a;
  if (v == lo || v == hi) return false;
  if (lo.x == hi.x) {  // vertical: xP==xL and yL < yP < yR
    return v.x == lo.x && lo.y < v.y && v.y < hi.y;
  }
  if (v.x < lo.x || v.x > hi.x) return false;
  const auto [ymin, ymax] = InterpolatedYBounds(lo, hi);
  if (v.y < ymin || v.y > ymax) return false;
  return YAtX(lo, hi, v.x) == v.y;
}

enum class Side : uint8_t { UNDER, OVER, ON, ENDS };

// Positive fill (Add: w > 0), intersection (Intersect: w > 1). Subtract feeds
// the second operand with negative multiplicity, so it uses the Add rule.
// EvenOdd reads the same signed winding by parity, so unlike Add it fills a
// lone clockwise contour (w == -1) as well as a counter-clockwise one.
// NonZero fills both signs at every nonzero magnitude.
bool IsInside(WindRule rule, int64_t w) {
  // Rounded, since the winding of the first can be negative.
  const int64_t second = (w + kSecondMult / 2) >> 16;
  const int64_t first = w - second * kSecondMult;
  switch (rule) {
    case WindRule::Add:
      return w > 0;
    case WindRule::Intersect:
      return w > 1;
    case WindRule::EvenOdd:
      return w % 2 != 0;
    case WindRule::NonZero:
      return w != 0;
    case WindRule::OnlyFirst:
      return first > 0 && second <= 0;
    case WindRule::OnlySecond:
      return first <= 0 && second > 0;
    case WindRule::Both:
      return first > 0 && second > 0;
  }
  return false;
}

using EdgeKey = std::pair<vec2, vec2>;

struct PairLexLess {
  bool operator()(const EdgeKey& a, const EdgeKey& b) const {
    if (kLexLess(a.first, b.first)) return true;
    if (kLexLess(b.first, a.first)) return false;
    return kLexLess(a.second, b.second);
  }
};

// The PolySet2 of Smith 7.1.2 / 6.5: directed edges with signed multiplicity,
// each keyed by its endpoints in lexicographic order (lo, hi). Reversing an
// edge negates m, exactly coincident edges sum, and edges with zero length or
// zero multiplicity drop out. The vector holds one entry per key, in key order.
using PolySet2 = std::vector<std::pair<EdgeKey, int64_t>>;

// A function object rather than a function: in Wasm builds, the compiler
// doesn't inline a function pointer through manifold::stable_sort, which makes
// CrossSection booleans about 10% slower. Native builds don't show this.
struct EntryLess {
  bool operator()(const PolySet2::value_type& a,
                  const PolySet2::value_type& b) const {
    return PairLexLess()(a.first, b.first);
  }
};
constexpr EntryLess kEntryLess{};

// Collects edges for a PolySet2. No stage reads a set until it is complete, so
// Add appends each edge, and Sorted combines duplicate keys once at the end.
class EdgeSum {
 public:
  void reserve(size_t n) { adds_.reserve(n); }

  // Add the directed edge a->b with multiplicity m: normalize the key to lex
  // order (negating m on reversal) and drop zero-length or zero-mult edges.
  void Add(vec2 a, vec2 b, int64_t m) {
    if (a == b || m == 0) return;  // drop zero-length / zero-mult edges (6.5)
    if (kLexLess(b, a)) {
      std::swap(a, b);
      m = -m;
    }
    adds_.push_back({{a, b}, m});
  }

  // Sort the edges, sum each key's multiplicities in insertion order, and drop
  // keys whose sum is zero. Each entry takes its coordinates from the first
  // edge added after the key's sum was last zero, as a map that erases an
  // entry when its sum reaches zero would. Equal keys can differ only in the
  // sign of a zero.
  PolySet2 Sorted() {
    manifold::stable_sort(adds_.begin(), adds_.end(), kEntryLess);
    PolySet2 ps;
    ps.reserve(adds_.size());
    for (size_t s = 0; s < adds_.size();) {
      const EdgeKey* key = nullptr;
      int64_t m = 0;
      size_t e = s;
      for (; e < adds_.size() && !kEntryLess(adds_[s], adds_[e]); ++e) {
        if (m == 0) key = &adds_[e].first;
        m += adds_[e].second;
      }
      if (m != 0) ps.push_back({*key, m});
      s = e;
    }
    return ps;
  }

 private:
  PolySet2 adds_;
};

// 7.6.1 footnote 9: resolve each x-group of coincident/overlapping vertical
// edges into signed-coverage segments between consecutive breakpoints, summing
// overlaps and cancelling opposing edges. Every input breakpoint is preserved -
// construction uses eps only and does not decimate collinear verts; Simplify
// owns that.
void MergeVerticals1D(PolySet2& ps) {
  std::map<double, std::vector<std::pair<std::pair<double, double>, int64_t>>>
      groups;
  auto kept = ps.begin();
  for (const auto& kv : ps) {
    if (kv.first.first.x == kv.first.second.x) {
      groups[kv.first.first.x].push_back(
          {{kv.first.first.y, kv.first.second.y}, kv.second});
    } else {
      *kept++ = kv;
    }
  }
  if (groups.empty()) return;
  ps.erase(kept, ps.end());
  const size_t numKept = ps.size();
  for (const auto& g : groups) {
    std::map<double, int64_t> delta;  // coverage change at y
    for (const auto& seg : g.second) {
      delta[seg.first.first] += seg.second;
      delta[seg.first.second] -= seg.second;
    }
    // Emit a segment for each consecutive breakpoint gap with the running
    // coverage, preserving every input vertex on the vertical.
    int64_t cover = 0;
    double prevY = 0;
    bool have = false;
    for (const auto& d : delta) {
      if (have && cover != 0)
        ps.push_back({{{g.first, prevY}, {g.first, d.first}}, cover});
      cover += d.second;
      prevY = d.first;
      have = true;
    }
  }
  // The loop above emits the new segments in (x, y) order, and none of them
  // equals another key, so merging the two sorted ranges sorts the vector.
  std::inplace_merge(ps.begin(), ps.begin() + numKept, ps.end(), kEntryLess);
}

// A live sweep edge. Roles (7.6.1): l = processed end, r = pending end. `m` is
// the winding increment crossing l->r; LexMultiplicity normalizes it to lex
// direction.
struct SweepEdge {
  vec2 l, r;
  int64_t m;
  uint64_t seq;
  double ymin, ymax;
};

SweepEdge MakeSweepEdge(vec2 l, vec2 r, int64_t m, uint64_t seq) {
  const auto [ymin, ymax] = InterpolatedYBounds(l, r);
  return {l, r, m, seq, ymin, ymax};
}

// One lexicographic sweep. Arrangement mode discovers crossings (TestPair) and
// emits every finalized piece with its signed multiplicity. Winding mode runs
// over the finished arrangement without crossing discovery and emits a piece
// iff the fill (IsInside) differs across it, oriented interior-on-left; the
// 7.6.2 forced-through block rule still splits bracketed edges at the event.
// Arrangement mode also collects the winding output until it first splits an
// edge.
enum class SweepMode { Arrangement, Winding };

class SweepPass {
 public:
  SweepPass(WindRule rule, SweepMode mode)
      : rule_(rule), mode_(mode), winding_(true) {}

  void Run(const PolySet2& arr) {
    const std::vector<vec2> staticEvents = CollectEventPoints(arr);
    static_ = &arr;
    staticNext_ = arr.begin();
    size_t staticIdx = 0;
    while (staticIdx < staticEvents.size() || !events_.empty()) {
      const bool haveStatic = staticIdx < staticEvents.size();
      const bool haveDyn = !events_.empty();
      // Merge staticEvents with dynamic crossing events in lex order. On a tie,
      // keep the input point so signed-zero coordinate bits follow input order.
      // Erase any dynamic event before ProcessEvent so a remainder requeued at
      // p creates a new entry instead of landing in the erased one.
      if (haveStatic && (!haveDyn || !kLexLess(events_.begin()->first,
                                               staticEvents[staticIdx]))) {
        const vec2 p = staticEvents[staticIdx++];
        if (haveDyn && !kLexLess(p, events_.begin()->first)) {
          auto event = events_.begin();
          auto pending = std::move(event->second);
          events_.erase(event);
          ProcessEvent(p, &pending);
        } else {
          ProcessEvent(p);
        }
      } else {
        auto event = events_.begin();
        const vec2 p = event->first;
        auto pending = std::move(event->second);
        events_.erase(event);
        ProcessEvent(p, &pending);
      }
    }
    DEBUG_ASSERT(status_.empty(), logicErr,
                 "Boolean2 sweep left live edges after draining");
  }

  void ReserveOut(size_t n) {
    out_.reserve(n);
    if (mode_ == SweepMode::Arrangement) windingOut_.reserve(n);
  }

  PolySet2 SortedOut() { return out_.Sorted(); }

  // Arrangement mode only. The winding output is valid when Unchanged() is
  // true.
  bool Unchanged() const { return winding_; }
  PolySet2 SortedWindingOut() { return windingOut_.Sorted(); }

 private:
  struct PendingEdge {
    vec2 r;
    int64_t m;
  };

  // Collect unique endpoints in lex order. Of equal coordinates, keep the one
  // from the earliest entry, its lo endpoint before its hi one, so signed-zero
  // bits follow input order. The set is sorted by its lo endpoints, so only
  // the hi endpoints need sorting before a merge. An entry's lo endpoint
  // precedes its hi one, so any entry whose hi endpoint equals a lo endpoint
  // comes earlier, and of equal points the merge takes hi endpoints first.
  static std::vector<vec2> CollectEventPoints(const PolySet2& arr) {
    const size_t n = arr.size();
    std::vector<vec2> hi(n);
    for (size_t k = 0; k < n; ++k) hi[k] = arr[k].first.second;
    manifold::stable_sort(hi.begin(), hi.end(), kLexLess);
    std::vector<vec2> events;
    events.reserve(2 * n);
    size_t i = 0, j = 0;
    while (i < n || j < n) {
      const bool takeLo =
          j == n || (i < n && kLexLess(arr[i].first.first, hi[j]));
      const vec2 p = takeLo ? arr[i++].first.first : hi[j++];
      if (events.empty() || kLexLess(events.back(), p)) events.push_back(p);
    }
    return events;
  }

  void MarkChanged() {
    if (mode_ == SweepMode::Arrangement) winding_ = false;
  }

  int64_t LexMultiplicity(const SweepEdge& e) const {
    return kLexLess(e.l, e.r) ? e.m : -e.m;
  }

  void PendingAdd(vec2 a, vec2 b, int64_t m) {
    if (a == b || m == 0) return;
    if (kLexLess(b, a)) {
      std::swap(a, b);
      m = -m;
    }
    auto& pending = events_[a];
    auto it = std::lower_bound(pending.begin(), pending.end(), b,
                               [](const PendingEdge& edge, const vec2& end) {
                                 return kLexLess(edge.r, end);
                               });
    if (it == pending.end() || kLexLess(b, it->r))
      pending.insert(it, {b, m});
    else if ((it->m += m) == 0)
      pending.erase(it);
    events_.try_emplace(b);
  }

  Side Classify(const SweepEdge& e, const vec2& p) const {
    if (e.l.x <= p.x && p.x <= e.r.x) {
      if (e.ymax < p.y) return Side::UNDER;
      if (e.ymin > p.y) return Side::OVER;
    }
    if (e.r == p) return Side::ENDS;
    if (e.l.x == e.r.x) {
      if (p.x != e.l.x) return Side::ON;
      if (e.l == p) return (e.r.y > p.y) ? Side::OVER : Side::UNDER;
      const double ylo = std::min(e.l.y, e.r.y), yhi = std::max(e.l.y, e.r.y);
      if (yhi <= p.y) return Side::UNDER;
      if (ylo >= p.y) return Side::OVER;
      return Side::ON;
    }
    const bool lFirst = e.l.x < e.r.x;
    const vec2 lo = lFirst ? e.l : e.r;
    const vec2 hi = lFirst ? e.r : e.l;
    if (p.x < lo.x || p.x > hi.x) return p.x < lo.x ? Side::OVER : Side::ON;
    const double ys = YAtX(lo, hi, p.x);
    if (ys < p.y) return Side::UNDER;
    if (ys > p.y) return Side::OVER;
    return Side::ON;
  }

  static int GradientRank(const SweepEdge& e) {
    if (e.r.x == e.l.x) return e.r.y > e.l.y ? 1 : -1;
    return 0;
  }
  static bool GradientLess(const SweepEdge& a, const SweepEdge& b) {
    const int ra = GradientRank(a), rb = GradientRank(b);
    if (ra != rb) return ra < rb;
    if (ra != 0) return a.seq < b.seq;
    const double c = la::cross(a.r - a.l, b.r - b.l);
    if (c != 0) return c > 0;
    return a.seq < b.seq;
  }

  // 7.4.3 (+collect override): in collect mode the piece goes to `out` with its
  // role multiplicity (building the arrangement). In measure mode emit iff the
  // fill below/above differs, oriented interior-on-left.
  void EmitBoundary(const vec2& from, const vec2& to, int64_t m, int64_t below,
                    int64_t above) {
    if (from == to) return;
    EdgeSum* windingOut = &out_;
    if (mode_ == SweepMode::Arrangement) {
      out_.Add(from, to, m);
      if (!winding_) return;
      windingOut = &windingOut_;
    }
    const bool insB = IsInside(rule_, below);
    const bool insA = IsInside(rule_, above);
    if (insB == insA) return;
    // above inside -> lex-forward; below inside -> lex-backward.
    windingOut->Add(
        from, to,
        insA ? (kLexLess(from, to) ? 1 : -1) : (kLexLess(from, to) ? -1 : 1));
  }

  static constexpr size_t kBlockShift = 3;
  static constexpr size_t kBlockSize = size_t{1} << kBlockShift;

  struct StatusBlock {
    double maxLx;
    double minRx;
    double maxY;
    double minY;
    int64_t wSum;
  };

  StatusBlock BuildBlock(size_t b) const {
    const size_t start = b << kBlockShift;
    const size_t end = std::min(start + kBlockSize, status_.size());
    const SweepEdge& e0 = status_[start];
    StatusBlock block{e0.l.x, e0.r.x, e0.ymax, e0.ymin,
                      winding_ ? LexMultiplicity(e0) : 0};
    for (size_t i = start + 1; i < end; ++i) {
      const SweepEdge& e = status_[i];
      block.maxLx = std::max(block.maxLx, e.l.x);
      block.minRx = std::min(block.minRx, e.r.x);
      block.maxY = std::max(block.maxY, e.ymax);
      block.minY = std::min(block.minY, e.ymin);
      if (winding_) block.wSum += LexMultiplicity(e);
    }
    return block;
  }

  void RebuildBlocksFrom(size_t startIdx) {
    const size_t numBlocks = (status_.size() + kBlockSize - 1) >> kBlockShift;
    blocks_.resize(numBlocks);
    for (size_t b = startIdx >> kBlockShift; b < numBlocks; ++b) {
      blocks_[b] = BuildBlock(b);
    }
  }

  // 7.4.1: split status edge idx at q; shorten in place, requeue the remainder.
  void SplitAt(size_t idx, const vec2& q) {
    SweepEdge e = status_[idx];
    if (q == e.r) return;
    MarkChanged();
    if (q == e.l) {
      status_.erase(status_.begin() + idx);
      dirtySizeChanged_ = true;
      if (idx < dirtyLo_) dirtyLo_ = idx;
      PendingAdd(q, e.r, e.m);
      return;
    }
    status_[idx] = MakeSweepEdge(e.l, q, e.m, e.seq);
    if (idx < dirtyLo_) dirtyLo_ = idx;
    if (idx + 1 > dirtyHi_) dirtyHi_ = idx + 1;
    PendingAdd(q, e.r, e.m);
  }

  // 7.4.2 preliminary + 7.1.1/8.5 crossing test on a neighbour pair.
  void TestPair(size_t i, size_t j) {
    if (j >= status_.size() || i >= j) return;
    SweepEdge a = status_[i], b = status_[j];
    if (a.l == b.l || a.l == b.r || a.r == b.l || a.r == b.r) return;
    const double axlo = std::min(a.l.x, a.r.x), axhi = std::max(a.l.x, a.r.x);
    const double bxlo = std::min(b.l.x, b.r.x), bxhi = std::max(b.l.x, b.r.x);
    const double xL = std::max(axlo, bxlo), xR = std::min(axhi, bxhi);
    if (xL > xR) return;
    const double aylo = a.ymin, ayhi = a.ymax;
    const double bylo = b.ymin, byhi = b.ymax;
    if (ayhi < bylo || byhi < aylo) return;
    if (OnInterior(b.r, a.l, a.r)) return SplitAt(i, b.r);
    if (OnInterior(a.r, b.l, b.r)) return SplitAt(j, a.r);
    double yAL, yAR, yBL, yBR;
    if (axlo == axhi) {
      yAL = std::min(a.l.y, a.r.y);
      yAR = std::max(a.l.y, a.r.y);
    } else {
      const vec2& lo = kLexLess(a.l, a.r) ? a.l : a.r;
      const vec2& hi = kLexLess(a.l, a.r) ? a.r : a.l;
      yAL = YAtX(lo, hi, xL);
      yAR = YAtX(lo, hi, xR);
    }
    if (bxlo == bxhi) {
      yBL = std::min(b.l.y, b.r.y);
      yBR = std::max(b.l.y, b.r.y);
    } else {
      const vec2& lo = kLexLess(b.l, b.r) ? b.l : b.r;
      const vec2& hi = kLexLess(b.l, b.r) ? b.r : b.l;
      yBL = YAtX(lo, hi, xL);
      yBR = YAtX(lo, hi, xR);
    }
    const bool aLower =
        (yAL <= yBL) && (yBR <= yAR) && (yAL < yBL || yBR < yAR);
    const bool bLower =
        (yBL <= yAL) && (yAR <= yBR) && (yBL < yAL || yAR < yBR);
    if (!aLower && !bLower) return;
    const vec2 q = aLower ? Interpolate2(xL, yAL, yBL, xR, yAR, yBR)
                          : Interpolate2(xL, yBL, yAL, xR, yBR, yAR);
    SplitAt(j, q);  // j first: index safety
    SplitAt(i, q);
  }

  struct EventRange {
    size_t lo, hi;
    int64_t windingBelow;
  };

  EventRange FindEventRange(const vec2& p) const {
    const size_t n = status_.size();
    const size_t numBlocks = blocks_.size();
    size_t lo = 0;
    Side clsLo = Side::UNDER;
    int64_t w = 0;
    for (size_t b = 0; b < numBlocks; ++b) {
      const size_t bEnd = std::min((b + 1) << kBlockShift, n);
      const StatusBlock& blk = blocks_[b];
      if (blk.maxLx <= p.x && p.x <= blk.minRx && blk.maxY < p.y) {
        if (winding_) w += blk.wSum;
        lo = bEnd;
        continue;
      }
      while (lo < bEnd && (clsLo = Classify(status_[lo], p)) == Side::UNDER) {
        if (winding_) w += LexMultiplicity(status_[lo]);
        ++lo;
      }
      if (lo < bEnd) break;
    }
    size_t hi = n;
    if (lo < n) {
      const size_t loBlock = lo >> kBlockShift;
      for (size_t b = numBlocks; b-- > loBlock;) {
        const size_t bStart = b << kBlockShift;
        if (bStart > lo) {
          const StatusBlock& blk = blocks_[b];
          if (blk.maxLx <= p.x && p.x <= blk.minRx && blk.minY > p.y) {
            hi = bStart;
            continue;
          }
        }
        const size_t limit = std::max(bStart, lo + 1);
        while (hi > limit && Classify(status_[hi - 1], p) == Side::OVER) {
          --hi;
        }
        if (hi > limit) break;
        if (hi - 1 == lo) {
          if (clsLo == Side::OVER) --hi;
          break;
        }
      }
    }
    return {lo, hi, w};
  }

  void ReplaceStatusRange(size_t lo, size_t hi) {
    const size_t k = reinsert_.size();
    const size_t removed = hi - lo;
    dirtySizeChanged_ = false;
    dirtyLo_ = lo;
    dirtyHi_ = lo + k;
    if (k == removed) {
      if (k > 0) {
        std::copy(reinsert_.begin(), reinsert_.end(), status_.begin() + lo);
      }
    } else if (k < removed) {
      std::copy(reinsert_.begin(), reinsert_.end(), status_.begin() + lo);
      status_.erase(status_.begin() + lo + k, status_.begin() + hi);
      dirtySizeChanged_ = true;
    } else {
      std::copy(reinsert_.begin(), reinsert_.begin() + removed,
                status_.begin() + lo);
      status_.insert(status_.begin() + hi, reinsert_.begin() + removed,
                     reinsert_.end());
      dirtySizeChanged_ = true;
    }
  }

  // 7.6.2 block rule: bracket the contiguous status block straddling p (from
  // the last strictly-under edge to the first strictly-over edge), split each
  // bracketed edge through p, and re-enter the remainders sorted by gradient.
  // In arrangement mode, test the newly-adjacent pairs for crossings.
  void ProcessEvent(const vec2& p,
                    const std::vector<PendingEdge>* pending = nullptr) {
    const auto [lo, hi, windingBelow] = FindEventRange(p);
    int64_t w = windingBelow;
    reinsert_.clear();
    for (size_t i = lo; i < hi; ++i) {
      SweepEdge& e = status_[i];
      const int64_t below = w;
      if (winding_) w += LexMultiplicity(e);
      if (e.r == p) {
        EmitBoundary(e.l, e.r, e.m, below, w);
      } else {
        MarkChanged();
        if (e.l != p) EmitBoundary(e.l, p, e.m, below, w);
        reinsert_.push_back(MakeSweepEdge(p, e.r, e.m, seqCounter_++));
      }
    }
    const bool removedAny = hi > lo;
    // Both streams stay sorted by far endpoint r; merging them in r order
    // keeps seqCounter_ (and GradientLess tie-breaking) independent of queuing
    // order.
    size_t di = 0;
    const size_t dn = pending ? pending->size() : 0;
    while (staticNext_ != static_->end() &&
           !kLexLess(p, staticNext_->first.first)) {
      const vec2& sr = staticNext_->first.second;
      if (di < dn && kLexLess((*pending)[di].r, sr)) {
        const auto& edge = (*pending)[di++];
        reinsert_.push_back(MakeSweepEdge(p, edge.r, edge.m, seqCounter_++));
      } else if (di < dn && !kLexLess(sr, (*pending)[di].r)) {
        const int64_t m = staticNext_->second + (*pending)[di++].m;
        if (m != 0) reinsert_.push_back(MakeSweepEdge(p, sr, m, seqCounter_++));
        ++staticNext_;
      } else {
        reinsert_.push_back(
            MakeSweepEdge(p, sr, staticNext_->second, seqCounter_++));
        ++staticNext_;
      }
    }
    while (di < dn) {
      const auto& edge = (*pending)[di++];
      reinsert_.push_back(MakeSweepEdge(p, edge.r, edge.m, seqCounter_++));
    }
    const size_t k = reinsert_.size();
    if (k == 2) {
      if (GradientLess(reinsert_[1], reinsert_[0])) {
        std::swap(reinsert_[0], reinsert_[1]);
      }
    } else if (k > 2) {
      std::stable_sort(reinsert_.begin(), reinsert_.end(), GradientLess);
    }
    ReplaceStatusRange(lo, hi);
    // 8.4: test the pairs that just became adjacent. The arrangement is static
    // in winding mode, so no adjacency tests and no constructed points.
    if (mode_ == SweepMode::Arrangement) {
      if (k > 0) {
        TestPair(lo + k - 1, lo + k);
        if (lo > 0) TestPair(lo - 1, lo);
      } else if (removedAny && lo > 0) {
        TestPair(lo - 1, lo);
      }
    }
    if (dirtySizeChanged_) {
      RebuildBlocksFrom(dirtyLo_);
    } else if (dirtyLo_ < dirtyHi_) {
      const size_t bFirst = dirtyLo_ >> kBlockShift;
      const size_t bLast = (dirtyHi_ - 1) >> kBlockShift;
      for (size_t b = bFirst; b <= bLast; ++b) blocks_[b] = BuildBlock(b);
    }
  }

  WindRule rule_;
  SweepMode mode_;
  // Whether the pass sums winding numbers: always in winding mode, and in
  // arrangement mode until the pass splits an edge.
  bool winding_;
  EdgeSum windingOut_;
  // Dynamic crossing-remainder events and the pending edges starting at each
  // point. Each list stays sorted by r so repeated edges merge and the seq
  // order that breaks GradientLess ties does not depend on queuing order.
  std::map<vec2, std::vector<PendingEdge>, LexLess> events_;
  std::vector<SweepEdge> status_;
  std::vector<StatusBlock> blocks_;
  std::vector<SweepEdge> reinsert_;
  EdgeSum out_;
  const PolySet2* static_ = nullptr;
  PolySet2::const_iterator staticNext_;
  uint64_t seqCounter_ = 0;
  size_t dirtyLo_ = 0;
  size_t dirtyHi_ = 0;
  bool dirtySizeChanged_ = false;
};

// Arrangement pass, then winding pass over the resulting true arrangement. If
// the arrangement pass splits no edge, the winding pass would see the same
// events in the same order, so return the arrangement pass's winding output.
// SweepWinding has already merged the input's vertical edges, so that case
// needs no second merge. Otherwise merge coincident vertical edges, which the
// sweep status can't order, before the winding pass.
PolySet2 CollectThenMeasure(const PolySet2& arr, WindRule rule) {
  SweepPass collect(rule, SweepMode::Arrangement);
  collect.ReserveOut(arr.size());
  collect.Run(arr);
  // With assertions enabled, run the winding pass to verify the fast path.
#if !(defined(MANIFOLD_ASSERT) && defined(MANIFOLD_DEBUG))
  if (collect.Unchanged()) return collect.SortedWindingOut();
#endif
  PolySet2 clean = collect.SortedOut();
  MergeVerticals1D(clean);
  SweepPass measure(rule, SweepMode::Winding);
  measure.Run(clean);
  PolySet2 out = measure.SortedOut();
  // Endpoints can differ in the sign of zero. PointIndex gives them the same
  // vertex ID.
  DEBUG_ASSERT(!collect.Unchanged() || collect.SortedWindingOut() == out,
               logicErr,
               "Arrangement pass winding output differs from winding pass");
  return out;
}

// The index of each point in a vector of vertices, appending new points.
// Points equal under ==, including 0 and -0, share the index of the first of
// them. A hash table with linear probing holds the indices.
class PointIndex {
 public:
  explicit PointIndex(std::vector<vec2>& verts) : verts_(verts) {
    size_t size = 16;
    while (size < 2 * verts.size()) size *= 2;
    slots_.assign(size, -1);
    for (int v = 0; v < static_cast<int>(verts.size()); ++v) {
      const size_t s = Find(verts[v]);
      if (slots_[s] < 0) Fill(s, v);
    }
  }

  int Get(const vec2& p) {
    const size_t s = Find(p);
    if (slots_[s] >= 0) return slots_[s];
    const int v = static_cast<int>(verts_.size());
    verts_.push_back(p);
    Fill(s, v);
    return v;
  }

 private:
  // Equal coordinates have equal bits, except 0 and -0.
  static uint64_t Bits(double x) {
    if (x == 0) return 0;
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
  }

  // The slot that holds p's index, or else the empty slot where it belongs.
  size_t Find(const vec2& p) const {
    const size_t mask = slots_.size() - 1;
    size_t s = hash64bit(Bits(p.x) ^ hash64bit(Bits(p.y))) & mask;
    while (slots_[s] >= 0 && !(verts_[slots_[s]] == p)) s = (s + 1) & mask;
    return s;
  }

  // Stores v in empty slot s, and doubles the table once it is half full.
  void Fill(size_t s, int v) {
    slots_[s] = v;
    if (2 * ++count_ <= slots_.size()) return;
    std::vector<int> old(2 * slots_.size(), -1);
    old.swap(slots_);
    for (const int u : old)
      if (u >= 0) slots_[Find(verts_[u])] = u;
  }

  std::vector<vec2>& verts_;
  std::vector<int> slots_;
  size_t count_ = 0;
};

}  // namespace

// Arranges `edges` (referencing `verts`) and returns the retained boundary as
// directed OutEdges under `rule`. `verts` is in/out: the constructed crossing
// vertices the returned edges reference are appended to it.
std::vector<OutEdge> SweepWinding(const std::vector<EdgeM>& edges,
                                  std::vector<vec2>& verts, WindRule rule) {
  PointIndex vertId(verts);

  // Seed the sweep from the input edges as a lex-normalized signed-multiplicity
  // PolySet2 (coincident edges sum, opposite ones cancel). The sweep discovers
  // the exact crossings and applies the 7.6.2 block rule, collapsing dense
  // near-concurrences to a single shared vertex; eps-scale vertex-on-edge
  // incidences are pre-split by the caller.
  PolySet2 arr;
  {
    EdgeSum sum;
    sum.reserve(edges.size());
    for (const auto& e : edges) {
      if (e.v0 == e.v1) continue;
      sum.Add(verts[e.v0], verts[e.v1], e.mult);
    }
    arr = sum.Sorted();
  }
  MergeVerticals1D(arr);

  const PolySet2 out = CollectThenMeasure(arr, rule);

  // Materialize the retained boundary as directed OutEdges. A key stores the
  // lex-min/lex-max endpoints with signed multiplicity: positive runs lo->hi.
  std::vector<OutEdge> result;
  for (const auto& kv : out) {
    const int64_t m = kv.second;
    if (m == 0) continue;
    const int loId = vertId.Get(kv.first.first);
    const int hiId = vertId.Get(kv.first.second);
    const int from = m > 0 ? loId : hiId;
    const int to = m > 0 ? hiId : loId;
    for (int64_t c = 0; c < std::abs(m); ++c) result.push_back({from, to, 1});
  }
  return result;
}

}  // namespace manifold
