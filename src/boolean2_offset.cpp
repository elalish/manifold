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
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "boolean2.h"
#include "collider.h"
#include "manifold/optional_assert.h"
#include "parallel.h"
#include "utils.h"

// Polygon offset backing `CrossSection::Offset`.
namespace manifold {

namespace {

// Upper bound on round-join chords per 360 degrees, so a direct caller passing
// an absurd segment count cannot blow up the vertex count.
constexpr int kMaxRoundJoinSegments = 1 << 15;

// A miter join is squared once 1 + dot(nPrev, nNext) falls below this, which
// bounds a miter point to sqrt(2 / kMinMiterDenom) * |delta| from its vertex.
constexpr double kMinMiterDenom = 2e-12;

struct ScaledDirection {
  vec2 unit = vec2(0, 0);
  double scale = 0;
};

ScaledDirection UnitFromScaled(vec2 v) {
  const double scale = std::max(std::fabs(v.x), std::fabs(v.y));
  if (scale == 0 || !std::isfinite(scale)) return {};
  const vec2 u = v / scale;
  const double len = la::length(u);
  if (len == 0 || !std::isfinite(len)) return {};
  return {u / len, scale};
}

// Outward normal of a directed edge (right-perpendicular, unit length).
// For a CCW polygon, this points away from the interior.
vec2 OutwardNormal(vec2 edge) {
  const ScaledDirection dir = UnitFromScaled(edge);
  // Keep this exact: public CrossSection inputs are regularized before
  // Offset, and a local eps threshold here can erase valid tiny-edge corners.
  if (dir.scale == 0) return vec2(0, 0);
  return vec2(dir.unit.y, -dir.unit.x);
}

vec2 RotateDegrees(vec2 v, double angle) {
  const double c = cosd(angle);
  const double s = sind(angle);
  return vec2(v.x * c - v.y * s, v.x * s + v.y * c);
}

// Append a round (arc) join between the offset endpoints, sweeping the short
// (convex) side from nPrev to nNext on a circle of radius |delta| around V.
// Distributes `segments`-per-360 chords evenly across the corner so no short
// final chord is left; the caller appends startNext. Step direction is
// sign(delta) so inset sweeps the mirror direction.
void AppendRoundJoin(SimplePolygon& out, vec2 V, vec2 nPrev, vec2 nNext,
                     double delta, int segments) {
  const double rotSign = (delta >= 0) ? 1.0 : -1.0;
  const double fullStep = 360.0 / segments;
  const double sweep =
      degrees(math::acos(std::clamp(dot(nPrev, nNext), -1.0, 1.0)));
  const int nSub = std::max(1, static_cast<int>(std::ceil(sweep / fullStep)));
  const double subStep = sweep / nSub;
  for (int i = 1; i < nSub; ++i) {
    out.push_back(V + delta * RotateDegrees(nPrev, rotSign * i * subStep));
  }
}

// Square join: two extra vertices forming a chord tangent to a circle
// of radius |delta| around V at the bisector, capping the corner with a
// flat. Matches Clipper2's `DoSquare`. For a corner with half-angle
// alpha (angle between bisector and either normal), the chord half-
// length is |delta| * tan(alpha/2) = |delta| * (1 - cos alpha) /
// sin alpha; using the more FP-stable form sin / (1 + cos).
void AppendSquareJoin(SimplePolygon& out, vec2 V, vec2 nPrev, vec2 nNext,
                      double delta) {
  vec2 bisector = nPrev + nNext;
  const ScaledDirection bisectorDir = UnitFromScaled(bisector);
  if (bisectorDir.scale == 0) return;  // 180-deg reversal; nothing reasonable
  bisector = bisectorDir.unit;
  const vec2 tangent(-bisector.y, bisector.x);
  // A convex corner can round cosHalf slightly below 0 as it approaches a
  // 180-degree reversal; clamp to 0 so the cap degrades to its limiting
  // half-width (|delta|) instead of vanishing. Exact reversals are handled by
  // the bisectorDir.scale == 0 guard above.
  const double cosHalf = std::max(0.0, dot(bisector, nPrev));
  const double sinHalf = std::sqrt(std::max(0.0, 1.0 - cosHalf * cosHalf));
  const double half = std::fabs(delta) * sinHalf / (1.0 + cosHalf);
  // Signed delta: the cap follows the offset side (outward for delta > 0,
  // inward for inset). Using std::fabs here would mirror the cap to the wrong
  // side for inset, which the Positive union cannot recover.
  const vec2 mid = V + delta * bisector;
  out.push_back(mid - half * tangent);
  out.push_back(mid + half * tangent);
}

// Intersect the two offset edges (prev edge's offset line and next edge's
// offset line) at the vertex V. Returns the miter point. Falls back to V
// + delta * average-normal if lines are parallel.
vec2 MiterPoint(vec2 V, vec2 nPrev, vec2 nNext, double delta) {
  // The two offset lines pass through V + delta*nPrev (perp to ePrev)
  // and V + delta*nNext (perp to eNext). Their intersection lies along
  // the bisector at distance delta / cos(half-angle).
  const double dotN = dot(nPrev, nNext);
  const double denom = 1.0 + dotN;
  if (denom <= 0) {
    // Opposite normals make the miter unbounded. The caller's miter-limit
    // check handles near-opposite normals before this point.
    return V + delta * nPrev;
  }
  // Divide before scaling by delta to match the original per-component order
  // ((sum / denom) * delta), so the linalg rewrite stays numerically identical.
  return V + delta * ((nPrev + nNext) / denom);
}

double ValidMiterLimit(double miterLimit) {
  return std::isfinite(miterLimit) && miterLimit >= 2.0 ? miterLimit : 2.0;
}

// Appends the points of the join at convex corner V. The caller appends the
// offset endpoints V + delta * nPrev before them and V + delta * nNext after
// them, and passes a miterLimit already checked by ValidMiterLimit.
void AppendJoin(SimplePolygon& out, vec2 V, vec2 nPrev, vec2 nNext,
                double delta, JoinType jt, double miterLimit, int segments) {
  switch (jt) {
    case JoinType::Round:
      AppendRoundJoin(out, V, nPrev, nNext, delta, segments);
      break;
    case JoinType::Miter: {
      // miterLen / |delta| = 1 / cos(half_angle) =
      // sqrt(2 / (1 + dot(nPrev, nNext))). The limit
      // miterLen <= miterLimit * |delta| rearranges to
      // dot >= 2 / miterLimit^2 - 1. Comparing on the dot product
      // directly avoids computing the miter point in the
      // clamped case (and avoids FP-fragility of MiterPoint when
      // the denominator (1 + dot) approaches zero - exactly the
      // case where we'd clamp anyway).
      const double dotN = dot(nPrev, nNext);
      const double miterCosThresh = 2.0 / (miterLimit * miterLimit) - 1.0;
      // Equality is allowed by the miter limit. `dotN` comes from rounded
      // unit normals, so use only the baseline unit-scale predicate epsilon
      // to avoid squaring a corner that is exactly on the limit.
      const double miterTieTol = EpsilonFromScale(1.0, /*k_budget=*/0);
      // Near-opposite normals make MiterPoint unbounded (it scales as
      // 1/(1 + dotN)), and the miterLimit gate stops bounding it once
      // 2/miterLimit^2 underflows miterTieTol (i.e. for very large
      // miterLimit). Independently square such degenerate-sharp corners so
      // the emitted coordinate stays bounded by sqrt(2 / kMinMiterDenom) *
      // |delta|, about 1e6 * |delta|: far beyond any meaningful miter, so
      // honest finite limits are unaffected.
      if (dotN + miterTieTol < miterCosThresh || 1.0 + dotN < kMinMiterDenom) {
        AppendSquareJoin(out, V, nPrev, nNext, delta);
      } else {
        out.push_back(MiterPoint(V, nPrev, nNext, delta));
      }
      break;
    }
    case JoinType::Square:
      AppendSquareJoin(out, V, nPrev, nNext, delta);
      break;
    case JoinType::Bevel:
      break;
  }
}

// Offset a single input contour. Positive `delta` inflates the solid
// region (outer CCW rings expand outward; inner CW holes shrink as
// their boundary moves into the hole). Negative `delta` does the
// reverse. Orientation handling falls out automatically from
// OutwardNormal's right-of-edge-direction convention:
//   - CCW outer: right-of-edge = outward of solid.
//   - CW hole:   right-of-edge = into the hole = outward of solid.
// So `V + delta * OutwardNormal` always moves the boundary outward of
// the solid for delta > 0, regardless of ring orientation, and the
// convex/concave decision depends only on `cross * sign(delta)`.
SimplePolygon OffsetContour(const SimplePolygon& contour, double delta,
                            JoinType jt, double miterLimit, int segments,
                            double mergeTol) {
  const int n = static_cast<int>(contour.size());
  if (n < 3 || delta == 0) return contour;
  const double deltaSign = (delta >= 0) ? 1.0 : -1.0;
  miterLimit = ValidMiterLimit(miterLimit);

  // Edge k runs from contour[k] to contour[k + 1]. Rounding error sets the
  // direction of an edge shorter than eps, so give such an edge the bisector
  // of the normals of its nearest edges that are not short.
  Rect box;
  for (const vec2& v : contour) box.Union(v);
  const double shortEps = EpsilonFromScale(box.Scale());
  std::vector<vec2> normals(n);
  std::vector<bool> isShort(n);
  int longEdges = 0;
  for (int k = 0; k < n; ++k) {
    const vec2 e = contour[(k + 1) % n] - contour[k];
    isShort[k] = la::length2(e) <= shortEps * shortEps;
    normals[k] = OutwardNormal(e);
    if (!isShort[k]) ++longEdges;
  }
  if (longEdges > 0 && longEdges < n) {
    for (int k = 0; k < n; ++k) {
      if (!isShort[k]) continue;
      int before = (k + n - 1) % n, after = (k + 1) % n;
      while (isShort[before]) before = (before + n - 1) % n;
      while (isShort[after]) after = (after + 1) % n;
      const ScaledDirection bisector =
          UnitFromScaled(normals[before] + normals[after]);
      normals[k] = bisector.scale != 0 ? bisector.unit : normals[before];
    }
  }

  SimplePolygon out;
  out.reserve(static_cast<size_t>(n) * 2);
  for (int i = 0; i < n; ++i) {
    const vec2 V = contour[i];
    const vec2 P = contour[(i + n - 1) % n];
    const vec2 N = contour[(i + 1) % n];
    const vec2 ePrev = V - P;
    const vec2 eNext = N - V;
    const int prevEdge = (i + n - 1) % n;
    const vec2 nPrev = normals[prevEdge];
    const vec2 nNext = normals[i];
    if (nPrev == vec2(0, 0) || nNext == vec2(0, 0)) continue;
    const vec2 endPrev = V + delta * nPrev;
    const vec2 startNext = V + delta * nNext;
    // Solid's convex/concave at this vertex: cross > 0 is a convex
    // outer corner of the solid regardless of ring orientation (CCW
    // outer left-turn = convex outer; CW hole left-turn = hole's
    // concave indent = solid's convex bulge into the hole). Negative
    // delta flips the offset role (a solid-convex corner becomes a
    // shrinking-corner that needs a miter), hence the `* deltaSign`.
    // Next to a short edge, the vertex positions are too close together to
    // give the direction of the turn, so take it from the normals. Consecutive
    // normals turn by the same angle as their edges.
    const bool besideShort = isShort[prevEdge] || isShort[i];
    const double cross =
        besideShort ? la::cross(nPrev, nNext) : la::cross(ePrev, eNext);
    // Collinearity reuses the canonical CCW predicate, with a scale-derived
    // tolerance from the larger adjacent edge.
    const double eps = EpsilonFromScale(
        std::sqrt(std::max(la::length2(ePrev), la::length2(eNext))));
    const bool straight = besideShort ? nPrev == nNext || nPrev == -nNext
                                      : CCW(P, V, N, eps) == 0;
    if (straight) {
      // Zero cross is either a straight continuation (dot >= 0: nPrev == nNext,
      // so endPrev == startNext - one point suffices) or an antiparallel
      // reversal (dot < 0: nPrev == -nNext, so the offset endpoints are
      // distinct and on opposite sides). Emit both for the reversal to bevel
      // across the spike instead of collapsing it to a single point.
      out.push_back(endPrev);
      if (dot(nPrev, nNext) < 0) out.push_back(startNext);
      continue;
    }
    const bool convex = cross * deltaSign > 0;
    if (!convex) {
      // The two offset edges cross at the miter point, |x| from their offset
      // endpoints along each edge. If the crossing lies within the first half
      // of both adjacent edges, neither neighboring join reaches it, and it
      // is the corner of the offset: one point, no self-intersection to
      // resolve. This keeps insets of dense convex outlines fast.
      //
      // That argument is local. Without V, the ring's crossings are input
      // vertices of the fill, which merges those within its tolerance, so
      // near a collapse or the precision limit a region could vanish or a
      // collapsed one survive; the three-point join keeps both right. So
      // each edge must keep more than 4 * mergeTol between the crossings of
      // its two ends (the factor is a margin, not derived). Crossings on
      // opposite sides of a remainder about one tolerance wide can still
      // merge and erase it.
      const double dotN = dot(nPrev, nNext);
      if (!besideShort && dotN > -0.999) {
        const double x =
            std::fabs(delta * la::cross(nPrev, nNext) / (1 + dotN));
        const double room = 2 * x + 4 * mergeTol;
        if (room * room < la::length2(ePrev) &&
            room * room < la::length2(eNext)) {
          out.push_back(MiterPoint(V, nPrev, nNext, delta));
          continue;
        }
      }
      // Otherwise: concave joins intentionally leave a self-intersection that
      // the final Positive union resolves, keeping the correct corner fill
      // (matching Clipper2's offset cleanup). Emit V between endPrev and
      // startNext, as Clipper2 does: the chord endPrev-startNext alone can
      // cross the join of a corner closer than |delta| and leave a region of
      // winding 0 (a hole in a dilation, an island in an inset). Here always
      // emit V: keeping the chord but dropping V (as older Clipper2 did at
      // nearly straight corners) brings those regions back.
      out.push_back(endPrev);
      out.push_back(V);
      out.push_back(startNext);
      continue;
    }
    // Convex corner: apply the join. Round and Bevel joins connect endPrev to
    // startNext, so they need both. A Miter or Square join starts on the
    // previous offset edge and ends on the next one, and the neighboring
    // vertices' points lie on those edges too, so endPrev and startNext would
    // only add collinear points. Keep them only when the join emits no points
    // (a Square join at an exact reversal).
    if (jt == JoinType::Round || jt == JoinType::Bevel) {
      out.push_back(endPrev);
      AppendJoin(out, V, nPrev, nNext, delta, jt, miterLimit, segments);
      out.push_back(startNext);
      continue;
    }
    const size_t joinStart = out.size();
    AppendJoin(out, V, nPrev, nNext, delta, jt, miterLimit, segments);
    if (out.size() == joinStart) {
      out.push_back(endPrev);
      out.push_back(startNext);
    }
  }
  return out;
}

// True when the offset erases the region `contour` bounds (an outer under
// inset or a hole under dilation): the region fits within the narrower side
// of its bounding box, so |delta| of at least half that side leaves nothing.
// The fill rule removes such a contour too. Skipping it saves that work and
// keeps its coordinates out of the fill's tolerance.
bool CollapsesUnderOffset(const SimplePolygon& contour, double delta) {
  // The ring contracts when its orientation (CCW outer, CW hole) opposes the
  // offset direction. A zero-area ring has no orientation; leave it to
  // OffsetContour.
  const double area = SignedArea(contour);
  if (area == 0 || (area > 0) == (delta > 0)) return false;
  Rect box;
  for (const vec2& v : contour) box.Union(v);
  const vec2 size = box.Size();
  return 2 * std::fabs(delta) >= std::min(size.x, size.y);
}

}  // namespace

// Public Offset API. `delta` is the offset distance (positive = inflate,
// negative = inset). `miterLimit` is relative to |delta|. `quality` sets the
// chord count per 360 degrees of Round join for radius |delta|.
//
// Each input contour produces one offset ring, or none if the offset erases
// it, then all rings are regularized with Positive/Add filling. Joins add no
// collinear vertices. Collinear input vertices keep their offset copies,
// consistent with Manifold's tolerance model, and the caller can remove them
// with `Simplify`; Clipper2 removes them during the offset.
Polygons Offset(const Polygons& in, double delta, JoinType jt,
                double miterLimit, const CircularQuality& quality) {
  // Reject NaN/Inf delta and input coordinates.
  if (!std::isfinite(delta)) return {};
  for (const auto& ring : in) {
    for (const auto& v : ring) {
      if (!la::all(la::isfinite(v))) return {};
    }
  }
  if (delta == 0 || in.empty()) return in;
  // Resolve the round-join segment count once, clamped so a caller cannot blow
  // up the vertex count.
  const int segments =
      std::min(std::max(quality.SegmentsFor(std::fabs(delta)), 3),
               kMaxRoundJoinSegments);
  // Contours the offset erases are skipped and stay out of the tolerance.
  std::vector<const SimplePolygon*> kept;
  kept.reserve(in.size());
  Rect box;
  for (const auto& ring : in) {
    if (ring.size() < 3 || CollapsesUnderOffset(ring, delta)) continue;
    kept.push_back(&ring);
    for (const auto& v : ring) box.Union(v);
  }
  if (kept.empty()) return {};
  // A bound on the fill's merge tolerance, known before offsetting: no offset
  // vertex lies farther than `reach` from the box of the contours that are
  // offset. If the bound is not finite, no concave join ends at its crossing.
  const double maxMiter =
      std::min(ValidMiterLimit(miterLimit), std::sqrt(2 / kMinMiterDenom));
  const double reach =
      std::fabs(delta) * (jt == JoinType::Miter    ? maxMiter
                          : jt == JoinType::Square ? std::sqrt(2.0)
                                                   : 1.0);
  const double scale = box.Scale() + reach;
  const double mergeTol = std::isfinite(scale)
                              ? EpsilonFromScale(scale)
                              : std::numeric_limits<double>::infinity();
  Polygons offsetRings;
  offsetRings.reserve(kept.size());
  for (const SimplePolygon* ring : kept) {
    auto off = OffsetContour(*ring, delta, jt, miterLimit, segments, mergeTol);
    if (off.size() >= 3) offsetRings.push_back(std::move(off));
  }
  if (offsetRings.empty()) return {};
  const double eps = InferEps(offsetRings, {});
  // Resolve self-intersecting offset rings (e.g. when delta exceeds a
  // thin feature's half-width and the offset pinches itself into multiple
  // loops). CrossSection storage is normal-oriented before reaching Offset,
  // so Positive/Add cleanup keeps the filled side for both dilation and inset.
  // This is fill-rule application at machine eps, not tolerance decimation -
  // the caller can Simplify the result if it wants collinear verts removed.
  return ApplyFillRule(offsetRings, eps, WindRule::Add);
}

// ===== Containment decompose =====
// Standalone polygon utilities used by `CrossSection::Decompose`
// (containment grouping). Not part of the boolean-overlap algorithm
// pipeline; operates on already-regularized Positive `Polygons`.

namespace {

bool PointOnSegment(vec2 p, vec2 a, vec2 b, double eps) {
  // Cheap bounding-box reject first; CCW (the colinearity test) is costlier.
  if (p.x < std::min(a.x, b.x) - eps || p.x > std::max(a.x, b.x) + eps ||
      p.y < std::min(a.y, b.y) - eps || p.y > std::max(a.y, b.y) + eps) {
    return false;
  }
  return CCW(a, b, p, eps) == 0;
}

// Standard ray-cast point-in-polygon: cast +x ray from `p`, count
// crossings of `ring`'s edges. Returns +1 when `p` is inside `ring`, -1 when
// it is outside, and 0 when it is within `eps` (`ring`'s scale-derived
// tolerance) of the boundary.
int PointInRing(vec2 p, const SimplePolygon& ring, double eps) {
  bool inside = false;
  const int n = static_cast<int>(ring.size());
  for (int i = 0, j = n - 1; i < n; j = i++) {
    const vec2 a = ring[i], b = ring[j];
    if (PointOnSegment(p, a, b, eps)) return 0;
    if (((a.y > p.y) != (b.y > p.y)) &&
        (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x)) {
      inside = !inside;
    }
  }
  return inside ? 1 : -1;
}

// Half the larger bbox extent: the length scale feeding EpsilonFromScale.
// This is a SIZE scale (extent), deliberately not Rect::Scale() (which is the
// max absolute coordinate); the two diverge for rings far from the origin.
double BoxScale(const Rect& box) {
  const vec2 size = box.Size();
  return 0.5 * la::maxelem(size);
}

struct RingInfo {
  Rect box;     // bbox
  double area;  // signed; CCW > 0, CW (hole) < 0
  double eps;   // scale-derived tolerance, EpsilonFromScale(BoxScale(box))
};

RingInfo Summarize(const SimplePolygon& ring) {
  RingInfo r;
  for (const vec2& v : ring) r.box.Union(v);
  r.area = SignedArea(ring);
  r.eps = EpsilonFromScale(BoxScale(r.box));
  return r;
}

// Tolerant bbox containment prefilter: is a's box inside b's box, inflated by
// b's epsilon? Uses the same eps as the later ring test so it is never
// stricter than that test.
bool BoxInside(const RingInfo& a, const RingInfo& b) {
  const double eps = b.eps;
  return la::all(la::gequal(a.box.min, b.box.min - vec2(eps))) &&
         la::all(la::lequal(a.box.max, b.box.max + vec2(eps)));
}

// Is ring `a` inside ring `b`? Regularized rings never cross, so this returns
// the result for the first vertex of `a` that is not on b's boundary. It skips
// boundary vertices because boolean output can contain a hole that touches its
// outer ring at a vertex, and that hole still belongs to the outer component.
// If every vertex of `a` is on b's boundary, `a` counts as inside.
bool RingInside(const SimplePolygon& a, const SimplePolygon& b, double bEps) {
  for (const vec2& p : a) {
    const int side = PointInRing(p, b, bEps);
    if (side != 0) return side > 0;
  }
  return true;
}

}  // namespace

// Decompose regularized simple loops into outer-ring components with their
// directly contained holes.
std::vector<Polygons> DecomposeByContainment(const Polygons& polys) {
  std::vector<int> src;  // index into polys of each kept ring
  std::vector<RingInfo> info;
  src.reserve(polys.size());
  info.reserve(polys.size());
  for (size_t i = 0; i < polys.size(); ++i) {
    const SimplePolygon& r = polys[i];
    if (r.size() < 3) continue;  // sub-3 rings bound no area
    RingInfo ri = Summarize(r);
    // Drop near-zero-area (collinear/sliver) rings before they leak as
    // degenerate hole contours. Area is length^2, so the threshold is
    // length * epsilon (scale-consistent), matching the CrossSection
    // area-drop idiom rather than comparing an area against a length eps.
    const vec2 size = ri.box.Size();
    if (std::fabs(ri.area) <= la::maxelem(size) * ri.eps) continue;
    src.push_back(static_cast<int>(i));
    info.push_back(ri);
  }
  const int n = static_cast<int>(src.size());
  if (n == 0) return {};
  auto ring = [&](int i) -> const SimplePolygon& { return polys[src[i]]; };

  // Each positive (outer) ring starts a component, even one nested in another
  // outer ring in raw input. Each hole joins the component of the smallest
  // outer ring that contains it, or the lowest-index one among equal areas.
  std::vector<int> outers, holes;
  for (int i = 0; i < n; ++i) (info[i].area > 0 ? outers : holes).push_back(i);
  std::stable_sort(outers.begin(), outers.end(),
                   [&](int a, int b) { return info[a].area < info[b].area; });
  std::vector<int> outerOf(n, -1);
  auto consider = [&](int h, int o) {
    const int best = outerOf[h];
    if (best >= 0 && (info[o].area > info[best].area ||
                      (info[o].area == info[best].area && o > best)))
      return;
    if (BoxInside(info[h], info[o]) &&
        RingInside(ring(h), ring(o), info[o].eps))
      outerOf[h] = o;
  };

  // An outer ring can contain a hole only if its epsilon-expanded box contains
  // the hole's lower-left corner.
  const int numOuters = static_cast<int>(outers.size());
  bool indexed = false;
  if (n >= 256 && !holes.empty()) {
    Vec<Box> boxes(numOuters);
    Box bounds;
    vec2 overlapMin(-std::numeric_limits<double>::infinity());
    vec2 overlapMax(std::numeric_limits<double>::infinity());
    bool finite = true;
    for (int k = 0; k < numOuters; ++k) {
      const RingInfo& oi = info[outers[k]];
      const vec2 low = oi.box.min - vec2(oi.eps);
      const vec2 high = oi.box.max + vec2(oi.eps);
      boxes[k] = Box(vec3(low, 0), vec3(high, 0));
      finite &= boxes[k].IsFinite();
      bounds = bounds.Union(boxes[k]);
      overlapMin = la::max(overlapMin, low);
      overlapMax = la::min(overlapMax, high);
    }
    // Non-finite expanded bounds or extents cannot be safely Morton-coded.
    // If all boxes share a point (deeply nested rings, or a single outer
    // ring), a tree can't rule out any candidates, so use the scan.
    if (finite && la::all(la::isfinite(bounds.Size())) &&
        (overlapMin.x > overlapMax.x || overlapMin.y > overlapMax.y) &&
        bounds.Size().x > 0 && bounds.Size().y > 0) {
      bounds.max.z = 1;
      std::vector<int> order(numOuters);
      std::iota(order.begin(), order.end(), 0);
      Vec<uint32_t> codes(numOuters);
      for (int k = 0; k < numOuters; ++k)
        codes[k] = Collider::MortonCode(boxes[k].min * 0.5 + boxes[k].max * 0.5,
                                        bounds);
      manifold::radix_sort(order.begin(), order.end(),
                           [&codes](int idx) { return codes[idx]; });
      Vec<Box> leaves(numOuters);
      Vec<uint32_t> sortedCodes(numOuters);
      for (int k = 0; k < numOuters; ++k) {
        leaves[k] = boxes[order[k]];
        sortedCodes[k] = codes[order[k]];
      }
      const Collider tree(leaves, sortedCodes);
      auto record = [&](int q, int leaf) {
        consider(holes[q], outers[order[leaf]]);
      };
      auto recorder = MakeSimpleRecorder(record);
      tree.Collisions(
          recorder, [&](int q) { return vec3(info[holes[q]].box.min, 0); },
          static_cast<int>(holes.size()), false);
      indexed = true;
    }
  }
  if (!indexed) {
    // `outers` is sorted by area, so the first match is the smallest.
    for (const int h : holes)
      for (const int o : outers) consider(h, o);
  }

  // Only invalid input has a hole that no outer ring contains. Decompose drops
  // such a hole, because a lone hole is not a valid CrossSection.
  std::vector<int> compOf(n, -1);
  std::vector<Polygons> components;
  for (int i = 0; i < n; ++i) {
    if (info[i].area <= 0) continue;
    compOf[i] = static_cast<int>(components.size());
    components.push_back({ring(i)});
  }
  for (int i = 0; i < n; ++i) {
    if (info[i].area > 0 || outerOf[i] < 0) continue;
    components[compOf[outerOf[i]]].push_back(ring(i));
  }
  return components;
}

}  // namespace manifold
