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
#include <optional>
#include <vector>

#include "boolean2.h"
#include "collider.h"
#include "manifold/optional_assert.h"
#include "utils.h"

// Polygon offset backing `CrossSection::Offset`.
namespace manifold {

namespace {

// Upper bound on round-join chords per 360 degrees, so a direct caller passing
// an absurd segment count cannot blow up the vertex count.
constexpr int kMaxRoundJoinSegments = 1 << 15;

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
      degrees(std::acos(std::clamp(dot(nPrev, nNext), -1.0, 1.0)));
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
      // |delta|; 2e-12 caps it at ~1e6 * |delta|, far beyond any meaningful
      // miter, so honest finite limits are unaffected.
      constexpr double kMinMiterDenom = 2e-12;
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
                            JoinType jt, double miterLimit, int segments) {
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
      // Concave joins intentionally leave a self-intersection that the final
      // Positive union resolves, keeping the correct corner fill (matching
      // Clipper2's offset cleanup). endPrev and startNext suffice; the original
      // vertex V is redundant - the union fills the same region with or without
      // it, V only changes the corner's winding multiplicity. That holds only
      // because Offset skips contours that collapse entirely (see
      // CollapsesUnderOffset); Clipper2 emits V, which also removes those.
      out.push_back(endPrev);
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
//
// The fill rule cannot drop such a contour by itself. The offset edge normals
// turn once around the ring, so once |delta| exceeds about the contour's
// circumradius, the offset ring is a loop of radius ~|delta| with the original
// orientation, and Positive fill keeps it as a phantom island or hole. Smaller
// over-insets self-intersect and cancel, except on near-circles, whose
// circumradius is their inradius. Since the circumradius is at least half the
// narrower box side, this check fires first. Emitting the original vertex at
// concave joins, as Clipper2 does, gives the same results but is slower.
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
  Polygons offsetRings;
  offsetRings.reserve(in.size());
  for (const auto& ring : in) {
    if (ring.size() < 3 || CollapsesUnderOffset(ring, delta)) continue;
    auto off = OffsetContour(ring, delta, jt, miterLimit, segments);
    if (off.size() >= 3) offsetRings.push_back(std::move(off));
  }
  if (offsetRings.empty()) return {};
  const double eps = InferEps(offsetRings, {});
  // Resolve self-intersecting offset rings (e.g. when delta exceeds a
  // thin feature's half-width and the offset pinches itself into multiple
  // loops). CrossSection storage is normal-oriented before reaching Offset,
  // so Positive/Add cleanup keeps the filled side for both dilation and inset
  // once erased contours are skipped.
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
// crossings of `ring`'s edges. Returns true when `p` is inside `ring`
// or on its boundary. Boundary inclusion matters for containment
// grouping: boolean output can contain a hole ring touching its outer
// ring at a vertex, and that hole still belongs to the outer component.
// `eps` is `ring`'s scale-derived tolerance, hoisted in by the caller so it
// is computed once per ring rather than once per query point.
bool PointInRing(vec2 p, const SimplePolygon& ring, double eps,
                 bool includeBoundary = true) {
  bool inside = false;
  const int n = static_cast<int>(ring.size());
  for (int i = 0, j = n - 1; i < n; j = i++) {
    const vec2 a = ring[i], b = ring[j];
    if (PointOnSegment(p, a, b, eps)) return includeBoundary;
    if (((a.y > p.y) != (b.y > p.y)) &&
        (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x)) {
      inside = !inside;
    }
  }
  return inside;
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
  std::optional<bool> convex;
};

bool StrictlyConvex(const SimplePolygon& ring, double area) {
  const double orientation = area > 0 ? 1.0 : -1.0;
  const double turnEps = EpsilonFromScale(1.0, /*k_budget=*/0);
  vec2 prev = UnitFromScaled(ring.front() - ring.back()).unit;
  for (size_t i = 0; i < ring.size(); ++i) {
    const vec2 next =
        UnitFromScaled(ring[(i + 1) % ring.size()] - ring[i]).unit;
    // Normalized edges avoid squaring the coordinate scale. Collinear or
    // numerically ambiguous turns use the general containment test.
    if (orientation * CCW(vec2(0.0), prev, next, turnEps) <= 0) return false;
    prev = next;
  }
  return true;
}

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

bool RingInside(const SimplePolygon& a, const RingInfo& aInfo,
                const SimplePolygon& b, RingInfo& bInfo) {
  // A convex ring containing all four box corners contains every point in
  // the box. Require strict interior corners so boundary tolerances cannot
  // make this shortcut more permissive than testing the original vertices.
  if (a.size() > 4 && !bInfo.convex.has_value())
    bInfo.convex = StrictlyConvex(b, bInfo.area);
  if (a.size() > 4 && *bInfo.convex) {
    const vec2 low = aInfo.box.min, high = aInfo.box.max;
    if (PointInRing(low, b, bInfo.eps, false) &&
        PointInRing(high, b, bInfo.eps, false) &&
        PointInRing(vec2(low.x, high.y), b, bInfo.eps, false) &&
        PointInRing(vec2(high.x, low.y), b, bInfo.eps, false))
      return true;
  }
  return std::all_of(a.begin(), a.end(), [&](const vec2& p) {
    return PointInRing(p, b, bInfo.eps);
  });
}

}  // namespace

// Decompose regularized simple loops into outer-ring components with their
// directly contained holes.
std::vector<Polygons> DecomposeByContainment(const Polygons& polys) {
  Polygons rings;
  std::vector<RingInfo> info;
  rings.reserve(polys.size());
  info.reserve(polys.size());
  for (const auto& r : polys) {
    if (r.size() < 3) continue;  // sub-3 rings bound no area
    RingInfo ri = Summarize(r);
    // Drop near-zero-area (collinear/sliver) rings before they leak as
    // degenerate hole contours. Area is length^2, so the threshold is
    // length * epsilon (scale-consistent), matching the CrossSection
    // area-drop idiom rather than comparing an area against a length eps.
    const vec2 size = ri.box.Size();
    if (std::fabs(ri.area) <= la::maxelem(size) * ri.eps) continue;
    rings.push_back(r);
    info.push_back(ri);
  }
  const int n = static_cast<int>(rings.size());
  if (n == 0) return {};

  // For each ring, find its smallest-area containing parent. A possible
  // parent's epsilon-expanded box must contain the child's lower-left corner.
  // Index that necessary condition for large collections, while retaining the
  // exact box and ring predicates below as the authority on containment.
  std::vector<int> parent(n, -1);
  auto consider = [&](int i, int j, double& bestParentArea) {
    if (i == j || !BoxInside(info[i], info[j])) return;
    if (!RingInside(rings[i], info[i], rings[j], info[j])) return;
    const double area = std::fabs(info[j].area);
    // Tree traversal need not follow input order. Preserve the original
    // lowest-index choice when multiple containing rings have equal area.
    if (area < bestParentArea || (area == bestParentArea && j < parent[i])) {
      bestParentArea = area;
      parent[i] = j;
    }
  };
  bool indexed = false;
  if (n >= 256) {
    Vec<Box> boxes(n);
    Box bounds;
    vec2 overlapMin(-std::numeric_limits<double>::infinity());
    vec2 overlapMax(std::numeric_limits<double>::infinity());
    bool finite = true;
    for (int i = 0; i < n; ++i) {
      const vec2 low = info[i].box.min - vec2(info[i].eps);
      const vec2 high = info[i].box.max + vec2(info[i].eps);
      boxes[i] = Box(vec3(low, 0), vec3(high, 0));
      finite &= boxes[i].IsFinite();
      bounds = bounds.Union(boxes[i]);
      overlapMin = la::max(overlapMin, low);
      overlapMax = la::min(overlapMax, high);
    }
    // Non-finite expanded bounds or extents cannot be safely Morton-coded.
    // When all boxes share a point (e.g. deeply nested rings), retain the scan
    // instead of paying for a tree that offers little spatial separation.
    if (finite && la::all(la::isfinite(bounds.Size())) &&
        (overlapMin.x > overlapMax.x || overlapMin.y > overlapMax.y) &&
        bounds.Size().x > 0 && bounds.Size().y > 0) {
      bounds.max.z = 1;
      std::vector<int> order(n);
      std::iota(order.begin(), order.end(), 0);
      Vec<uint32_t> codes(n);
      for (int i = 0; i < n; ++i)
        codes[i] = Collider::MortonCode(boxes[i].min * 0.5 + boxes[i].max * 0.5,
                                        bounds);
      std::stable_sort(order.begin(), order.end(),
                       [&](int a, int b) { return codes[a] < codes[b]; });
      Vec<Box> leaves(n);
      Vec<uint32_t> sortedCodes(n);
      for (int i = 0; i < n; ++i) {
        leaves[i] = boxes[order[i]];
        sortedCodes[i] = codes[order[i]];
      }
      const Collider tree(leaves, sortedCodes);
      std::vector<double> bestArea(n, std::numeric_limits<double>::infinity());
      auto record = [&](int i, int leaf) {
        consider(i, order[leaf], bestArea[i]);
      };
      auto recorder = MakeSimpleRecorder(record);
      tree.Collisions(
          recorder, [&](int i) { return vec3(info[i].box.min, 0); }, n, false);
      indexed = true;
    }
  }
  if (!indexed) {
    for (int i = 0; i < n; ++i) {
      double bestArea = std::numeric_limits<double>::infinity();
      for (int j = 0; j < n; ++j) consider(i, j, bestArea);
    }
  }
  // Every positive ring seeds a component, regardless of its parent's sign.
  // For regularized Positive input a positive ring never nests directly in
  // another positive ring, so this is the ordinary even-odd nesting; for raw
  // input it makes positive-in-positive a deliberate double-region rather than
  // a silent area drop.
  std::vector<int> compOf(n, -1);
  std::vector<Polygons> components;
  for (int i = 0; i < n; ++i) {
    if (info[i].area <= 0) continue;
    compOf[i] = static_cast<int>(components.size());
    components.emplace_back();
    components.back().push_back(rings[i]);
  }
  // Hole rings attach to the component of their nearest positive ancestor.
  for (int i = 0; i < n; ++i) {
    if (info[i].area > 0) continue;  // skip outers
    int p = parent[i];
    // Walk up until we find a positive ring; that's the containing component.
    // Bounded by the ring count in case a malformed parent chain loops.
    for (int hops = 0; p >= 0 && info[p].area < 0 && hops <= n; ++hops) {
      p = parent[p];
    }
    if (p < 0 || compOf[p] < 0) continue;  // orphan hole; drop
    components[compOf[p]].push_back(rings[i]);
  }
  // Seeding every positive ring above leaves none without a component.
  for (int i = 0; i < n; ++i) {
    DEBUG_ASSERT(info[i].area <= 0 || compOf[i] >= 0, logicErr,
                 "positive ring left without a component");
  }
  return components;
}

}  // namespace manifold
