// Copyright 2023 The Manifold Authors.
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

#include "manifold/cross_section.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <queue>

#include "boolean2.h"
#include "collider.h"
#include "manifold/optional_assert.h"
#include "parallel.h"
#include "svd.h"
#include "utils.h"

// CrossSection implementation. Public methods route through `boolean2/` for
// polygon boolean operations, containment grouping, offsets, and polygon
// utilities.
using namespace manifold;

namespace manifold {
struct PathImpl {
  PathImpl(Polygons paths) : paths_(std::move(paths)) {}
  operator const Polygons&() const { return paths_; }
  const Polygons paths_;
};
}  // namespace manifold

namespace {

bool AllFinite(const mat2x3& m) {
  for (const int c : {0, 1, 2}) {
    if (!la::all(la::isfinite(m[c]))) return false;
  }
  return true;
}

// Signed crossings of the ray from p towards +x.
int PointWinding(vec2 p, const SimplePolygon& path) {
  int winding = 0;
  if (path.empty()) return winding;
  vec2 a = path.back();
  for (const vec2& b : path) {
    if (a.y <= p.y && b.y > p.y && la::cross(b - a, p - a) > 0) ++winding;
    if (b.y <= p.y && a.y > p.y && la::cross(b - a, p - a) < 0) --winding;
    a = b;
  }
  return winding;
}

int PointWinding(vec2 p, const Polygons& paths) {
  int winding = 0;
  for (const auto& path : paths) winding += PointWinding(p, path);
  return winding;
}

Polygons TransformPolygons(const Polygons& paths, const mat2x3& transform) {
  // Only the determinant's sign is needed. Compare its two products with a
  // common exponent so tiny scales cannot underflow to zero and large shears
  // cannot produce inf - inf. Each mantissa product stays in [-1, 1].
  int ax, ay, bx, by;
  const double ad =
      std::frexp(transform[0].x, &ax) * std::frexp(transform[1].y, &by);
  const double bc =
      std::frexp(transform[0].y, &ay) * std::frexp(transform[1].x, &bx);
  const int exponent = std::max(ax + by, ay + bx);
  const bool invert = ad == 0.0 || bc == 0.0
                          ? ad < bc
                          : std::ldexp(ad, ax + by - exponent) <
                                std::ldexp(bc, ay + bx - exponent);
  Polygons out;
  out.reserve(paths.size());
  for (const auto& path : paths) {
    const size_t size = path.size();
    SimplePolygon transformed(size);
    for (size_t i = 0; i < size; ++i) {
      const size_t index = invert ? size - 1 - i : i;
      transformed[index] = transform * vec3(path[i].x, path[i].y, 1.0);
    }
    out.push_back(std::move(transformed));
  }
  return out;
}

std::shared_ptr<const PathImpl> shared_paths(Polygons paths) {
  return std::make_shared<const PathImpl>(std::move(paths));
}

std::shared_ptr<const PathImpl> shared_path(SimplePolygon path) {
  Polygons paths;
  // An initializer_list would make its element const and copy the vertices.
  paths.push_back(std::move(path));
  return shared_paths(std::move(paths));
}

void HullBacktrack(const vec2& point, std::vector<vec2>& stack) {
  size_t size = stack.size();
  while (size >= 2 &&
         CCW(stack[size - 2], stack[size - 1], point, 0.0) <= 0.0) {
    stack.pop_back();
    size = stack.size();
  }
}

SimplePolygon HullImpl(SimplePolygon& points) {
  if (points.size() < 3) return {};
  for (const vec2& p : points) {
    if (!la::all(la::isfinite(p))) return {};
  }
  manifold::stable_sort(points.begin(), points.end(), [](vec2 a, vec2 b) {
    if (a.x == b.x) return a.y < b.y;
    return a.x < b.x;
  });

  std::vector<vec2> lower;
  for (const vec2& point : points) {
    HullBacktrack(point, lower);
    lower.push_back(point);
  }

  std::vector<vec2> upper;
  for (auto it = points.rbegin(); it != points.rend(); ++it) {
    HullBacktrack(*it, upper);
    upper.push_back(*it);
  }

  upper.pop_back();
  lower.pop_back();

  SimplePolygon path;
  path.reserve(lower.size() + upper.size());
  for (const vec2& point : lower) path.push_back(point);
  for (const vec2& point : upper) path.push_back(point);
  return path;
}

// Drop the vertex closest to the line through its current neighbors, repeating
// while under tol (Clipper2 SimplifyPaths semantics). Re-checking current, not
// original, neighbors each step is what keeps a curve from collapsing. A
// min-heap over (deviation, index) with stamp-based lazy invalidation makes
// each removal re-key only the two neighbors, so the pass is O(n log n).
// Exactly-tied deviations remove the lowest original index first.
SimplePolygon SimplifyRing(const SimplePolygon& ring, double tol,
                           double scale) {
  const int n = static_cast<int>(ring.size());
  if (n <= 3) return ring;
  // The squared cross product below has fourth-power units. Work in a safe
  // exponent range for very small/large contours, scaling the tolerance by
  // the same exact power of two. Keep ordinary-scale arithmetic unchanged so
  // tied deviations retain their deterministic vertex-removal order.
  int exponent;
  std::frexp(scale, &exponent);
  const int shift = exponent < -200 || exponent > 200 ? -exponent : 0;
  const double scaledTol = std::ldexp(tol, shift);
  const double tol2 = scaledTol * scaledTol;

  auto deviation2 = [&](int p, int i, int nx) {
    const vec2 P = ring[p];
    const vec2 N = ring[nx];
    vec2 pn = N - P;
    vec2 delta = ring[i] - P;
    if (shift != 0) {
      pn = {std::ldexp(pn.x, shift), std::ldexp(pn.y, shift)};
      delta = {std::ldexp(delta.x, shift), std::ldexp(delta.y, shift)};
    }
    const double pnLen2 = la::dot(pn, pn);
    const double cross = la::cross(delta, pn);
    return pnLen2 > 0.0 ? cross * cross / pnLen2 : 0.0;
  };

  // Without an initial removal, no neighbors can change. Avoid constructing
  // the linked indices and heap when the requested tolerance keeps the ring.
  bool needsRemoval = false;
  for (int i = 0; i < n; ++i) {
    if (!(deviation2((i + n - 1) % n, i, (i + 1) % n) >= tol2)) {
      needsRemoval = true;
      break;
    }
  }
  if (!needsRemoval) return ring;

  std::vector<int> prev(n), next(n), stamp(n, 0);
  std::vector<char> alive(n, 1);
  for (int i = 0; i < n; ++i) {
    prev[i] = (i + n - 1) % n;
    next[i] = (i + 1) % n;
  }

  struct Entry {
    double d2;
    int stamp;
    int idx;
  };
  auto worse = [](const Entry& a, const Entry& b) {
    return a.d2 > b.d2 || (a.d2 == b.d2 && a.idx > b.idx);
  };
  std::vector<Entry> entries;
  entries.reserve(n);
  for (int i = 0; i < n; ++i)
    entries.push_back({deviation2(prev[i], i, next[i]), 0, i});
  // Heapify the initial entries in linear time; later removals still update
  // only the two neighboring vertices.
  std::priority_queue<Entry, std::vector<Entry>, decltype(worse)> heap(
      worse, std::move(entries));

  int numAlive = n;
  while (numAlive > 3 && !heap.empty()) {
    const Entry top = heap.top();
    heap.pop();
    // Each live vertex always has exactly one current-stamp entry, so the
    // first non-stale pop is the true global minimum.
    if (!alive[top.idx] || top.stamp != stamp[top.idx]) continue;
    if (top.d2 >= tol2) break;  // every vertex deviates by >= tol
    alive[top.idx] = 0;
    --numAlive;
    const int p = prev[top.idx];
    const int nx = next[top.idx];
    next[p] = nx;
    prev[nx] = p;
    for (const int j : {p, nx}) {
      ++stamp[j];
      heap.push({deviation2(prev[j], j, next[j]), stamp[j], j});
    }
  }

  SimplePolygon out;
  out.reserve(numAlive);
  for (int i = 0; i < n; ++i) {
    if (alive[i]) out.push_back(ring[i]);
  }
  return out;
}

}  // namespace

namespace manifold {

/**
 * The default constructor is an empty cross-section (containing no contours).
 */
CrossSection::CrossSection() : paths_(shared_paths({})) {}

CrossSection::~CrossSection() = default;

// Explicit move ops keep `other.pathsMutex_` intact so a subsequent copy-
// or move-assign into the moved-from object can still lock it.
CrossSection::CrossSection(CrossSection&& other) noexcept {
  std::lock_guard<std::mutex> lock(other.pathsMutex_);
  paths_ = std::move(other.paths_);
  transform_ = other.transform_;
}

CrossSection& CrossSection::operator=(CrossSection&& other) noexcept {
  if (this == &other) return *this;
  std::scoped_lock lock(pathsMutex_, other.pathsMutex_);
  paths_ = std::move(other.paths_);
  transform_ = other.transform_;
  return *this;
}

/**
 * The copy constructor avoids copying the underlying paths vector (sharing
 * with its parent via shared_ptr), however subsequent transformations, and
 * their application will not be shared. It is generally recommended to avoid
 * this, opting instead to simply create CrossSections with the available
 * const methods.
 */
CrossSection::CrossSection(const CrossSection& other) {
  std::lock_guard<std::mutex> lock(other.pathsMutex_);
  paths_ = other.paths_;
  transform_ = other.transform_;
}

CrossSection& CrossSection::operator=(const CrossSection& other) {
  if (this == &other) return *this;
  std::scoped_lock lock(pathsMutex_, other.pathsMutex_);
  paths_ = other.paths_;
  transform_ = other.transform_;
  return *this;
}

CrossSection::CrossSection(std::shared_ptr<const PathImpl> paths)
    : paths_(std::move(paths)) {}

/**
 * Create a 2d cross-section from a single contour. A boolean union operation
 * is performed to ensure the resulting CrossSection is free of
 * self-intersections.
 *
 * @param contour A closed path outlining the desired cross-section.
 */
CrossSection::CrossSection(const SimplePolygon& contour)
    : CrossSection(Polygons{contour}) {}

/**
 * Create a 2d cross-section from a set of contours (complex polygons). A
 * boolean union operation (with the Positive filling rule) is performed to
 * combine overlapping polygons and ensure the resulting CrossSection is free
 * of intersections.
 *
 * @param contours A set of closed paths describing zero or more complex
 * polygons.
 */
CrossSection::CrossSection(const Polygons& contours) {
  const double eps = InferEps(contours, {});
  paths_ = shared_paths(ApplyFillRule(contours, eps, WindRule::Add));
}

/**
 * Create a 2d cross-section from a single contour, reading it by the even-odd
 * rule rather than the positive rule the constructors use. See
 * CrossSection::EvenOdd(const Polygons&).
 *
 * @param contour A closed path outlining the desired cross-section.
 */
CrossSection CrossSection::EvenOdd(const SimplePolygon& contour) {
  return EvenOdd(Polygons{contour});
}

/**
 * Create a 2d cross-section from a set of contours, reading them by the
 * even-odd rule: a sub-region is filled when its winding number is odd, so
 * overlapping an odd number of contours fills and overlapping an even number
 * leaves a hole. The constructors instead use the positive rule (filled where
 * the winding number is greater than zero), which ignores contour count and
 * only cares about direction. Use this to take input authored for an even-odd
 * tool such as OpenSCAD.
 *
 * The rule only decides how these contours are read. The result is regularized
 * and normal-oriented like any other CrossSection, so every later operation
 * behaves the same. Note that Manifold::Extrude and Manifold::Revolve take raw
 * contours straight to the triangulator without applying any fill rule, so
 * even-odd input has to be regularized here first, by passing
 * EvenOdd(contours).ToPolygons() to them.
 *
 * @param contours A set of closed paths describing zero or more complex
 * polygons.
 */
CrossSection CrossSection::EvenOdd(const Polygons& contours) {
  const double eps = InferEps(contours, {});
  return CrossSection(
      shared_paths(ApplyFillRule(contours, eps, WindRule::EvenOdd)));
}

/**
 * Create a 2d cross-section from a single contour using the nonzero winding
 * rule. See CrossSection::NonZero(const Polygons&).
 *
 * @param contour A closed path outlining the desired cross-section.
 */
CrossSection CrossSection::NonZero(const SimplePolygon& contour) {
  return NonZero(Polygons{contour});
}

/**
 * Create a 2d cross-section from a set of contours using the nonzero winding
 * rule: a sub-region is filled whenever its signed winding number is not zero.
 * Both clockwise and counter-clockwise contours can enclose solid regions;
 * oppositely wound overlapping contours cancel where their windings sum to
 * zero. Unlike even-odd fill, a winding of two is still filled.
 *
 * The rule only controls how the input contours are read. The result has
 * normal-oriented boundaries like any other CrossSection, so later operations
 * retain their usual behavior. Manifold::Extrude and Manifold::Revolve take raw
 * contours without applying a fill rule; regularize nonzero input here first
 * and pass NonZero(contours).ToPolygons() to them.
 *
 * @param contours A set of closed paths describing zero or more complex
 * polygons.
 */
CrossSection CrossSection::NonZero(const Polygons& contours) {
  const double eps = InferEps(contours, {});
  return CrossSection(
      shared_paths(ApplyFillRule(contours, eps, WindRule::NonZero)));
}

/**
 * Create a 2d cross-section from an axis-aligned rectangle (bounding box).
 * Empty or non-finite bounds produce an empty CrossSection.
 *
 * @param rect An axis-aligned rectangular bounding box.
 */
CrossSection::CrossSection(const Rect& rect) {
  if (rect.IsEmpty() || !rect.IsFinite()) {
    paths_ = shared_paths({});
    return;
  }
  paths_ = shared_paths({{{rect.min.x, rect.min.y},
                          {rect.max.x, rect.min.y},
                          {rect.max.x, rect.max.y},
                          {rect.min.x, rect.max.y}}});
}

std::shared_ptr<const PathImpl> CrossSection::GetPaths() const {
  std::lock_guard<std::mutex> lock(pathsMutex_);
  if (transform_ == mat2x3(la::identity)) return paths_;
  paths_ = shared_paths(TransformPolygons(paths_->paths_, transform_));
  transform_ = mat2x3(la::identity);
  return paths_;
}

/**
 * Constructs a square with the given XY dimensions. By default it is
 * positioned in the first quadrant, touching the origin. If any dimensions in
 * size are negative or non-finite, or if all are zero, an empty CrossSection
 * will be returned.
 *
 * @param size The X, and Y dimensions of the square.
 * @param center Set to true to shift the center to the origin.
 */
CrossSection CrossSection::Square(const vec2 size, bool center) {
  if (size.x < 0.0 || size.y < 0.0 || la::length(size) == 0.0) {
    return CrossSection();
  }
  const vec2 half = size * 0.5;
  if (center) return CrossSection(Rect(-half, half));
  return CrossSection(Rect({0.0, 0.0}, size));
}

/**
 * Constructs a circle of a given radius.
 *
 * @param radius Radius of the circle. Must be positive and finite; otherwise
 * returns an empty CrossSection.
 * @param quality Number of segments in a full circle, see CircularQuality.
 */
CrossSection CrossSection::Circle(double radius, CircularQuality quality) {
  if (radius <= 0.0 || !std::isfinite(radius)) return CrossSection();
  const int n = quality.SegmentsFor(radius);
  SimplePolygon circle(n);
  const double dPhi = 360.0 / n;
  for (int i = 0; i < n; ++i)
    circle[i] = {radius * cosd(dPhi * i), radius * sind(dPhi * i)};
  return CrossSection(shared_path(std::move(circle)));
}

/**
 * Perform the given boolean operation between this and another CrossSection.
 */
CrossSection CrossSection::Boolean(const CrossSection& second,
                                   OpType op) const {
  // GetPaths() returns a snapshot aliasing each source's paths_, which stays
  // alive for this call, so bind by reference instead of deep-copying.
  const Polygons& a = GetPaths()->paths_;
  const Polygons& b = second.GetPaths()->paths_;
  return CrossSection(shared_paths(Boolean2D(a, b, op)));
}

/**
 * Perform the given boolean operation on a list of CrossSections. In case of
 * Subtract, all CrossSections in the tail are differenced from the head.
 */
CrossSection CrossSection::BatchBoolean(
    const std::vector<CrossSection>& crossSections, OpType op) {
  if (crossSections.empty()) return CrossSection();
  if (crossSections.size() == 1) return crossSections[0];

  if (op == OpType::Intersect) {
    Polygons result = crossSections[0].GetPaths()->paths_;
    for (size_t i = 1; i < crossSections.size() && !result.empty(); ++i) {
      const auto& clip = crossSections[i].GetPaths()->paths_;
      result = Boolean2D(result, clip, OpType::Intersect);
    }
    return CrossSection(shared_paths(std::move(result)));
  }

  Polygons clips;
  for (size_t i = 1; i < crossSections.size(); ++i) {
    const auto& paths = crossSections[i].GetPaths()->paths_;
    clips.insert(clips.end(), paths.begin(), paths.end());
  }
  const auto& subject = crossSections[0].GetPaths()->paths_;
  return CrossSection(shared_paths(Boolean2D(subject, clips, op)));
}

/**
 * Compute the boolean union between two cross-sections.
 */
CrossSection CrossSection::operator+(const CrossSection& Q) const {
  return Boolean(Q, OpType::Add);
}

/**
 * Compute the boolean union between two cross-sections, assigning the result
 * to the first.
 */
CrossSection& CrossSection::operator+=(const CrossSection& Q) {
  *this = *this + Q;
  return *this;
}

/**
 * Compute the boolean difference of a (clip) cross-section from another
 * (subject).
 */
CrossSection CrossSection::operator-(const CrossSection& Q) const {
  return Boolean(Q, OpType::Subtract);
}

/**
 * Compute the boolean difference of a (clip) cross-section from a another
 * (subject), assigning the result to the subject.
 */
CrossSection& CrossSection::operator-=(const CrossSection& Q) {
  *this = *this - Q;
  return *this;
}

/**
 * Compute the boolean intersection between two cross-sections.
 */
CrossSection CrossSection::operator^(const CrossSection& Q) const {
  return Boolean(Q, OpType::Intersect);
}

/**
 * Compute the boolean intersection between two cross-sections, assigning the
 * result to the first.
 */
CrossSection& CrossSection::operator^=(const CrossSection& Q) {
  *this = *this ^ Q;
  return *this;
}

/**
 * This operation returns a vector of CrossSections that are topologically
 * disconnected, each containing one outline contour with zero or more
 * holes.
 */
std::vector<CrossSection> CrossSection::Decompose() const {
  const size_t count = NumContour();
  if (count == 0) return {};
  if (count == 1) return {*this};
  const auto& paths = GetPaths()->paths_;
  std::vector<Polygons> components = DecomposeByContainment(paths);
  std::vector<CrossSection> out;
  out.reserve(components.size());
  for (auto& component : components) {
    out.push_back(CrossSection(shared_paths(std::move(component))));
  }
  return out;
}

/**
 * Move this CrossSection in space. This operation can be chained. Transforms
 * are combined and applied lazily.
 *
 * @param v The vector to add to every vertex.
 */
CrossSection CrossSection::Translate(const vec2 v) const {
  mat2x3 m({1.0, 0.0}, {0.0, 1.0}, {v.x, v.y});
  return Transform(m);
}

/**
 * Applies a (Z-axis) rotation to the CrossSection, in degrees. This operation
 * can be chained. Transforms are combined and applied lazily.
 *
 * @param degrees degrees about the Z-axis to rotate.
 */
CrossSection CrossSection::Rotate(double degrees) const {
  const double s = sind(degrees);
  const double c = cosd(degrees);
  mat2x3 m({c, s}, {-s, c}, {0.0, 0.0});
  return Transform(m);
}

/**
 * Scale this CrossSection in space. This operation can be chained. Transforms
 * are combined and applied lazily.
 *
 * @param v The vector to multiply every vertex by per component.
 */
CrossSection CrossSection::Scale(const vec2 v) const {
  mat2x3 m({v.x, 0.0}, {0.0, v.y}, {0.0, 0.0});
  return Transform(m);
}

/**
 * Mirror this CrossSection over the arbitrary axis whose normal is described by
 * the unit form of the given vector. A zero vector, or one with a non-finite
 * component, gives an empty CrossSection. This operation can be chained.
 * Transforms are combined and applied lazily.
 *
 * @param normal The normal vector of the axis to be mirrored over
 */
CrossSection CrossSection::Mirror(const vec2 normal) const {
  // Dividing by the largest component first keeps the length from overflowing
  // or underflowing.
  const vec2 scaled = normal / la::maxelem(la::abs(normal));
  if (!la::all(la::isfinite(scaled))) return CrossSection();
  const vec2 n = la::normalize(scaled);
  return Transform(
      mat2x3(mat2(la::identity) - 2.0 * la::outerprod(n, n), vec2(0.0)));
}

/**
 * Transform this CrossSection in space. The first two columns form a 2x2
 * matrix transform and the last is a translation vector. This operation can
 * be chained. Transforms are combined and applied lazily.
 *
 * @param m The affine transform matrix to apply to all the vertices.
 */
CrossSection CrossSection::Transform(const mat2x3& m) const {
  // A non-finite transform is a no-op rather than poisoning coords.
  if (!AllFinite(m)) return *this;
  std::lock_guard<std::mutex> lock(pathsMutex_);
  CrossSection transformed;
  transformed.transform_ = m * Mat3(transform_);
  transformed.paths_ = paths_;
  return transformed;
}

/**
 * Move the vertices of this CrossSection (creating a new one) according to
 * any arbitrary input function, followed by a union operation (with a
 * Positive fill rule) that ensures any introduced intersections are not
 * included in the result.
 *
 * @param warpFunc A function that modifies a given vertex position.
 */
CrossSection CrossSection::Warp(std::function<void(vec2&)> warpFunc) const {
  return WarpBatch([&warpFunc](VecView<vec2> points) {
    for (vec2& point : points) warpFunc(point);
  });
}

/**
 * Same as CrossSection::Warp but calls warpFunc with
 * a VecView which is roughly equivalent to std::span
 * pointing to all vec2 elements to be modified in-place
 *
 * @param warpFunc A function that modifies multiple vertex positions.
 */
CrossSection CrossSection::WarpBatch(
    std::function<void(VecView<vec2>)> warpFunc) const {
  Polygons paths = GetPaths()->paths_;
  std::vector<vec2> points;
  for (const auto& path : paths) {
    points.insert(points.end(), path.begin(), path.end());
  }
  warpFunc(VecView<vec2>(points.data(), points.size()));
  auto point = points.begin();
  for (auto& path : paths) {
    for (auto& v : path) v = *point++;
  }
  // Warping can self-intersect the rings, so re-apply the fill rule at machine
  // eps. This regularization step does not carry a persistent tolerance state.
  const double eps = InferEps(paths, {});
  // Positive regardless of how this section was originally read: a CrossSection
  // carries no fill rule, and its stored geometry is already regularized.
  return CrossSection(shared_paths(ApplyFillRule(paths, eps, WindRule::Add)));
}

/**
 * Remove vertices from the contours in this CrossSection that are less than
 * the specified distance tolerance from an imaginary line that passes through
 * its two adjacent vertices. Near duplicate vertices and collinear points
 * will be removed at lower tolerances, with elimination of line segments
 * becoming increasingly aggressive with larger tolerances.
 *
 * It is recommended to apply this function following Offset, in order to
 * clean up any spurious tiny line segments introduced that do not improve
 * quality in any meaningful way. This is particularly important if further
 * offseting operations are to be performed, which would compound the issue.
 *
 * @param tolerance Default 0 uses the cross-section's own tolerance, which is
 * geometry-scale-derived and may be larger than a fixed epsilon for
 * large-coordinate geometry. Pass an explicit value to override.
 */
CrossSection CrossSection::Simplify(double tolerance) const {
  // Drop tiny contours, then remove near-collinear verts per ring at
  // `tolerance` (clipper2 SimplifyPaths style, not Ramer-Douglas-Peucker).
  // Tolerance 0 decimates at the cross-section's own tolerance, matching
  // Manifold.
  const Polygons& paths = GetPaths()->paths_;
  const double eps = InferEps(paths, {});
  tolerance = std::max(eps, tolerance);
  Polygons out;
  out.reserve(paths.size());
  bool changed = false;
  for (const auto& ring : paths) {
    const double area = SignedArea(ring);
    Rect box;
    for (const vec2& v : ring) box.Union(v);
    const vec2 size = box.Size();
    if (std::fabs(area) > std::max(size.x, size.y) * tolerance) {
      SimplePolygon simplified =
          SimplifyRing(ring, tolerance, std::max(size.x, size.y));
      changed |= simplified.size() != ring.size();
      if (simplified.size() >= 3) out.push_back(std::move(simplified));
    } else {
      changed = true;
    }
  }
  // Decimation can fold a ring over itself or across a neighbor, and dropping
  // a tiny outer ring can orphan its hole. Re-apply the fill rule to keep the
  // class invariant (no overlaps or self-intersections) that Area, Decompose
  // and the booleans rely on. If nothing was removed, the stored paths
  // already hold it.
  if (!changed) return *this;
  return CrossSection(shared_paths(ApplyFillRule(out, eps, WindRule::Add)));
}

/**
 * Inflate the contours in CrossSection by the specified delta, handling
 * corners according to the given JoinType.
 *
 * @param delta Positive deltas will cause the expansion of outlining contours
 * to expand, and retraction of inner (hole) contours. Negative deltas will
 * have the opposite effect.
 * @param join_type The join type specifying the treatment of contour joins
 * (corners). Defaults to Round.
 * @param miter_limit The maximum distance in multiples of delta that vertices
 * can be offset from their original positions with before squaring is
 * applied, <B>when the join type is Miter</B> (default is 2, which is the
 * minimum allowed). See the [Clipper2
 * MiterLimit](http://www.angusj.com/clipper2/Docs/Units/Clipper.Offset/Classes/ClipperOffset/Properties/MiterLimit.htm)
 * page for a visual example.
 * @param quality Number of segments per 360 degrees of
 * <B>JoinType::Round</B> corners (roughly, the number of vertices that
 * will be added to each contour), see CircularQuality.
 */
CrossSection CrossSection::Offset(double delta, JoinType joinType,
                                  double miterLimit,
                                  CircularQuality quality) const {
  // Qualified: unqualified lookup inside the class finds this member and
  // hides the namespace-scope polygon offset.
  Polygons offset = manifold::Offset(GetPaths()->paths_, delta, joinType,
                                     miterLimit, quality);
  return CrossSection(shared_paths(std::move(offset)));
}

/**
 * Compute the convex hull enveloping a set of cross-sections.
 *
 * @param crossSections A vector of cross-sections over which to compute a
 * convex hull.
 */
CrossSection CrossSection::Hull(
    const std::vector<CrossSection>& crossSections) {
  size_t numPoints = 0;
  for (const auto& cs : crossSections) {
    numPoints += cs.NumVert();
  }

  SimplePolygon points;
  points.reserve(numPoints);
  for (const auto& cs : crossSections) {
    const auto& paths = cs.GetPaths()->paths_;
    for (const auto& path : paths)
      for (const vec2& point : path) points.push_back(point);
  }

  SimplePolygon hull = HullImpl(points);
  if (hull.size() < 3) return CrossSection();
  return CrossSection(shared_path(std::move(hull)));
}

/**
 * Compute the convex hull of this cross-section.
 */
CrossSection CrossSection::Hull() const { return Hull({*this}); }

/**
 * Compute the convex hull of a set of points. If the given points are fewer
 * than 3, an empty CrossSection will be returned.
 *
 * @param points A vector of 2-dimensional points over which to compute a
 * convex hull.
 */
CrossSection CrossSection::Hull(const SimplePolygon& points) {
  SimplePolygon sorted = points;  // HullImpl sorts in place
  SimplePolygon hull = HullImpl(sorted);
  if (hull.size() < 3) return CrossSection();
  return CrossSection(shared_path(std::move(hull)));
}

/**
 * Compute the convex hull of a set of points/polygons. If the given points are
 * fewer than 3, an empty CrossSection will be returned.
 *
 * @param polys A vector of vectors of 2-dimensional points over which to
 * compute a convex hull.
 */
CrossSection CrossSection::Hull(const Polygons& polys) {
  size_t numPoints = 0;
  for (const auto& path : polys) numPoints += path.size();

  SimplePolygon points;
  points.reserve(numPoints);
  for (const auto& path : polys)
    points.insert(points.end(), path.begin(), path.end());

  SimplePolygon hull = HullImpl(points);
  if (hull.size() < 3) return CrossSection();
  return CrossSection(shared_path(std::move(hull)));
}

/**
 * Return the total area covered by complex polygons making up the
 * CrossSection.
 */
double CrossSection::Area() const {
  return TotalSignedArea(GetPaths()->paths_);
}

/**
 * Returns the winding number of this CrossSection around each of the given
 * points: 1 for points inside and 0 for points outside, including in holes. A
 * point on or within rounding of the boundary may give either value. A
 * non-finite point gives 0.
 *
 * @param points The 2D query points.
 */
std::vector<int> CrossSection::WindingNumber(
    const std::vector<vec2>& points) const {
  const auto paths = GetPaths();
  const Rect bounds = Bounds();
  std::vector<int> winding(points.size());
  const size_t numPaths = paths->paths_.size();
  if (numPaths >= 64 && points.size() >= 256 &&
      numPaths <= size_t(std::numeric_limits<int>::max()) / 2 + 1 &&
      points.size() <= std::numeric_limits<int>::max()) {
    Vec<Box> boxes(numPaths);
    Box treeBounds;
    vec2 overlapMin(-std::numeric_limits<double>::infinity());
    vec2 overlapMax(std::numeric_limits<double>::infinity());
    bool finite = true;
    for (size_t i = 0; i < numPaths; ++i) {
      boxes[i] = Box();
      for (const vec2& v : paths->paths_[i]) boxes[i].Union(vec3(v, 0));
      if (boxes[i].IsFinite()) {
        // Keep roundoff-scale boundary contributions of the crossing
        // predicate: exact bounds can reject a point one ULP from a corner.
        const double eps = EpsilonFromScale(boxes[i].Scale(), 0);
        const vec3 padding(eps, eps, 0);
        boxes[i].min -= padding;
        boxes[i].max += padding;
      }
      finite &= boxes[i].IsFinite();
      treeBounds = treeBounds.Union(boxes[i]);
      overlapMin = la::max(overlapMin, vec2(boxes[i].min));
      overlapMax = la::min(overlapMax, vec2(boxes[i].max));
    }
    // A contour contributes zero outside its bounds. Index that necessary
    // condition for large query batches, then keep the original crossing
    // predicate for every candidate, including holes and concave contours.
    // Fully overlapping boxes provide no useful spatial separation.
    if (finite && la::all(la::isfinite(treeBounds.Size())) &&
        treeBounds.Size().x > 0 && treeBounds.Size().y > 0 &&
        (overlapMin.x > overlapMax.x || overlapMin.y > overlapMax.y)) {
      treeBounds.max.z = 1;
      std::vector<int> order(numPaths);
      std::iota(order.begin(), order.end(), 0);
      Vec<uint32_t> codes(numPaths);
      for (size_t i = 0; i < numPaths; ++i)
        codes[i] = Collider::MortonCode(boxes[i].min * 0.5 + boxes[i].max * 0.5,
                                        treeBounds);
      std::stable_sort(order.begin(), order.end(),
                       [&](int a, int b) { return codes[a] < codes[b]; });
      Vec<Box> leaves(numPaths);
      Vec<uint32_t> sortedCodes(numPaths);
      for (size_t i = 0; i < numPaths; ++i) {
        leaves[i] = boxes[order[i]];
        sortedCodes[i] = codes[order[i]];
      }
      const Collider tree(leaves, sortedCodes);
      auto record = [&](int query, int leaf) {
        if (!bounds.Contains(points[query])) return;
        winding[query] +=
            PointWinding(points[query], paths->paths_[order[leaf]]);
      };
      auto recorder = MakeSimpleRecorder(record);
      tree.Collisions(
          recorder, [&](int i) { return vec3(points[i], 0); }, points.size(),
          points.size() >= 1e4);
      for (int& value : winding) value = la::clamp(value, 0, 1);
      return winding;
    }
  }
  for_each_n(autoPolicy(points.size(), 1e4), countAt(0_uz), points.size(),
             [&](const size_t i) {
               if (!bounds.Contains(points[i])) return;
               // Rounding near the boundary can give -1 or 2.
               winding[i] =
                   la::clamp(PointWinding(points[i], paths->paths_), 0, 1);
             });
  return winding;
}

/**
 * Return the number of vertices in the CrossSection.
 */
size_t CrossSection::NumVert() const {
  // Affine transforms preserve contour sizes. Keep them deferred when only
  // the topology is requested, without copying or rounding vertex positions.
  std::lock_guard<std::mutex> lock(pathsMutex_);
  size_t numVert = 0;
  for (const auto& path : paths_->paths_) numVert += path.size();
  return numVert;
}

/**
 * Return the number of contours (both outer and inner paths) in the
 * CrossSection.
 */
size_t CrossSection::NumContour() const {
  std::lock_guard<std::mutex> lock(pathsMutex_);
  return paths_->paths_.size();
}

/**
 * Does the CrossSection contain any contours?
 */
bool CrossSection::IsEmpty() const {
  std::lock_guard<std::mutex> lock(pathsMutex_);
  return paths_->paths_.empty();
}

/**
 * Returns the axis-aligned bounding rectangle of all the CrossSections'
 * vertices.
 */
Rect CrossSection::Bounds() const {
  Rect box;
  for (const auto& path : GetPaths()->paths_) {
    for (const vec2& v : path) box.Union(v);
  }
  return box;
}

/**
 * Return the contours of this CrossSection as a Polygons.
 */
Polygons CrossSection::ToPolygons() const { return GetPaths()->paths_; }

}  // namespace manifold
