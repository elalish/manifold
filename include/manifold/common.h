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
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

#if defined(MANIFOLD_DEBUG) || defined(MANIFOLD_TIMING)
#include <chrono>
#include <iostream>
#endif

#include "./math.h"
#include "linalg.h"

namespace manifold {

// Forward decls for ExecutionContext factory methods (full defs in
// manifold.h / mesh.h).
class Manifold;
template <typename Precision, typename I = uint32_t>
struct MeshGLP;
using MeshGL = MeshGLP<float>;
using MeshGL64 = MeshGLP<double, uint64_t>;
struct Box;  // defined below; needed by ExecutionContext::LevelSet

/// Return true only when the entire box is strictly on one side of the
/// requested level. Return false if unsure or if the box touches the level.
using LevelSetRangeQuery = std::function<bool(const Box&)>;

// MANIFOLD_NO_THREADS (a CMake option) makes the locks no-ops, for a standard
// library without std::mutex. Manifold objects are then not safe to share
// between threads. libc++ 19 and earlier spell it _LIBCPP_HAS_NO_THREADS.
#if ((defined(_LIBCPP_HAS_THREADS) && !_LIBCPP_HAS_THREADS) || \
     defined(_LIBCPP_HAS_NO_THREADS)) &&                       \
    !defined(MANIFOLD_NO_THREADS)
#error \
    "libc++ is configured without threads. Build with MANIFOLD_NO_THREADS=ON."
#endif
#ifdef MANIFOLD_NO_THREADS
class Mutex {
 public:
  constexpr Mutex() noexcept = default;
  Mutex(const Mutex&) = delete;
  Mutex& operator=(const Mutex&) = delete;
  void lock() {}
  void unlock() {}
};
#else
using Mutex = std::mutex;
#endif

/** @addtogroup Math
 * @ingroup Core
 * @brief Simple math operations.
 * */

/** @addtogroup LinAlg
 *  @{
 */
namespace la = linalg;
using vec2 = la::vec<double, 2>;
using vec3 = la::vec<double, 3>;
using vec4 = la::vec<double, 4>;
using bvec4 = la::vec<bool, 4>;
using mat2 = la::mat<double, 2, 2>;
using mat3x2 = la::mat<double, 3, 2>;
using mat4x2 = la::mat<double, 4, 2>;
using mat2x3 = la::mat<double, 2, 3>;
using mat3 = la::mat<double, 3, 3>;
using mat4x3 = la::mat<double, 4, 3>;
using mat3x4 = la::mat<double, 3, 4>;
using mat4 = la::mat<double, 4, 4>;
using ivec2 = la::vec<int, 2>;
using ivec3 = la::vec<int, 3>;
using ivec4 = la::vec<int, 4>;
using quat = la::vec<double, 4>;
/** @} */

/** @addtogroup Scalar
 * @ingroup Math
 *  @brief Simple scalar operations.
 *  @{
 */

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr double kTwoPi = 6.28318530717958647692528676655900576;
constexpr double kHalfPi = 1.57079632679489661923132169163975144;

/**
 * The default relative precision of a Manifold made from MeshGL or built by a
 * factory such as Cube() or LevelSet(): float epsilon. A Manifold's epsilon is
 * its relative precision times its bounding box scale.
 *
 * Manifold::WithPrecision() with 0, a negative value, NaN or infinity gives
 * this default, even for a Manifold made from MeshGL64.
 */
constexpr double kDefaultRelativePrecision =
    std::numeric_limits<float>::epsilon();

/**
 * The smallest relative precision allowed, and the default for a Manifold made
 * from MeshGL64. Pass it to request the finest precision.
 */
constexpr double kMinRelativePrecision = 1e-12;

/**
 * Convert degrees to radians.
 *
 * @param a Angle in degrees.
 */
constexpr double radians(double a) { return a * kPi / 180; }

/**
 * Convert radians to degrees.
 *
 * @param a Angle in radians.
 */
constexpr double degrees(double a) { return a * 180 / kPi; }

/**
 * Performs smooth Hermite interpolation between 0 and 1 when edge0 < x < edge1.
 *
 * @param edge0 Specifies the value of the lower edge of the Hermite function.
 * @param edge1 Specifies the value of the upper edge of the Hermite function.
 * @param a Specifies the source value for interpolation.
 */
constexpr double smoothstep(double edge0, double edge1, double a) {
  const double x = la::clamp((a - edge0) / (edge1 - edge0), 0, 1);
  return x * x * (3 - 2 * x);
}

/**
 * Sine function where multiples of 90 degrees come out exact.
 *
 * @param x Angle in degrees.
 */
inline double sind(double x) {
  if (!la::isfinite(x)) return NAN;
  if (x < 0.0) return -sind(-x);
#if defined(_WIN32) && defined(_M_ARM64)
  x = std::fmod(x, 360.0);
  const int quo = static_cast<int>(std::floor(x / 90.0 + 0.5));
  x -= quo * 90.0;
#else
  int quo;
  x = std::remquo(std::fabs(x), 90.0, &quo);
#endif
  const double xr = radians(x);
  switch (quo % 4) {
    case 0:
      return math::sin(xr);
    case 1:
      return math::cos(xr);
    case 2:
      return -math::sin(xr);
    case 3:
      return -math::cos(xr);
  }
  return 0.0;
}

/**
 * Cosine function where multiples of 90 degrees come out exact.
 *
 * @param x Angle in degrees.
 */
inline double cosd(double x) {
  if (!la::isfinite(x)) return NAN;
  return sind(90.0 - std::fmod(std::fabs(x), 360.0));
}
/** @} */

/** @addtogroup Structs
 * @ingroup Core
 * @brief Miscellaneous data structures for interfacing with this library.
 *  @{
 */

/**
 * @brief Single polygon contour, wound CCW. First and last point are implicitly
 * connected. Should ensure all input is
 * [&epsilon;-valid](https://github.com/elalish/manifold/wiki/Manifold-Library#definition-of-%CE%B5-valid).
 */
using SimplePolygon = std::vector<vec2>;

/**
 * @brief Set of polygons with holes. Order of contours is arbitrary. Can
 * contain any depth of nested holes and any number of separate polygons. Should
 * ensure all input is
 * [&epsilon;-valid](https://github.com/elalish/manifold/wiki/Manifold-Library#definition-of-%CE%B5-valid).
 */
using Polygons = std::vector<SimplePolygon>;

/**
 * @brief Result of a ray cast query against a Manifold.
 */
struct RayHit {
  /// The originalID of the input mesh the hit triangle came from, as in
  /// MeshGL::runOriginalID. It is 0 if that mesh was not tracked, e.g. a
  /// primitive that never went through AsOriginal().
  uint32_t originalID = 0;
  /// The faceID the hit triangle got from its input mesh, as in
  /// MeshGL::faceID. It is 0 if that mesh had no faceID.
  uint32_t faceID = 0;
  /// The parametric distance along the ray segment in the closed interval
  /// [0, 1], where 0 is the origin and 1 is the endpoint. Hits exactly at
  /// the origin or endpoint are included.
  double distance = 0;
  /// The 3D position of the hit point.
  vec3 position = vec3(0.0);
  /// The geometric face normal at the hit.
  vec3 normal = vec3(0.0);
  /// +1 if the ray enters the solid here, -1 if it exits. Summing these
  /// along the ray gives the change in winding number from origin to
  /// endpoint. Prefer this over the sign of dot(normal, direction), which
  /// can disagree with the mesh's internal crossing in degenerate cases.
  /// A ray grazing a vertex or edge can return a +1/-1 pair at the same
  /// distance. Such ties are returned in a deterministic order.
  int crossing = 0;
};

/**
 * @brief Observe and control a long-running Manifold evaluation.
 *
 * Attach to a Manifold via Manifold::WithContext(ctx); the next *eager* op
 * invoked on the result (Status, WithPrecision, GetPrecision, Refine /
 * RefineToLength / RefineToTolerance, Hull, MinkowskiSum /
 * MinkowskiDifference) snapshots the ctx and reports progress and observes
 * cancellation through it. Safe to read/write from any thread.
 *
 * Copyable and movable: copies share the same underlying state via a
 * shared_ptr, so one thread can evaluate while another holds a copy and
 * observes Progress() or calls Cancel(). Use a separate context per
 * evaluation; passing the same context (or a copy of it) to two concurrent
 * eager ops produces meaningless progress values because both calls can
 * reset and mutate the same counters.
 *
 * Cancellation is permanent for a Manifold: once requested and detected,
 * the Manifold's status becomes Error::Cancelled and stays Cancelled. To
 * retry, construct a new Manifold. A context, however, is reusable: each
 * evaluation of Booleans through it, and each FromMeshGL or LevelSet call on
 * it, resets the progress counters. Any other call that evaluates no
 * Booleans, such as a query on an evaluated Manifold, leaves them as they
 * are. Reuse does NOT clear the cancel flag -- once Cancel() has been called
 * on a context, every subsequent evaluation with that context (or any copy of
 * it) will short-circuit to Error::Cancelled. Construct a fresh context to
 * make a new evaluation cancellable independently.
 *
 * Cancellation granularity varies by op: Boolean trees check between
 * sub-booleans and between the phases inside each one; Hull checks at the
 * boundaries of its main phases (post-buildMesh and post-SortGeometry);
 * Minkowski checks per face of the first input and per internal BatchBoolean
 * batch.
 *
 * Example: cancel a long-running BatchBoolean from an observer thread.
 * @code
 * ExecutionContext ctx;
 * Manifold big = Manifold::BatchBoolean(items, OpType::Add).WithContext(ctx);
 * std::thread eval([&] {
 *   if (big.Status() == Manifold::Error::Cancelled) {
 *     // evaluation was cancelled
 *   }
 * });
 * // ...later, from the UI thread:
 * ctx.Cancel();
 * eval.join();
 * @endcode
 *
 * Example: cancel a Minkowski sum mid-evaluation.
 * @code
 * ExecutionContext ctx;
 * std::thread eval([&] {
 *   if (a.WithContext(ctx).MinkowskiSum(b).Status() ==
 *       Manifold::Error::Cancelled) {
 *     // evaluation was cancelled
 *   }
 * });
 * ctx.Cancel();
 * eval.join();
 * @endcode
 */
class ExecutionContext {
 public:
  ExecutionContext();
  ~ExecutionContext();
  ExecutionContext(const ExecutionContext&);
  ExecutionContext(ExecutionContext&&) noexcept;
  ExecutionContext& operator=(const ExecutionContext&);
  ExecutionContext& operator=(ExecutionContext&&) noexcept;

  /// Request cancellation. Can be called from any thread. Idempotent.
  void Cancel();
  /// Has cancellation been requested?
  bool Cancelled() const;
  /// Normalized progress in [0, 1] of the last evaluation through this
  /// context. Monotonically increases during evaluation. Returns 1.0 before
  /// any evaluation (no work scheduled reads as trivially complete). A call
  /// that evaluates no Booleans, such as a query on an evaluated Manifold,
  /// leaves it as it was, except FromMeshGL and LevelSet below.
  double Progress() const;

  /// Eager ctx-aware `Manifold(MeshGL)`. The heavy ingest steps check
  /// cancel and credit `Progress()` between phases. Precedence: a
  /// Cancel() before this call wins over empty/malformed input;
  /// validation errors win over a Cancel() that races in after that.
  /// Concurrent calls on the same ctx produce undefined progress
  /// values; the returned Manifolds remain valid. The result has the
  /// default relative precision of `Manifold(MeshGL)` or
  /// `Manifold(MeshGL64)`. Use `Manifold::WithPrecision` to change it.
  Manifold FromMeshGL(const MeshGL& mesh);
  Manifold FromMeshGL(const MeshGL64& mesh);

  /// Eager ctx-aware `Manifold::LevelSet`. The voxel-sampling and
  /// mesh-extraction phases check cancel and credit `Progress()` between
  /// phases. A Cancel() before or during the call yields a Cancelled result.
  Manifold LevelSet(std::function<double(vec3)> sdf, Box bounds,
                    double edgeLength, double level = 0, double tolerance = -1,
                    bool canParallel = true);
  /// Eager ctx-aware LevelSet with conservative range queries.
  Manifold LevelSet(std::function<double(vec3)> sdf, LevelSetRangeQuery range,
                    Box bounds, double edgeLength, double level = 0,
                    double tolerance = -1, bool canParallel = true);

  /// @internal Opaque implementation. Defined in src/execution_impl.h;
  /// accessible only to internal code that includes that header.
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

/**
 * @brief Axis-aligned 3D box, primarily for bounding.
 */
struct Box {
  vec3 min = vec3(std::numeric_limits<double>::infinity());
  vec3 max = vec3(-std::numeric_limits<double>::infinity());

  /**
   * Default constructor is an empty box, the bounding box of no points.
   */
  constexpr Box() {}

  /**
   * Creates a box that contains the two given points.
   */
  constexpr Box(const vec3 p1, const vec3 p2) {
    min = la::min(p1, p2);
    max = la::max(p1, p2);
  }

  /**
   * Returns the dimensions of the Box.
   */
  constexpr vec3 Size() const { return max - min; }

  /**
   * Returns the center point of the Box.
   */
  constexpr vec3 Center() const { return 0.5 * (max + min); }

  /**
   * Returns the absolute-largest coordinate value of any contained
   * point.
   */
  constexpr double Scale() const {
    vec3 absMax = la::max(la::abs(min), la::abs(max));
    return la::max(absMax.x, la::max(absMax.y, absMax.z));
  }

  /**
   * Does this box contain (includes equal) the given point?
   */
  constexpr bool Contains(const vec3& p) const {
    return la::all(la::gequal(p, min)) && la::all(la::gequal(max, p));
  }

  /**
   * Does this box contain (includes equal) the given box?
   */
  constexpr bool Contains(const Box& box) const {
    return la::all(la::gequal(box.min, min)) &&
           la::all(la::gequal(max, box.max));
  }

  /**
   * Does this box equal the given box exactly?
   */
  constexpr bool operator==(const Box& box) const {
    return la::all(la::equal(box.min, min)) && la::all(la::equal(max, box.max));
  }

  /**
   * Does this box not equal the given box exactly?
   */
  constexpr bool operator!=(const Box& box) const { return !(*this == box); }

  /**
   * Expand this box to include the given point.
   */
  void Union(const vec3 p) {
    min = la::min(min, p);
    max = la::max(max, p);
  }

  /**
   * Expand this box to include the given box.
   */
  constexpr Box Union(const Box& box) const {
    Box out;
    out.min = la::min(min, box.min);
    out.max = la::max(max, box.max);
    return out;
  }

  /**
   * Transform the given box by the given axis-aligned affine transform.
   *
   * Ensure the transform passed in is axis-aligned (rotations are all
   * multiples of 90 degrees), or else the resulting bounding box will no longer
   * bound properly.
   */
  constexpr Box Transform(const mat3x4& transform) const {
    Box out;
    vec3 minT = transform * vec4(min, 1.0);
    vec3 maxT = transform * vec4(max, 1.0);
    out.min = la::min(minT, maxT);
    out.max = la::max(minT, maxT);
    return out;
  }

  /**
   * Shift this box by the given vector.
   */
  constexpr Box operator+(vec3 shift) const {
    Box out;
    out.min = min + shift;
    out.max = max + shift;
    return out;
  }

  /**
   * Shift this box in-place by the given vector.
   */
  Box& operator+=(vec3 shift) {
    min += shift;
    max += shift;
    return *this;
  }

  /**
   * Scale this box by the given vector.
   */
  constexpr Box operator*(vec3 scale) const {
    Box out;
    out.min = min * scale;
    out.max = max * scale;
    return out;
  }

  /**
   * Scale this box in-place by the given vector.
   */
  Box& operator*=(vec3 scale) {
    min *= scale;
    max *= scale;
    return *this;
  }

  /**
   * Does this box overlap the one given (including equality)?
   */
  constexpr bool DoesOverlap(const Box& box) const {
    return min.x <= box.max.x && min.y <= box.max.y && min.z <= box.max.z &&
           max.x >= box.min.x && max.y >= box.min.y && max.z >= box.min.z;
  }

  /**
   * Does the given point project within the XY extent of this box
   * (including equality)?
   */
  constexpr bool DoesOverlap(vec3 p) const {  // projected in z
    return p.x <= max.x && p.x >= min.x && p.y <= max.y && p.y >= min.y;
  }

  /**
   * Does this box have finite bounds?
   */
  constexpr bool IsFinite() const {
    return la::all(la::isfinite(min)) && la::all(la::isfinite(max));
  }
};

/**
 * @brief Axis-aligned 2D box, primarily for bounding.
 */
struct Rect {
  vec2 min = vec2(std::numeric_limits<double>::infinity());
  vec2 max = vec2(-std::numeric_limits<double>::infinity());

  /**
   * Default constructor is an empty rectangle..
   */
  constexpr Rect() {}

  /**
   * Create a rectangle that contains the two given points.
   */
  constexpr Rect(const vec2 a, const vec2 b) {
    min = la::min(a, b);
    max = la::max(a, b);
  }

  /** @name Information
   *  Details of the rectangle
   */
  ///@{

  /**
   * Return the dimensions of the rectangle.
   */
  constexpr vec2 Size() const { return max - min; }

  /**
   * Return the area of the rectangle.
   */
  constexpr double Area() const {
    auto sz = Size();
    return sz.x * sz.y;
  }

  /**
   * Returns the absolute-largest coordinate value of any contained
   * point.
   */
  constexpr double Scale() const {
    vec2 absMax = la::max(la::abs(min), la::abs(max));
    return la::max(absMax.x, absMax.y);
  }

  /**
   * Returns the center point of the rectangle.
   */
  constexpr vec2 Center() const { return 0.5 * (max + min); }

  /**
   * Does this rectangle contain (includes on border) the given point?
   */
  constexpr bool Contains(const vec2& p) const {
    return la::all(la::gequal(p, min)) && la::all(la::gequal(max, p));
  }

  /**
   * Does this rectangle contain (includes equal) the given rectangle?
   */
  constexpr bool Contains(const Rect& rect) const {
    return la::all(la::gequal(rect.min, min)) &&
           la::all(la::gequal(max, rect.max));
  }

  /**
   * Does this rectangle overlap the one given (including equality)?
   */
  constexpr bool DoesOverlap(const Rect& rect) const {
    return min.x <= rect.max.x && min.y <= rect.max.y && max.x >= rect.min.x &&
           max.y >= rect.min.y;
  }

  /**
   * Is the rectangle empty (containing no space)?
   */
  constexpr bool IsEmpty() const { return max.y <= min.y || max.x <= min.x; }

  /**
   * Does this recangle have finite bounds?
   */
  constexpr bool IsFinite() const {
    return la::all(la::isfinite(min)) && la::all(la::isfinite(max));
  }

  ///@}

  /** @name Modification
   */
  ///@{

  /**
   * Expand this rectangle (in place) to include the given point.
   */
  void Union(const vec2 p) {
    min = la::min(min, p);
    max = la::max(max, p);
  }

  /**
   * Expand this rectangle to include the given Rect.
   */
  constexpr Rect Union(const Rect& rect) const {
    Rect out;
    out.min = la::min(min, rect.min);
    out.max = la::max(max, rect.max);
    return out;
  }

  /**
   * Shift this rectangle by the given vector.
   */
  constexpr Rect operator+(const vec2 shift) const {
    Rect out;
    out.min = min + shift;
    out.max = max + shift;
    return out;
  }

  /**
   * Shift this rectangle in-place by the given vector.
   */
  Rect& operator+=(const vec2 shift) {
    min += shift;
    max += shift;
    return *this;
  }

  /**
   * Scale this rectangle by the given vector.
   */
  constexpr Rect operator*(const vec2 scale) const {
    Rect out;
    out.min = min * scale;
    out.max = max * scale;
    return out;
  }

  /**
   * Scale this rectangle in-place by the given vector.
   */
  Rect& operator*=(const vec2 scale) {
    min *= scale;
    max *= scale;
    return *this;
  }

  /**
   * Transform the rectangle by the given axis-aligned affine transform.
   *
   * Ensure the transform passed in is axis-aligned (rotations are all
   * multiples of 90 degrees), or else the resulting rectangle will no longer
   * bound properly.
   */
  constexpr Rect Transform(const mat2x3& m) const {
    Rect rect;
    vec2 minT = m * vec3(min, 1);
    vec2 maxT = m * vec3(max, 1);
    rect.min = la::min(minT, maxT);
    rect.max = la::max(minT, maxT);
    return rect;
  }
  ///@}
};

/**
 * @brief Boolean operation type: Add (Union), Subtract (Difference), and
 * Intersect.
 */
enum class OpType : char { Add, Subtract, Intersect };

// Adapted from Clipper2 docs:
// http://www.angusj.com/clipper2/Docs/Units/Clipper/Types/JoinType.htm
// (Copyright © 2010-2023 Angus Johnson)
/**
 * Specifies the treatment of path/contour joins (corners) when offseting
 * CrossSections. See the [Clipper2
 * doc](http://www.angusj.com/clipper2/Docs/Units/Clipper/Types/JoinType.htm)
 * for illustrations.
 */
enum class JoinType {
  Square, /*!< Squaring is applied uniformly at all joins where the internal
            join angle is less that 90 degrees. The squared edge will be at
            exactly the offset distance from the join vertex. */
  Round,  /*!< Rounding is applied to all joins that have convex external
           angles, and it maintains the exact offset distance from the join
           vertex. */
  Miter,  /*!< There's a necessary limit to mitered joins (to avoid narrow
           angled joins producing excessively long and narrow
           [spikes](http://www.angusj.com/clipper2/Docs/Units/Clipper.Offset/Classes/ClipperOffset/Properties/MiterLimit.htm)).
           So where mitered joins would exceed a given maximum miter distance
           (relative to the offset distance), these are 'squared' instead. */
  Bevel   /*!< Bevelled joins are similar to 'squared' joins except that
           squaring won't occur at a fixed distance. While bevelled joins may
           not be as pretty as squared joins, bevelling is much easier (ie
           faster) than squaring. And perhaps this is why bevelling rather
           than squaring is preferred in numerous graphics display formats
           (including
           [SVG](https://developer.mozilla.org/en-US/docs/Web/SVG/Attribute/stroke-linejoin)
           and
           [PDF](https://helpx.adobe.com/indesign/using/applying-line-stroke-settings.html)
           document formats). */
};

/**
 * @brief Controls how circular shapes are quantized on construction. Pass one
 * to CrossSection::Circle(), CrossSection::Offset(), Manifold::Cylinder(),
 * Manifold::Sphere(), and Manifold::Revolve().
 *
 * If segments is greater than two (for a Sphere, positive), it takes
 * precedence. Otherwise the minimum is used of the segments calculated based on
 * edge length and angle, rounded up to the nearest multiple of four. To get
 * numbers not divisible by four, segments must be specified.
 */
struct CircularQuality {
  /// Number of segments in a full 360-degree circle. Pass `{n}` to set just
  /// this. Partial revolves use the matching fraction of it, rounded up,
  /// ignoring an excess of one unit in the last place so floating-point error
  /// cannot add a division (see ForDivisions()). A Sphere rounds it up to a
  /// multiple of four. Values below 3 apply no constraint, except that Sphere
  /// takes any positive count.
  int segments = 0;
  /// Minimum angle in degrees between consecutive segments. The angle
  /// increases if the segments hit the minimum edge length.
  double minAngle = 10.0;
  /// Minimum length of segments. The length increases if the segments hit
  /// the minimum angle.
  double minEdgeLength = 1.0;

  int SegmentsFor(double radius) const;
  static CircularQuality ForDivisions(int divisions, double degrees);
};
/** @} */

/** @addtogroup Debug
 * @ingroup Optional
 * @{
 */

/**
 * @brief Global parameters that control debugging output. Only has an
 * effect when compiled with the MANIFOLD_DEBUG flag.
 */
struct ExecutionParams {
  /// Perform extra sanity checks and assertions on the intermediate data
  /// structures.
  bool intermediateChecks = false;
  /// Perform 3D mesh self-intersection test on intermediate boolean results to
  /// test for ϵ-validity. For debug purposes only.
  bool selfIntersectionChecks = false;
  /// Check that each Boolean does not produce any degenerate triangles. For
  /// debug purposes only. Only valid for inputs that also don't contain
  /// degenerate triangles.
  bool verifyNoDegenerates = false;
  /// If processOverlaps is false, a geometric check will be performed to assert
  /// all triangles are CCW.
  bool processOverlaps = true;
  /// Suppresses printed errors regarding CW triangles. Has no effect if
  /// processOverlaps is true.
  bool suppressErrors = false;
  /// Verbose level:
  /// - 0 for no verbose output
  /// - 1 for Boolean debug dumps on failures and invalid intermediate meshes.
  /// - 2 for Boolean timing and size statistics, plus triangulator action.
  int verbose = 0;
};
/** @} */

#ifdef MANIFOLD_DEBUG

inline std::ostream& operator<<(std::ostream& stream, const Box& box) {
  return stream << "min: " << box.min << ", " << "max: " << box.max;
}

inline std::ostream& operator<<(std::ostream& stream, const Rect& box) {
  return stream << "min: " << box.min << ", " << "max: " << box.max;
}

/**
 * Print the contents of this vector to standard output. Only exists if compiled
 * with MANIFOLD_DEBUG flag.
 */
template <typename T>
void Dump(const std::vector<T>& vec) {
  std::cout << "Vec = " << std::endl;
  for (size_t i = 0; i < vec.size(); ++i) {
    std::cout << i << ", " << vec[i] << ", " << std::endl;
  }
  std::cout << std::endl;
}

template <typename T>
void Diff(const std::vector<T>& a, const std::vector<T>& b) {
  std::cout << "Diff = " << std::endl;
  if (a.size() != b.size()) {
    std::cout << "a and b must have the same length, aborting Diff"
              << std::endl;
    return;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i])
      std::cout << i << ": " << a[i] << ", " << b[i] << std::endl;
  }
  std::cout << std::endl;
}

#endif

#if defined(MANIFOLD_DEBUG) || defined(MANIFOLD_TIMING)
struct Timer {
  std::chrono::high_resolution_clock::time_point start, end;

  void Start() { start = std::chrono::high_resolution_clock::now(); }

  void Stop() { end = std::chrono::high_resolution_clock::now(); }

  float Elapsed() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
        .count();
  }
  void Print(std::string message) {
    std::cout << "----------- " << std::round(Elapsed()) << " ms for "
              << message << std::endl;
  }
};
#endif
}  // namespace manifold
