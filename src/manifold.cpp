// Copyright 2021 The Manifold Authors.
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

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>

#include "atomic_compat.h"
#include "boolean3.h"
#include "csg_tree.h"
#include "execution_impl.h"
#include "impl.h"
#include "manifold/version.h"
#include "parallel.h"
#include "shared.h"

namespace {
using namespace manifold;

ExecutionParams manifoldParams;

// The unit normal of a plane, or nullopt for a zero or non-finite normal.
// Dividing by the largest component first keeps the length from overflowing or
// underflowing.
std::optional<vec3> UnitNormal(vec3 normal) {
  const vec3 scaled = normal / la::maxelem(la::abs(normal));
  if (!la::all(la::isfinite(scaled))) return std::nullopt;
  return la::normalize(scaled);
}

// Return the side containing the entire box, or zero when the plane is close
// enough to require the normal Boolean path. The normal must be a unit vector.
int BoxPlaneSide(Box box, vec3 normal, double originOffset, double epsilon) {
  if (!(epsilon >= 0) || !std::isfinite(epsilon)) return 0;
  double minProjection = 0;
  double maxProjection = 0;
  for (int axis = 0; axis < 3; ++axis) {
    const double a = normal[axis] * box.min[axis];
    const double b = normal[axis] * box.max[axis];
    minProjection += std::min(a, b);
    maxProjection += std::max(a, b);
  }
  if (!std::isfinite(minProjection) || !std::isfinite(maxProjection)) return 0;
  // Leave two epsilon of headroom for projection roundoff; near-boundary
  // planes continue through the Boolean path.
  if (minProjection - originOffset > 2 * epsilon) return 1;
  if (maxProjection - originOffset < -2 * epsilon) return -1;
  return 0;
}

// The cutter carries relPrecision, so cutting keeps the source's precision.
// The normal must be a unit vector.
Manifold Halfspace(Box bBox, vec3 normal, double originOffset,
                   double relPrecision) {
  Manifold cutter = Manifold::Cube(vec3(2.0), true)
                        .WithPrecision(relPrecision)
                        .Translate({1.0, 0.0, 0.0});
  double size = la::length(bBox.Center() - normal * originOffset) +
                0.5 * la::length(bBox.Size());
  cutter = cutter.Scale(vec3(size)).Translate({originOffset, 0.0, 0.0});
  double yDeg =
      degrees(-math::atan2(normal.z, la::length(vec2(normal.x, normal.y))));
  double zDeg = degrees(math::atan2(normal.y, normal.x));
  return cutter.Rotate(0.0, yDeg, zDeg);
}

// Property arrays are indexed with int, so their size must fit in one.
bool PropertiesTooLarge(int64_t numProp, size_t numPropVert) {
  return numProp * static_cast<int64_t>(numPropVert) >
         std::numeric_limits<int>::max();
}

// Converts a requested division count to int. Counts this large are rejected
// by Subdivide, so clamping only keeps the conversion defined.
int ToDivisions(double divisions) {
  if (!(divisions > 0.0)) return 0;
  return divisions < std::numeric_limits<int>::max()
             ? static_cast<int>(divisions)
             : std::numeric_limits<int>::max();
}
}  // namespace

namespace manifold {

std::array<int, 3> Version() {
  return {MANIFOLD_VERSION_MAJOR, MANIFOLD_VERSION_MINOR,
          MANIFOLD_VERSION_PATCH};
}

// Returns the {name, message} pair of an error status.
static constexpr std::pair<const char*, const char*> ErrorStrings(
    Manifold::Error error) {
  using Error = Manifold::Error;
  switch (error) {
    case Error::NoError:
      return {"NoError", "No error"};
    case Error::NonFiniteVertex:
      return {"NonFiniteVertex", "Non-finite vertex"};
    case Error::NotManifold:
      return {"NotManifold", "Not manifold"};
    case Error::VertexOutOfBounds:
      return {"VertexOutOfBounds", "Vertex index out of bounds"};
    case Error::PropertiesWrongLength:
      return {"PropertiesWrongLength", "Properties have wrong length"};
    case Error::MissingPositionProperties:
      return {"MissingPositionProperties",
              "Fewer than three properties per vertex"};
    case Error::MergeVectorsDifferentLengths:
      return {"MergeVectorsDifferentLengths",
              "Merge vectors have different lengths"};
    case Error::MergeIndexOutOfBounds:
      return {"MergeIndexOutOfBounds", "Merge index out of bounds"};
    case Error::TransformWrongLength:
      return {"TransformWrongLength", "Transform vector has wrong length"};
    case Error::RunIndexWrongLength:
      return {"RunIndexWrongLength", "Invalid run index vector"};
    case Error::FaceIDWrongLength:
      return {"FaceIDWrongLength", "Face ID vector has wrong length"};
    case Error::InvalidConstruction:
      return {"InvalidConstruction",
              "Manifold constructed with invalid parameters"};
    case Error::ResultTooLarge:
      return {"ResultTooLarge", "Result exceeds maximum size"};
    case Error::InvalidTangents:
      return {"InvalidTangents", "Invalid halfedge tangents"};
    case Error::Cancelled:
      return {"Cancelled", "Operation cancelled"};
  }
  return {"UnknownError", "Unknown error"};
}

// The bindings and tests loop over 0..Cancelled, so Cancelled must be last.
static_assert(
    std::string_view(
        ErrorStrings(static_cast<Manifold::Error>(
                         static_cast<int>(Manifold::Error::Cancelled) + 1))
            .first) == "UnknownError",
    "Cancelled is no longer the last Manifold::Error: add the new value to "
    "ManifoldError in the C bindings and move the Cancelled bound in the "
    "binding and test loops and in this assert");

const char* ErrorName(Manifold::Error error) {
  return ErrorStrings(error).first;
}

const char* ToString(Manifold::Error error) {
  return ErrorStrings(error).second;
}

/**
 * Returns the number of segments a circle of this radius gets with these
 * settings. A minAngle or minEdgeLength that is not positive (or is NaN) uses
 * the member default instead.
 *
 * @param radius For a given radius of circle, determine how many segments
 * there will be.
 */
int CircularQuality::SegmentsFor(double radius) const {
  if (segments > 2) return segments;
  const CircularQuality kDefault;
  const double angle = minAngle > 0 ? minAngle : kDefault.minAngle;
  const double length =
      minEdgeLength > 0 ? minEdgeLength : kDefault.minEdgeLength;
  // Clamp in double before the truncating cast, which is undefined for a
  // non-finite or huge radius, or a tiny angle.
  const double nSegA = 360.0 / angle;
  const double nSegL = 2.0 * std::abs(radius) * kPi / length;
  const double kMaxSeg = std::numeric_limits<int>::max() - 3;
  int nSeg = std::min(fmin(nSegA, nSegL), kMaxSeg) + 3;
  nSeg -= nSeg % 4;
  return std::max(nSeg, 4);
}

/**
 * Construct an empty Manifold.
 *
 */
Manifold::Manifold() : pNode_{std::make_shared<CsgLeafNode>()} {}
Manifold::~Manifold() = default;
Manifold::Manifold(Manifold&&) noexcept = default;
Manifold& Manifold::operator=(Manifold&&) noexcept = default;

// The defaulted move ops leave the source without a mutex, so the copy ops
// below must handle a moved-from Manifold on either side.
Manifold::Manifold(const Manifold& other) {
  if (!other.pNodeMutex_) return;
  std::lock_guard<Mutex> lock(*other.pNodeMutex_);
  pNode_ = other.pNode_;
  AtomicStoreShared(&ctx_, AtomicLoadShared(&other.ctx_));
}

Manifold::Manifold(std::shared_ptr<CsgNode> pNode) : pNode_(pNode) {}

Manifold::Manifold(std::shared_ptr<Impl> pImpl_)
    : pNode_(std::make_shared<CsgLeafNode>(pImpl_)) {}

Manifold Manifold::Invalid() {
  auto pImpl_ = std::make_shared<Impl>();
  pImpl_->status_ = Error::InvalidConstruction;
  return Manifold(pImpl_);
}

Manifold Manifold::PropagateStatus(Error status) {
  auto pImpl = std::make_shared<Impl>();
  pImpl->status_ = status;
  return Manifold(pImpl);
}

Manifold Manifold::FromImpl(std::shared_ptr<Impl> pImpl) {
  return Manifold(std::move(pImpl));
}

Manifold& Manifold::operator=(const Manifold& other) {
  if (this != &other) {
    if (!other.pNodeMutex_) return *this = Manifold(other);
    if (!pNodeMutex_) pNodeMutex_ = std::make_shared<Mutex>();
    ScopedLock<Mutex, Mutex> lock(*pNodeMutex_, *other.pNodeMutex_);
    pNode_ = other.pNode_;
    AtomicStoreShared(&ctx_, AtomicLoadShared(&other.ctx_));
  }
  return *this;
}

/**
 * Returns a copy of this Manifold with the given ExecutionContext attached.
 * The attachment is consumed by the eager ops on the result (Status,
 * WithPrecision, GetPrecision, the Refine family, Hull, ConvexDecomposition,
 * MinkowskiSum / MinkowskiDifference). Every other op that returns a Manifold
 * produces a result with no attached ctx. A raw copy preserves the attachment.
 * See ExecutionContext in common.h for the full model.
 */
Manifold Manifold::WithContext(const ExecutionContext& ctx) const {
  Manifold result = *this;
  AtomicStoreShared(&result.ctx_, ctx.impl_);
  return result;
}

std::shared_ptr<CsgNode> Manifold::LoadPNode() const {
  std::lock_guard<Mutex> lock(*pNodeMutex_);
  return pNode_;
}

CsgLeafNode& Manifold::GetCsgLeafNode(ExecutionContext::Impl* ctx) const {
  std::lock_guard<Mutex> lock(*pNodeMutex_);
  if (pNode_->GetNodeType() != CsgNodeType::Leaf) {
    // Reset the counters only when Booleans remain to evaluate. An evaluated
    // op node counts as one leaf, so a call with no Boolean work leaves the
    // ctx's progress from its last evaluation untouched. The cancel flag is
    // never reset: sticky cancel is part of the documented API contract (see
    // ExecutionContext in common.h).
    const size_t leaves = ctx != nullptr ? pNode_->NumLeaves() : 0;
    if (leaves > 1) {
      const int booleans = static_cast<int>(leaves - 1);
      // Reset numerators before denominators so a concurrent `Progress()`
      // observer cannot see (old donePhases / new totalPhases), which could
      // yield Progress > 1.0 transiently when a ctx is reused across evals.
      ctx->doneBooleans.store(0, std::memory_order_relaxed);
      ctx->donePhases.store(0, std::memory_order_relaxed);
      ctx->totalBooleans.store(booleans, std::memory_order_relaxed);
      ctx->totalPhases.store(booleans * kPhasesPerBoolean,
                             std::memory_order_relaxed);
    }
    pNode_ = pNode_->ToLeafNode(ctx);
  }
  return *std::static_pointer_cast<CsgLeafNode>(pNode_);
}

/**
 * Convert a MeshGL into a Manifold, retaining its properties and merging only
 * the positions according to the merge vectors. Will return an empty Manifold
 * and set an Error Status if the result is not an oriented 2-manifold.
 * Triangles with a repeated vertex after merging are dropped. Other degenerate
 * triangles are kept. Use RemoveDegenerates() to collapse them.
 *
 * All fields are read, making this structure suitable for a lossless round-trip
 * of data from GetMeshGL. For multi-material input, use ReserveIDs to set a
 * unique originalID for each material, and sort the materials into triangle
 * runs.
 *
 * The result has relative precision kDefaultRelativePrecision. Precision is
 * not stored in the mesh, so use WithPrecision() to change it after ingest.
 *
 * The conversion runs in this constructor, so it cannot be cancelled or report
 * progress. Use ExecutionContext::FromMeshGL for that.
 *
 * @param meshGL The input MeshGL.
 */
Manifold::Manifold(const MeshGL& meshGL)
    : pNode_(std::make_shared<CsgLeafNode>(std::make_shared<Impl>(meshGL))) {}

/**
 * Convert a MeshGL64 into a Manifold, retaining its properties and merging only
 * the positions according to the merge vectors. Will return an empty Manifold
 * and set an Error Status if the result is not an oriented 2-manifold.
 * Triangles with a repeated vertex after merging are dropped. Other degenerate
 * triangles are kept. Use RemoveDegenerates() to collapse them.
 *
 * All fields are read, making this structure suitable for a lossless round-trip
 * of data from GetMeshGL64. For multi-material input, use ReserveIDs to set a
 * unique originalID for each material, and sort the materials into triangle
 * runs.
 *
 * The result has relative precision kMinRelativePrecision. Precision is not
 * stored in the mesh, so use WithPrecision() to change it after ingest.
 *
 * The conversion runs in this constructor, so it cannot be cancelled or report
 * progress. Use ExecutionContext::FromMeshGL for that.
 *
 * @param meshGL64 The input MeshGL64.
 */
Manifold::Manifold(const MeshGL64& meshGL64)
    : pNode_(std::make_shared<CsgLeafNode>(std::make_shared<Impl>(meshGL64))) {}

/**
 * Returns a MeshGL that is designed
 * to easily push into a renderer, including all interleaved vertex properties
 * that may have been input. It also includes relations to all the input meshes
 * that form a part of this result and the transforms applied to each.
 *
 * For each run that records normals (runFlags bit 1), the first three extra
 * property channels contain world-frame normals. Non-original results
 * normalize them for graphics output. Their run transforms are retained as
 * metadata and must not be applied again to the normal channels.
 *
 * Unflagged values in those channels are ordinary properties. To have normals
 * follow transforms, use `CalculateNormals()` or `FlagNormals()` on every
 * operand, or import a MeshGL with runFlags bit 1 set.
 */
MeshGL Manifold::GetMeshGL() const {
  const Impl& impl = *GetCsgLeafNode().GetImpl();
  return GetMeshGLImpl<float, uint32_t>(impl);
}

/**
 * Returns a MeshGL64 that is designed
 * to easily push into a renderer, including all interleaved vertex properties
 * that may have been input. It also includes relations to all the input meshes
 * that form a part of this result and the transforms applied to each.
 *
 * For each run that records normals (runFlags bit 1), the first three extra
 * property channels contain world-frame normals. Non-original results
 * normalize them for graphics output. Their run transforms are retained as
 * metadata and must not be applied again to the normal channels.
 *
 * Unflagged values in those channels are ordinary properties. To have normals
 * follow transforms, use `CalculateNormals()` or `FlagNormals()` on every
 * operand, or import a MeshGL with runFlags bit 1 set.
 */
MeshGL64 Manifold::GetMeshGL64() const {
  const Impl& impl = *GetCsgLeafNode().GetImpl();
  return GetMeshGLImpl<double, uint64_t>(impl);
}

/**
 * Does the Manifold have any triangles?
 */
bool Manifold::IsEmpty() const { return GetCsgLeafNode().GetImpl()->IsEmpty(); }
/**
 * Returns the error status of this Manifold. This is the way to check for
 * errors, since the library reports them only through this status. A failed
 * constructor or operation always gives an empty Manifold, and its status
 * carries on through later operations like NaN propagation, so an error
 * doesn't get mysteriously lost. Invalid parameters, such as a non-finite or
 * negative size, give InvalidConstruction. Empty Manifolds may still show
 * NoError: empty input gives empty output with no error, as does the
 * intersection of non-overlapping meshes.
 */
Manifold::Error Manifold::Status() const {
  // Routes through any attached ExecutionContext (see WithContext). The
  // atomic_load temporary pins the Impl's lifetime for the duration of the full
  // expression -- through the lazy eval inside GetCsgLeafNode -- so a
  // concurrent op= reseating ctx_ on this Manifold can't free the Impl out
  // from under us.
  return GetCsgLeafNode(AtomicLoadShared(&ctx_).get()).GetImpl()->status_;
}
/**
 * The number of vertices in the Manifold.
 */
size_t Manifold::NumVert() const {
  return GetCsgLeafNode().GetImpl()->NumVert();
}
/**
 * The number of edges in the Manifold.
 */
size_t Manifold::NumEdge() const {
  return GetCsgLeafNode().GetImpl()->NumEdge();
}
/**
 * The number of triangles in the Manifold.
 */
size_t Manifold::NumTri() const { return GetCsgLeafNode().GetImpl()->NumTri(); }
/**
 * The number of properties per vertex in the Manifold.
 */
size_t Manifold::NumProp() const {
  return GetCsgLeafNode().GetImpl()->NumProp();
}
/**
 * The number of property vertices in the Manifold. This will always be >=
 * NumVert, as some physical vertices may be duplicated to account for different
 * properties on different neighboring triangles.
 */
size_t Manifold::NumPropVert() const {
  return GetCsgLeafNode().GetImpl()->NumPropVert();
}

/**
 * Returns the axis-aligned bounding box of all the Manifold's vertices.
 */
Box Manifold::BoundingBox() const { return GetCsgLeafNode().GetImpl()->bBox_; }

/**
 * Returns the epsilon value of this Manifold's vertices: its relative
 * precision times its bounding box scale, or -1 if it is empty. This is the
 * value of &epsilon; defining
 * [&epsilon;-valid](https://github.com/elalish/manifold/wiki/Manifold-Library#definition-of-%CE%B5-valid).
 */
double Manifold::GetEpsilon() const {
  const auto impl = GetCsgLeafNode().GetImpl();
  return impl->IsEmpty() ? -1 : impl->epsilon_;
}

/**
 * Evaluates this Manifold and returns it with the given relative precision,
 * which defines what counts as coplanar or degenerate. The geometry is not
 * recomputed: the precision applies only to later operations. Booleans and
 * other operations on several Manifolds use the smallest precision among their
 * non-empty inputs.
 *
 * @param relPrecision The relative precision. 0, negative values, NaN and
 * infinity give kDefaultRelativePrecision, even for a Manifold made from
 * MeshGL64. Positive values below
 * kMinRelativePrecision are raised to it, so pass kMinRelativePrecision for the
 * finest.
 */
Manifold Manifold::WithPrecision(double relPrecision) const {
  relPrecision = relPrecision > 0 && std::isfinite(relPrecision)
                     ? std::max(kMinRelativePrecision, relPrecision)
                     : kDefaultRelativePrecision;
  return Manifold(GetCsgLeafNode(AtomicLoadShared(&ctx_).get())
                      .WithPrecision(relPrecision));
}

/**
 * Returns the relative precision of this Manifold. A Manifold made from
 * MeshGL or built by a factory such as Cube(), Extrude(), LevelSet() or Hull()
 * of points has kDefaultRelativePrecision. One made from MeshGL64 or by
 * ReadOBJ() has kMinRelativePrecision. WithPrecision() sets it, other
 * operations on one Manifold keep it, and operations on several take the
 * smallest among their non-empty inputs. An empty Boolean or Minkowski result
 * takes the smallest among all its inputs.
 */
double Manifold::GetPrecision() const {
  return GetCsgLeafNode(AtomicLoadShared(&ctx_).get()).RelPrecision();
}

/**
 * Return a simplified copy of the manifold. The tolerance controls the local
 * error when collapsing edges, measured relative to nearby face planes.
 * Simplification tends to remove features thinner than the tolerance. If any
 * edges are modified, existing halfedge tangents (e.g. from SmoothByNormals())
 * are cleared because the stored Bezier vectors and quad markers no longer
 * match the retriangulated edges.
 * @param tolerance Simplification tolerance, lower-bounded by the manifold's
 * epsilon. NaN is treated as 0.
 */
Manifold Manifold::Simplify(double tolerance) const {
  auto leafImpl = GetCsgLeafNode().GetImpl();
  if (leafImpl->status_ != Error::NoError)
    return PropagateStatus(leafImpl->status_);
  auto impl = std::make_shared<Impl>(*leafImpl);
  impl->RemoveDegenerates();
  impl->Decimate(tolerance);
  impl->SortGeometry();
  return Manifold(impl);
}

/**
 * Returns a copy of the manifold with all degenerate triangles removed, as well
 * as collapsing coplanar edges that are not important boundaries. If any edges
 * are modified, existing halfedge tangents (e.g. from SmoothByNormals()) are
 * cleared because the stored Bezier vectors and quad markers no longer match
 * the updated topology.
 */
Manifold Manifold::RemoveDegenerates() const {
  auto leafImpl = GetCsgLeafNode().GetImpl();
  if (leafImpl->status_ != Error::NoError)
    return PropagateStatus(leafImpl->status_);
  auto impl = std::make_shared<Impl>(*leafImpl);
  impl->RemoveDegenerates();
  impl->SortGeometry();
  return Manifold(impl);
}

/**
 * The genus is a topological property of the manifold, representing the number
 * of "handles". A sphere is 0, torus 1, etc. It is only meaningful for a single
 * mesh, so it is best to call Decompose() first.
 */
int Manifold::Genus() const {
  int chi = NumVert() - NumEdge() + NumTri();
  return 1 - chi / 2;
}

/**
 * Returns the surface area of the manifold.
 */
double Manifold::SurfaceArea() const {
  return GetCsgLeafNode().GetImpl()->GetProperty(Impl::Property::SurfaceArea);
}

/**
 * Returns the volume of the manifold. Negative volume is considered a class of
 * overlapped geometry and should be avoided as much as self-intersection.
 */
double Manifold::Volume() const {
  return GetCsgLeafNode().GetImpl()->GetProperty(Impl::Property::Volume);
}

/**
 * Returns the centroid of the manifold's volume, which is the center of mass if
 * the density is even. It is NaN if the manifold is empty or has no volume
 * beyond rounding error.
 */
vec3 Manifold::Centroid() const {
  return GetCsgLeafNode().GetImpl()->Centroid();
}

/**
 * If this mesh is an original, this returns its meshID that can be referenced
 * by product manifolds' MeshRelation. If this manifold is a product, this
 * returns -1. The ID 0 is special, indicating this ID is not unique to this
 * object. ID 0 is the default, allowing maximum simplification of coplanar
 * faces.
 */
int Manifold::OriginalID() const {
  return GetCsgLeafNode().GetImpl()->meshRelation_.originalID;
}

/**
 * This removes all relations (originalID, faceID, transform) to ancestor meshes
 * and this new Manifold is marked an original. It also recreates faces
 * - these don't get joined at boundaries where originalID changes, so the
 * reset may allow triangles of flat faces to be further collapsed with
 * RemoveDegenerates().
 *
 * If only some of the input recorded normals, the result keeps two runs with
 * this ID, one for the triangles with normals and one for the rest.
 *
 * @param id The ID to assign to this manifold. If negative (the default), a new
 * ID is assigned. Use zero to match all default-constructed manifolds, thus not
 * keeping track of the joints between input manifolds.
 */
Manifold Manifold::AsOriginal(int id) const {
  auto oldImpl = GetCsgLeafNode().GetImpl();
  if (oldImpl->status_ != Error::NoError)
    return PropagateStatus(oldImpl->status_);
  auto newImpl = std::make_shared<Impl>(*oldImpl);
  newImpl->InitializeOriginal(id);
  newImpl->SetFaceAndVertNormals();
  return Manifold(std::make_shared<CsgLeafNode>(newImpl));
}

/**
 * Returns the first of n sequential new unique mesh IDs for marking sets of
 * triangles that can be looked up after further operations. Assign to
 * MeshGL.runOriginalID vector.
 */
uint32_t Manifold::ReserveIDs(uint32_t n) {
  return Manifold::Impl::ReserveIDs(n);
}

/**
 * The triangle normal vectors are saved over the course of operations rather
 * than recalculated to avoid rounding error. This checks that triangles still
 * match their normal vectors within GetEpsilon().
 */
bool Manifold::MatchesTriNormals() const {
  const auto impl = GetCsgLeafNode().GetImpl();
  return impl->MatchesTriNormals(impl->epsilon_, /*checkFlat=*/true);
}

/**
 * Returns true if properties are shared everywhere except across mesh
 * boundaries. This is not true in general, but only because an input mesh may
 * have property discontinuities. For simple input meshes where properties are
 * 1:1 with verts, this HasSimpleProps condition should still be true after any
 * combination of boolean operations and simplifications. CalculateNormals()
 * will cause this to be false anytime the mesh contains a sharp edge.
 */
bool Manifold::HasSimpleProps() const {
  return GetCsgLeafNode().GetImpl()->HasSimpleProps();
}

/**
 * The number of triangles that are colinear within GetEpsilon(). This library
 * attempts to remove all of these, but it cannot always remove all of them
 * without changing the mesh by too much.
 */
size_t Manifold::NumDegenerateTris() const {
  return GetCsgLeafNode().GetImpl()->NumDegenerateTris();
}

/**
 * Converts triangle IDs to face IDs. This enables RelatedGL to work by
 * providing a mapping back to the original input triangles. It is not a good
 * idea to use generally because by making unique faceIDs, it prevents
 * collapsing coplanar edges.
 */
Manifold Manifold::TriID2FaceID() const {
  auto oldImpl = GetCsgLeafNode().GetImpl();
  if (oldImpl->status_ != Error::NoError)
    return PropagateStatus(oldImpl->status_);
  auto newImpl = std::make_shared<Impl>(*oldImpl);

  auto& triRef = newImpl->meshRelation_.triRef;
  for_each_n(autoPolicy(triRef.size()), triRef.begin(), triRef.size(),
             [&](TriRef& ref) { ref.faceID = ref.triID; });
  return Manifold(newImpl);
}

/**
 * Move this Manifold in space. This operation can be chained. Transforms are
 * combined and applied lazily.
 *
 * @param v The vector to add to every vertex.
 */
Manifold Manifold::Translate(vec3 v) const {
  return Manifold(LoadPNode()->Translate(v));
}

/**
 * Scale this Manifold in space. This operation can be chained. Transforms are
 * combined and applied lazily.
 *
 * @param v The vector to multiply every vertex by per component.
 */
Manifold Manifold::Scale(vec3 v) const {
  return Manifold(LoadPNode()->Scale(v));
}

/**
 * Applies an Euler angle rotation to the manifold, This operation can be
 * chained. Transforms are combined and applied lazily.
 *
 * We use degrees so that we can minimize rounding error, and eliminate it
 * completely for any multiples of 90 degrees. Additionally, more efficient code
 * paths are used to update the manifold when the transforms only rotate by
 * multiples of 90 degrees.
 *
 * From the reference frame of the model being rotated, rotations are applied in
 * *z-y'-x"* order. That is yaw first, then pitch and finally roll.
 *
 * From the global reference frame, a model will be rotated in *x-y-z* order.
 * That is about the global X axis, then global Y axis, and finally global Z.
 *
 * @param xDegrees First rotation, degrees about the global X-axis.
 * @param yDegrees Second rotation, degrees about the global Y-axis.
 * @param zDegrees Third rotation, degrees about the global Z-axis.
 */
Manifold Manifold::Rotate(double xDegrees, double yDegrees,
                          double zDegrees) const {
  return Manifold(LoadPNode()->Rotate(xDegrees, yDegrees, zDegrees));
}

/**
 * Transform this Manifold in space. The first three columns form a 3x3 matrix
 * transform and the last is a translation vector. This operation can be
 * chained. Transforms are combined and applied lazily.
 *
 * @param m The affine transform matrix to apply to all the vertices.
 */
Manifold Manifold::Transform(const mat3x4& m) const {
  return Manifold(LoadPNode()->Transform(m));
}

/**
 * Mirror this Manifold over the plane described by the unit form of the given
 * normal vector. A zero normal, or one with a non-finite component, gives
 * InvalidConstruction unless this Manifold already has an error. This operation
 * can be chained. Transforms are combined and applied lazily.
 *
 * @param normal The normal vector of the plane to be mirrored over
 */
Manifold Manifold::Mirror(vec3 normal) const {
  const std::optional<vec3> n = UnitNormal(normal);
  if (!n) {
    // An invalid normal must not hide an existing error. Valid mirrors stay
    // deferred, and Impl::Transform propagates errors.
    const Error status = GetCsgLeafNode().GetImpl()->status_;
    return PropagateStatus(
        status != Error::NoError ? status : Error::InvalidConstruction);
  }
  auto m = mat3x4(mat3(la::identity) - 2.0 * la::outerprod(*n, *n), vec3());
  return Manifold(LoadPNode()->Transform(m));
}

/**
 * This function does not change the topology, but allows the vertices to be
 * moved according to any arbitrary input function. It is easy to create a
 * function that warps a geometrically valid object into one which overlaps, but
 * that is not checked here, so it is up to the user to choose their function
 * with discretion. RemoveOverlaps() resolves them.
 *
 * Clears smoothing tangents and the recorded-normal flags. All property
 * values, including previous normals, are preserved; those normals may no
 * longer match the warped surface.
 * Re-call `CalculateNormals()` and `SmoothByNormals()` to smooth the new
 * geometry, or use `Transform()` to preserve smoothing under an affine change.
 *
 * @param warpFunc A function that modifies a given vertex position.
 */
Manifold Manifold::Warp(std::function<void(vec3&)> warpFunc) const {
  auto oldImpl = GetCsgLeafNode().GetImpl();
  if (oldImpl->status_ != Error::NoError)
    return PropagateStatus(oldImpl->status_);
  auto pImpl = std::make_shared<Impl>(*oldImpl);
  pImpl->Warp(warpFunc);
  return Manifold(std::make_shared<CsgLeafNode>(pImpl));
}

/**
 * Same as Manifold::Warp but calls warpFunc with
 * a VecView which is roughly equivalent to std::span
 * pointing to all vec3 elements to be modified in-place. Like Warp, this
 * clears smoothing tangents and recorded-normal flags while preserving all
 * property values. Re-call `CalculateNormals()` and `SmoothByNormals()` to
 * smooth the new geometry.
 *
 * @param warpFunc A function that modifies multiple vertex positions.
 */
Manifold Manifold::WarpBatch(
    std::function<void(VecView<vec3>)> warpFunc) const {
  auto oldImpl = GetCsgLeafNode().GetImpl();
  if (oldImpl->status_ != Error::NoError)
    return PropagateStatus(oldImpl->status_);
  auto pImpl = std::make_shared<Impl>(*oldImpl);
  pImpl->WarpBatch(warpFunc);
  return Manifold(std::make_shared<CsgLeafNode>(pImpl));
}

/**
 * Create a new copy of this manifold with updated vertex properties by
 * supplying a function that takes the existing position and properties as
 * input. You may specify any number of output properties, allowing creation and
 * removal of channels. Note: undefined behavior will result if you read past
 * the number of input properties or write past the number of output properties.
 *
 * If propFunc is a nullptr, this function will just set the channel to zeroes.
 *
 * Any normals recording set by `CalculateNormals()` or `FlagNormals()` is
 * preserved if numProp is at least 3, and dropped otherwise. If this starts or
 * stops storing normals in slot 0..2, call `FlagNormals()` on the result.
 *
 * @param numProp The new number of properties per vertex.
 * @param propFunc A function that modifies the properties of a given vertex.
 */
Manifold Manifold::SetProperties(
    int numProp,
    std::function<void(double* newProp, vec3 position, const double* oldProp)>
        propFunc) const {
  auto leafImpl = GetCsgLeafNode().GetImpl();
  if (leafImpl->status_ != Error::NoError)
    return PropagateStatus(leafImpl->status_);
  if (numProp < 0) return Invalid();
  if (PropertiesTooLarge(numProp, leafImpl->NumPropVert()))
    return PropagateStatus(Error::ResultTooLarge);
  auto pImpl = std::make_shared<Impl>(*leafImpl);
  const int oldNumProp = NumProp();
  const Vec<double> oldProperties = std::move(pImpl->properties_);

  if (numProp == 0) {
    pImpl->properties_.clear();
  } else {
    pImpl->properties_ = Vec<double>(numProp * NumPropVert(), 0);
    if (propFunc != nullptr) {
      for_each_n(ExecutionPolicy::Seq, countAt(0), NumTri(), [&](int tri) {
        for (int i : {0, 1, 2}) {
          const int edge = 3 * tri + i;
          const int vert = pImpl->halfedge_.Start(edge);
          const int propVert = pImpl->halfedge_.Prop(edge);
          propFunc(&pImpl->properties_[numProp * propVert],
                   pImpl->vertPos_[vert],
                   oldProperties.data() + oldNumProp * propVert);
        }
      });
    }
  }

  pImpl->numProp_ = numProp;
  // Normals need slots 0..2, so with fewer channels the recording is dropped.
  if (numProp < 3) {
    for (auto& m : pImpl->meshRelation_.meshIDtransform) {
      m.second.hasNormals = false;
    }
  }
  return Manifold(std::make_shared<CsgLeafNode>(pImpl));
}

/**
 * Curvature is the inverse of the radius of curvature, and signed such that
 * positive is convex and negative is concave. There are two orthogonal
 * principal curvatures at any point on a manifold, with one maximum and the
 * other minimum. Gaussian curvature is their product, while mean
 * curvature is their sum. This approximates them for every vertex and assigns
 * them as vertex properties on the given channels.
 *
 * @param gaussianIdx The property channel index in which to store the Gaussian
 * curvature. An index < 0 will be ignored (stores nothing). The property set
 * will be automatically expanded to include the channel index specified.
 *
 * @param meanIdx The property channel index in which to store the mean
 * curvature. An index < 0 will be ignored (stores nothing). The property set
 * will be automatically expanded to include the channel index specified.
 */
Manifold Manifold::CalculateCurvature(int gaussianIdx, int meanIdx) const {
  auto leafImpl = GetCsgLeafNode().GetImpl();
  if (leafImpl->status_ != Error::NoError)
    return PropagateStatus(leafImpl->status_);
  if (PropertiesTooLarge(std::max(gaussianIdx, meanIdx) + int64_t(1),
                         leafImpl->NumPropVert()))
    return PropagateStatus(Error::ResultTooLarge);
  auto pImpl = std::make_shared<Impl>(*leafImpl);
  pImpl->CalculateCurvature(gaussianIdx, meanIdx);
  return Manifold(std::make_shared<CsgLeafNode>(pImpl));
}

/**
 * Fills in vertex properties for normal vectors, calculated from the mesh
 * geometry.
 *
 * Normals are stored in the first three extra property channels (MeshGL
 * channels 3, 4, 5). The Manifold records them per mesh ID so subsequent
 * `GetMeshGL()` and `GetMeshGL64()` return world-frame normals and mark each
 * output run via runFlags bit 1.
 *
 * To record normals written with `SetProperties()`, use `FlagNormals()`.
 *
 * @param minSharpAngle Any edges with angles greater than this value will
 * remain sharp, getting different normal vector properties on each side of the
 * edge. Default is 52.5 degrees. With a value of zero, the model is faceted
 * and all normals match their triangle normals, but in this case it would be
 * better not to calculate normals at all.
 */
Manifold Manifold::CalculateNormals(double minSharpAngle) const {
  auto leafImpl = GetCsgLeafNode().GetImpl();
  if (leafImpl->status_ != Error::NoError)
    return PropagateStatus(leafImpl->status_);
  if (PropertiesTooLarge(3, leafImpl->NumPropVert()))
    return PropagateStatus(Error::ResultTooLarge);
  auto pImpl = std::make_shared<Impl>(*leafImpl);
  pImpl->SetNormals(minSharpAngle);
  for (auto& m : pImpl->meshRelation_.meshIDtransform) {
    m.second.hasNormals = true;
  }
  return Manifold(std::make_shared<CsgLeafNode>(pImpl));
}

/**
 * Sets whether the first three extra property channels (MeshGL channels 3, 4,
 * 5) are recorded as vertex normals. No property values change. Recorded
 * normals follow transforms and Booleans, while other properties do not.
 *
 * `CalculateNormals()` already records the normals it writes. Use this for
 * normals that you write with `SetProperties()`, before any transform they
 * should follow. They should be outward unit vectors in the current frame of
 * this Manifold, or zero if missing.
 *
 * This does nothing if there are fewer than three extra property channels.
 *
 * @param hasNormals True to record the channels as normals, false to treat them
 * as ordinary properties.
 */
Manifold Manifold::FlagNormals(bool hasNormals) const {
  auto leafImpl = GetCsgLeafNode().GetImpl();
  if (leafImpl->status_ != Error::NoError)
    return PropagateStatus(leafImpl->status_);
  auto pImpl = std::make_shared<Impl>(*leafImpl);
  if (pImpl->NumProp() >= 3) {
    for (auto& m : pImpl->meshRelation_.meshIDtransform) {
      m.second.hasNormals = hasNormals;
    }
  }
  return Manifold(std::make_shared<CsgLeafNode>(pImpl));
}

/**
 * Smooths out the Manifold by filling in the halfedgeTangent vectors. The
 * geometry will remain unchanged until Refine, RefineToLength, or
 * RefineToTolerance is called to interpolate the surface. This version uses the
 * standard vertex normal properties to define the tangent vectors. Zero-length
 * normals are considered missing and will defer to their neighboring normals
 * instead. If all normals are missing, the vertex pseudonormal will be used.
 *
 * Fewer than three properties count as missing normals. Any vertex where
 * multiple normals exist and don't agree will result in a sharp edge.
 *
 * The normals are read in the current frame of this Manifold. They only follow
 * earlier transforms if they were recorded, see `FlagNormals()`.
 */
Manifold Manifold::SmoothByNormals() const {
  auto leafImpl = GetCsgLeafNode().GetImpl();
  if (leafImpl->status_ != Error::NoError)
    return PropagateStatus(leafImpl->status_);
  auto pImpl = std::make_shared<Impl>(*leafImpl);
  if (!IsEmpty()) {
    pImpl->CreateTangents();
  }
  return Manifold(std::make_shared<CsgLeafNode>(pImpl));
}

/**
 * Increase the density of the mesh by splitting every edge into n pieces. For
 * instance, with n = 2, each triangle will be split into 4 triangles. Quads
 * will ignore their interior triangle bisector. These will all be coplanar (and
 * will not be immediately collapsed) unless the Mesh/Manifold has
 * halfedgeTangents specified (e.g. from SmoothByNormals()), in which
 * case the new vertices will be moved to the interpolated surface according to
 * their barycentric coordinates. Any normals recording is preserved; the new
 * verts get linearly-interpolated normals, which are less precise than
 * recomputed ones but still meaningful.
 *
 * @param n The number of pieces to split every edge into. Must be > 1.
 */
Manifold Manifold::Refine(int n) const {
  auto ctx = AtomicLoadShared(&ctx_);
  auto leafImpl = GetCsgLeafNode(ctx.get()).GetImpl();
  if (leafImpl->status_ != Error::NoError)
    return PropagateStatus(leafImpl->status_);
  auto pImpl = std::make_shared<Impl>(*leafImpl);
  if (n > 1) {
    pImpl->Refine([n](vec3, vec4, vec4) { return n - 1; }, false, ctx.get());
  }
  return Manifold(std::make_shared<CsgLeafNode>(pImpl));
}

/**
 * Increase the density of the mesh by splitting each edge into pieces of
 * roughly the input length. Interior verts are added to keep the rest of the
 * triangulation edges also of roughly the same length. If halfedgeTangents are
 * present (e.g. from SmoothByNormals()), the new vertices will be moved
 * to the interpolated surface according to their barycentric coordinates. Quads
 * will ignore their interior triangle bisector. Any normals recording is
 * preserved; the new verts get linearly-interpolated normals, which are less
 * precise than recomputed ones but still meaningful.
 *
 * @param length The length that edges will be broken down to. Its sign is
 * ignored, and zero or NaN is an error.
 */
Manifold Manifold::RefineToLength(double length) const {
  length = std::abs(length);
  auto ctx = AtomicLoadShared(&ctx_);
  auto leafImpl = GetCsgLeafNode(ctx.get()).GetImpl();
  if (leafImpl->status_ != Error::NoError)
    return PropagateStatus(leafImpl->status_);
  if (!(length > 0)) return Invalid();
  auto pImpl = std::make_shared<Impl>(*leafImpl);
  pImpl->Refine(
      [length](vec3 edge, vec4, vec4) {
        return ToDivisions(la::length(edge) / length);
      },
      false, ctx.get());
  return Manifold(std::make_shared<CsgLeafNode>(pImpl));
}

/**
 * Increase the density of the mesh by splitting each edge into pieces such that
 * any point on the resulting triangles is roughly within tolerance of the
 * smoothly curved surface defined by the tangent vectors. This means tightly
 * curving regions will be divided more finely than smoother regions. If
 * halfedgeTangents are not present, the result will simply be a copy of the
 * original. Quads will ignore their interior triangle bisector. Any normals
 * recording is preserved; the new verts get linearly-interpolated normals.
 *
 * @param tolerance The desired maximum distance between the faceted mesh
 * produced and the exact smoothly curving surface. All vertices are exactly on
 * the surface, within rounding error. Its sign is ignored, and zero or NaN is
 * an error.
 */
Manifold Manifold::RefineToTolerance(double tolerance) const {
  tolerance = std::abs(tolerance);
  auto ctx = AtomicLoadShared(&ctx_);
  auto leafImpl = GetCsgLeafNode(ctx.get()).GetImpl();
  if (leafImpl->status_ != Error::NoError)
    return PropagateStatus(leafImpl->status_);
  if (!(tolerance > 0)) return Invalid();
  auto pImpl = std::make_shared<Impl>(*leafImpl);
  if (!pImpl->halfedgeTangent_.empty()) {
    pImpl->Refine(
        [tolerance](vec3 edge, vec4 tangentStart, vec4 tangentEnd) {
          const vec3 edgeNorm = SafeNormalize(edge);
          // Weight heuristic
          const vec3 tStart = vec3(tangentStart);
          const vec3 tEnd = vec3(tangentEnd);
          // Perpendicular to edge
          const vec3 start = tStart - edgeNorm * la::dot(edgeNorm, tStart);
          const vec3 end = tEnd - edgeNorm * la::dot(edgeNorm, tEnd);
          // Circular arc result plus heuristic term for non-circular curves
          const double d = 0.5 * (la::length(start) + la::length(end)) +
                           la::length(start - end);
          return ToDivisions(std::sqrt(3 * d / (4 * tolerance)));
        },
        true, ctx.get());
  }
  return Manifold(std::make_shared<CsgLeafNode>(pImpl));
}

/**
 * The central operation of this library: the Boolean combines two manifolds
 * into another by calculating their intersections and removing the unused
 * portions.
 * [&epsilon;-valid](https://github.com/elalish/manifold/wiki/Manifold-Library#definition-of-%CE%B5-valid)
 * inputs will produce &epsilon;-valid output. &epsilon;-invalid input may fail
 * triangulation.
 *
 * These operations are optimized to produce nearly-instant results if either
 * input is empty or their bounding boxes do not overlap.
 *
 * The result uses the smaller relative precision of the two inputs, ignoring
 * an empty input unless the result is also empty. See WithPrecision().
 *
 * @param second The other Manifold.
 * @param op The type of operation to perform.
 */
Manifold Manifold::Boolean(const Manifold& second, OpType op) const {
  return Manifold(LoadPNode()->Boolean(second.LoadPNode(), op));
}

/**
 * Perform the given boolean operation on a list of Manifolds. In case of
 * Subtract, all Manifolds in the tail are differenced from the head. The
 * empty-input case returns a default-constructed Manifold; the
 * single-input case returns the input unchanged, without any attached
 * ExecutionContext. The result's relative precision follows the same rule as
 * Boolean().
 */
Manifold Manifold::BatchBoolean(const std::vector<Manifold>& manifolds,
                                OpType op) {
  if (manifolds.size() == 0)
    return Manifold();
  else if (manifolds.size() == 1)
    return Manifold(manifolds[0].LoadPNode());
  std::vector<std::shared_ptr<CsgNode>> children;
  children.reserve(manifolds.size());
  for (const auto& m : manifolds) children.push_back(m.LoadPNode());
  return Manifold(std::make_shared<CsgOpNode>(children, op));
}

/**
 * Shorthand for Boolean Union.
 */
Manifold Manifold::operator+(const Manifold& Q) const {
  return Boolean(Q, OpType::Add);
}

/**
 * Shorthand for Boolean Union assignment.
 */
Manifold& Manifold::operator+=(const Manifold& Q) {
  *this = *this + Q;
  return *this;
}

/**
 * Shorthand for Boolean Difference.
 */
Manifold Manifold::operator-(const Manifold& Q) const {
  return Boolean(Q, OpType::Subtract);
}

/**
 * Shorthand for Boolean Difference assignment.
 */
Manifold& Manifold::operator-=(const Manifold& Q) {
  *this = *this - Q;
  return *this;
}

/**
 * Shorthand for Boolean Intersection.
 */
Manifold Manifold::operator^(const Manifold& Q) const {
  return Boolean(Q, OpType::Intersect);
}

/**
 * Shorthand for Boolean Intersection assignment.
 */
Manifold& Manifold::operator^=(const Manifold& Q) {
  *this = *this ^ Q;
  return *this;
}

/**
 * Split cuts this manifold in two using the cutter manifold. The first result
 * is the intersection, second is the difference. This is more efficient than
 * doing them separately.
 *
 * @param cutter
 */
std::pair<Manifold, Manifold> Manifold::Split(const Manifold& cutter) const {
  auto impl1 = GetCsgLeafNode().GetImpl();
  auto impl2 = cutter.GetCsgLeafNode().GetImpl();

  Boolean3 boolean(*impl1, *impl2, OpType::Subtract);
  auto result1 = std::make_shared<CsgLeafNode>(
      std::make_unique<Impl>(boolean.Result(OpType::Intersect)));
  auto result2 = std::make_shared<CsgLeafNode>(
      std::make_unique<Impl>(boolean.Result(OpType::Subtract)));
  return std::make_pair(Manifold(result1), Manifold(result2));
}

/**
 * Convenient version of Split() for a half-space. An error on this Manifold
 * goes to both results. Otherwise a zero normal, a normal with a non-finite
 * component, or a non-finite offset gives InvalidConstruction, even for an
 * empty input.
 *
 * @param normal This vector is normal to the cutting plane and its length does
 * not matter. The first result is in the direction of this vector, the second
 * result is on the opposite side.
 * @param originOffset The distance of the plane from the origin in the
 * direction of the normal vector.
 */
std::pair<Manifold, Manifold> Manifold::SplitByPlane(
    vec3 normal, double originOffset) const {
  auto leafImpl = GetCsgLeafNode().GetImpl();
  const std::optional<vec3> unit = UnitNormal(normal);
  if (leafImpl->status_ != Error::NoError || !unit ||
      !std::isfinite(originOffset)) {
    Manifold err = PropagateStatus(leafImpl->status_ != Error::NoError
                                       ? leafImpl->status_
                                       : Error::InvalidConstruction);
    return {err, err};
  }
  const Manifold empty = Manifold().WithPrecision(leafImpl->relPrecision_);
  if (IsEmpty()) return {empty, empty};
  const int side =
      BoxPlaneSide(leafImpl->bBox_, *unit, originOffset, leafImpl->epsilon_);
  if (side != 0) {
    // No Boolean work is needed, so retain the source's tangent data too.
    auto resultImpl = std::make_shared<Impl>(*leafImpl);
    resultImpl->meshRelation_.originalID = -1;
    Manifold result(std::make_shared<CsgLeafNode>(resultImpl));
    return side > 0 ? std::make_pair(result, empty)
                    : std::make_pair(empty, result);
  }
  return Split(Halfspace(BoundingBox(), *unit, originOffset, GetPrecision()));
}

/**
 * Identical to SplitByPlane(), but calculating and returning only the first
 * result.
 *
 * @param normal This vector is normal to the cutting plane and its length does
 * not matter. The result is in the direction of this vector from the plane.
 * @param originOffset The distance of the plane from the origin in the
 * direction of the normal vector.
 */
Manifold Manifold::TrimByPlane(vec3 normal, double originOffset) const {
  auto leafImpl = GetCsgLeafNode().GetImpl();
  if (leafImpl->status_ != Error::NoError)
    return PropagateStatus(leafImpl->status_);
  const std::optional<vec3> unit = UnitNormal(normal);
  if (!unit || !std::isfinite(originOffset))
    return PropagateStatus(Error::InvalidConstruction);
  // An empty input has no bounding box to size the cutter.
  if (leafImpl->IsEmpty())
    return Manifold().WithPrecision(leafImpl->relPrecision_);
  const int side =
      BoxPlaneSide(leafImpl->bBox_, *unit, originOffset, leafImpl->epsilon_);
  if (side < 0) return Manifold().WithPrecision(leafImpl->relPrecision_);
  if (side > 0) {
    // Preserve unchanged geometry and tangents, as with an empty cutter.
    auto resultImpl = std::make_shared<Impl>(*leafImpl);
    resultImpl->meshRelation_.originalID = -1;
    return Manifold(std::make_shared<CsgLeafNode>(resultImpl));
  }
  return *this ^ Halfspace(BoundingBox(), *unit, originOffset, GetPrecision());
}

/**
 * Compute the minkowski sum of this manifold with another.
 * This corresponds to the morphological dilation of the manifold.
 *
 * Each point of the result is a point of this manifold plus one of the other.
 * It gets the properties of the former, except that faces which are not one of
 * this manifold's have no normals. Those of the other manifold are dropped.
 *
 * @note Two convex objects are the fastest. For others the time depends on the
 * number of pairs of a face or edge of one with a vert or edge of the other
 * that can touch.
 *
 * @param other The other manifold to minkowski sum to this one.
 */
Manifold Manifold::MinkowskiSum(const Manifold& other) const {
  auto ctx = AtomicLoadShared(&ctx_);
  auto aImpl = GetCsgLeafNode(ctx.get()).GetImpl();
  if (aImpl->status_ != Error::NoError) return PropagateStatus(aImpl->status_);
  auto bImpl = other.GetCsgLeafNode(ctx.get()).GetImpl();
  if (bImpl->status_ != Error::NoError) return PropagateStatus(bImpl->status_);
  if (aImpl->IsEmpty() != bImpl->IsEmpty()) {
    if (IsCancelled(ctx.get())) return PropagateStatus(Error::Cancelled);
    return Manifold(
        std::make_shared<CsgLeafNode>(aImpl->IsEmpty() ? bImpl : aImpl));
  }
  return aImpl->Minkowski(*bImpl, false, ctx.get());
}

/**
 * The space that this manifold passes through while it moves along a path.
 *
 * Between two poses each vert moves in a straight line, so use enough of them
 * for turns. A large face that turns can reach a bit too far, so split it with
 * RefineToLength() first if that matters. If it only moves, the result is
 * exact.
 *
 * Each point of the result has the properties of the point that came there,
 * without normals.
 *
 * @note Large turns from one pose to the next are slow, above all for round
 * solids, since many faces cross each other. More poses can even be faster.
 *
 * @param path The poses in order. Each can move, turn, scale and shear. A scale
 * of zero is fine, but a pose that mirrors gives an empty Manifold with
 * InvalidConstruction status. For a closed loop, repeat the first pose at the
 * end.
 */
Manifold Manifold::Sweep(const std::vector<mat3x4>& path) const {
  auto ctx = AtomicLoadShared(&ctx_);
  auto impl = GetCsgLeafNode(ctx.get()).GetImpl();
  if (impl->status_ != Error::NoError) return PropagateStatus(impl->status_);
  for (const mat3x4& pose : path) {
    // Rounding can turn a flat pose over, but it stays much thinner than long.
    constexpr double kFlat = 1e-12;
    const vec3 x = pose[0], y = pose[1], z = pose[2];
    const double length =
        la::maxelem(vec3(la::length(x), la::length(y), la::length(z)));
    const double area = la::maxelem(vec3(la::length(la::cross(x, y)),
                                         la::length(la::cross(y, z)),
                                         la::length(la::cross(z, x))));
    if (!(la::determinant(mat3(x, y, z)) >= -kFlat * length * area) ||
        !la::all(la::isfinite(pose)))
      return Invalid();
  }
  auto result = std::make_shared<Impl>();
  result->relPrecision_ = impl->relPrecision_;
  if (!impl->IsEmpty() && !path.empty()) {
    *result = impl->Sweep(path, ctx.get());
    if (IsCancelled(ctx.get())) return PropagateStatus(Error::Cancelled);
  }
  return Manifold(result);
}

/**
 * The space that this manifold passes through while it changes its shape.
 *
 * The function gives each vert its own way, so that a solid can bend, twist or
 * turn into another one while it moves. It is called for each vert at the times
 * 0, 1 / numSteps, ..., 1. In between each vert moves in a straight line, so
 * use enough steps, and split large faces with RefineToLength() first.
 *
 * Each point of the result has the properties of the point that came there,
 * without normals.
 *
 * The result never overlaps itself, even if the function makes the solid do so
 * for a while. Where that turns parts of it inside out, they also count as
 * space that it passes through. Only if they are already inside out at time 0,
 * some of the space there can be missing.
 *
 * @param numSteps The number of steps, at least one.
 * @param warpFunc A function that modifies a given vertex position. It also
 * gets the time from 0 to 1. A solid that is inside out as a whole at one of
 * the times gives an empty Manifold with InvalidConstruction status.
 */
Manifold Manifold::Sweep(int numSteps,
                         std::function<void(vec3&, double)> warpFunc) const {
  return SweepBatch(numSteps, [&warpFunc](VecView<vec3> verts, double time) {
    for (vec3& v : verts) warpFunc(v, time);
  });
}

/**
 * Same as Sweep() with a function, but calls it only once for each time, with a
 * VecView of all verts to be modified in-place.
 *
 * @param numSteps The number of steps, at least one.
 * @param warpFunc A function that modifies multiple vertex positions. It also
 * gets the time from 0 to 1.
 */
Manifold Manifold::SweepBatch(
    int numSteps, std::function<void(VecView<vec3>, double)> warpFunc) const {
  auto ctx = AtomicLoadShared(&ctx_);
  auto impl = GetCsgLeafNode(ctx.get()).GetImpl();
  if (impl->status_ != Error::NoError) return PropagateStatus(impl->status_);
  if (numSteps < 1) return Invalid();
  auto result = std::make_shared<Impl>();
  result->relPrecision_ = impl->relPrecision_;
  if (!impl->IsEmpty()) {
    *result = impl->Sweep(numSteps, warpFunc, ctx.get());
    if (IsCancelled(ctx.get())) return PropagateStatus(Error::Cancelled);
  }
  return Manifold(result);
}

/**
 * The space that a cross-section passes through while it moves along a path.
 *
 * Between two poses each vert moves in a straight line, and a side that is
 * twisted bends along its shorter diagonal. So use enough of them for turns.
 *
 * @param crossSection A set of non-overlapping polygons to sweep,
 * counter-clockwise with clockwise holes.
 * @param path The poses in order. For a closed loop, repeat the first one at
 * the end.
 */
Manifold Manifold::Sweep(const Polygons& crossSection,
                         const std::vector<mat3x4>& path) {
  return Sweep(std::vector<Polygons>(path.size(), crossSection), path);
}

/**
 * The space that a cross-section passes through while it moves along a path and
 * changes its shape.
 *
 * Between two poses each point of an outline moves in a straight line to the
 * same point of the same outline in the next cross-section. So the order of the
 * points decides what becomes what. A side that is twisted bends along its
 * shorter diagonal. For curved sides, use more poses.
 *
 * The outlines can touch or overlap each other and themselves. Inside is where
 * they wind around a point a positive number of times: parts that overlap
 * become one, and a part fills a hole that it overlaps. So the number of parts
 * or holes can change:
 * - Where a part divides, use two outlines from the start: two copies in the
 *   same place that move apart, or two pieces that share the cut.
 * - Where a pipe divides, sweep its outside and its hole on their own and
 *   subtract one from the other, because the walls of two copies would cross
 *   inside the pipe and block it.
 * - Where a hole or a part starts or ends, all of its points are in one place.
 * - Where a ring opens, one outline goes around its outside, in along the cut,
 *   around its inside, and out again.
 *
 * Pieces that share a cut in only one of the poses just touch in a line there.
 * To connect them, use that cross-section for two poses in a row.
 *
 * @param crossSections The outlines at each pose, counter-clockwise with
 * clockwise holes. Each cross-section needs the same number of outlines with
 * the same numbers of points, and those with fewer than three are ignored. If
 * one doesn't fit, or there is not one for each pose, or anything is not
 * finite, it returns an empty Manifold with InvalidConstruction status.
 * @param path The poses in order. For a closed loop, repeat the first one at
 * the end, and its cross-section too.
 */
Manifold Manifold::Sweep(const std::vector<Polygons>& crossSections,
                         const std::vector<mat3x4>& path) {
  if (crossSections.size() != path.size()) return Invalid();
  std::vector<mat3x4> flat = path;
  size_t numVert = 0;
  for (size_t i = 0; i < path.size(); ++i) {
    flat[i][2] = vec3(0.0);
    if (!la::all(la::isfinite(flat[i])) ||
        crossSections[i].size() != crossSections[0].size())
      return Invalid();
    for (size_t j = 0; j < crossSections[i].size(); ++j) {
      const SimplePolygon& poly = crossSections[i][j];
      if (poly.size() != crossSections[0][j].size()) return Invalid();
      for (const vec2& v : poly)
        if (!la::all(la::isfinite(v))) return Invalid();
      numVert += poly.size();
    }
  }
  if (numVert == 0) return Manifold();
  if (numVert > std::numeric_limits<int>::max() / 12)
    return PropagateStatus(Error::ResultTooLarge);
  return Manifold(
      std::make_shared<Impl>(Impl::Sweep(crossSections, flat, nullptr)));
}

/**
 * Resolves the places where this manifold overlaps itself, for example after a
 * Warp() or because the input mesh already does.
 *
 * The surface is closed, even if it crosses itself, so it winds around each
 * point a whole number of times. The result is the space where that number is
 * positive: parts that overlap or contain each other become one solid. Parts
 * that are inside out take away from the others, and vanish where there is
 * nothing to take. Solids that only touch in an edge or a vert stay apart, as
 * separate components.
 *
 * If nothing overlaps or touches, the result is this manifold, unchanged. Faces
 * that touch within the precision are joined, as in a Boolean, and properties
 * are kept in the same way.
 *
 * Where many faces touch or cross in one place, rounding leaves some limits:
 * the result can still cross itself by a tiny bit, or keep a sheet without a
 * volume, and calling this again can change the mesh there. Parts of less than
 * about 100 times the precision can get lost.
 *
 * @note This takes a few times longer than a Boolean of two solids that have as
 * many triangles together. To join separate solids, use BatchBoolean().
 */
Manifold Manifold::RemoveOverlaps() const {
  auto ctx = AtomicLoadShared(&ctx_);
  auto impl = GetCsgLeafNode(ctx.get()).GetImpl();
  if (impl->status_ != Error::NoError) return PropagateStatus(impl->status_);
  auto result = std::make_shared<Impl>(impl->RemoveOverlaps(ctx.get()));
  if (IsCancelled(ctx.get())) return PropagateStatus(Error::Cancelled);
  return Manifold(result);
}

/**
 * Subtract the sweep of the other manifold across this manifold's surface.
 * This corresponds to the morphological erosion of the manifold. The result has
 * the properties of this manifold in the same way as a MinkowskiSum.
 *
 * @note The time depends on the number of pairs of a face or edge of one with a
 * vert or edge of the other that can touch.
 *
 * @param other The other manifold to minkowski subtract from this one.
 */
Manifold Manifold::MinkowskiDifference(const Manifold& other) const {
  auto ctx = AtomicLoadShared(&ctx_);
  auto aImpl = GetCsgLeafNode(ctx.get()).GetImpl();
  if (aImpl->status_ != Error::NoError) return PropagateStatus(aImpl->status_);
  auto bImpl = other.GetCsgLeafNode(ctx.get()).GetImpl();
  if (bImpl->status_ != Error::NoError) return PropagateStatus(bImpl->status_);
  if (!aImpl->IsEmpty() && bImpl->IsEmpty()) {
    if (IsCancelled(ctx.get())) return PropagateStatus(Error::Cancelled);
    return Manifold(std::make_shared<CsgLeafNode>(aImpl));
  }
  return aImpl->Minkowski(*bImpl, true, ctx.get());
}

/**
 * Returns the cross section of this object parallel to the X-Y plane at the
 * specified Z height, defaulting to zero. Using a height equal to the bottom of
 * the bounding box will return the bottom faces, while using a height equal to
 * the top of the bounding box will return empty.
 */
Polygons Manifold::Slice(double height) const {
  return GetCsgLeafNode().GetImpl()->Slice(height);
}

/**
 * Returns polygons representing the projected outline of this object
 * onto the X-Y plane. These polygons will often self-intersect, so it is
 * recommended to run them through the positive fill rule of CrossSection to get
 * a sensible result before using them.
 */
Polygons Manifold::Project() const {
  return GetCsgLeafNode().GetImpl()->Project();
}

ExecutionParams& ManifoldParams() { return manifoldParams; }

/**
 * Compute the convex hull of a set of points. If the given points are fewer
 * than 4, or they are all within epsilon of a plane, an empty Manifold will be
 * returned. Points that are no more than epsilon outside of the hull of the
 * others can be left out. A non-finite point gives NonFiniteVertex.
 *
 * @param points A vector of 3-dimensional points over which to compute a
 * convex hull.
 */
Manifold Manifold::Hull(const std::vector<vec3>& points) {
  std::shared_ptr<Impl> impl = std::make_shared<Impl>();
  impl->Hull(VecView<const vec3>(points));
  return Manifold(std::make_shared<CsgLeafNode>(impl));
}

/**
 * Compute the convex hull of this manifold. Its vertices keep their properties.
 * If those differ between the triangles at a vertex, each triangle of the hull
 * gets the ones of the triangle that faces most like it. Triangles that are not
 * on the surface of this manifold have no normals.
 */
Manifold Manifold::Hull() const {
  auto ctx = AtomicLoadShared(&ctx_);
  auto srcImpl = GetCsgLeafNode(ctx.get()).GetImpl();
  if (srcImpl->status_ != Error::NoError)
    return PropagateStatus(srcImpl->status_);
  std::shared_ptr<Impl> impl = std::make_shared<Impl>();
  impl->relPrecision_ = srcImpl->relPrecision_;
  impl->Hull(srcImpl->vertPos_, ctx.get(), {srcImpl});
  return Manifold(std::make_shared<CsgLeafNode>(impl));
}

/**
 * Compute the convex hull enveloping a set of manifolds. If the input list
 * is empty (or all input manifolds are empty), returns a default-constructed
 * Manifold with no attached ExecutionContext (no source operand to inherit
 * from).
 *
 * The result uses the smallest relative precision among the non-empty inputs.
 * It has the most properties that any input has, and those that the others lack
 * are zero there.
 *
 * @param manifolds A vector of manifolds over which to compute a convex hull.
 */
Manifold Manifold::Hull(const std::vector<Manifold>& manifolds) {
  for (const auto& man : manifolds) {
    // Static factories ignore contexts attached to their inputs.
    auto status = man.GetCsgLeafNode().GetImpl()->status_;
    if (status != Error::NoError) return PropagateStatus(status);
  }
  std::vector<vec3> vertPos;
  size_t size = 0;
  for (const auto& man : manifolds) size += man.NumVert();
  if (size == 0) return Manifold();
  vertPos.reserve(size);
  double relPrecision = std::numeric_limits<double>::infinity();
  std::vector<std::shared_ptr<const Impl>> inputs;
  for (const auto& man : manifolds) {
    const auto& impl = man.GetCsgLeafNode().GetImpl();
    if (impl->IsEmpty()) continue;
    inputs.push_back(impl);
    relPrecision = std::min(relPrecision, impl->relPrecision_);
    vertPos.insert(vertPos.end(), impl->vertPos_.begin(), impl->vertPos_.end());
  }
  std::shared_ptr<Impl> impl = std::make_shared<Impl>();
  impl->relPrecision_ = relPrecision;
  impl->Hull(VecView<const vec3>(vertPos), nullptr, inputs);
  return Manifold(std::make_shared<CsgLeafNode>(impl));
}

/**
 * Split this manifold into convex pieces, by cutting it along planes through
 * its concave edges. The pieces do not overlap and together fill the same
 * space, to within epsilon. Any part thinner than epsilon is left out, so an
 * empty or degenerate manifold gives an empty vector. The pieces have no
 * properties, and their number is not necessarily the fewest possible.
 *
 * The surface should not cross itself by more than epsilon. The pieces are
 * still convex if it does, but there they can overlap, fill too much or leave
 * parts out.
 *
 * An exact decomposition of a curved concave surface needs about one piece for
 * each of its facets. A tolerance gives far fewer pieces, by letting each one
 * be the convex hull of a part that is only nearly convex.
 *
 * If this manifold has an error, the result is a single manifold with that
 * error. The same goes for Cancelled, when the context attached by
 * WithContext() is cancelled.
 *
 * @param tolerance How far the pieces may extend beyond the surface of this
 * manifold. They then overlap each other as well. They always cover all of it.
 * The default, or anything less than epsilon, gives an exact decomposition.
 */
std::vector<Manifold> Manifold::ConvexDecomposition(double tolerance) const {
  auto ctx = AtomicLoadShared(&ctx_);
  auto impl = GetCsgLeafNode(ctx.get()).GetImpl();
  if (impl->status_ != Error::NoError) return {PropagateStatus(impl->status_)};
  return impl->ConvexDecomposition(tolerance, ctx.get());
}

/**
 * Returns the minimum gap between two manifolds. Returns a double between
 * 0 and searchLength.
 *
 * @param other The other manifold to compute the minimum gap to.
 * @param searchLength The maximum distance to search for a minimum gap.
 */
double Manifold::MinGap(const Manifold& other, double searchLength) const {
  const auto impl = GetCsgLeafNode().GetImpl();
  const auto otherImpl = other.GetCsgLeafNode().GetImpl();
  // The mesh bounds give a lower bound on the gap. If they are already beyond
  // a positive search limit, even the solid intersection check is unnecessary.
  const vec3 gap =
      la::max(vec3(0.0), la::max(impl->bBox_.min - otherImpl->bBox_.max,
                                 otherImpl->bBox_.min - impl->bBox_.max));
  const double gapSquared = la::length2(gap);
  if (searchLength > 0 && gapSquared > 0 &&
      gapSquared >= searchLength * searchLength) {
    return searchLength;
  }

  auto intersect = *this ^ other;
  if (!intersect.IsEmpty()) return 0.0;

  // Build query bounds for the smaller mesh and traverse the larger mesh's BVH.
  if (impl->NumTri() < otherImpl->NumTri()) {
    return otherImpl->MinGap(*impl, searchLength);
  }
  return impl->MinGap(*otherImpl, searchLength);
}

/**
 * Cast a ray segment against this manifold, returning all hits sorted by
 * distance from origin. A non-finite origin or endpoint gives no hits.
 *
 * @param origin The start point of the ray segment.
 * @param endpoint The end point of the ray segment.
 * @return A vector of RayHit sorted by distance, empty on miss.
 */
std::vector<RayHit> Manifold::RayCast(vec3 origin, vec3 endpoint) const {
  return GetCsgLeafNode().GetImpl()->RayCast(origin, endpoint);
}

/**
 * Returns the closest point on the surface for each query point, in input
 * order. Each hit describes one of the closest triangles and reports a
 * Euclidean distance in model units. An empty manifold or a non-finite query
 * gives a result with infinite distance.
 */
std::vector<RayHit> Manifold::NearestPoint(
    const std::vector<vec3>& points) const {
  if (points.empty()) return {};
  return GetCsgLeafNode().GetImpl()->NearestPoint(
      VecView<const vec3>(points.data(), points.size()));
}

/**
 * Returns the winding number of this manifold around each of the given points.
 * Returns 0 for points outside, and 1 for points
 * inside a non-overlapped manifold. Any other values indicate overlapping
 * regions, e.g. -1 for inverted regions, 2 for double-enclosed regions.
 *
 * @param points The 3D query points.
 */
std::vector<int> Manifold::WindingNumber(
    const std::vector<vec3>& points) const {
  if (points.empty()) return {};
  const auto impl = GetCsgLeafNode().GetImpl();
  Vec<int> w =
      impl->PointWinding(VecView<const vec3>(points.data(), points.size()));
  return std::vector<int>(w.begin(), w.end());
}
}  // namespace manifold
