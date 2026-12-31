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

#pragma once
#include <algorithm>
#include <limits>
#include <map>
#include <numeric>
#include <utility>

#include "collider.h"
#include "disjoint_sets.h"
#include "execution_impl.h"
#include "manifold/common.h"
#include "manifold/manifold.h"
#include "shared.h"
#include "vec.h"

namespace manifold {

/** @ingroup Private */
struct Manifold::Impl {
  struct Relation {
    int originalID = -1;
    mat3x4 transform = la::identity;
    bool backSide = false;
    // True when this meshID's contribution to properties_ slots 0..2 holds
    // world-frame vertex normals (set by CalculateNormals or FlagNormals).
    // Carries through Transforms and Booleans. Exported as runFlags bit 1.
    bool hasNormals = false;
  };
  struct MeshRelationD {
    /// The originalID of this Manifold if it is an original; -1 otherwise.
    int originalID = -1;
    std::map<int, Relation> meshIDtransform;
    Vec<TriRef> triRef;
  };
  struct BaryIndices {
    int tri, start4, end4;
  };

  Box bBox_;
  // The requested relative precision. CalculateBBox sets epsilon_ to this
  // times the bounding box scale.
  double relPrecision_ = kDefaultRelativePrecision;
  double epsilon_ = -1;
  int numProp_ = 0;
  Error status_ = Error::NoError;

  Vec<vec3> vertPos_;
  Halfedges halfedge_;
  Vec<double> properties_;
  Vec<vec3> vertNormal_;
  Vec<vec3> faceNormal_;
  Vec<vec4> halfedgeTangent_;
  MeshRelationD meshRelation_;
  Collider collider_;

  static std::atomic<uint32_t> meshIDCounter_;
  static uint32_t ReserveIDs(uint32_t);

  Impl() {};
  enum class Shape { Tetrahedron, Cube, Octahedron };
  Impl(Shape, const mat3x4 = la::identity);

  template <typename Precision, typename I>
  Impl(const MeshGLP<Precision, I>& meshGL,
       ExecutionContext::Impl* ctx = nullptr);

  // sdf.cpp. Populates an empty Impl with the level set of `sdf`. `ctx`
  // (when non-null) checks cancel and credits Progress() between the five
  // phases counted by kPhasesPerLevelSet.
  // `batchSdf`, when set, samples the voxel grid in chunks instead of calling
  // `sdf` once per grid point; `sdf` is still used for surface refinement.
  void CreateLevelSet(std::function<double(vec3)> sdf, Box bounds,
                      double edgeLength, double level, double tolerance,
                      bool canParallel, ExecutionContext::Impl* ctx = nullptr,
                      std::function<void(VecView<const vec3>, VecView<double>)>
                          batchSdf = nullptr,
                      const LevelSetRangeQuery& range = {});

  template <typename F>
  inline void ForVert(int halfedge, F func) const;

  template <typename T>
  void ForVert(
      int halfedge, std::function<T(int halfedge)> transform,
      std::function<void(int halfedge, const T& here, T& next)> binaryOp) const;

  // True when any meshID carries normals in slots 0..2.
  static bool AnyHasNormals(const MeshRelationD& meshRelation) {
    for (const auto& m : meshRelation.meshIDtransform) {
      if (m.second.hasNormals) return true;
    }
    return false;
  }

  // True iff the meshID owning `tri` has hasNormals set. Returns false when
  // the meshID isn't in meshRelation_.meshIDtransform (treat as no-normals).
  static bool TriHasNormals(const MeshRelationD& meshRelation, int tri) {
    const int meshID = meshRelation.triRef[tri].meshID;
    auto it = meshRelation.meshIDtransform.find(meshID);
    return it != meshRelation.meshIDtransform.end() && it->second.hasNormals;
  }

  void SetFaceAndVertNormals();
  void DedupePropVerts();
  void RemoveUnreferencedVerts();
  void InitializeOriginal(int id = 0);
  void CreateHalfedges(const Vec<ivec3>& triProp,
                       const Vec<ivec3>& triVert = {});
  void CalculateVertNormals();
  void IncrementMeshIDs();

  // Eager-transform slot 0..2 of properties_ for propVerts whose meshID
  // carries hasNormals. Used by both Impl::Transform and Compose. The buffer
  // is laid out as `properties[(offset + propVert) * stride + i]` so the
  // helper can target either an in-place properties_ vector (offset=0) or
  // a per-node slice of a combined properties array (offset=propVertIndices,
  // stride=numPropOut).
  static void EagerTransformPropNormals(const Halfedges& halfedge,
                                        const MeshRelationD& meshRelation,
                                        const mat3& normalTransform,
                                        Vec<double>& properties,
                                        int numPropVert, int stride,
                                        int offset = 0);

  void MakeEmpty(Error status);
  void Warp(std::function<void(vec3&)> warpFunc);
  void WarpBatch(std::function<void(VecView<vec3>)> warpFunc);
  Impl Transform(const mat3x4& transform) const;

  bool IsEmpty() const { return NumTri() == 0; }
  size_t NumVert() const { return vertPos_.size(); }
  size_t NumEdge() const { return halfedge_.size() / 2; }
  size_t NumTri() const { return halfedge_.size() / 3; }
  size_t NumProp() const { return numProp_; }
  size_t NumPropVert() const {
    return NumProp() == 0 ? NumVert() : properties_.size() / NumProp();
  }

  // properties.cpp
  enum class Property { Volume, SurfaceArea };
  double GetProperty(Property prop) const;
  vec3 Centroid() const;
  void CalculateCurvature(int gaussianIdx, int meanIdx);
  void CalculateBBox();
  bool IsFinite() const;
  bool IsIndexInBounds(VecView<const ivec3> triVerts) const;
  bool IsManifold() const;
  bool Is2Manifold() const;
  bool IsSelfIntersecting() const;
  bool MatchesTriNormals(double epsilon, bool checkFlat) const;
  bool IsFlat(int tri, vec3 normal) const;
  int NumDegenerateTris() const;
  bool HasSimpleProps() const;
  bool IsConvex() const;
  bool IsVug() const;
  std::vector<RayHit> NearestPoint(VecView<const vec3> points) const;
  double MinGap(const Impl& other, double searchLength) const;

  // boolean3.cpp
  std::vector<RayHit> RayCast(vec3 origin, vec3 endpoint) const;
  Vec<int> PointWinding(VecView<const vec3> points) const;

  // sort.cpp
  void SortGeometry(ExecutionContext::Impl* ctx = nullptr);
  void SortVerts(ExecutionContext::Impl* ctx = nullptr);
  void ReindexVerts(const Vec<int>& vertNew2Old, size_t numOldVert,
                    ExecutionContext::Impl* ctx = nullptr);
  void CompactProps(ExecutionContext::Impl* ctx = nullptr);
  void GatherProps(VecView<const double> oldProp,
                   ExecutionContext::Impl* ctx = nullptr);
  void GetFaceBoxMorton(Vec<Box>& faceBox, Vec<uint32_t>& faceMorton,
                        ExecutionContext::Impl* ctx = nullptr) const;
  void SortFaces(Vec<Box>& faceBox, Vec<uint32_t>& faceMorton,
                 ExecutionContext::Impl* ctx = nullptr);
  void GatherFaces(const Vec<int>& faceNew2Old,
                   ExecutionContext::Impl* ctx = nullptr);
  void GatherFaces(const Impl& old, const Vec<int>& faceNew2Old,
                   ExecutionContext::Impl* ctx = nullptr);
  void ReorderHalfedges(ExecutionContext::Impl* ctx = nullptr);

  // face_op.cpp
  void Face2Tri(const Vec<int>& faceEdge, const VecView<const Halfedge>&,
                const Vec<TriRef>& halfedgeRef, bool allowConvex = false,
                ExecutionContext::Impl* ctx = nullptr);
  Polygons Slice(double height) const;
  Polygons Project() const;

  // edge_op.cpp
  struct Merger {
    double addedCost = std::numeric_limits<double>::infinity();
    double totalCost = std::numeric_limits<double>::infinity();
    double a = std::numeric_limits<double>::quiet_NaN();
    vec3 newPos = vec3(a);

    static constexpr double kShort = -2;
    static constexpr double kSwap = -1;

    bool Valid() const { return std::isfinite(addedCost); }
    bool Free() const { return totalCost < 0; }
    bool Short() const { return totalCost == kShort; }
    bool Swap() const { return totalCost == kSwap; }
  };

  struct TriResult {
    bool colinear;
    int longEdge;  // 0, 1, 2
  };

  void CleanupTopology();
  void RemoveDegenerates(int firstNewVert = 0);
  void Decimate(double tolerance);
  TriResult IsDegenerate(int tri) const;
  bool IsFolded(int edge) const;
  Merger CheckEdge(int edge) const;
  bool Continuous(int edge) const;
  bool Swappable(int edge) const;
  bool Colinear(int edge) const;
  void SwapEdge(int edge, double a);
  bool IsDuplicated(int edge) const;
  void DedupeEdge(int edge);
  void CollapseDegenerate(int edge, Vec<int>& scratch);
  bool CollapseEdge(int edge, Vec<int>& scratch, const Merger& merger);
  int SwapDegenerateEdges(Vec<int>& scratch, bool nearFlatOnly);
  void SplitEdge(int edge, double fraction);
  bool SplitQuad(int edge, bool nextDiag);
  void RemoveIfFolded(int edge);
  bool SwapFolds(bool keepFaces);
  bool RemoveFolds(bool keepFaces);
  void PairUp(int edge0, int edge1);
  void UpdateVert(int vert, int startEdge, int endEdge);
  void FormLoop(int current, int end);
  void CollapseTri(const ivec3& triEdge);
  void SplitPinchedVerts();
  void DedupeEdges();

  // subdivision.cpp
  int GetNeighbor(int tri) const;
  ivec4 GetHalfedges(int tri) const;
  BaryIndices GetIndices(int halfedge) const;
  void FillRetainedVerts(Vec<Barycentric>& vertBary) const;
  Vec<Barycentric> Subdivide(std::function<int(vec3, vec4, vec4)>,
                             bool = false);

  // smoothing.cpp
  bool IsMarkedInsideQuad(int halfedge) const;
  vec3 GetNormal(int halfedge) const;
  vec4 TangentFromNormal(const vec3& normal, int halfedge) const;
  Vec<int> VertHalfedge() const;
  bool ValidTangents() const;
  void MarkQuads(const Vec<bool>& fixedHalfedge);
  void SetNormals(double minSharpAngle);
  void DistributeTangents(Vec<bool>& fixedHalfedges);
  void CreateTangents();

  void Refine(std::function<int(vec3, vec4, vec4)>, bool = false,
              ExecutionContext::Impl* ctx = nullptr);

  // hull.cpp
  void Hull(VecView<const vec3> vertPos, ExecutionContext::Impl* ctx = nullptr,
            const std::vector<std::shared_ptr<const Impl>>& inputs = {});

  // convex_decomposition.cpp
  std::vector<Manifold> ConvexDecomposition(
      double tolerance, ExecutionContext::Impl* ctx = nullptr) const;

  // minkowski.cpp
  Manifold Minkowski(const Impl& other, bool inset,
                     ExecutionContext::Impl* ctx = nullptr) const;

  // convolution.cpp
  void Convolve(const Impl& a, const Impl& b, bool isSweep,
                ExecutionContext::Impl* ctx);

  // sweep.cpp
  Impl Sweep(const std::vector<mat3x4>& path,
             ExecutionContext::Impl* ctx) const;
  Impl Sweep(int numSteps, std::function<void(VecView<vec3>, double)> warpFunc,
             ExecutionContext::Impl* ctx) const;
  static Impl Sweep(const std::vector<Polygons>& crossSections,
                    const std::vector<mat3x4>& path,
                    ExecutionContext::Impl* ctx);

  // overlap.cpp
  Impl RemoveOverlaps(ExecutionContext::Impl* ctx) const;
};

extern Mutex dump_lock;
std::ostream& operator<<(std::ostream& stream, const Manifold::Impl& impl);

// ------------------------------------------------------------------------------
// Template implementations follow:

template <typename F>
inline void Manifold::Impl::ForVert(int halfedge, F func) const {
  int current = halfedge;
  do {
    current = NextHalfedge(halfedge_.Pair(current));
    func(current);
  } while (current != halfedge);
}

template <typename T>
void Manifold::Impl::ForVert(
    int halfedge, std::function<T(int halfedge)> transform,
    std::function<void(int halfedge, const T& here, T& next)> binaryOp) const {
  T here = transform(halfedge);
  int current = halfedge;
  do {
    const int nextHalfedge = NextHalfedge(halfedge_.Pair(current));
    T next = transform(nextHalfedge);
    binaryOp(current, here, next);
    here = next;
    current = nextHalfedge;
  } while (current != halfedge);
}

template <typename Precision, typename I>
bool GetMergeMap(const MeshGLP<Precision, I>& mesh, std::vector<int>& merge) {
  const auto numVert = mesh.NumVert();
  const auto& from = mesh.mergeFromVert;
  const auto& to = mesh.mergeToVert;
  merge.resize(numVert);
  std::iota(merge.begin(), merge.end(), 0);
  for (size_t i = 0; i < from.size(); ++i) {
    if (from[i] >= numVert || to[i] >= numVert) return false;
    merge[from[i]] = to[i];
  }

  // GetMeshGL already points each copy directly at its shared vertex.
  // Only build disjoint sets if a pair still maps to two different vertices.
  if (std::equal(from.begin(), from.end(), to.begin(),
                 [&](I a, I b) { return merge[a] == merge[b]; })) {
    return true;
  }

  DisjointSets uf(numVert);
  for (size_t i = 0; i < from.size(); ++i) uf.unite(from[i], to[i]);
  for (size_t v = 0; v < numVert; ++v) merge[v] = static_cast<int>(uf.find(v));
  return true;
}

template <typename Precision, typename I>
Manifold::Impl::Impl(const MeshGLP<Precision, I>& meshGL,
                     ExecutionContext::Impl* ctx)
    : relPrecision_(std::is_same<Precision, float>::value
                        ? kDefaultRelativePrecision
                        : kMinRelativePrecision) {
  MANIFOLD_BEGIN_PHASE_TIMING();
  // Entry-time cancel wins over empty/malformed input; past this gate,
  // validation errors win over races.
  if (IsCancelled(ctx)) {
    MakeEmpty(Error::Cancelled);
    return;
  }

  if (meshGL.numProp < 3) {
    MakeEmpty(Error::MissingPositionProperties);
    return;
  }

  if (meshGL.vertProperties.size() % meshGL.numProp != 0) {
    MakeEmpty(Error::PropertiesWrongLength);
    return;
  }

  const uint32_t numVert = meshGL.NumVert();
  const uint32_t numTri = meshGL.NumTri();

  if (numVert == 0 && numTri == 0) {
    MakeEmpty(Error::NoError);
    if (ctx) ctx->donePhases.store(ctx->totalPhases.load());
    return;
  }

  if (numVert < 4 || numTri < 4) {
    MakeEmpty(Error::NotManifold);
    return;
  }

  if (meshGL.mergeFromVert.size() != meshGL.mergeToVert.size()) {
    MakeEmpty(Error::MergeVectorsDifferentLengths);
    return;
  }

  if (!meshGL.runTransform.empty() &&
      12 * meshGL.runOriginalID.size() != meshGL.runTransform.size()) {
    MakeEmpty(Error::TransformWrongLength);
    return;
  }

  if (!meshGL.runOriginalID.empty() && !meshGL.runIndex.empty() &&
      meshGL.runOriginalID.size() + 1 != meshGL.runIndex.size() &&
      meshGL.runOriginalID.size() != meshGL.runIndex.size()) {
    MakeEmpty(Error::RunIndexWrongLength);
    return;
  }

  if (!meshGL.faceID.empty() && meshGL.faceID.size() != meshGL.NumTri()) {
    MakeEmpty(Error::FaceIDWrongLength);
    return;
  }

  if (!manifold::all_of(meshGL.faceID.begin(), meshGL.faceID.end(), [](I id) {
        return id <= std::numeric_limits<int>::max();
      })) {
    MakeEmpty(Error::InvalidConstruction);
    return;
  }

  if (!meshGL.halfedgeTangent.empty() &&
      meshGL.halfedgeTangent.size() < 4 * meshGL.triVerts.size()) {
    MakeEmpty(Error::InvalidConstruction);
    return;
  }

  if (!manifold::all_of(meshGL.vertProperties.begin(),
                        meshGL.vertProperties.end(),
                        [](Precision x) { return std::isfinite(x); })) {
    MakeEmpty(Error::NonFiniteVertex);
    return;
  }

  if (!manifold::all_of(meshGL.runTransform.begin(), meshGL.runTransform.end(),
                        [](Precision x) { return std::isfinite(x); })) {
    MakeEmpty(Error::InvalidConstruction);
    return;
  }

  if (!manifold::all_of(meshGL.halfedgeTangent.begin(),
                        meshGL.halfedgeTangent.end(),
                        [](Precision x) { return std::isfinite(x); })) {
    MakeEmpty(Error::InvalidConstruction);
    return;
  }

  std::vector<int> prop2vert;
  if (!meshGL.mergeFromVert.empty() && !GetMergeMap(meshGL, prop2vert)) {
    MakeEmpty(Error::MergeIndexOutOfBounds);
    return;
  }

  const auto numProp = meshGL.numProp - 3;
  numProp_ = numProp;
  properties_.resize_nofill(meshGL.NumVert() * numProp);

  // Keep merge targets in input order for ties in SortVerts().
  if (numProp == 0 && !prop2vert.empty()) {
    std::vector<int> old2compact(numVert, -1);
    for (size_t v = 0; v < numVert; ++v) {
      old2compact[prop2vert[v]] = 1;
    }
    int compactNumVert = 0;
    for (size_t v = 0; v < numVert; ++v) {
      if (old2compact[v] == 1) old2compact[v] = compactNumVert++;
    }
    vertPos_.resize_nofill(compactNumVert);
    const Precision* vp = meshGL.vertProperties.data();
    for (size_t i = 0; i < numVert; ++i) {
      const int dst = old2compact[i];
      if (dst >= 0) {
        vertPos_[dst] = vec3(vp[3 * i], vp[3 * i + 1], vp[3 * i + 2]);
      }
    }
    for (size_t v = 0; v < numVert; ++v) {
      prop2vert[v] = old2compact[prop2vert[v]];
    }
  } else {
    vertPos_.resize_nofill(meshGL.NumVert());

    for (size_t i = 0; i < meshGL.NumVert(); ++i) {
      for (const int j : {0, 1, 2})
        vertPos_[i][j] = meshGL.vertProperties[meshGL.numProp * i + j];
      for (size_t j = 0; j < numProp; ++j)
        properties_[i * numProp + j] =
            meshGL.vertProperties[meshGL.numProp * i + 3 + j];
    }
  }

  const bool hasInputTangents = !meshGL.halfedgeTangent.empty();
  if (hasInputTangents) {
    halfedgeTangent_.reserve(meshGL.triVerts.size());
  }

  Vec<TriRef> triRef;
  triRef.resize_nofill(meshGL.NumTri());

  auto runIndex = meshGL.runIndex;
  const auto runEnd = meshGL.triVerts.size();
  if (runIndex.empty()) {
    runIndex = {0, static_cast<I>(runEnd)};
  } else if (runIndex.size() == meshGL.runOriginalID.size()) {
    runIndex.push_back(runEnd);
  } else if (runIndex.size() == 1) {
    runIndex.push_back(runEnd);
  }

  auto runOriginalID = meshGL.runOriginalID;
  if (runOriginalID.empty()) {
    runOriginalID.push_back(0);  // untracked
  }

  if (runIndex.size() < runOriginalID.size() + 1 || runIndex[0] != 0 ||
      runIndex[runOriginalID.size()] != runEnd ||
      !std::is_sorted(runIndex.begin(),
                      runIndex.begin() + runOriginalID.size() + 1)) {
    MakeEmpty(Error::RunIndexWrongLength);
    return;
  }
  // Untracked runs (originalID 0) share meshID 0, but the relation also
  // records hasNormals. Like the Boolean's split of meshID 0, give the
  // untracked runs that disagree with the first one their own meshID so a
  // later run doesn't overwrite the first one's flag.
  int untrackedHasN = -1;
  int splitUntrackedID = -1;
  for (size_t i = 0; i < runOriginalID.size(); ++i) {
    const int originalID = runOriginalID[i];
    const bool backside = meshGL.Backside(i);
    // Per-run hasNormals (runFlags bit 1). Defensively require numProp >= 3
    // so a caller setting the bit on a too-small MeshGL doesn't make us read
    // past the property bounds.
    const bool runHasN = meshGL.HasNormals(i) && numProp >= 3;
    int meshID = 0;
    if (originalID != 0) {
      meshID = Impl::ReserveIDs(1);
    } else if (untrackedHasN < 0) {
      untrackedHasN = runHasN;
    } else if (untrackedHasN != static_cast<int>(runHasN)) {
      if (splitUntrackedID < 0) splitUntrackedID = Impl::ReserveIDs(1);
      meshID = splitUntrackedID;
    }
    for (size_t tri = runIndex[i] / 3; tri < runIndex[i + 1] / 3; ++tri) {
      TriRef& ref = triRef[tri];
      ref.meshID = meshID;
      ref.originalID = originalID;
      ref.faceID = meshGL.faceID.empty() ? -1 : meshGL.faceID[tri];
      ref.triID = meshGL.faceID.empty() ? tri : meshGL.faceID[tri];
    }

    if (meshGL.runTransform.empty()) {
      meshRelation_.meshIDtransform[meshID] = {originalID, la::identity, false,
                                               runHasN};
    } else {
      const Precision* m = meshGL.runTransform.data() + 12 * i;
      meshRelation_.meshIDtransform[meshID] = {originalID,
                                               {{m[0], m[1], m[2]},
                                                {m[3], m[4], m[5]},
                                                {m[6], m[7], m[8]},
                                                {m[9], m[10], m[11]}},
                                               backside,
                                               runHasN};
    }
  }

  Vec<ivec3> triProp;
  triProp.reserve(numTri);
  Vec<ivec3> triVert;
  const bool needsPropMap = numProp > 0 && !prop2vert.empty();
  if (needsPropMap) triVert.reserve(numTri);
  if (triRef.size() > 0) meshRelation_.triRef.reserve(numTri);
  for (size_t i = 0; i < numTri; ++i) {
    ivec3 triP, triV;
    for (const size_t j : {0, 1, 2}) {
      const auto vert = meshGL.triVerts[3 * i + j];
      if (vert >= numVert) {
        MakeEmpty(Error::VertexOutOfBounds);
        return;
      }
      triP[j] = vert;
      triV[j] = prop2vert.empty() ? vert : prop2vert[vert];
    }
    if (triV[0] != triV[1] && triV[1] != triV[2] && triV[2] != triV[0]) {
      if (needsPropMap) {
        triProp.push_back(triP);
        triVert.push_back(triV);
      } else {
        triProp.push_back(triV);
      }
      if (triRef.size() > 0) {
        meshRelation_.triRef.push_back(triRef[i]);
      }
      if (hasInputTangents) {
        for (const size_t j : {0, 1, 2}) {
          const size_t base = 4 * (3 * i + j);
          halfedgeTangent_.push_back({meshGL.halfedgeTangent[base],
                                      meshGL.halfedgeTangent[base + 1],
                                      meshGL.halfedgeTangent[base + 2],
                                      meshGL.halfedgeTangent[base + 3]});
        }
      }
    }
  }

  // Phase boundaries; count of ADVANCE_PHASE_OR_RETURN calls below must
  // equal kPhasesPerFromMesh.
  CreateHalfedges(triProp, triVert);
  if (!IsManifold()) {
    MakeEmpty(Error::NotManifold);
    return;
  }
  ADVANCE_PHASE_OR_RETURN(ctx);

  // we need to split pinched verts before calculating vertex normals, because
  // the algorithm doesn't work with pinched verts
  CleanupTopology();
  if (!halfedgeTangent_.empty() &&
      halfedgeTangent_.size() != halfedge_.size()) {
    halfedgeTangent_.clear();
  }
  ADVANCE_PHASE_OR_RETURN(ctx);

  DedupePropVerts();
  ADVANCE_PHASE_OR_RETURN(ctx);

  SetFaceAndVertNormals();
  ADVANCE_PHASE_OR_RETURN(ctx);

  RemoveUnreferencedVerts();
  ADVANCE_PHASE_OR_RETURN(ctx);

  CalculateBBox();
  SortGeometry(ctx);
  ADVANCE_PHASE_OR_RETURN(ctx);

  if (!IsFinite()) {
    MakeEmpty(Error::NonFiniteVertex);
    return;
  }

  // A Manifold created from an input mesh is never an original - the input is
  // the original.
  meshRelation_.originalID = -1;
}

template <typename Precision, typename I>
inline MeshGLP<Precision, I> GetMeshGLImpl(
    const manifold::Manifold::Impl& impl) {
  ZoneScoped;
  const int numProp = impl.NumProp();
  const int numVert = impl.NumVert();
  const int numTri = impl.NumTri();

  const bool isOriginal = impl.meshRelation_.originalID >= 0;

  MeshGLP<Precision, I> out;
  out.numProp = 3 + numProp;
  out.triVerts.resize(3 * numTri);

  const int numHalfedge = impl.halfedgeTangent_.size();
  out.halfedgeTangent.resize(4 * numHalfedge);
  // Sort the triangles into runs
  std::vector<int> triNew2Old(numTri);
  std::iota(triNew2Old.begin(), triNew2Old.end(), 0);
  VecView<const TriRef> triRef = impl.meshRelation_.triRef;
  // Keep originals in order, unless AsOriginal split them into two runs
  if (!isOriginal || impl.meshRelation_.meshIDtransform.size() > 1) {
    std::stable_sort(triNew2Old.begin(), triNew2Old.end(),
                     [triRef](int a, int b) {
                       return triRef[a].originalID == triRef[b].originalID
                                  ? triRef[a].meshID < triRef[b].meshID
                                  : triRef[a].originalID < triRef[b].originalID;
                     });
  }

  // runFlags layout: bit 0 = backSide, bit 1 = hasNormals (slot 0..2 of the
  // extra properties is world-frame vertex normals; consumers should skip
  // re-applying runTransform to those channels).
  auto addRun = [isOriginal](MeshGLP<Precision, I>& out, int tri,
                             const manifold::Manifold::Impl::Relation& rel) {
    out.runIndex.push_back(3 * tri);
    out.runOriginalID.push_back(rel.originalID);
    // runFlags carries hasNormals (bit 1) which we want on originals too;
    // runTransform is just metadata so skip it for originals where it would
    // always be identity.
    const uint8_t flags = (rel.backSide ? 1u : 0u) | (rel.hasNormals ? 2u : 0u);
    out.runFlags.push_back(flags);
    if (!isOriginal) {
      for (const int col : {0, 1, 2, 3}) {
        for (const int row : {0, 1, 2}) {
          out.runTransform.push_back(rel.transform[col][row]);
        }
      }
    }
  };

  // only create the faceID array if the mesh relation faceIDs are not all -1.
  if (std::any_of(triRef.begin(), triRef.end(),
                  [](const TriRef& ref) { return ref.faceID != -1; })) {
    out.faceID.resize(numTri);
  }
  auto meshIDtransform = impl.meshRelation_.meshIDtransform;
  int lastID = -1;
  for (int tri = 0; tri < numTri; ++tri) {
    const int oldTri = triNew2Old[tri];
    const auto ref = triRef[oldTri];
    const int meshID = ref.meshID;

    if (!out.faceID.empty()) {
      out.faceID[tri] = std::max(ref.faceID, 0);
    }
    for (const int i : {0, 1, 2}) {
      out.triVerts[3 * tri + i] = impl.halfedge_.Start(3 * oldTri + i);
      if (numHalfedge > 0) {
        // Tangents belong to halfedges, so follow the same run ordering as
        // the triangle corners they describe.
        const vec4 tangent = impl.halfedgeTangent_[3 * oldTri + i];
        for (const int j : {0, 1, 2, 3}) {
          out.halfedgeTangent[4 * (3 * tri + i) + j] = tangent[j];
        }
      }
    }

    if (meshID != lastID) {
      manifold::Manifold::Impl::Relation rel;
      auto it = meshIDtransform.find(meshID);
      if (it != meshIDtransform.end()) rel = it->second;
      addRun(out, tri, rel);
      meshIDtransform.erase(meshID);
      lastID = meshID;
    }
  }
  // Add runs for originals that did not contribute any faces to the output
  for (const auto& pair : meshIDtransform) {
    addRun(out, numTri, pair.second);
  }
  out.runIndex.push_back(3 * numTri);

  // Early return for no props
  if (numProp == 0) {
    out.vertProperties.resize(3 * numVert);
    for (int i = 0; i < numVert; ++i) {
      const vec3 v = impl.vertPos_[i];
      out.vertProperties[3 * i] = v.x;
      out.vertProperties[3 * i + 1] = v.y;
      out.vertProperties[3 * i + 2] = v.z;
    }
    return out;
  }

  // Each (vertex, property) pair gets one output index. All splits merge
  // back to the first index we emit for that geometric vertex.
  struct PropertyVertex {
    int prop = -1;
    int index = -1;
  };
  const size_t numPropVert = impl.NumPropVert();
  std::vector<PropertyVertex> firstAtVert(numVert);
  std::vector<int> propToMerge(numPropVert, -1);
  std::vector<PropertyVertex> sharedAtVert;
  std::map<std::pair<int, int>, int> extraSplits;

  auto getOrAddSplit = [&](int vert, int prop, int newIndex) -> int {
    const int target = firstAtVert[vert].index;
    // The merge pair already records the split index and its destination.
    // Index it by property to avoid scanning all the splits at a vertex.
    int& merge = propToMerge[prop];
    if (merge < 0) {
      merge = out.mergeFromVert.size();
    } else if (out.mergeToVert[merge] == target) {
      return out.mergeFromVert[merge];
    } else {
      // A cut by a mesh without properties can share one zero-filled
      // property across the entire cut. Cache one shared split per vertex.
      if (sharedAtVert.empty()) sharedAtVert.resize(numVert);
      auto& shared = sharedAtVert[vert];
      if (shared.prop == prop) return shared.index;
      if (shared.prop < 0) {
        shared = {prop, newIndex};
      } else {
        const auto [it, inserted] =
            extraSplits.try_emplace({vert, prop}, newIndex);
        if (!inserted) return it->second;
      }
    }
    out.mergeFromVert.push_back(newIndex);
    out.mergeToVert.push_back(target);
    return newIndex;
  };

  out.vertProperties.reserve(numPropVert * out.numProp);
  int nextIndex = 0;
  for (size_t run = 0; run < out.runOriginalID.size(); ++run) {
    for (size_t tri = out.runIndex[run] / 3; tri < out.runIndex[run + 1] / 3;
         ++tri) {
      for (const int i : {0, 1, 2}) {
        const int prop = impl.halfedge_.Prop(3 * triNew2Old[tri] + i);
        const int vert = out.triVerts[3 * tri + i];
        auto& first = firstAtVert[vert];
        if (first.prop < 0) first = {prop, nextIndex};
        const int index = first.prop == prop
                              ? first.index
                              : getOrAddSplit(vert, prop, nextIndex);
        out.triVerts[3 * tri + i] = index;
        if (index != nextIndex) continue;

        ++nextIndex;
        for (int p : {0, 1, 2}) {
          out.vertProperties.push_back(impl.vertPos_[vert][p]);
        }
        for (int p = 0; p < numProp; ++p) {
          out.vertProperties.push_back(impl.properties_[prop * numProp + p]);
        }

        // Runs flagged with runFlags bit 1 record world-frame normals in the
        // standard property slot. Normalize them for graphics output without
        // applying run transforms.
        if (!isOriginal && (out.runFlags[run] & 2)) {
          vec3 normal;
          const int start = out.vertProperties.size() - out.numProp;
          for (int i : {0, 1, 2}) {
            normal[i] = out.vertProperties[start + 3 + i];
          }
          normal = SafeNormalize(normal);
          for (int i : {0, 1, 2}) {
            out.vertProperties[start + 3 + i] = normal[i];
          }
        }
      }
    }
  }
  return out;
}
}  // namespace manifold
