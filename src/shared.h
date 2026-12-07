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

#include "parallel.h"
#include "utils.h"
#include "vec.h"

namespace manifold {

inline vec3 SafeNormalize(vec3 v) {
  if (!std::isnormal(la::length2(v)) && la::all(la::isfinite(v))) {
    const double scale = la::maxelem(la::abs(v));
    if (scale > 0.0) {
      // Keep the squared norm in range without changing the direction.
      int exponent;
      std::frexp(scale, &exponent);
      v = la::map(v,
                  [exponent](double x) { return std::scalbn(x, -exponent); });
    }
  }
  v = la::normalize(v);
  return std::isfinite(v.x) ? v : vec3(0.0);
}

inline int NextHalfedge(int current) {
  current += current % 3 == 2 ? -2 : 1;
  return current;
}

inline int PrevHalfedge(int current) {
  current += current % 3 == 0 ? 2 : -1;
  return current;
}

// Recover orientation when the determinant overflows or underflows.
// Keep the ordinary path unchanged; only retry an indeterminate
// result after exact, positive power-of-two scaling of each column.
inline bool IsTransformReflection(const mat3x4& transform) {
  const mat3 linear(transform);
  const double determinant = la::determinant(linear);
  if (std::isfinite(determinant) && determinant != 0.0) return determinant < 0;

  mat3 scaled;
  for (const int column : {0, 1, 2}) {
    const double scale = la::maxelem(la::abs(linear[column]));
    if (scale == 0.0) return false;
    int exponent;
    std::frexp(scale, &exponent);
    for (const int row : {0, 1, 2}) {
      scaled[column][row] = std::scalbn(linear[column][row], -exponent);
      // Do not discard a much smaller entry when scaling a column.
      if (std::scalbn(scaled[column][row], exponent) != linear[column][row])
        return determinant < 0;
    }
  }
  return la::determinant(scaled) < 0;
}

/**
When a transform is applied to the verts of an object, and different transform
is needed for the normals. Note that applying this transform will stretch their
length, so they should be renormalized after.
*/
inline mat3 NormalTransform(const mat3x4& transform) {
  const mat3 linear(transform);
  const mat3 normal = la::inverse(la::transpose(linear));
  if (la::all(la::isfinite(normal)) && normal != mat3(0.0)) return normal;

  const double scale = std::max({la::maxelem(la::abs(linear[0])),
                                 la::maxelem(la::abs(linear[1])),
                                 la::maxelem(la::abs(linear[2]))});
  if (!(scale > 0) || !std::isfinite(scale)) return normal;

  // A positive uniform factor changes normal lengths, not their directions.
  // Use a power of two to avoid introducing rounding into singular matrices.
  int exponent;
  std::frexp(scale, &exponent);
  const mat3 scaled = la::map(
      linear, [exponent](double x) { return std::scalbn(x, -exponent); });
  // Preserve the original result if a much smaller entry loses precision.
  if (la::map(scaled, [exponent](double x) {
        return std::scalbn(x, exponent);
      }) != linear)
    return normal;
  return la::inverse(la::transpose(scaled));
}

/**
 * Symbolic perturbation primitives shared by Boolean3 and Boolean2.
 * Carefully designed to minimize FP rounding error and eliminate it at edge
 * cases.
 */

inline double withSign(bool pos, double v) { return pos ? v : -v; }

/**
 * Interpolate the (y, z) of segment aL-aR at the given x. The choice of
 * (x - aL) vs (x - aR) is the smaller in magnitude, which keeps FP error
 * low near either endpoint. Positive tol allows clamping x to the segment
 * within that tolerance. Domain check via DEBUG_ASSERT.
 */
inline vec2 Interpolate(vec3 aL, vec3 aR, double x, double tol = 0) {
  const double clamped =
      la::clamp(x, std::min(aL.x, aR.x), std::max(aL.x, aR.x));
  DEBUG_ASSERT(std::abs(clamped - x) <= 2 * tol, logicErr,
               "Boolean manifold error: not in domain");
  x = clamped;

  const double dxL = x - aL.x;
  const double dxR = x - aR.x;
  DEBUG_ASSERT(dxL * dxR <= 0, logicErr,
               "Boolean manifold error: not in domain");
  const bool useL = fabs(dxL) < fabs(dxR);
  const vec3 dLR = aR - aL;
  const double lambda = (useL ? dxL : dxR) / dLR.x;
  if (!std::isfinite(lambda) || !std::isfinite(dLR.y) || !std::isfinite(dLR.z))
    return vec2(aL.y, aL.z);
  vec2 yz;
  yz[0] = lambda * dLR.y + (useL ? aL.y : aR.y);
  yz[1] = lambda * dLR.z + (useL ? aL.z : aR.z);
  return yz;
}

/**
 * Interpolate on the whole line through aL and aR: no clamping to the segment,
 * and always measured from aL. A tie decision compares a value with the same
 * value after its vertices are moved, so both must come from one formula, and
 * a moved point can lie a little outside its moved segment.
 */
inline vec2 InterpolateLine(vec3 aL, vec3 aR, double x) {
  const double dx = aR.x - aL.x;
  const double t = dx == 0 ? 0.5 : (x - aL.x) / dx;
  return vec2(aL.y + t * (aR.y - aL.y), aL.z + t * (aR.z - aL.z));
}

/**
 * Intersect two projected segments aL-aR and bL-bR. The segments are ordered
 * over the same x interval, and their y gaps must bracket zero. The returned
 * value is (x, y, a.z, b.z) at the crossing. Positive tol snaps b's endpoint
 * y coordinates to a's when they are within that tolerance.
 */
inline vec4 Intersect(const vec3& aL, const vec3& aR, vec3 bL, vec3 bR,
                      double tol = 0) {
  if (std::abs(bL.y - aL.y) <= tol) bL.y = aL.y;
  if (std::abs(bR.y - aR.y) <= tol) bR.y = aR.y;

  const double dyL = bL.y - aL.y;
  const double dyR = bR.y - aR.y;
  DEBUG_ASSERT(dyL * dyR <= 0 || std::min(fabs(dyL), fabs(dyR)) <= 2 * tol,
               logicErr, "Boolean manifold error: no intersection");
  const bool useL = fabs(dyL) < fabs(dyR);
  const double dx = aR.x - aL.x;
  double lambda = (useL ? dyL : dyR) / (dyL - dyR);
  if (!std::isfinite(lambda)) lambda = 0.0;
  lambda = useL ? la::clamp(lambda, 0.0, 1.0) : la::clamp(lambda, -1.0, 0.0);
  vec4 xyzz;
  xyzz.x = lambda * dx + (useL ? aL.x : aR.x);
  const double aDy = aR.y - aL.y;
  const double bDy = bR.y - bL.y;
  const bool useA = fabs(aDy) < fabs(bDy);
  xyzz.y = lambda * (useA ? aDy : bDy) +
           (useL ? (useA ? aL.y : bL.y) : (useA ? aR.y : bR.y));
  xyzz.z = lambda * (aR.z - aL.z) + (useL ? aL.z : aR.z);
  xyzz.w = lambda * (bR.z - bL.z) + (useL ? bL.z : bR.z);
  return xyzz;
}

/**
 * The (a.z, b.z) of Intersect, on the whole lines: no snapping of y within a
 * tolerance, and always measured from the left. For tie decisions, like
 * InterpolateLine.
 */
inline vec2 IntersectZ(const vec3& aL, const vec3& aR, const vec3& bL,
                       const vec3& bR) {
  const double dyL = bL.y - aL.y;
  const double dyR = bR.y - aR.y;
  const double t = dyL == dyR ? 0.5 : dyL / (dyL - dyR);
  return vec2(aL.z + t * (aR.z - aL.z), bL.z + t * (bR.z - bL.z));
}

/**
 * The long edge and short edge vectors start from the same point. Returns true
 * if they are colinear within epsilon.
 */
inline bool IsColinear(vec3 longEdge, vec3 shortEdge, double epsilon) {
  return length2(cross(longEdge, shortEdge)) <=
         length2(longEdge) * epsilon * epsilon;
}

/**
 * By using the closest axis-aligned projection to the normal instead of a
 * projection along the normal, we avoid introducing any rounding error.
 */
inline mat2x3 GetAxisAlignedProjection(vec3 normal) {
  vec3 absNormal = la::abs(normal);
  double xyzMax;
  mat3x2 projection;
  if (absNormal.z > absNormal.x && absNormal.z > absNormal.y) {
    projection = mat3x2({1.0, 0.0, 0.0},  //
                        {0.0, 1.0, 0.0});
    xyzMax = normal.z;
  } else if (absNormal.y > absNormal.x) {
    projection = mat3x2({0.0, 0.0, 1.0},  //
                        {1.0, 0.0, 0.0});
    xyzMax = normal.y;
  } else {
    projection = mat3x2({0.0, 1.0, 0.0},  //
                        {0.0, 0.0, 1.0});
    xyzMax = normal.x;
  }
  if (xyzMax < 0) projection[0] *= -1.0;
  return la::transpose(projection);
}

inline vec3 GetBarycentric(const vec3& v, const mat3& triPos,
                           double tolerance) {
  const mat3 edges(triPos[2] - triPos[1], triPos[0] - triPos[2],
                   triPos[1] - triPos[0]);
  const vec3 d2(la::dot(edges[0], edges[0]), la::dot(edges[1], edges[1]),
                la::dot(edges[2], edges[2]));
  const int longSide = d2[0] > d2[1] && d2[0] > d2[2] ? 0
                       : d2[1] > d2[2]                ? 1
                                                      : 2;
  const vec3 crossP = la::cross(edges[0], edges[1]);
  const double area2 = la::dot(crossP, crossP);
  const double tol2 = tolerance * tolerance;

  vec3 uvw(0.0);
  for (const int i : {0, 1, 2}) {
    const vec3 dv = v - triPos[i];
    if (la::dot(dv, dv) < tol2) {
      // Return exactly equal if within tolerance of vert.
      uvw[i] = 1;
      return uvw;
    }
  }

  if (d2[longSide] < tol2) {  // point
    return vec3(1, 0, 0);
  } else if (area2 > d2[longSide] * tol2) {  // triangle
    for (const int i : {0, 1, 2}) {
      const int j = Next3(i);
      const vec3 crossPv = la::cross(edges[i], v - triPos[j]);
      const double area2v = la::dot(crossPv, crossPv);
      // Return exactly equal if within tolerance of edge.
      uvw[i] = area2v < d2[i] * tol2 ? 0 : la::dot(crossPv, crossP);
    }
    const double sum = uvw[0] + uvw[1] + uvw[2];
    // If all weights are zero, give each corner equal weight rather than
    // dividing by zero.
    return sum == 0 ? vec3(1.0 / 3.0) : uvw / sum;
  } else {  // line
    const int nextV = Next3(longSide);
    const double alpha =
        la::dot(v - triPos[nextV], edges[longSide]) / d2[longSide];
    uvw[longSide] = 0;
    uvw[nextV] = 1 - alpha;
    const int lastV = Next3(nextV);
    uvw[lastV] = alpha;
    return uvw;
  }
}

/**
 * Temporary or value-style halfedge record. Persistent Manifold storage uses
 * Halfedges below, which derives endVert from the next halfedge in each face.
 */
struct Halfedge {
  int startVert, endVert;
  int pairedHalfedge;
  int propVert;
  bool IsForward() const { return startVert < endVert; }
  bool operator<(const Halfedge& other) const {
    return startVert == other.startVert ? endVert < other.endVert
                                        : startVert < other.startVert;
  }
};

class Halfedges {
 public:
  Halfedges() = default;
  explicit Halfedges(size_t size) { resize_nofill(size); }
  explicit Halfedges(const VecView<const Halfedge>& edges) { FromData(edges); }

  size_t size() const { return start_.size(); }
  bool empty() const { return start_.empty(); }

  bool Valid(int idx) const { return Pair(idx) >= 0; }
  int Tri(int idx) const { return idx / 3; }
  int Start(int idx) const { return start_[idx]; }
  int End(int idx) const { return start_[NextHalfedge(idx)]; }
  int Pair(int idx) const { return paired_[idx]; }
  int Prop(int idx) const { return propVert_[idx]; }
  int PropEnd(int idx) const { return propVert_[NextHalfedge(idx)]; }

  void MakeInvalid(int idx) {
    paired_[idx] = -1;
    start_[idx] = -1;
    start_[NextHalfedge(idx)] = -1;
    propVert_[idx] = -1;
  }
  void SetStart(int idx, int vert) { start_[idx] = vert; }
  void SetEnd(int idx, int vert) { start_[NextHalfedge(idx)] = vert; }
  void SetPair(int idx, int pair) { paired_[idx] = pair; }
  void SetProp(int idx, int prop) { propVert_[idx] = prop; }

  bool IsForward(int idx) const { return Start(idx) < End(idx); }

  Halfedge Get(int idx) const {
    return {Start(idx), End(idx), Pair(idx), Prop(idx)};
  }

  void Set(int idx, int startVert, int pairedHalfedge, int propVert) {
    SetStart(idx, startVert);
    SetPair(idx, pairedHalfedge);
    SetProp(idx, propVert);
  }

  void push_back(int startVert, int pairedHalfedge, int propVert) {
    start_.push_back(startVert);
    paired_.push_back(pairedHalfedge);
    propVert_.push_back(propVert);
  }

  void resize(size_t newSize) {
    start_.resize(newSize, -1);
    paired_.resize(newSize, -1);
    propVert_.resize(newSize, -1);
  }

  void resize_nofill(size_t newSize) {
    start_.resize_nofill(newSize);
    paired_.resize_nofill(newSize);
    propVert_.resize_nofill(newSize);
  }

  void clear(bool shrink = true) {
    start_.clear(shrink);
    paired_.clear(shrink);
    propVert_.clear(shrink);
  }

  void MakeUnique() {
    start_.MakeUnique();
    paired_.MakeUnique();
    propVert_.MakeUnique();
  }

  Vec<Halfedge> ToData() const {
    Vec<Halfedge> data(size());
    for_each_n(autoPolicy(size()), countAt(0), size(),
               [this, &data](int idx) { data[idx] = Get(idx); });
    return data;
  }

  void FromData(const VecView<const Halfedge>& data) {
    clear(true);
    resize_nofill(data.size());
    for_each_n(autoPolicy(data.size()), countAt(0), data.size(),
               [this, &data](int idx) {
                 start_[idx] = data[idx].startVert;
                 paired_[idx] = data[idx].pairedHalfedge;
                 propVert_[idx] = data[idx].propVert;
               });
#ifdef MANIFOLD_DEBUG
    DEBUG_ASSERT(data.size() % 3 == 0, topologyErr,
                 "Halfedges::FromData requires triangle faces!");
    for (size_t idx = 0; idx < data.size(); ++idx) {
      const int next = NextHalfedge(static_cast<int>(idx));
      if (data[idx].endVert >= 0 && data[next].startVert >= 0) {
        DEBUG_ASSERT(data[idx].endVert == data[next].startVert, topologyErr,
                     "Halfedges::FromData requires triangle-ordered edges!");
      }
    }
#endif
  }

  SharedVec<int> start_;
  SharedVec<int> paired_;
  SharedVec<int> propVert_;
};

struct Barycentric {
  int tri;
  vec4 uvw;
};

struct TriRef {
  /// The unique ID of the mesh instance of this triangle. If .meshID and .tri
  /// match for two triangles, then they are coplanar and came from the same
  /// face.
  int meshID;
  /// The OriginalID of the mesh this triangle came from. This ID is ideal for
  /// reapplying properties like UV coordinates to the output mesh.
  int originalID;
  /// If set as an input of MeshGL, it is passed along unchanged. This is how
  /// the user can tell us not to collapse certain edges: those that divide
  /// difference faceIDs. If not set, this is always -1.
  int faceID;
  /// Starts as a canonical
  /// triangle index, but after boolean operations it may refer to a triangle
  /// that is no longer present in this mesh.
  int triID;
};

/**
 * This is a temporary edge structure which only stores edges forward and
 * references the halfedge it was created from.
 */
struct TmpEdge {
  int first, second, halfedgeIdx;

  TmpEdge() {}
  TmpEdge(int start, int end, int idx) {
    first = std::min(start, end);
    second = std::max(start, end);
    halfedgeIdx = idx;
  }

  bool operator<(const TmpEdge& other) const {
    return first == other.first ? second < other.second : first < other.first;
  }
};

Vec<TmpEdge> inline CreateTmpEdges(const Halfedges& halfedge) {
  Vec<TmpEdge> edges(halfedge.size());
  for_each_n(autoPolicy(edges.size()), countAt(0), edges.size(),
             [&edges, &halfedge](const int idx) {
               edges[idx] = TmpEdge(halfedge.Start(idx), halfedge.End(idx),
                                    halfedge.IsForward(idx) ? idx : -1);
             });

  size_t numEdge =
      remove_if(edges.begin(), edges.end(),
                [](const TmpEdge& edge) { return edge.halfedgeIdx < 0; }) -
      edges.begin();
  DEBUG_ASSERT(numEdge == halfedge.size() / 2, topologyErr, "Not oriented!");
  edges.resize(numEdge);
  return edges;
}

#ifdef MANIFOLD_DEBUG
inline std::ostream& operator<<(std::ostream& stream, const Halfedge& edge) {
  return stream << "startVert = " << edge.startVert
                << ", endVert = " << edge.endVert
                << ", pairedHalfedge = " << edge.pairedHalfedge
                << ", propVert = " << edge.propVert;
}

inline std::ostream& operator<<(std::ostream& stream, const Barycentric& bary) {
  return stream << "tri = " << bary.tri << ", uvw = " << bary.uvw;
}

inline std::ostream& operator<<(std::ostream& stream, const TriRef& ref) {
  return stream << "meshID: " << ref.meshID
                << ", originalID: " << ref.originalID
                << ", faceID: " << ref.faceID << ", triID: " << ref.triID;
}
#endif
}  // namespace manifold
