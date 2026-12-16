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

#include <cmath>
#include <limits>
#include <utility>

#if MANIFOLD_PAR == 1
#include <tbb/combinable.h>
#endif

#include "impl.h"
#include "parallel.h"
#include "tri_dist.h"

namespace {
using namespace manifold;

// Computes each triangle's contributions to its vertices' curvature sums. The
// sums are accumulated afterwards in triangle order, so the result doesn't
// depend on the execution policy or thread scheduling.
struct CurvatureAngles {
  VecView<double> dihedral;  // per halfedge, if mean curvature is requested
  VecView<double> angle;     // per halfedge, if Gaussian curvature is requested
  VecView<double> area3;     // per triangle, a third of its area
  const Halfedges& halfedge;
  VecView<const vec3> vertPos;
  VecView<const vec3> triNormal;

  void operator()(size_t tri) {
    vec3 edge[3];
    vec3 edgeLength(0.0);
    for (int i : {0, 1, 2}) {
      const int edgeIdx = 3 * tri + i;
      const int startVert = halfedge.Start(edgeIdx);
      const int endVert = halfedge.End(edgeIdx);
      edge[i] = vertPos[endVert] - vertPos[startVert];
      edgeLength[i] = la::length(edge[i]);
      if (edgeLength[i] > 0) edge[i] /= edgeLength[i];
      if (!dihedral.empty()) {
        const int neighborTri = halfedge.Pair(edgeIdx) / 3;
        const double sine =
            la::dot(la::cross(triNormal[tri], triNormal[neighborTri]), edge[i]);
        const double cosine = la::dot(triNormal[tri], triNormal[neighborTri]);
        // Retain the signed exterior angle even when it exceeds pi/2.
        dihedral[edgeIdx] = 0.25 * edgeLength[i] * math::atan2(sine, cosine);
      }
    }

    if (!angle.empty()) {
      // Normalized edge dot products can round just outside [-1, 1].
      const double phi0 =
          math::acos(la::clamp(-la::dot(edge[2], edge[0]), -1.0, 1.0));
      const double phi1 =
          math::acos(la::clamp(-la::dot(edge[0], edge[1]), -1.0, 1.0));
      angle[3 * tri] = phi0;
      angle[3 * tri + 1] = phi1;
      angle[3 * tri + 2] = kPi - phi0 - phi1;
    }
    area3[tri] = edgeLength[0] * edgeLength[1] *
                 la::length(la::cross(edge[0], edge[1])) / 6;
  }
};

struct CheckHalfedges {
  const Halfedges& halfedges;

  bool operator()(size_t edge) const {
    const int start = halfedges.Start(edge);
    const int end = halfedges.End(edge);
    const int pair = halfedges.Pair(edge);
    if (start == -1 && end == -1 && pair == -1) return true;
    if (halfedges.Start(NextHalfedge(edge)) == -1 ||
        halfedges.Start(NextHalfedge(NextHalfedge(edge))) == -1) {
      return false;
    }
    if (pair == -1) return false;

    bool good = true;
    good &= halfedges.Pair(pair) == static_cast<int>(edge);
    good &= start != end;
    good &= start == halfedges.End(pair);
    good &= end == halfedges.Start(pair);
    return good;
  }
};
}  // namespace

namespace manifold {

/**
 * Returns true if this manifold is in fact an oriented even manifold and all of
 * the data structures are consistent.
 */
bool Manifold::Impl::IsManifold() const {
  if (halfedge_.size() == 0) return true;
  if (halfedge_.size() % 3 != 0) return false;
  return all_of(countAt(0_uz), countAt(halfedge_.size()),
                CheckHalfedges{halfedge_});
}

/**
 * Returns true if this manifold is in fact an oriented 2-manifold and all of
 * the data structures are consistent.
 */
bool Manifold::Impl::Is2Manifold() const {
  if (halfedge_.size() == 0) return true;
  if (!IsManifold()) return false;

  Vec<Halfedge> halfedge = halfedge_.ToData();
  stable_sort(halfedge.begin(), halfedge.end());

  return all_of(
      countAt(0_uz), countAt(2 * NumEdge() - 1), [&halfedge](size_t edge) {
        const Halfedge h = halfedge[edge];
        if (h.startVert == -1 && h.endVert == -1 && h.pairedHalfedge == -1)
          return true;
        return h.startVert != halfedge[edge + 1].startVert ||
               h.endVert != halfedge[edge + 1].endVert;
      });
}

#ifdef MANIFOLD_DEBUG
Mutex dump_lock;
#endif

/**
 * Returns true if this manifold is self-intersecting.
 * Note that this is not checking for epsilon-validity.
 */
bool Manifold::Impl::IsSelfIntersecting() const {
  const double ep = 2 * epsilon_;
  const double epsilonSq = ep * ep;
  Vec<Box> faceBox;
  Vec<uint32_t> faceMorton;
  GetFaceBoxMorton(faceBox, faceMorton);

  std::atomic<bool> intersecting(false);

  auto f = [&](int tri0, int tri1) {
    std::array<vec3, 3> triVerts0, triVerts1;
    for (int i : {0, 1, 2}) {
      triVerts0[i] = vertPos_[halfedge_.Start(3 * tri0 + i)];
      triVerts1[i] = vertPos_[halfedge_.Start(3 * tri1 + i)];
    }
    // if triangles tri0 and tri1 share a vertex, return true to skip the
    // check. we relax the sharing criteria a bit to allow for at most
    // distance epsilon squared
    for (int i : {0, 1, 2})
      for (int j : {0, 1, 2})
        if (distance2(triVerts0[i], triVerts1[j]) <= epsilonSq) return;

    if (DistanceTriangleTriangleSquared(triVerts0, triVerts1) == 0.0) {
      // try to move the triangles around the normal of the other face
      std::array<vec3, 3> tmp0, tmp1;
      for (int i : {0, 1, 2}) tmp0[i] = triVerts0[i] + ep * faceNormal_[tri1];
      if (DistanceTriangleTriangleSquared(tmp0, triVerts1) > 0.0) return;
      for (int i : {0, 1, 2}) tmp0[i] = triVerts0[i] - ep * faceNormal_[tri1];
      if (DistanceTriangleTriangleSquared(tmp0, triVerts1) > 0.0) return;
      for (int i : {0, 1, 2}) tmp1[i] = triVerts1[i] + ep * faceNormal_[tri0];
      if (DistanceTriangleTriangleSquared(triVerts0, tmp1) > 0.0) return;
      for (int i : {0, 1, 2}) tmp1[i] = triVerts1[i] - ep * faceNormal_[tri0];
      if (DistanceTriangleTriangleSquared(triVerts0, tmp1) > 0.0) return;

#ifdef MANIFOLD_DEBUG
      if (ManifoldParams().verbose > 0) {
        dump_lock.lock();
        std::cout << "intersecting:" << std::endl;
        for (int i : {0, 1, 2}) std::cout << triVerts0[i] << " ";
        std::cout << std::endl;
        for (int i : {0, 1, 2}) std::cout << triVerts1[i] << " ";
        std::cout << std::endl;
        dump_lock.unlock();
      }
#endif
      intersecting.store(true);
    }
  };

  auto recorder = MakeSimpleRecorder(f);
  collider_.Collisions<true>(recorder, faceBox.cview());

  return intersecting.load();
}

/**
 * Returns true if all triangles are CCW relative to their faceNormal_, with
 * tolerances scaled by epsilon. If checkFlat, also returns false if a triangle
 * is far from the plane of its faceNormal_.
 */
bool Manifold::Impl::MatchesTriNormals(double epsilon, bool checkFlat) const {
  if (halfedge_.size() == 0 || faceNormal_.size() != NumTri()) return true;
  const double tol = 1000 * epsilon;
  return all_of(countAt(0_uz), countAt(NumTri()), [&](size_t face) {
    if (halfedge_.Pair(3 * face) < 0) return true;

    const mat2x3 projection = GetAxisAlignedProjection(faceNormal_[face]);
    vec2 v[3];
    double max = -std::numeric_limits<double>::infinity();
    double min = std::numeric_limits<double>::infinity();
    for (int i : {0, 1, 2}) {
      const vec3 p = vertPos_[halfedge_.Start(3 * face + i)];
      v[i] = projection * p;
      const double d = la::dot(p, faceNormal_[face]);
      if (!std::isfinite(d)) return true;
      max = std::max(max, d);
      min = std::min(min, d);
    }
    if (checkFlat && max - min > tol) return false;

    // Rejects triangles reversed by more than 10 epsilon.
    const int ccw = CCW(v[0], v[1], v[2], 20 * epsilon);
    return ccw >= 0;
  });
}

/**
 * Returns true if the triangle has no area when projected along the axis
 * closest to normal.
 */
bool Manifold::Impl::IsFlat(int tri, vec3 normal) const {
  const mat2x3 projection = GetAxisAlignedProjection(normal);
  vec2 v[3];
  for (int i : {0, 1, 2})
    v[i] = projection * vertPos_[halfedge_.Start(3 * tri + i)];
  return CCW(v[0], v[1], v[2], epsilon_ / 2) == 0;
}

/**
 * Returns the number of triangles that are flat along their face normal.
 */
int Manifold::Impl::NumDegenerateTris() const {
  if (halfedge_.size() == 0 || faceNormal_.size() != NumTri()) return 0;
  return count_if(countAt(0_uz), countAt(NumTri()), [this](size_t face) {
    if (halfedge_.Pair(3 * face) < 0) return false;
    return IsFlat(face, faceNormal_[face]);
  });
}

/**
 * Returns true if properties are shared everywhere except across mesh
 * boundaries. This is not true in general, but only because an input mesh may
 * have property discontinuities. For simple input meshes where properties are
 * 1:1 with verts, this HasSimpleProps condition should still be true after any
 * combination of boolean operations and simplifications. CalculateNormals()
 * will cause this to be false anytime the mesh contains a sharp edge.
 */
bool Manifold::Impl::HasSimpleProps() const {
  if (halfedge_.size() == 0 || NumProp() == 0) return true;
  return all_of(countAt(0_uz), countAt(halfedge_.size()), [this](size_t edge) {
    const int pair = halfedge_.Pair(edge);
    if (pair < 0 || !halfedge_.IsForward(edge)) return true;

    const bool propsMatch = halfedge_.Prop(edge) == halfedge_.PropEnd(pair) &&
                            halfedge_.Prop(pair) == halfedge_.PropEnd(edge);
    const bool meshesMatch = meshRelation_.triRef[halfedge_.Tri(edge)].meshID ==
                             meshRelation_.triRef[halfedge_.Tri(pair)].meshID;
    // if (meshesMatch != propsMatch) {
    //   std::cout << "edge: " << edge << ", pair: " << pair
    //             << ", meshesMatch: " << meshesMatch
    //             << ", propsMatch: " << propsMatch << std::endl;
    // }
    return meshesMatch == propsMatch;
  });
}

/**
 * Returns true if the Manifold is genus 0 and contains no concave edges.
 */
bool Manifold::Impl::IsConvex() const {
  // Convex shape must have genus of 0
  int chi = NumVert() - NumEdge() + NumTri();
  int genus = 1 - chi / 2;
  if (genus != 0) return false;

  // Iterate across all edges; return false if any edges are concave
  const size_t nbEdges = halfedge_.size();
  return all_of(countAt(0_uz), countAt(nbEdges), [this](size_t idx) {
    if (!halfedge_.IsForward(idx)) return true;

    const vec3 normal0 = faceNormal_[idx / 3];
    const vec3 normal1 = faceNormal_[halfedge_.Pair(idx) / 3];

    if (linalg::all(linalg::equal(normal0, normal1))) return true;

    const vec3 edgeVec =
        vertPos_[halfedge_.End(idx)] - vertPos_[halfedge_.Start(idx)];
    const bool convex =
        linalg::dot(edgeVec, linalg::cross(normal0, normal1)) > 0;
    return convex;
  });
}

/**
 * Returns true if the Manifold has negative volume, not including manifolds
 * less than tolerance thick on average (indeterminate volume).
 */
bool Manifold::Impl::IsVug() const {
  const double volume = GetProperty(Property::Volume);
  const double area = GetProperty(Property::SurfaceArea);
  return volume < -area * bBox_.Scale() * relPrecision_;
}

double Manifold::Impl::GetProperty(Property prop) const {
  ZoneScoped;
  if (IsEmpty()) return 0;

  auto Volume = [this](size_t tri) {
    const vec3 v = vertPos_[halfedge_.Start(3 * tri)];
    vec3 crossP = la::cross(vertPos_[halfedge_.Start(3 * tri + 1)] - v,
                            vertPos_[halfedge_.Start(3 * tri + 2)] - v);
    return la::dot(crossP, v) / 6.0;
  };

  auto Area = [this](size_t tri) {
    const vec3 v = vertPos_[halfedge_.Start(3 * tri)];
    return la::length(la::cross(vertPos_[halfedge_.Start(3 * tri + 1)] - v,
                                vertPos_[halfedge_.Start(3 * tri + 2)] - v)) /
           2.0;
  };

  // Kahan summation
  double value = 0;
  double valueCompensation = 0;
  for (size_t i = 0; i < NumTri(); ++i) {
    const double value1 = prop == Property::SurfaceArea ? Area(i) : Volume(i);
    const double t = value + value1;
    valueCompensation += (value - t) + value1;
    value = t;
  }
  value += valueCompensation;
  return value;
}

void Manifold::Impl::CalculateCurvature(int gaussianIdx, int meanIdx) {
  ZoneScoped;
  if (IsEmpty()) return;
  if (gaussianIdx < 0 && meanIdx < 0) return;
  const size_t numHalfedge = halfedge_.size();
  Vec<double> dihedral(meanIdx >= 0 ? numHalfedge : 0);
  Vec<double> angle(gaussianIdx >= 0 ? numHalfedge : 0);
  Vec<double> area3(NumTri());
  auto policy = autoPolicy(NumTri(), 1e4);
  for_each(policy, countAt(0_uz), countAt(NumTri()),
           CurvatureAngles{dihedral, angle, area3, halfedge_, vertPos_,
                           faceNormal_});

  // Sequential, so each vertex sums its terms in the same order every time.
  Vec<double> vertMeanCurvature(meanIdx >= 0 ? NumVert() : 0, 0);
  Vec<double> vertGaussianCurvature(gaussianIdx >= 0 ? NumVert() : 0, kTwoPi);
  Vec<double> vertArea(NumVert(), 0);
  Vec<int> degree(NumVert(), 0);
  for (size_t tri = 0; tri < NumTri(); ++tri) {
    for (const int i : {0, 1, 2}) {
      const size_t edge = 3 * tri + i;
      const int startVert = halfedge_.Start(edge);
      if (!dihedral.empty()) {
        vertMeanCurvature[startVert] += dihedral[edge];
        vertMeanCurvature[halfedge_.End(edge)] += dihedral[edge];
      }
      degree[startVert] += 1;
      if (!angle.empty()) vertGaussianCurvature[startVert] -= angle[edge];
      vertArea[startVert] += area3[tri];
    }
  }
  for_each_n(policy, countAt(0), NumVert(),
             [&vertMeanCurvature, &vertGaussianCurvature, &vertArea,
              &degree](const int vert) {
               const double factor = degree[vert] / (6 * vertArea[vert]);
               if (!vertMeanCurvature.empty())
                 vertMeanCurvature[vert] *= factor;
               if (!vertGaussianCurvature.empty())
                 vertGaussianCurvature[vert] *= factor;
             });

  const int oldNumProp = NumProp();
  const int numProp = std::max(oldNumProp, std::max(gaussianIdx, meanIdx) + 1);
  const size_t numPropVert = NumPropVert();
  const Vec<double> oldProperties = std::move(properties_);
  properties_ = Vec<double>(numProp * numPropVert, 0);
  numProp_ = numProp;

  Vec<uint8_t> counters(NumPropVert(), 0);
  for_each_n(policy, countAt(0_uz), NumTri(), [&](const size_t tri) {
    for (const int i : {0, 1, 2}) {
      const int edge = 3 * tri + i;
      const int vert = halfedge_.Start(edge);
      const int propVert = halfedge_.Prop(edge);

      auto old = AtomicRef<uint8_t>(counters[propVert])
                     .exchange(static_cast<uint8_t>(1));
      if (old == 1) continue;

      for (int p = 0; p < oldNumProp; ++p) {
        properties_[numProp * propVert + p] =
            oldProperties[oldNumProp * propVert + p];
      }

      if (gaussianIdx >= 0) {
        properties_[numProp * propVert + gaussianIdx] =
            vertGaussianCurvature[vert];
      }
      if (meanIdx >= 0) {
        properties_[numProp * propVert + meanIdx] = vertMeanCurvature[vert];
      }
    }
  });
}

/**
 * Calculates the bounding box of the entire manifold, which is stored
 * internally to short-cut Boolean operations. Ignores NaNs.
 */
void Manifold::Impl::CalculateBBox() {
  bBox_.min =
      reduce(vertPos_.begin(), vertPos_.end(),
             vec3(std::numeric_limits<double>::infinity()), [](auto a, auto b) {
               if (std::isnan(a.x)) return b;
               if (std::isnan(b.x)) return a;
               return la::min(a, b);
             });
  bBox_.max = reduce(vertPos_.begin(), vertPos_.end(),
                     vec3(-std::numeric_limits<double>::infinity()),
                     [](auto a, auto b) {
                       if (std::isnan(a.x)) return b;
                       if (std::isnan(b.x)) return a;
                       return la::max(a, b);
                     });

  if (!bBox_.IsFinite()) {
    // Decimated out of existence - early out.
    MakeEmpty(Error::NoError);
  }
  epsilon_ = relPrecision_ * bBox_.Scale();
}

/**
 * Determines if all verts are finite. Checking just the bounding box dimensions
 * is insufficient as it ignores NaNs.
 */
bool Manifold::Impl::IsFinite() const {
  return transform_reduce(
      vertPos_.begin(), vertPos_.end(), true,
      [](bool a, bool b) { return a && b; },
      [](auto v) { return la::all(la::isfinite(v)); });
}

/**
 * Checks that the input triVerts array has all indices inside bounds of the
 * vertPos_ array.
 */
bool Manifold::Impl::IsIndexInBounds(VecView<const ivec3> triVerts) const {
  ivec2 minmax = transform_reduce(
      triVerts.begin(), triVerts.end(),
      ivec2(std::numeric_limits<int>::max(), std::numeric_limits<int>::min()),
      [](auto a, auto b) {
        a[0] = std::min(a[0], b[0]);
        a[1] = std::max(a[1], b[1]);
        return a;
      },
      [](auto tri) {
        return ivec2(std::min(tri[0], std::min(tri[1], tri[2])),
                     std::max(tri[0], std::max(tri[1], tri[2])));
      });

  return minmax[0] >= 0 && minmax[1] < static_cast<int>(NumVert());
}

struct MinDistanceRecorder {
  using Local = double;
  const Manifold::Impl &self, &other;
#if MANIFOLD_PAR == 1
  tbb::combinable<double> store = tbb::combinable<double>(
      []() { return std::numeric_limits<double>::infinity(); });
  Local& local() { return store.local(); }
  double get() {
    double result = std::numeric_limits<double>::infinity();
    store.combine_each([&](double& val) { result = std::min(result, val); });
    return result;
  }
#else
  double result = std::numeric_limits<double>::infinity();
  Local& local() { return result; }
  double get() { return result; }
#endif

  void record(int triOther, int tri, double& minDistance) {
    if (minDistance == 0.0) return;
    std::array<vec3, 3> p;
    std::array<vec3, 3> q;

    for (const int j : {0, 1, 2}) {
      p[j] = self.vertPos_[self.halfedge_.Start(3 * tri + j)];
      q[j] = other.vertPos_[other.halfedge_.Start(3 * triOther + j)];
    }
    minDistance = std::min(minDistance, DistanceTriangleTriangleSquared(p, q));
  }
};

/*
 * Returns the minimum gap between two manifolds. Returns a double between
 * 0 and searchLength.
 */
double Manifold::Impl::MinGap(const Manifold::Impl& other,
                              double searchLength) const {
  ZoneScoped;
  // The collider already tracks each face's bounds after mesh transforms and
  // edits. Expand them on demand instead of rebuilding boxes and Morton codes.
  const auto query = [&other, searchLength](int tri) {
    const Box box = other.collider_.GetLeafBox(tri);
    return Box(box.min - vec3(searchLength), box.max + vec3(searchLength));
  };
  MinDistanceRecorder recorder{*this, other};
  collider_.Collisions<false>(recorder, query, other.NumTri(), false);
  double minDistanceSquared =
      std::min(recorder.get(), searchLength * searchLength);
  return sqrt(minDistanceSquared);
};

namespace {
// Use the face projection inside the triangle and the closest edge otherwise.
// The edge path also handles degenerate triangles.
double PointTriangleDistance(vec3 p, const std::array<vec3, 3>& tri,
                             vec3& closest) {
  const std::array<vec3, 3> edge = {tri[1] - tri[0], tri[2] - tri[1],
                                    tri[0] - tri[2]};
  const vec3 normal = la::cross(edge[0], edge[1]);
  const double normalLen2 = la::dot(normal, normal);

  vec3 weights;
  if (normalLen2 > 0.0 && std::isfinite(normalLen2) &&
      PointProjectsInsideTriangle(p, tri, edge, normal, weights)) {
    const double sum = weights.x + weights.y + weights.z;
    if (std::isfinite(sum)) {
      // Anchor the interpolation at the vertex with the largest weight.
      int k = weights.y > weights.x ? 1 : 0;
      if (weights.z > weights[k]) k = 2;
      const vec3 delta = edge[k] * (weights[(k + 1) % 3] / sum) -
                         edge[(k + 2) % 3] * (weights[(k + 2) % 3] / sum);
      closest = tri[k] + delta;
      const vec3 diff = (tri[k] - p) + delta;
      return std::hypot(diff.x, diff.y, diff.z);
    }
  }

  double best = std::numeric_limits<double>::infinity();
  for (int i = 0; i < 3; ++i) {
    const vec3& v0 = tri[i];
    const vec3& v1 = tri[(i + 1) % 3];
    const vec3& e = edge[i];
    const vec3 ap = p - v0;
    const vec3 bp = p - v1;
    const double ee = la::dot(e, e);
    const double dotA = la::dot(ap, e);
    const double dotB = la::dot(bp, e);
    vec3 diff;
    vec3 cand;
    // Project relative to the nearer endpoint to preserve small residuals.
    if (!(ee > 0.0 && std::isfinite(ee)) || dotA <= 0.0) {
      diff = ap;
      cand = v0;
    } else if (dotB >= 0.0) {
      diff = bp;
      cand = v1;
    } else if (dotA <= -dotB) {
      const double t = la::clamp(dotA / ee, 0.0, 1.0);
      diff = ap - e * t;
      cand = v0 + e * t;
    } else {
      const double s = la::clamp(-dotB / ee, 0.0, 1.0);
      diff = bp + e * s;
      cand = v1 - e * s;
    }
    const double distance = std::hypot(diff.x, diff.y, diff.z);
    if (i == 0 || distance < best) {
      best = distance;
      closest = cand;
    }
  }
  return best;
}
}  // namespace

std::vector<RayHit> Manifold::Impl::NearestPoint(
    VecView<const vec3> points) const {
  ZoneScoped;
  RayHit miss;
  miss.distance = std::numeric_limits<double>::infinity();
  std::vector<RayHit> out(points.size(), miss);
  if (points.empty() || IsEmpty()) return out;
  const Vec<int> winding = PointWinding(points);
  for_each_n(
      autoPolicy(points.size()), countAt(0_uz), points.size(), [&](size_t i) {
        const vec3 point = points[i];
        if (!la::all(la::isfinite(point))) return;
        RayHit& hit = out[i];
        collider_.Nearest(point, hit.distance, [&](int tri) {
          std::array<vec3, 3> verts;
          for (int j : {0, 1, 2}) {
            verts[j] = vertPos_[halfedge_.Start(3 * tri + j)];
          }
          vec3 closest;
          const double distance = PointTriangleDistance(point, verts, closest);
          if (distance < hit.distance) {
            const TriRef& ref = meshRelation_.triRef[tri];
            hit = {static_cast<uint32_t>(ref.originalID),
                   static_cast<uint32_t>(std::max(ref.faceID, 0)),
                   distance,
                   closest,
                   faceNormal_[tri],
                   0};
          }
        });
        if (hit.distance > 0.0 && std::isfinite(hit.distance))
          hit.crossing = winding[i] != 0 ? -1 : 1;
      });
  return out;
}

}  // namespace manifold
