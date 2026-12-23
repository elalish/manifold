// Copyright 2024 The Manifold Authors.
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
//
// Derived from the public domain work of Antti Kuukka at
// https://github.com/akuukka/quickhull

#include "quickhull.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <unordered_map>

#include "execution_impl.h"
#include "impl.h"
#include "tri_dist.h"

namespace manifold {

double defaultEps() { return 0.0000001; }

namespace {
// More than any error of the distance to the plane of a face that is as wide as
// the scale of the points, relative to that scale.
constexpr double kRounding = 1e-13;

// The sign of the determinant of three vectors, exactly. Their elements can be
// up to 2^54. Numbers are lists of digits of 27 bits, lowest first, of which
// only the highest can be negative. This keeps every sum of products of digits
// below 2^58.
int DeterminantSign(const std::array<std::array<int64_t, 3>, 3>& vectors) {
  const auto carry = [](int64_t* digits, int num) {
    constexpr int64_t kBase = int64_t{1} << 27;
    for (int i = 0; i + 1 < num; ++i) {
      int64_t next = digits[i] / kBase;
      if (digits[i] % kBase < 0) --next;
      digits[i] -= next * kBase;
      digits[i + 1] += next;
    }
  };
  int64_t v[3][3][2];
  for (int i : {0, 1, 2}) {
    for (int j : {0, 1, 2}) {
      v[i][j][0] = vectors[i][j];
      v[i][j][1] = 0;
      carry(v[i][j], 2);
    }
  }
  int64_t sum[5] = {};
  for (int i : {0, 1, 2}) {
    const int j = (i + 1) % 3;
    const int k = (i + 2) % 3;
    int64_t minor[4] = {};
    for (int m : {0, 1})
      for (int n : {0, 1})
        minor[m + n] += v[1][j][m] * v[2][k][n] - v[1][k][m] * v[2][j][n];
    carry(minor, 4);
    for (int m : {0, 1, 2, 3})
      for (int n : {0, 1}) sum[m + n] += minor[m] * v[0][i][n];
  }
  carry(sum, 5);
  if (sum[4] < 0) return -1;
  return std::any_of(sum, sum + 5, [](int64_t digit) { return digit > 0; });
}
}  // namespace

inline double getSquaredDistanceBetweenPointAndRay(const vec3& p,
                                                   const Ray& r) {
  const vec3 s = p - r.S;
  // Subtracting squared parallel lengths loses thin, non-collinear clouds.
  const vec3 perpendicular = s - (la::dot(s, r.V) * r.VInvLengthSquared) * r.V;
  return la::dot(perpendicular, perpendicular);
}

inline double getSquaredDistance(const vec3& p1, const vec3& p2) {
  return la::dot(p1 - p2, p1 - p2);
}

inline double getSignedDistanceToPlane(const vec3& v, const Plane& p) {
  return la::dot(p.N, v) + p.D;
}

size_t MeshBuilder::addFace() {
  if (disabledFaces.size()) {
    size_t index = disabledFaces.back();
    auto& f = faces[index];
    DEBUG_ASSERT(f.isDisabled(), logicErr, "f should be disabled");
    DEBUG_ASSERT(!f.pointsOnPositiveSide, logicErr,
                 "f should not be on the positive side");
    f.farthest = {};
    disabledFaces.pop_back();
    return index;
  }
  faces.emplace_back();
  return faces.size() - 1;
}

size_t MeshBuilder::addHalfedge() {
  if (disabledHalfedges.size()) {
    const size_t index = disabledHalfedges.back();
    disabledHalfedges.pop_back();
    return index;
  }
  halfedges.push_back({});
  halfedgeToFace.push_back(0);
  halfedgeNext.push_back(0);
  return halfedges.size() - 1;
}

void MeshBuilder::setup(int a, int b, int c, int d) {
  faces.clear();
  halfedges.clear();
  halfedgeToFace.clear();
  halfedgeNext.clear();
  disabledFaces.clear();
  disabledHalfedges.clear();

  faces.reserve(4);
  halfedges.reserve(12);

  // Create halfedges
  // AB
  halfedges.push_back({0, b, 6});
  halfedgeToFace.push_back(0);
  halfedgeNext.push_back(1);
  // BC
  halfedges.push_back({0, c, 9});
  halfedgeToFace.push_back(0);
  halfedgeNext.push_back(2);
  // CA
  halfedges.push_back({0, a, 3});
  halfedgeToFace.push_back(0);
  halfedgeNext.push_back(0);
  // AC
  halfedges.push_back({0, c, 2});
  halfedgeToFace.push_back(1);
  halfedgeNext.push_back(4);
  // CD
  halfedges.push_back({0, d, 11});
  halfedgeToFace.push_back(1);
  halfedgeNext.push_back(5);
  // DA
  halfedges.push_back({0, a, 7});
  halfedgeToFace.push_back(1);
  halfedgeNext.push_back(3);
  // BA
  halfedges.push_back({0, a, 0});
  halfedgeToFace.push_back(2);
  halfedgeNext.push_back(7);
  // AD
  halfedges.push_back({0, d, 5});
  halfedgeToFace.push_back(2);
  halfedgeNext.push_back(8);
  // DB
  halfedges.push_back({0, b, 10});
  halfedgeToFace.push_back(2);
  halfedgeNext.push_back(6);
  // CB
  halfedges.push_back({0, b, 1});
  halfedgeToFace.push_back(3);
  halfedgeNext.push_back(10);
  // BD
  halfedges.push_back({0, d, 8});
  halfedgeToFace.push_back(3);
  halfedgeNext.push_back(11);
  // DC
  halfedges.push_back({0, c, 4});
  halfedgeToFace.push_back(3);
  halfedgeNext.push_back(9);

  // Create faces
  faces.emplace_back(0);
  faces.emplace_back(3);
  faces.emplace_back(6);
  faces.emplace_back(9);
}

std::array<int, 3> MeshBuilder::getVertexIndicesOfFace(const Face& f) const {
  std::array<int, 3> v;
  size_t index = f.he;
  auto* he = &halfedges[index];
  v[0] = he->endVert;

  index = halfedgeNext[index];
  he = &halfedges[index];
  v[1] = he->endVert;

  index = halfedgeNext[index];
  he = &halfedges[index];
  v[2] = he->endVert;
  return v;
}

HalfEdgeMesh::HalfEdgeMesh(const MeshBuilder& builderObject,
                           const VecView<vec3>& vertexData) {
  std::unordered_map<size_t, size_t> faceMapping;
  std::unordered_map<size_t, size_t> halfEdgeMapping;
  std::unordered_map<size_t, size_t> vertexMapping;

  size_t i = 0;
  for (const auto& face : builderObject.faces) {
    if (!face.isDisabled()) {
      halfEdgeIndexFaces.emplace_back(static_cast<size_t>(face.he));
      faceMapping[i] = halfEdgeIndexFaces.size() - 1;

      const auto heIndices = builderObject.getHalfEdgeIndicesOfFace(face);
      for (const auto heIndex : heIndices) {
        const auto vertexIndex = builderObject.halfedges[heIndex].endVert;
        if (vertexMapping.count(vertexIndex) == 0) {
          vertices.push_back(vertexData[vertexIndex]);
          vertexMapping[vertexIndex] = vertices.size() - 1;
        }
      }
    }
    i++;
  }

  i = 0;
  for (const auto& halfEdge : builderObject.halfedges) {
    if (halfEdge.pairedHalfedge != -1) {
      halfedges.push_back({halfEdge.endVert, halfEdge.pairedHalfedge,
                           builderObject.halfedgeToFace[i]});
      halfedgeToFace.push_back(builderObject.halfedgeToFace[i]);
      halfedgeNext.push_back(builderObject.halfedgeNext[i]);
      halfEdgeMapping[i] = halfedges.size() - 1;
    }
    i++;
  }

  for (auto& halfEdgeIndexFace : halfEdgeIndexFaces) {
    DEBUG_ASSERT(halfEdgeMapping.count(halfEdgeIndexFace) == 1, logicErr,
                 "invalid halfedge mapping");
    halfEdgeIndexFace = halfEdgeMapping[halfEdgeIndexFace];
  }

  for (size_t i = 0; i < halfedges.size(); i++) {
    auto& he = halfedges[i];
    halfedgeToFace[i] = faceMapping[halfedgeToFace[i]];
    he.pairedHalfedge = halfEdgeMapping[he.pairedHalfedge];
    halfedgeNext[i] = halfEdgeMapping[halfedgeNext[i]];
    he.endVert = vertexMapping[he.endVert];
  }
}

/*
 * Implementation of the algorithm
 */
std::pair<SharedVec<Halfedge>, Vec<vec3>> QuickHull::buildMesh(double epsilon) {
  if (originalVertexData.size() == 0) {
    return {SharedVec<Halfedge>(), Vec<vec3>()};
  }

  scale = getScale();

  // Epsilon we use depends on the scale
  m_epsilon = epsilon * scale;
  epsilonSquared = m_epsilon * m_epsilon;
  int exponent;
  std::frexp(scale, &exponent);
  toGrid = std::ldexp(1.0, 53 - exponent);

  // Points that are all within epsilon of a plane have no hull.
  if (!setupInitialTetrahedron()) {
    return {SharedVec<Halfedge>(), Vec<vec3>()};
  }
  createConvexHalfedgeMesh();

  // reorder halfedges
  const size_t numHalfedge = mesh.halfedges.size();
  Vec<int> counts(numHalfedge + 1, 0);
  Vec<int> mapping(numHalfedge);

  // Each face that is kept goes to the output in the order of its lowest
  // halfedge index, starting from that halfedge, so the result does not depend
  // on scheduling.
  for_each_n(autoPolicy(numHalfedge), countAt(0), numHalfedge, [&](int i) {
    if (mesh.halfedges[i].pairedHalfedge < 0) return;
    if (mesh.faces[mesh.halfedgeToFace[i]].isDisabled()) return;
    const int k = mesh.halfedgeNext[i];
    if (i < k && i < mesh.halfedgeNext[k]) counts[i] = 3;
  });
  exclusive_scan(counts.begin(), counts.end(), counts.begin(), 0);
  SharedVec<Halfedge> halfedges(counts.back());
  for_each_n(autoPolicy(numHalfedge), countAt(0), numHalfedge, [&](int i) {
    const int currIndex = counts[i];
    if (counts[i + 1] == currIndex) return;
    int k = i;
    for (const int c : {0, 1, 2}) {
      mapping[k] = currIndex + c;
      halfedges[currIndex + c] = mesh.halfedges[k];
      k = mesh.halfedgeNext[k];
    }
    halfedges[currIndex + 0].startVert = halfedges[currIndex + 2].endVert;
    halfedges[currIndex + 1].startVert = halfedges[currIndex + 0].endVert;
    halfedges[currIndex + 2].startVert = halfedges[currIndex + 1].endVert;
  });
  // fix pairedHalfedge id
  for_each(
      autoPolicy(halfedges.size()), halfedges.begin(), halfedges.end(),
      [&](Halfedge& he) { he.pairedHalfedge = mapping[he.pairedHalfedge]; });
  counts.resize_nofill(originalVertexData.size() + 1);
  fill(counts.begin(), counts.end(), 0);

  // remove unused vertices
  for_each(autoPolicy(halfedges.size() / 3), countAt(0_uz),
           countAt(halfedges.size() / 3), [&](size_t i) {
             AtomicAdd(counts[halfedges[3 * i].startVert], 1);
             AtomicAdd(counts[halfedges[3 * i + 1].startVert], 1);
             AtomicAdd(counts[halfedges[3 * i + 2].startVert], 1);
           });
  auto saturate = [](int c) { return c > 0 ? 1 : 0; };
  exclusive_scan(TransformIterator(counts.begin(), saturate),
                 TransformIterator(counts.end(), saturate), counts.begin(), 0);
  Vec<vec3> vertices(counts.back());
  for_each(autoPolicy(originalVertexData.size()), countAt(0_uz),
           countAt(originalVertexData.size()), [&](size_t i) {
             if (counts[i + 1] - counts[i] > 0) {
               vertices[counts[i]] = originalVertexData[i];
             }
           });
  for_each(autoPolicy(halfedges.size()), halfedges.begin(), halfedges.end(),
           [&](Halfedge& he) {
             he.startVert = counts[he.startVert];
             he.endVert = counts[he.endVert];
           });
  return {std::move(halfedges), std::move(vertices)};
}

void QuickHull::createConvexHalfedgeMesh() {
  visibleFaces.clear();
  horizonEdgesData.clear();
  possiblyVisibleFaces.clear();

  DEBUG_ASSERT(mesh.faces.size() == 4, logicErr, "not a tetrahedron");

  // Init face stack with those faces that have points assigned to them
  faceList.clear();
  for (size_t i = 0; i < 4; i++) {
    auto& f = mesh.faces[i];
    if (f.pointsOnPositiveSide && f.pointsOnPositiveSide->size() > 0) {
      faceList.push_back(i);
      f.inFaceStack = 1;
    }
  }

  // Process faces until the face list is empty.
  size_t iter = 0;
  while (!faceList.empty()) {
    iter++;
    if (iter == std::numeric_limits<size_t>::max()) {
      // Visible face traversal marks visited faces with iteration counter (to
      // mark that the face has been visited on this iteration) and the max
      // value represents unvisited faces. At this point we have to reset
      // iteration counter. This shouldn't be an issue on 64 bit machines.
      iter = 0;
    }

    const auto topFaceIndex = faceList.front();
    faceList.pop_front();

    auto& tf = mesh.faces[topFaceIndex];
    tf.inFaceStack = 0;

    DEBUG_ASSERT(
        !tf.pointsOnPositiveSide || tf.pointsOnPositiveSide->size() > 0,
        logicErr, "there should be points on the positive side");
    if (!tf.pointsOnPositiveSide || tf.isDisabled()) {
      continue;
    }

    // Pick the most distant point to this triangle plane as the point to which
    // we extrude
    const vec3& activePoint = originalVertexData[tf.farthest.index];
    const size_t activePointIndex = tf.farthest.index;

    // Find out the faces that have our active point on their positive side
    // (these are the "visible faces"). The face on top of the stack of course
    // is one of them. At the same time, we create a list of horizon edges.
    // Since the test is exact, these always form a single loop and the hull
    // stays convex.
    horizonEdgesData.clear();
    possiblyVisibleFaces.clear();
    visibleFaces.clear();
    possiblyVisibleFaces.push_back({topFaceIndex, -1});
    while (possiblyVisibleFaces.size()) {
      const auto faceData = possiblyVisibleFaces.back();
      possiblyVisibleFaces.pop_back();
      auto& pvf = mesh.faces[faceData.faceIndex];
      DEBUG_ASSERT(!pvf.isDisabled(), logicErr, "pvf should not be disabled");

      if (pvf.visibilityCheckedOnIteration == iter) {
        if (pvf.isVisibleFaceOnCurrentIteration) continue;
      } else {
        pvf.visibilityCheckedOnIteration = iter;
        pvf.isVisibleFaceOnCurrentIteration = side(pvf, activePoint) > 0;
        if (pvf.isVisibleFaceOnCurrentIteration) {
          pvf.horizonEdgesOnCurrentIteration = 0;
          visibleFaces.push_back(faceData.faceIndex);
          for (auto heIndex : mesh.getHalfEdgeIndicesOfFace(pvf)) {
            if (mesh.halfedges[heIndex].pairedHalfedge !=
                faceData.enteredFromHalfedge) {
              possiblyVisibleFaces.push_back(
                  {mesh.halfedgeToFace[mesh.halfedges[heIndex].pairedHalfedge],
                   heIndex});
            }
          }
          continue;
        }
        DEBUG_ASSERT(faceData.faceIndex != topFaceIndex, logicErr,
                     "face index invalid");
      }

      // The face is not visible. Therefore, the halfedge we came from is part
      // of the horizon edge.
      horizonEdgesData.push_back(faceData.enteredFromHalfedge);
      // Store which half edge is the horizon edge. The other half edges of the
      // face will not be part of the final mesh so their data slots can by
      // recycled.
      const auto halfEdgesMesh = mesh.getHalfEdgeIndicesOfFace(
          mesh.faces[mesh.halfedgeToFace[faceData.enteredFromHalfedge]]);
      const std::int8_t ind =
          (halfEdgesMesh[0] == faceData.enteredFromHalfedge)
              ? 0
              : (halfEdgesMesh[1] == faceData.enteredFromHalfedge ? 1 : 2);
      mesh.faces[mesh.halfedgeToFace[faceData.enteredFromHalfedge]]
          .horizonEdgesOnCurrentIteration |= (1 << ind);
    }
    const size_t horizonEdgeCount = horizonEdgesData.size();
    reorderHorizonEdges(horizonEdgesData);

    // Except for the horizon edges, all half edges of the visible faces can be
    // marked as disabled. Their data slots will be reused. The faces will be
    // disabled as well, but we need to remember the points that were on the
    // positive side of them - therefore we save pointers to them.
    newFaceIndices.clear();
    newHalfedgeIndices.clear();
    disabledFacePointVectors.clear();
    size_t disableCounter = 0;
    for (auto faceIndex : visibleFaces) {
      auto& disabledFace = mesh.faces[faceIndex];
      auto halfEdgesMesh = mesh.getHalfEdgeIndicesOfFace(disabledFace);
      for (size_t j = 0; j < 3; j++) {
        if ((disabledFace.horizonEdgesOnCurrentIteration & (1 << j)) == 0) {
          if (disableCounter < horizonEdgeCount * 2) {
            // Use on this iteration
            newHalfedgeIndices.push_back(halfEdgesMesh[j]);
            disableCounter++;
          } else {
            // Mark for reusal on later iteration step
            mesh.disableHalfedge(halfEdgesMesh[j]);
          }
        }
      }
      // Disable the face, but retain pointer to the points that were on the
      // positive side of it. We need to assign those points to the new faces we
      // create shortly.
      auto t = mesh.disableFace(faceIndex);
      if (t) {
        // Because we should not assign point vectors to faces unless needed...
        DEBUG_ASSERT(t->size(), logicErr, "t should not be empty");
        disabledFacePointVectors.push_back(std::move(t));
      }
    }
    if (disableCounter < horizonEdgeCount * 2) {
      const size_t newHalfEdgesNeeded = horizonEdgeCount * 2 - disableCounter;
      for (size_t i = 0; i < newHalfEdgesNeeded; i++) {
        newHalfedgeIndices.push_back(mesh.addHalfedge());
      }
    }

    // Create new faces using the edgeloop
    for (size_t i = 0; i < horizonEdgeCount; i++) {
      const size_t AB = horizonEdgesData[i];

      auto horizonEdgeVertexIndices =
          mesh.getVertexIndicesOfHalfEdge(mesh.halfedges[AB]);
      size_t A, B, C;
      A = horizonEdgeVertexIndices[0];
      B = horizonEdgeVertexIndices[1];
      C = activePointIndex;

      const size_t newFaceIndex = mesh.addFace();
      newFaceIndices.push_back(newFaceIndex);

      const size_t CA = newHalfedgeIndices[2 * i + 0];
      const size_t BC = newHalfedgeIndices[2 * i + 1];

      mesh.halfedgeNext[AB] = BC;
      mesh.halfedgeNext[BC] = CA;
      mesh.halfedgeNext[CA] = AB;

      mesh.halfedgeToFace[BC] = newFaceIndex;
      mesh.halfedgeToFace[CA] = newFaceIndex;
      mesh.halfedgeToFace[AB] = newFaceIndex;

      mesh.halfedges[CA].endVert = A;
      mesh.halfedges[BC].endVert = C;

      auto& newFace = mesh.faces[newFaceIndex];
      newFace.he = AB;
      setPlane(newFace);

      mesh.halfedges[CA].pairedHalfedge =
          newHalfedgeIndices[i > 0 ? i * 2 - 1 : 2 * horizonEdgeCount - 1];
      mesh.halfedges[BC].pairedHalfedge =
          newHalfedgeIndices[((i + 1) * 2) % (horizonEdgeCount * 2)];
    }

    // Assign points that were on the positive side of the disabled faces to the
    // new faces.
    for (auto& disabledPoints : disabledFacePointVectors) {
      DEBUG_ASSERT(disabledPoints != nullptr, logicErr,
                   "disabledPoints should not be null");
      for (const auto& point : *(disabledPoints)) {
        if (point == activePointIndex) {
          continue;
        }
        addPointToFaces(newFaceIndices, point);
      }
      // The points are no longer needed: we can move them to the vector pool
      // for reuse.
      reclaimToIndexVectorPool(disabledPoints);
    }

    // Increase face stack size if needed
    for (const auto newFaceIndex : newFaceIndices) {
      auto& newFace = mesh.faces[newFaceIndex];
      if (newFace.pointsOnPositiveSide) {
        DEBUG_ASSERT(newFace.pointsOnPositiveSide->size() > 0, logicErr,
                     "there should be points on the positive side");
        if (!newFace.inFaceStack) {
          faceList.push_back(newFaceIndex);
          newFace.inFaceStack = 1;
        }
      }
    }
  }

  // Cleanup
  indexVectorPool.clear();
}

/*
 * Private helper functions
 */

void Farthest::add(size_t i, const vec3& point, double newDistance,
                   double tolerance) {
  if (newDistance < distance - tolerance) return;
  distance = std::max(distance, newDistance);
  const double newAlong = la::dot(vec3(0.36, 0.48, 0.8), point);
  // The chosen point has to stay close to the farthest one, even if the
  // distance grows by small steps.
  if (indexDistance < distance - tolerance || newAlong > along) {
    index = i;
    indexDistance = newDistance;
    along = newAlong;
  }
}

void QuickHull::reorderHorizonEdges(VecView<size_t>& horizonEdges) {
  const size_t horizonEdgeCount = horizonEdges.size();
  for (size_t i = 0; i < horizonEdgeCount; i++) {
    const int endVertex = mesh.halfedges[horizonEdges[i]].endVert;
    size_t j = i + 1;
    while (j < horizonEdgeCount &&
           mesh.getVertexIndicesOfHalfEdge(
               mesh.halfedges[horizonEdges[j]])[0] != endVertex)
      ++j;
    DEBUG_ASSERT(j < horizonEdgeCount || i + 1 == horizonEdgeCount, logicErr,
                 "horizon is not a loop");
    if (j < horizonEdgeCount) std::swap(horizonEdges[i + 1], horizonEdges[j]);
  }
}

std::array<vec3, 3> QuickHull::getVerticesOfFace(
    const MeshBuilder::Face& f) const {
  const auto v = mesh.getVertexIndicesOfFace(f);
  return {originalVertexData[v[0]], originalVertexData[v[1]],
          originalVertexData[v[2]]};
}

void QuickHull::setPlane(MeshBuilder::Face& f) {
  const auto v = getVerticesOfFace(f);
  const vec3 normal = la::cross(v[0] - v[2], v[1] - v[2]);
  const double longest =
      std::sqrt(std::max(getSquaredDistance(v[0], v[1]),
                         std::max(getSquaredDistance(v[1], v[2]),
                                  getSquaredDistance(v[2], v[0]))));
  f.P = Plane(SafeNormalize(normal), v[2]);
  // The normal is less precise for narrow faces.
  const double width = la::length(normal) / longest;
  f.margin = kRounding * scale * (1 + scale / width);
}

int QuickHull::side(const MeshBuilder::Face& f, const vec3& point) const {
  const double distance = getSignedDistanceToPlane(point, f.P);
  if (std::abs(distance) > f.margin) return distance > 0 ? 1 : -1;
  // Rounded to integers, the differences between points are exact.
  const auto round = [this](const vec3& v) {
    std::array<int64_t, 3> out;
    for (int i : {0, 1, 2}) out[i] = static_cast<int64_t>(v[i] * toGrid);
    return out;
  };
  const auto origin = round(point);
  std::array<std::array<int64_t, 3>, 3> vectors;
  const auto v = getVerticesOfFace(f);
  for (int i : {0, 1, 2}) {
    vectors[i] = round(v[i]);
    for (int j : {0, 1, 2}) vectors[i][j] -= origin[j];
  }
  return -DeterminantSign(vectors);
}

double QuickHull::getScale() const {
  double s = 0;
  for (const vec3& v : originalVertexData)
    s = std::max(s, la::maxelem(la::abs(v)));
  return s;
}

bool QuickHull::setupInitialTetrahedron() {
  const size_t vCount = originalVertexData.size();
  // The point farthest from any other is always a corner of the hull.
  const auto farthestFrom = [&](size_t start) {
    size_t farthest = start;
    double maxD = epsilonSquared;
    for (size_t i = 0; i < vCount; i++) {
      const double d =
          getSquaredDistance(originalVertexData[i], originalVertexData[start]);
      if (d > maxD) {
        maxD = d;
        farthest = i;
      }
    }
    return farthest;
  };
  const size_t first = farthestFrom(0);
  const size_t second = farthestFrom(first);
  // The point cloud seems to consist of a single point
  if (first == second) return false;

  // Find the most distant point to the line between the two chosen points.
  const Ray r(originalVertexData[first],
              originalVertexData[second] - originalVertexData[first]);
  Farthest third;
  for (size_t i = 0; i < vCount; i++) {
    const vec3& v = originalVertexData[i];
    third.add(i, v, std::sqrt(getSquaredDistanceBetweenPointAndRay(v, r)),
              m_epsilon / 2);
  }
  // The point cloud seems to belong to a line
  if (!(third.distance > m_epsilon)) return false;

  // Next step is to find the 4th vertex of the tetrahedron. We naturally choose
  // the point farthest away from the triangle plane.
  setupTetrahedron({first, second, third.index, third.index});
  const auto& f = mesh.faces[0];
  Farthest fourth;
  for (size_t i = 0; i < vCount; i++) {
    const vec3& v = originalVertexData[i];
    if (side(f, v) != 0)
      fourth.add(i, v, std::abs(getSignedDistanceToPlane(v, f.P)),
                 m_epsilon / 2);
  }
  // The point cloud seems to belong to a plane
  if (!(fourth.distance > m_epsilon)) return false;
  setupTetrahedron({first, second, third.index, fourth.index});

  // Finally we assign a face for each vertex outside the tetrahedron (vertices
  // inside the tetrahedron have no role anymore)
  newFaceIndices.clear();
  for (size_t i = 0; i < 4; i++) newFaceIndices.push_back(i);
  for (size_t i = 0; i < vCount; i++) addPointToFaces(newFaceIndices, i);
  return true;
}

void QuickHull::setupTetrahedron(std::array<size_t, 4> v) {
  mesh.setup(v[0], v[1], v[2], v[3]);
  setPlane(mesh.faces[0]);
  // Enforce CCW orientation (if user prefers clockwise orientation, swap two
  // vertices in each triangle when final mesh is created)
  if (side(mesh.faces[0], originalVertexData[v[3]]) > 0)
    mesh.setup(v[1], v[0], v[2], v[3]);
  for (auto& f : mesh.faces) setPlane(f);
}

std::unique_ptr<Vec<size_t>> QuickHull::getIndexVectorFromPool() {
  auto r = indexVectorPool.get();
  r->clear();
  return r;
}

void QuickHull::reclaimToIndexVectorPool(std::unique_ptr<Vec<size_t>>& ptr) {
  const size_t oldSize = ptr->size();
  if ((oldSize + 1) * 128 < ptr->capacity()) {
    // Reduce memory usage! Huge vectors are needed at the beginning of
    // iteration when faces have many points on their positive side. Later on,
    // smaller vectors will suffice.
    ptr.reset(nullptr);
    return;
  }
  indexVectorPool.reclaim(ptr);
}

void QuickHull::addPointToFaces(VecView<const size_t> faceIndices,
                                size_t pointIndex) {
  const vec3& point = originalVertexData[pointIndex];
  MeshBuilder::Face* face = nullptr;
  double distance = 0;
  for (const size_t index : faceIndices) {
    auto& f = mesh.faces[index];
    const double d = getSignedDistanceToPlane(point, f.P);
    if (d < -f.margin || side(f, point) <= 0) continue;
    face = &f;
    distance = d;
    if (distance > m_epsilon) break;
    // The point can still be far from the face itself, since nearly parallel
    // faces have planes that stay close to each other far outside of the hull.
    vec3 closest;
    if (PointTriangleDistanceSquared(point, getVerticesOfFace(f), closest) <=
        epsilonSquared)
      return;
  }
  // It is inside.
  if (!face) return;
  if (!face->pointsOnPositiveSide)
    face->pointsOnPositiveSide = getIndexVectorFromPool();
  face->pointsOnPositiveSide->push_back(pointIndex);
  face->farthest.add(pointIndex, point, distance, m_epsilon / 2);
}

// Wrapper to call the QuickHull algorithm with the given vertex data to build
// the Impl. Cancellation is observed between QuickHull's hot kernel and the
// SortGeometry post-pass, plus during SortGeometry itself (which is
// ctx-aware). QuickHull's own loop is cancel-blind for now -- the
// granularity is "after buildMesh returns", matching how Refine handles
// Subdivide.
void Manifold::Impl::Hull(VecView<const vec3> vertPos,
                          ExecutionContext::Impl* ctx) {
  size_t numVert = vertPos.size();
  // empty hull
  if (vertPos.empty()) return;
  if (IsCancelled(ctx)) {
    MakeEmpty(Error::Cancelled);
    return;
  }
  if (!all_of(vertPos.begin(), vertPos.end(),
              [](vec3 v) { return la::all(la::isfinite(v)); })) {
    MakeEmpty(Error::NonFiniteVertex);
    return;
  }
  QuickHull qh(vertPos);
  Vec<Halfedge> Halfedge;
  std::tie(Halfedge, vertPos_) = qh.buildMesh(relPrecision_);
  halfedge_ = Halfedges(std::move(Halfedge));
  if (IsCancelled(ctx)) {
    MakeEmpty(Error::Cancelled);
    return;
  }
  CalculateBBox();
  InitializeOriginal();
  SetFaceAndVertNormals();
  // Removing degenerates is not needed, since points close to the hull have
  // been left out. It could also fold the hull if that is only a few epsilon
  // thick.
  SortGeometry(ctx);
  // SortGeometry returns silently on cancel, leaving the Impl in a
  // partial state; catch that here so InitializeOriginal doesn't
  // run on broken geometry and the caller sees a Cancelled result.
  if (IsCancelled(ctx)) {
    MakeEmpty(Error::Cancelled);
    return;
  }
  InitializeOriginal();
}

}  // namespace manifold
