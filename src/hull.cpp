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

#include "execution_impl.h"
#include "impl.h"
#include "parallel.h"
#include "tri_dist.h"

namespace {
using namespace manifold;

// The sign of the determinant of three vectors, exactly. Their elements can be
// up to 2^54. Numbers are lists of digits of 27 bits, lowest first, of which
// only the highest can be negative. This keeps every sum of products of digits
// below 2^58.
int DeterminantSign(const std::array<std::array<int64_t, 3>, 3>& vectors) {
  // MSVC gets this wrong with / and % instead of >> and &.
  const auto carry = [](int64_t* digits, int num) {
    for (int i = 0; i + 1 < num; ++i) {
      digits[i + 1] += digits[i] >> 27;
      digits[i] &= (int64_t{1} << 27) - 1;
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

// Finds the point that is farthest away. Of points that are about equally far,
// it takes the one with the largest offset from a fixed point. That is a corner
// of the flat part they are on, instead of a point in its middle.
struct Farthest {
  int vert = -1;
  double distance = -std::numeric_limits<double>::infinity();
  double maxDistance = distance;
  double offset2 = 0;

  void Add(int v, double dist, vec3 offset, double epsilon) {
    // With all of epsilon, the result could be too close to use as a corner of
    // the first tetrahedron.
    const double slack = epsilon / 2;
    maxDistance = std::max(maxDistance, dist);
    if (dist < maxDistance - slack) return;
    const double length2 = la::length2(offset);
    if (distance < maxDistance - slack || length2 > offset2) {
      vert = v;
      distance = dist;
      offset2 = length2;
    }
  }
};

// This is the quickhull algorithm of Barber, Dobkin and Huhdanpaa,
// https://doi.org/10.1145/235815.235821. It replaces the implementation by
// Antti Kuukka, https://github.com/akuukka/quickhull, which Manifold used
// before and which this one has learned from.
//
// The convex hull starts as a tetrahedron and grows by one point at a time.
// Each point outside is in the list of one face that it is above, and the next
// point is the farthest one in the list of some face. All faces that it is
// above are removed, and a fan of new faces connects it to the edge of the
// hole. Faces that it is only in the plane of stay, since replacing a large
// flat part for each of its corners would be slow.
//
// Whether a point is above a face is decided exactly, after rounding the
// coordinates to integers. So the hull is always closed and convex, no matter
// how thin it is, and needs no special cases. Epsilon only decides which points
// to leave out.
class ConvexHull {
 public:
  ConvexHull(VecView<const vec3> points, double precision);
  // Returns which point each vert is.
  Vec<int> Output(VecView<const vec3> points, Halfedges& halfedge,
                  Vec<vec3>& vertPos) const;

 private:
  struct Face {
    // Counterclockwise, seen from outside.
    ivec3 vert;
    // The halfedge on the other side of each edge. Halfedge i of face f is
    // 3 * f + i and starts at vert[i].
    ivec3 pair;
    vec3 normal;
    double offset;
    // More than the rounding error of Height().
    double error;
    // The first point of the list, which continues in next_.
    int outside = -1;
    Farthest farthest;
    bool removed = false;

    double Height(vec3 p) const { return la::dot(normal, p) - offset; }
  };

  // The points, scaled and rounded to integers below 2^53.
  Vec<vec3> pos_;
  double epsilon_;
  Vec<Face> faces_;
  // The next point in the list of the same face.
  Vec<int> next_;
  // Faces that may have points outside.
  Vec<int> pending_;

  // The rest is only used while adding a point. It is kept to reuse the memory.

  // The new faces.
  Vec<Face> fan_;
  // The indices of the removed faces, which the new ones take over.
  Vec<int> slots_;
  // The new face whose first edge starts at a vertex.
  Vec<int> startsAt_;
  // The points in the lists of the removed faces, and their new faces.
  Vec<int> orphans_;
  Vec<int> found_;

  bool FindTetrahedron(ivec4& vert) const;
  Face MakeFace(ivec3 vert, ivec3 pair) const;
  bool IsAbove(const Face& face, int vert) const;
  int FindFace(int vert) const;
  void SortOrphans();
  void AddPoint(int first);
};

ConvexHull::ConvexHull(VecView<const vec3> points, double precision)
    : pos_(points.size()) {
  const size_t numPoint = points.size();
  double maxAbs = 0;
  for (const vec3& p : points)
    maxAbs = std::max(maxAbs, la::maxelem(la::abs(p)));
  if (maxAbs == 0) return;
  int exponent;
  std::frexp(maxAbs, &exponent);
  // In two steps, since the scale of tiny points can be too big for a double.
  const int shift = 53 - exponent;
  const double scale = std::scalbn(1.0, shift / 2);
  const double scale2 = std::scalbn(1.0, shift - shift / 2);
  for_each_n(autoPolicy(numPoint), countAt(0), numPoint,
             [this, points, scale, scale2](const int i) {
               for (const int j : {0, 1, 2}) {
                 pos_[i][j] = static_cast<double>(
                     static_cast<int64_t>(points[i][j] * scale * scale2));
               }
             });
  // Rounding moves a point and the hull apart by less than 4.
  epsilon_ = precision * (maxAbs * scale * scale2) - 4;

  ivec4 v;
  if (!FindTetrahedron(v)) return;
  if (IsAbove(MakeFace({v[0], v[1], v[2]}, ivec3(-1)), v[3]))
    std::swap(v[1], v[2]);
  fan_.push_back(MakeFace({v[0], v[1], v[2]}, {6, 9, 3}));
  fan_.push_back(MakeFace({v[0], v[2], v[3]}, {2, 11, 7}));
  fan_.push_back(MakeFace({v[1], v[0], v[3]}, {0, 5, 10}));
  fan_.push_back(MakeFace({v[2], v[1], v[3]}, {1, 8, 4}));
  for (const int i : {0, 1, 2, 3}) {
    slots_.push_back(i);
    faces_.push_back(fan_[i]);
  }
  next_.resize_nofill(numPoint);
  startsAt_.resize_nofill(numPoint);
  orphans_.resize_nofill(numPoint);
  sequence(orphans_.begin(), orphans_.end());
  SortOrphans();
  // New faces go to the end, so the rough shape comes before the details. That
  // way fewer faces are replaced later.
  for (size_t i = 0; i < pending_.size(); ++i) {
    const Face& face = faces_[pending_[i]];
    if (!face.removed && face.outside >= 0) AddPoint(pending_[i]);
  }
}

// Returns false if all points are within epsilon of a plane, line or point.
bool ConvexHull::FindTetrahedron(ivec4& vert) const {
  const auto find = [this](vec3 from, auto distance) {
    Farthest farthest;
    for (size_t i = 0; i < pos_.size(); ++i) {
      farthest.Add(static_cast<int>(i), distance(pos_[i]), pos_[i] - from,
                   epsilon_);
    }
    return farthest.maxDistance > epsilon_ ? farthest.vert : -1;
  };
  const vec3 any = pos_[0];
  vert[0] = find(any, [any](vec3 p) { return la::distance(p, any); });
  if (vert[0] < 0) return false;
  const vec3 a = pos_[vert[0]];
  vert[1] = find(a, [a](vec3 p) { return la::distance(p, a); });
  const vec3 line = la::normalize(pos_[vert[1]] - a);
  vert[2] =
      find(a, [a, line](vec3 p) { return la::length(la::cross(line, p - a)); });
  if (vert[2] < 0) return false;
  vec3 normal = la::cross(line, pos_[vert[2]] - a);
  // For a needle, the rounding error along its length would be too large.
  normal = la::normalize(normal - line * la::dot(line, normal));
  vert[3] =
      find(a, [a, normal](vec3 p) { return std::abs(la::dot(normal, p - a)); });
  return vert[3] >= 0;
}

ConvexHull::Face ConvexHull::MakeFace(ivec3 vert, ivec3 pair) const {
  const vec3 a = pos_[vert[0]];
  const vec3 ab = pos_[vert[1]] - a;
  const vec3 ac = pos_[vert[2]] - a;
  const vec3 cross = la::cross(ab, ac);
  const double area = la::length(cross);
  Face face;
  face.vert = vert;
  face.pair = pair;
  face.normal = area > 0 ? cross / area : vec3(0.0);
  face.offset = la::dot(face.normal, a);
  // More than the worst case for coordinates below 2^53. The direction of the
  // normal is less precise the narrower the face is.
  face.error = 64 * std::sqrt(la::length2(ab) * la::length2(ac)) / area;
  return face;
}

bool ConvexHull::IsAbove(const Face& face, int vert) const {
  const double height = face.Height(pos_[vert]);
  if (std::abs(height) > face.error) return height > 0;
  std::array<std::array<int64_t, 3>, 3> vectors;
  for (const int i : {0, 1, 2}) {
    const vec3 p = pos_[i == 2 ? vert : face.vert[i + 1]];
    for (const int j : {0, 1, 2}) {
      vectors[i][j] = static_cast<int64_t>(p[j]) -
                      static_cast<int64_t>(pos_[face.vert[0]][j]);
    }
  }
  return DeterminantSign(vectors) > 0;
}

// Returns a new face that the point is above, or -1 if the point can be left
// out because it is inside the hull or within epsilon of it.
int ConvexHull::FindFace(int vert) const {
  const vec3 p = pos_[vert];
  const int num = static_cast<int>(fan_.size());
  bool isClose = false;
  for (int i = 0; i < num; ++i) {
    const double height = fan_[i].Height(p);
    if (height > std::max(epsilon_, fan_[i].error)) return i;
    if (!(height < -fan_[i].error)) isClose = true;
  }
  if (!isClose) return -1;
  int highest = -1;
  double maxHeight = 0;
  for (int i = 0; i < num; ++i) {
    const Face& face = fan_[i];
    const double height = face.Height(p);
    if (height < -face.error) continue;
    // Being close to the plane is not enough, since it goes on past the face.
    vec3 closest;
    if (PointTriangleDistanceSquared(
            p, {pos_[face.vert[0]], pos_[face.vert[1]], pos_[face.vert[2]]},
            closest) <= epsilon_ * epsilon_)
      return -1;
    if ((highest < 0 || height > maxHeight) && IsAbove(face, vert)) {
      highest = i;
      maxHeight = height;
    }
  }
  return highest;
}

// Puts the orphans in the lists of the new faces and the new faces in the hull.
// An orphan was above a removed face, so if it is still outside, it is above a
// new face too, and doesn't need to be compared to the others.
void ConvexHull::SortOrphans() {
  const size_t num = orphans_.size();
  // This is most of the work for a large input.
  const bool parallel = MANIFOLD_PAR == 1 && num > kSeqThreshold;
  if (parallel) {
    found_.resize_nofill(num);
    transform(ExecutionPolicy::Par, orphans_.begin(), orphans_.end(),
              found_.begin(), [this](const int v) { return FindFace(v); });
  }
  for (size_t i = 0; i < num; ++i) {
    const int v = orphans_[i];
    const int found = parallel ? found_[i] : FindFace(v);
    if (found < 0) continue;
    Face& face = fan_[found];
    next_[v] = face.outside;
    face.outside = v;
    face.farthest.Add(v, face.Height(pos_[v]), pos_[v] - pos_[face.vert[0]],
                      epsilon_);
  }
  for (size_t i = 0; i < fan_.size(); ++i) {
    faces_[slots_[i]] = fan_[i];
    if (fan_[i].outside >= 0) pending_.push_back(slots_[i]);
  }
}

void ConvexHull::AddPoint(int first) {
  const int apex = faces_[first].farthest.vert;
  fan_.clear(false);
  slots_.clear(false);
  orphans_.clear(false);
  faces_[first].removed = true;
  slots_.push_back(first);
  // The faces to remove are connected, so go from neighbor to neighbor.
  for (size_t i = 0; i < slots_.size(); ++i) {
    const Face& face = faces_[slots_[i]];
    for (int v = face.outside; v >= 0; v = next_[v])
      if (v != apex) orphans_.push_back(v);
    for (const int j : {0, 1, 2}) {
      const int pair = face.pair[j];
      Face& neighbor = faces_[pair / 3];
      if (neighbor.removed) continue;
      if (IsAbove(neighbor, apex)) {
        neighbor.removed = true;
        slots_.push_back(pair / 3);
      } else {
        startsAt_[face.vert[j]] = static_cast<int>(fan_.size());
        fan_.push_back(MakeFace({face.vert[j], face.vert[Next3(j)], apex},
                                {pair, -1, -1}));
      }
    }
  }
  for (size_t i = slots_.size(); i < fan_.size(); ++i) {
    slots_.push_back(static_cast<int>(faces_.size()));
    faces_.push_back(fan_[i]);
  }
  for (size_t i = 0; i < fan_.size(); ++i) {
    const int pair = fan_[i].pair[0];
    faces_[pair / 3].pair[pair % 3] = 3 * slots_[i];
    const int next = startsAt_[fan_[i].vert[1]];
    DEBUG_ASSERT(fan_[next].vert[0] == fan_[i].vert[1], topologyErr,
                 "the hole in the hull is not closed!");
    fan_[i].pair[1] = 3 * slots_[next] + 2;
    fan_[next].pair[2] = 3 * slots_[i] + 1;
  }
  SortOrphans();
}

Vec<int> ConvexHull::Output(VecView<const vec3> points, Halfedges& halfedge,
                            Vec<vec3>& vertPos) const {
  Vec<int> vert2point;
  Vec<int> newVert(points.size(), -1);
  Vec<int> newFace(faces_.size());
  int numFace = 0;
  for (size_t i = 0; i < faces_.size(); ++i) {
    if (faces_[i].removed) continue;
    newFace[i] = numFace++;
    for (const int v : {0, 1, 2}) {
      const int vert = faces_[i].vert[v];
      if (newVert[vert] >= 0) continue;
      newVert[vert] = static_cast<int>(vertPos.size());
      vertPos.push_back(points[vert]);
      vert2point.push_back(vert);
    }
  }
  halfedge.resize_nofill(3 * numFace);
  int edge = 0;
  for (const Face& face : faces_) {
    if (face.removed) continue;
    for (const int i : {0, 1, 2}) {
      const int vert = newVert[face.vert[i]];
      const int pair = face.pair[i];
      halfedge.Set(edge++, vert, 3 * newFace[pair / 3] + pair % 3, vert);
    }
  }
  return vert2point;
}

// Each corner takes the properties that its vert has in the inputs. If they
// differ between the triangles there, it takes those of the one that faces most
// like the hull. The points are the verts of all inputs, one after the other.
void CopyProperties(
    const std::vector<std::shared_ptr<const Manifold::Impl>>& inputs,
    const Vec<int>& vert2point, Manifold::Impl& hull) {
  size_t numProp = 0;
  for (const auto& input : inputs)
    numProp = std::max(numProp, input->NumProp());
  if (numProp == 0 || hull.IsEmpty()) return;

  std::vector<int> firstPoint;  // of each input
  Vec<int> pointEdge;
  for (const auto& input : inputs) {
    const int first = static_cast<int>(pointEdge.size());
    firstPoint.push_back(first);
    pointEdge.resize(first + input->NumVert(), -1);
    for (size_t edge = 0; edge < input->halfedge_.size(); ++edge)
      pointEdge[first + input->halfedge_.Start(edge)] = static_cast<int>(edge);
  }

  hull.numProp_ = numProp;
  hull.properties_.resize(numProp * hull.halfedge_.size(), 0);
  hull.meshRelation_.meshIDtransform[0] = {0};
  hull.meshRelation_.meshIDtransform[1] = {0, la::identity, false, true};
  for_each_n(
      autoPolicy(hull.NumTri(), 1e3), countAt(0), hull.NumTri(), [&](int tri) {
        const vec3 normal = hull.faceNormal_[tri];
        // Whether the triangle is on the surface of an input with normals.
        bool keepNormals = true;
        std::array<bool, 3> hasNormals;
        for (const int i : {0, 1, 2}) {
          const int edge = 3 * tri + i;
          hull.halfedge_.SetProp(edge, edge);
          const int point = vert2point[hull.halfedge_.Start(edge)];
          const auto next =
              std::upper_bound(firstPoint.begin(), firstPoint.end(), point);
          const Manifold::Impl& input = *inputs[next - firstPoint.begin() - 1];
          int best = -1;
          double maxDot = -2;
          input.ForVert(pointEdge[point], [&](int e) {
            const double dot = la::dot(normal, input.faceNormal_[e / 3]);
            if (dot <= maxDot) return;
            maxDot = dot;
            best = e;
          });
          const size_t num = input.NumProp();
          for (size_t p = 0; p < num; ++p)
            hull.properties_[numProp * edge + p] =
                input.properties_[num * input.halfedge_.Prop(best) + p];
          hasNormals[i] =
              Manifold::Impl::TriHasNormals(input.meshRelation_, best / 3);
          keepNormals = keepNormals && hasNormals[i] && maxDot > 1 - 1e-9;
        }
        hull.meshRelation_.triRef[tri].meshID = keepNormals;
        if (keepNormals) return;
        for (const int i : {0, 1, 2})
          for (const int p : {0, 1, 2})
            if (hasNormals[i])
              hull.properties_[numProp * (3 * tri + i) + p] = 0;
      });
  hull.DedupePropVerts();
}
}  // namespace

namespace manifold {

/**
 * Makes this the convex hull of the given points. Points up to epsilon outside
 * of the hull can be left out. If all points are within epsilon of a plane, the
 * result is empty.
 *
 * If the points are the verts of some inputs, one input after the other, the
 * result gets the properties of those.
 *
 * Cancellation is only observed before and after building the hull, and in
 * SortGeometry.
 */
void Manifold::Impl::Hull(
    VecView<const vec3> vertPos, ExecutionContext::Impl* ctx,
    const std::vector<std::shared_ptr<const Impl>>& inputs) {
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
  const Vec<int> vert2point =
      ConvexHull(vertPos, relPrecision_).Output(vertPos, halfedge_, vertPos_);
  if (IsCancelled(ctx)) {
    MakeEmpty(Error::Cancelled);
    return;
  }
  CalculateBBox();
  InitializeOriginal();
  SetFaceAndVertNormals();
  CopyProperties(inputs, vert2point, *this);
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
