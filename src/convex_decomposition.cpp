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

#include <algorithm>
#include <map>
#include <queue>
#include <tuple>

#include "disjoint_sets.h"
#include "impl.h"
#include "manifold/polygon.h"
#include "parallel.h"
#include "tri_dist.h"

// A solid is convex exactly when it has no reflex edges, which are called
// notches here. Cutting along any plane through a notch resolves it, since both
// sides then have less than a half turn there. A planar cut never makes a new
// notch: it only removes them or cuts them shorter. So this repeatedly cuts
// through notches until there are none, which must end. The cost depends on the
// number of notches rather than on the number of triangles.
//
// The cutting is not done with Boolean3, because the best planes to cut along
// contain edges and faces of the solid, where its symbolic perturbation can
// leave zero-thickness flaps, whose hull is much larger than the solid.

namespace {
using namespace manifold;
using Impl = Manifold::Impl;

struct Plane {
  vec3 normal;
  double offset;
  double Height(vec3 p) const { return la::dot(normal, p) - offset; }
};

// What cuts have left of a reflex edge of the input, which id refers to.
struct Notch {
  int start, end;
  int id;
};

// A closed triangle mesh, with only what cutting needs.
struct Solid {
  std::vector<vec3> verts;
  std::vector<ivec3> tris;
  std::vector<Notch> notches;
  // The cuts that made this solid, in increasing order.
  std::vector<int> cuts;
};

// The volume within triangles, given a function for the position of each
// corner. Measured from one of the corners, since tiny solids can be far from
// the origin.
template <typename F>
double LocalVolume(size_t numTri, F pos) {
  if (numTri == 0) return 0;
  const vec3 origin = pos(0, 0);
  double volume = 0;
  for (size_t tri = 0; tri < numTri; ++tri) {
    volume += la::dot(pos(tri, 0) - origin,
                      la::cross(pos(tri, 1) - origin, pos(tri, 2) - origin));
  }
  return volume / 6;
}

// Whether an edge is reflex by more than epsilon.
bool IsNotch(const Impl& impl, int edge) {
  const int pair = impl.halfedge_.Pair(edge);
  const vec3 pos = impl.vertPos_[impl.halfedge_.Start(edge)];
  const vec3 dir = impl.vertPos_[impl.halfedge_.End(edge)] - pos;
  const vec3 n0 = impl.faceNormal_[edge / 3];
  const vec3 n1 = impl.faceNormal_[pair / 3];
  if (la::dot(dir, la::cross(n0, n1)) >= 0) return false;
  const vec3 v0 = impl.vertPos_[impl.halfedge_.End(NextHalfedge(edge))];
  const vec3 v1 = impl.vertPos_[impl.halfedge_.End(NextHalfedge(pair))];
  return std::min(la::dot(n0, v1 - pos), la::dot(n1, v0 - pos)) > impl.epsilon_;
}

double LocalVolume(const Solid& solid) {
  return LocalVolume(solid.tris.size(), [&](size_t tri, int i) {
    return solid.verts[solid.tris[tri][i]];
  });
}

// A point inside, if the verts are of a convex solid.
template <typename Verts>
vec3 Center(const Verts& verts) {
  vec3 sum(0.0);
  for (const vec3& v : verts) sum += v - verts[0];
  return verts[0] + sum / static_cast<double>(verts.size());
}

double LocalArea(const Solid& solid) {
  double area = 0;
  for (const ivec3& tri : solid.tris) {
    const vec3 pos = solid.verts[tri[0]];
    area += la::length(
        la::cross(solid.verts[tri[1]] - pos, solid.verts[tri[2]] - pos));
  }
  return area / 2;
}

double LocalVolume(const Impl& impl) {
  return LocalVolume(impl.NumTri(), [&](size_t tri, int i) {
    return impl.vertPos_[impl.halfedge_.Start(3 * tri + i)];
  });
}

// The side of a piece that lies in a cut.
struct Facet {
  int cut;
  bool isAbove;
  Box box;
};

struct Piece {
  std::shared_ptr<Impl> hull;
  double volume;
  // How far the hull may be outside of the input.
  double error;
  std::vector<Facet> facets;
};

// Remove the inner verts of straight runs, which flat faces have many of and
// which are slow to triangulate. Each run is joined to its replacement edge by
// a flat fan of triangles.
SimplePolygonIdx Straighten(const SimplePolygonIdx& poly, double epsilon,
                            std::vector<ivec3>& tris) {
  // Much less than epsilon, so that the error cannot build up along a curve.
  const double tolerance = 1e-3 * epsilon;
  SimplePolygonIdx corners;
  for (size_t i = 0; i < poly.size(); ++i) {
    const PolyVert& next = poly[(i + 1) % poly.size()];
    if (!corners.empty() && corners.back().idx != next.idx) {
      const PolyVert& last = corners.back();
      const vec2 run = next.pos - last.pos;
      const vec2 step = poly[i].pos - last.pos;
      const double length = la::length(run);
      const double along = la::dot(run, step);
      if (std::abs(la::cross(run, step)) <= tolerance * length && along >= 0 &&
          along <= length * length) {
        tris.push_back({last.idx, poly[i].idx, next.idx});
        continue;
      }
    }
    corners.push_back(poly[i]);
  }
  return corners;
}

// Returns the part of the solid above a plane, given its normal and the height
// of each vert above it. Verts within epsilon of the plane count as below, so
// faces and edges in the plane are left out and nothing thinner than epsilon is
// kept.
Solid Trim(const Solid& in, const std::vector<double>& height, vec3 normal,
           double epsilon) {
  Solid out;
  out.cuts = in.cuts;
  const auto above = [&](int v) { return height[v] > epsilon; };
  const auto inPlane = [&](int v) { return std::abs(height[v]) <= epsilon; };

  std::vector<int> old2new(in.verts.size(), -1);
  for (size_t v = 0; v < in.verts.size(); ++v) {
    if (!above(v)) continue;
    old2new[v] = out.verts.size();
    out.verts.push_back(in.verts[v]);
  }
  if (out.verts.empty()) return out;

  // Each triangle that crosses the plane gives an edge of the cap's outline,
  // from the new vert on one of its edges to the one on another.
  struct Crossing {
    // The edge the outline comes from and then the one it goes to, by the verts
    // above and below the plane.
    std::pair<int, int> edge, nextEdge;
    // Starting with the vert that is alone on its side.
    ivec3 tri;
    int next = -1;
    int vert = -1;
  };
  std::vector<Crossing> crossings;
  for (const ivec3& tri : in.tris) {
    const int numAbove = above(tri[0]) + above(tri[1]) + above(tri[2]);
    if (numAbove == 0) continue;
    if (numAbove == 3) {
      out.tris.push_back({old2new[tri[0]], old2new[tri[1]], old2new[tri[2]]});
      continue;
    }
    int i = 0;
    while (above(tri[i]) != (numAbove == 1)) ++i;
    const ivec3 t(tri[i], tri[Next3(i)], tri[Prev3(i)]);
    if (numAbove == 1) {
      crossings.push_back({{t[0], t[2]}, {t[0], t[1]}, t});
    } else {
      crossings.push_back({{t[1], t[0]}, {t[2], t[0]}, t});
    }
  }
  std::sort(crossings.begin(), crossings.end(),
            [](const Crossing& a, const Crossing& b) {
              return std::tie(a.edge, a.nextEdge) <
                     std::tie(b.edge, b.nextEdge);
            });
  const auto find = [&](std::pair<int, int> edge) {
    return std::lower_bound(crossings.begin(), crossings.end(), edge,
                            [](const Crossing& a, std::pair<int, int> b) {
                              return a.edge < b;
                            }) -
           crossings.begin();
  };
  // More than two triangles can share an edge, so pair them up to be sure of
  // getting closed loops.
  std::vector<bool> isPaired(crossings.size(), false);
  for (Crossing& crossing : crossings) {
    crossing.next = find(crossing.nextEdge);
    while (isPaired[crossing.next]) ++crossing.next;
    isPaired[crossing.next] = true;
  }

  // Neighboring edges that end at the same vert in the plane share a new vert.
  const auto sameVert = [&](const Crossing& a, const Crossing& b) {
    return a.edge.second == b.edge.second && inPlane(a.edge.second);
  };
  const mat2x3 projection = GetAxisAlignedProjection(-normal);
  PolygonsIdx polys;
  for (size_t first = 0; first < crossings.size(); ++first) {
    if (crossings[first].vert >= 0) continue;
    // Start where the vert changes, if it does.
    size_t start = first;
    size_t last;
    do {
      last = start;
      start = crossings[last].next;
    } while (start != first && sameVert(crossings[last], crossings[start]));

    SimplePolygonIdx poly;
    // The verts above the plane that are joined to the latest new vert.
    std::vector<int> joined;
    size_t current = start;
    do {
      const auto [v1, v0] = crossings[current].edge;
      const vec3 pos = inPlane(v0)
                           ? in.verts[v0]
                           : la::lerp(in.verts[v0], in.verts[v1],
                                      height[v0] / (height[v0] - height[v1]));
      // Share the latest vert if it is at the same position, unless that would
      // make two edges between the same verts.
      const bool isShared =
          current != start &&
          (sameVert(crossings[last], crossings[current]) ||
           la::length(pos - out.verts.back()) <= 1e-3 * epsilon) &&
          (v1 == joined.back() ||
           std::find(joined.begin(), joined.end(), v1) == joined.end());
      if (!isShared) {
        poly.push_back({projection * pos, static_cast<int>(out.verts.size())});
        out.verts.push_back(pos);
        joined.clear();
      }
      crossings[current].vert = out.verts.size() - 1;
      joined.push_back(v1);
      last = current;
      current = crossings[current].next;
    } while (current != start);
    if (poly.size() > 3) poly = Straighten(poly, epsilon, out.tris);
    if (poly.size() > 2) polys.push_back(std::move(poly));
  }
  if (!polys.empty()) {
    const std::vector<ivec3> cap = TriangulateIdx(polys, epsilon);
    out.tris.insert(out.tris.end(), cap.begin(), cap.end());
  }

  for (const Crossing& crossing : crossings) {
    const ivec3& tri = crossing.tri;
    const int v1 = crossing.vert;
    const int v2 = crossings[crossing.next].vert;
    if (above(tri[0])) {
      if (v1 != v2) out.tris.push_back({old2new[tri[0]], v2, v1});
    } else {
      out.tris.push_back({v1, old2new[tri[1]], old2new[tri[2]]});
      if (v1 != v2) out.tris.push_back({v1, old2new[tri[2]], v2});
    }
  }

  for (const auto& [start, end, id] : in.notches) {
    if (!above(start) && !above(end)) continue;
    out.notches.push_back(
        {above(start) ? old2new[start] : crossings[find({end, start})].vert,
         above(end) ? old2new[end] : crossings[find({start, end})].vert, id});
  }
  return out;
}

// Append each connected component of the solid to the output.
void Separate(Solid&& solid, std::vector<Solid>& out) {
  if (solid.tris.empty()) return;
  DisjointSets connected(solid.verts.size());
  for (const ivec3& tri : solid.tris) {
    connected.unite(tri[0], tri[1]);
    connected.unite(tri[0], tri[2]);
  }
  std::vector<int> component;
  const int numComponent = connected.connectedComponents(component);
  if (numComponent == 1) {
    out.push_back(std::move(solid));
    return;
  }

  std::vector<std::vector<int>> tris(numComponent);
  std::vector<Box> box(numComponent);
  for (size_t tri = 0; tri < solid.tris.size(); ++tri) {
    const int c = component[solid.tris[tri][0]];
    tris[c].push_back(tri);
    for (int i : {0, 1, 2}) box[c].Union(solid.verts[solid.tris[tri][i]]);
  }
  // Keep a void with anything that might contain it, until a cut opens it.
  std::vector<bool> isVoid(numComponent);
  for (int i = 0; i < numComponent; ++i) {
    isVoid[i] = LocalVolume(tris[i].size(), [&](size_t tri, int j) {
                  return solid.verts[solid.tris[tris[i][tri]][j]];
                }) < 0;
  }
  DisjointSets grouped(numComponent);
  for (int i = 0; i < numComponent; ++i) {
    if (!isVoid[i]) continue;
    for (int j = 0; j < numComponent; ++j) {
      if (!isVoid[j] && box[j].Contains(box[i])) grouped.unite(i, j);
    }
  }
  std::vector<int> group;
  const int numGroup = grouped.connectedComponents(group);

  const size_t first = out.size();
  out.resize(first + numGroup);
  const auto output = [&](int vert) -> Solid& {
    return out[first + group[component[vert]]];
  };
  std::vector<int> old2new(solid.verts.size());
  for (size_t v = 0; v < solid.verts.size(); ++v) {
    old2new[v] = output(v).verts.size();
    output(v).verts.push_back(solid.verts[v]);
  }
  for (const ivec3& tri : solid.tris) {
    output(tri[0]).tris.push_back(
        {old2new[tri[0]], old2new[tri[1]], old2new[tri[2]]});
  }
  for (const auto& [start, end, id] : solid.notches) {
    output(start).notches.push_back({old2new[start], old2new[end], id});
  }
  for (size_t i = first; i < out.size(); ++i) out[i].cuts = solid.cuts;
}

// How far the hull is above the middle of a concave edge, given the sum of the
// normals of the faces it joins. This is measured through the space outside of
// the solid, since the closest part of the hull can be on the other side of a
// thin wall.
double Depth(const Impl& hull, vec3 middle, vec3 normalSum) {
  double depth = std::numeric_limits<double>::infinity();
  for (size_t tri = 0; tri < hull.NumTri(); ++tri) {
    const vec3 normal = hull.faceNormal_[tri];
    const double slope = la::dot(normal, normalSum);
    if (slope <= 0) continue;
    const vec3 pos = hull.vertPos_[hull.halfedge_.Start(3 * tri)];
    depth = std::min(depth, la::dot(normal, pos - middle) / slope);
  }
  return depth * la::length(normalSum);
}

// An upper bound on how far any of the surface of the hull is from the nearest
// of the meshes, or infinity if that might be more than the tolerance.
double Gap(const Impl& hull, const std::vector<const Impl*>& meshes,
           double tolerance) {
  using Triangle = std::array<vec3, 3>;
  const auto triangle = [](const Impl& impl, int tri) {
    Triangle verts;
    for (int i : {0, 1, 2})
      verts[i] = impl.vertPos_[impl.halfedge_.Start(3 * tri + i)];
    return verts;
  };
  constexpr double inf = std::numeric_limits<double>::infinity();
  const double precision = 0.3 * tolerance;
  double maxGap = 0;
  std::vector<Triangle> patches;
  for (size_t tri = 0; tri < hull.NumTri(); ++tri)
    patches.push_back(triangle(hull, tri));
  size_t maxPatches = 1000 + 10 * hull.NumTri();
  for (const Impl* mesh : meshes) maxPatches += 10 * mesh->NumTri();

  // In order of decreasing size, to find any large gap soon.
  for (size_t next = 0; next < patches.size(); ++next) {
    if (patches.size() > maxPatches) return inf;
    const Triangle patch = patches[next];
    const vec3 center = (patch[0] + patch[1] + patch[2]) / 3.0;
    // The distance to a single triangle is convex, so its maximum over the
    // patch is at a corner.
    const auto maxDistance = [&patch](const Triangle& verts) {
      double distSquared = 0;
      vec3 closest;
      for (const vec3& corner : patch) {
        distSquared = std::max(
            distSquared, PointTriangleDistanceSquared(corner, verts, closest));
      }
      return std::sqrt(distSquared);
    };
    double distSquared = inf;
    double gap = inf;
    Triangle nearest;
    for (const Impl* mesh : meshes) {
      mesh->collider_.Nearest(center, distSquared, [&](int tri) {
        const Triangle verts = triangle(*mesh, tri);
        vec3 closest;
        const double d = PointTriangleDistanceSquared(center, verts, closest);
        if (d >= distSquared) return;
        distSquared = d;
        nearest = verts;
        gap = maxDistance(verts);
        // Good enough, so stop looking.
        if (gap <= precision) distSquared = 0;
      });
    }
    const double dist = std::sqrt(distSquared);
    if (!(dist <= tolerance)) return inf;
    if (gap <= std::min(tolerance, dist + precision)) {
      maxGap = std::max(maxGap, gap);
      continue;
    }

    // Split the patch where it goes past an edge of the nearest triangle, or
    // else across the middle of its longest edge. The heights are relative to
    // the plane of the split.
    vec3 height(0.0);
    const double margin = hull.epsilon_;
    double farthest = margin;
    const vec3 normal =
        la::cross(nearest[1] - nearest[0], nearest[2] - nearest[0]);
    for (int i : {0, 1, 2}) {
      const vec3 out = la::cross(nearest[Next3(i)] - nearest[i], normal);
      const double length = la::length(out);
      if (!(length > 0)) continue;
      vec3 h;
      for (int j : {0, 1, 2})
        h[j] = la::dot(out, patch[j] - nearest[i]) / length;
      if (la::maxelem(h) > farthest && la::sum(h) < -3 * margin) {
        farthest = la::maxelem(h);
        height = h;
      }
    }
    if (farthest == margin) {
      int i = 0;
      for (int j : {1, 2}) {
        if (la::distance2(patch[j], patch[Next3(j)]) >
            la::distance2(patch[i], patch[Next3(i)]))
          i = j;
      }
      if (la::distance(patch[i], patch[Next3(i)]) < 0.1 * tolerance) return inf;
      height[i] = 1;
      height[Next3(i)] = -1;
    }
    // The corner that is alone on its side of the split.
    const int numAbove = (height[0] > 0) + (height[1] > 0) + (height[2] > 0);
    int i = 0;
    while ((height[i] > 0) != (numAbove == 1)) ++i;
    const auto cross = [&](int j) {
      return la::lerp(patch[i], patch[j], height[i] / (height[i] - height[j]));
    };
    const int j = Next3(i);
    const int k = Prev3(i);
    const vec3 onJ = cross(j);
    const vec3 onK = cross(k);
    patches.push_back({patch[i], onJ, onK});
    patches.push_back({onJ, patch[j], patch[k]});
    if (height[k] != 0) patches.push_back({onJ, patch[k], onK});
  }
  return maxGap;
}

// A solid is convex if it is all behind each of its faces, to within the
// uncertainty of the face's plane. If it is not, gives the plane of the face
// with the most in front of it. A face with nothing behind it is inverted,
// which cutting does not help.
bool FindConcavity(const Solid& solid, double epsilon, Plane& plane) {
  double maxHeight = 0;
  for (const ivec3& tri : solid.tris) {
    const vec3 pos = solid.verts[tri[0]];
    const vec3 edge1 = solid.verts[tri[1]] - pos;
    const vec3 edge2 = solid.verts[tri[2]] - pos;
    const vec3 cross = la::cross(edge1, edge2);
    const double area = la::length(cross);
    const double base = std::sqrt(std::max(
        {la::length2(edge1), la::length2(edge2), la::length2(edge2 - edge1)}));
    // Degenerate triangles have no meaningful plane.
    if (!(area > epsilon * base)) continue;
    const vec3 normal = cross / area;
    const double slope = epsilon * base / area;
    double front = 0;
    double back = 0;
    for (const vec3& v : solid.verts) {
      const double height = la::dot(normal, v - pos);
      const double error = 2 * (epsilon + slope * la::length(v - pos));
      if (height > error) front = std::max(front, height);
      if (height < -error) back = std::max(back, -height);
    }
    if (back > 0 && front > maxHeight) {
      maxHeight = front;
      plane = {normal, la::dot(normal, pos)};
    }
  }
  return maxHeight > 0;
}

// Pick the plane that resolves the most notches and cuts the fewest in two,
// from the given normals for each input notch. Trying more planes or testing
// more notches makes little difference to the number of pieces.
Plane ChooseCut(const Solid& solid, const std::vector<Notch>& notches,
                const std::vector<std::vector<vec3>>& normals, double epsilon) {
  constexpr size_t kNumTry = 16;
  constexpr size_t kNumTest = 64;
  constexpr double kBalance = 0.1;
  // Cutting something in two makes more to do on both sides.
  constexpr double kCrossing = 3;

  Box box;
  for (const vec3& v : solid.verts) box.Union(v);
  const vec3 center = box.Center();
  const double radius = 0.5 * la::length(box.Size());

  const size_t tryStep = (notches.size() + kNumTry - 1) / kNumTry;
  const size_t testStep = (notches.size() + kNumTest - 1) / kNumTest;
  Plane best;
  double bestScore = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < notches.size(); i += tryStep) {
    const vec3 middle =
        0.5 * (solid.verts[notches[i].start] + solid.verts[notches[i].end]);
    for (const vec3& normal : normals[notches[i].id]) {
      const Plane plane = {normal, la::dot(normal, middle)};
      // Break ties by balance, to keep the number of rounds down.
      double score = -kBalance * std::abs(plane.Height(center)) / radius;
      for (size_t j = 0; j < notches.size(); j += testStep) {
        const double h0 = plane.Height(solid.verts[notches[j].start]);
        const double h1 = plane.Height(solid.verts[notches[j].end]);
        const bool above = std::max(h0, h1) > epsilon;
        const bool below = std::min(h0, h1) < -epsilon;
        if (!above && !below) ++score;
        if (above && below) score -= kCrossing;
      }
      if (score > bestScore) {
        bestScore = score;
        best = plane;
      }
    }
  }
  return best;
}

// Call f(edge) for each halfedge of the outline of the facet of the piece in
// the plane, belonging to a triangle in the facet, until it returns false.
template <typename F>
bool AllOfOutline(const Impl& piece, const Plane& plane, double epsilon, F f) {
  const auto inPlane = [&](int tri) {
    for (int i : {0, 1, 2}) {
      const vec3 v = piece.vertPos_[piece.halfedge_.Start(3 * tri + i)];
      if (std::abs(plane.Height(v)) > epsilon) return false;
    }
    return true;
  };
  for (size_t tri = 0; tri < piece.NumTri(); ++tri) {
    if (!inPlane(tri)) continue;
    for (int i : {0, 1, 2}) {
      const int edge = 3 * tri + i;
      if (!inPlane(piece.halfedge_.Pair(edge) / 3) && !f(edge)) return false;
    }
  }
  return true;
}
}  // namespace

namespace manifold {

std::vector<Manifold> Manifold::Impl::ConvexDecomposition(
    double tolerance, ExecutionContext::Impl* ctx) const {
  const bool exact = !(tolerance > epsilon_);
  if (exact) tolerance = epsilon_;

  // Returns null if QuickHull fails. It gives nothing if the verts are too
  // flat, and when many of them are nearly coplanar its surface can be folded,
  // so part of it is inside out.
  const auto hullOf = [this](const std::vector<vec3>& verts) {
    auto hull = std::make_shared<Impl>();
    hull->relPrecision_ = relPrecision_;
    hull->Hull(VecView<const vec3>(verts.data(), verts.size()));
    if (hull->IsEmpty()) return std::shared_ptr<Impl>();
    const vec3 center = Center(hull->vertPos_);
    for (size_t tri = 0; tri < hull->NumTri(); ++tri) {
      const vec3 pos = hull->vertPos_[hull->halfedge_.Start(3 * tri)];
      if (la::dot(hull->faceNormal_[tri], center - pos) > epsilon_)
        return std::shared_ptr<Impl>();
    }
    return hull;
  };

  const auto meshOf = [this](const Solid& solid) {
    auto mesh = std::make_shared<Impl>();
    mesh->relPrecision_ = relPrecision_;
    mesh->vertPos_ = Vec<vec3>(solid.verts);
    mesh->CreateHalfedges(Vec<ivec3>(solid.tris));
    mesh->CalculateBBox();
    mesh->InitializeOriginal();
    mesh->SetFaceAndVertNormals();
    mesh->RemoveDegenerates();
    mesh->SortGeometry();
    mesh->InitializeOriginal();
    return mesh;
  };

  Solid input;
  input.verts.assign(vertPos_.begin(), vertPos_.end());
  input.tris.reserve(NumTri());
  for (size_t tri = 0; tri < NumTri(); ++tri) {
    input.tris.push_back({halfedge_.Start(3 * tri),
                          halfedge_.Start(3 * tri + 1),
                          halfedge_.Start(3 * tri + 2)});
  }

  // Unit normals of the planes to try through each notch.
  std::vector<std::vector<vec3>> normals;
  std::vector<int> lastNotch(NumVert(), -1);
  for (size_t edge = 0; edge < halfedge_.size(); ++edge) {
    if (!halfedge_.IsForward(edge) || !IsNotch(*this, edge)) continue;
    const int start = halfedge_.Start(edge);
    const int end = halfedge_.End(edge);
    const vec3 dir = vertPos_[end] - vertPos_[start];
    const vec3 n0 = faceNormal_[edge / 3];
    const vec3 n1 = faceNormal_[halfedge_.Pair(edge) / 3];

    const int id = normals.size();
    input.notches.push_back({start, end, id});
    normals.push_back({n0, n1});
    const vec3 bisector = la::cross(dir, n0 + n1);
    if (la::length2(bisector) > 0)
      normals[id].push_back(la::normalize(bisector));
    // The plane of a chain of notches, such as where two solids meet.
    for (int vert : {start, end}) {
      const int last = lastNotch[vert];
      lastNotch[vert] = id;
      if (last < 0) continue;
      const Notch& notch = input.notches[last];
      const vec3 lastDir = vertPos_[notch.end] - vertPos_[notch.start];
      const vec3 normal = la::cross(dir, lastDir);
      const double length = la::length(normal);
      if (length <=
          10 * epsilon_ * std::max(la::length(dir), la::length(lastDir)))
        continue;
      normals[id].push_back(normal / length);
      normals[last].push_back(normal / length);
    }
  }

  std::vector<Plane> cuts;
  const double snap = 4 * epsilon_;
  const auto facetsOf = [&](const Impl& hull, const std::vector<int>& cutIDs) {
    std::vector<Facet> facets;
    for (int cut : cutIDs) {
      Facet facet = {cut, false, {}};
      bool isBelow = false;
      int numInPlane = 0;
      for (const vec3& v : hull.vertPos_) {
        const double height = cuts[cut].Height(v);
        if (height > snap) {
          facet.isAbove = true;
        } else if (height < -snap) {
          isBelow = true;
        } else {
          facet.box.Union(v);
          ++numInPlane;
        }
      }
      if (facet.isAbove != isBelow && numInPlane > 2) facets.push_back(facet);
    }
    return facets;
  };

  std::vector<Piece> pieces;
  std::vector<Solid> solids;
  Separate(std::move(input), solids);
  while (!solids.empty()) {
    if (IsCancelled(ctx)) return {PropagateStatus(Error::Cancelled)};
    // Each solid either becomes a piece, or is cut into more solids.
    struct Result {
      Piece piece;
      Plane cut;
      std::vector<Solid> solids;
    };
    std::vector<Result> results(solids.size());
    for_each_n(
        autoPolicy(solids.size(), 1), countAt(0_uz), solids.size(),
        [&](size_t i) {
          const Solid& solid = solids[i];
          Result& result = results[i];
          // Drop a part of the input that is inside out.
          const double solidVolume = LocalVolume(solid);
          if (!(solidVolume > 0)) return;
          std::vector<Notch> notches = solid.notches;
          bool isChosen = false;
          if (notches.empty() || !exact) {
            // Drop anything thinner than epsilon.
            if (!(solidVolume > epsilon_ * LocalArea(solid))) return;

            double error = 0;
            auto hull = hullOf(solid.verts);
            bool isClose = hull && std::abs(LocalVolume(*hull) - solidVolume) <=
                                       tolerance * hull->GetProperty(
                                                       Property::SurfaceArea);
            if (isClose && !exact) {
              error = Gap(*hull, {meshOf(solid).get()}, tolerance);
              isClose = error <= tolerance;
              // The rest of the hull's surface can be close even if it closes
              // off a deep hole.
              if (isClose) {
                notches.clear();
                for (const Notch& notch : solid.notches) {
                  const vec3 middle =
                      0.5 * (solid.verts[notch.start] + solid.verts[notch.end]);
                  const std::vector<vec3>& n = normals[notch.id];
                  if (!(Depth(*hull, middle, n[0] + n[1]) <= tolerance))
                    notches.push_back(notch);
                }
              }
            }

            if (notches.empty() && !isClose) {
              // There can still be a concavity made of degenerate triangles, or
              // a spike thinner than epsilon between nearly parallel planes. No
              // plane is used twice, so this must end.
              isChosen = FindConcavity(solid, epsilon_, result.cut);
              // Otherwise the solid is its own hull, unless it is wrapped more
              // than once, where the input overlaps itself.
              if (!isChosen) {
                auto mesh = meshOf(solid);
                const vec3 center = Center(solid.verts);
                const int winding = Manifold(mesh).WindingNumber({center})[0];
                if (winding == 1) {
                  hull = mesh;
                  error = 0;
                } else if (!hull || std::abs(winding * LocalVolume(*hull) -
                                             solidVolume) >
                                        epsilon_ * LocalArea(solid)) {
                  // Without a hull either, try again with each half.
                  const vec3 size = mesh->bBox_.Size();
                  vec3 normal(0.0);
                  normal[la::argmax(size)] = 1;
                  result.cut = {normal, la::dot(normal, center)};
                  isChosen = true;
                }
              }
            }
            if (notches.empty() && !isChosen) {
              result.piece = {hull, LocalVolume(*hull), error,
                              facetsOf(*hull, solid.cuts)};
              return;
            }
          }

          if (!isChosen)
            result.cut = ChooseCut(solid, notches, normals, epsilon_);
          const vec3 normal = result.cut.normal;
          std::vector<double> height(solid.verts.size());
          for (size_t v = 0; v < height.size(); ++v)
            height[v] = result.cut.Height(solid.verts[v]);
          Separate(Trim(solid, height, normal, epsilon_), result.solids);
          for (double& h : height) h = -h;
          Separate(Trim(solid, height, -normal, epsilon_), result.solids);
        });

    solids.clear();
    for (Result& result : results) {
      if (result.piece.hull) pieces.push_back(std::move(result.piece));
      if (result.solids.empty()) continue;
      for (Solid& solid : result.solids) {
        solid.cuts.push_back(cuts.size());
        solids.push_back(std::move(solid));
      }
      cuts.push_back(result.cut);
    }
  }

  // A cut goes through the whole solid, so it may needlessly split other parts.
  // Two disjoint convex solids have a convex union only if they share an entire
  // facet, which makes the pairs worth merging quick to find.
  const auto merge = [&](const Piece& a, const Piece& b, const Facet& facetA,
                         const Facet& facetB) {
    Piece merged;
    const Plane& plane = cuts[facetA.cut];
    if (exact) {
      const vec3 minDiff = la::abs(facetA.box.min - facetB.box.min);
      const vec3 maxDiff = la::abs(facetA.box.max - facetB.box.max);
      if (la::maxelem(la::max(minDiff, maxDiff)) > snap) return merged;
      // Each piece must be behind the faces around the other's facet.
      const auto isBehind = [&](const Impl& p, const Impl& q) {
        return AllOfOutline(p, plane, snap, [&](int edge) {
          const vec3 normal = p.faceNormal_[p.halfedge_.Pair(edge) / 3];
          const vec3 pos = p.vertPos_[p.halfedge_.Start(edge)];
          return std::all_of(
              q.vertPos_.begin(), q.vertPos_.end(),
              [&](const vec3& v) { return la::dot(normal, v - pos) <= snap; });
        });
      };
      if (!isBehind(*a.hull, *b.hull) || !isBehind(*b.hull, *a.hull))
        return merged;
    } else {
      const vec3 margin(tolerance);
      if (!Box(facetA.box.min - margin, facetA.box.max + margin)
               .DoesOverlap(facetB.box))
        return merged;
    }

    std::vector<vec3> verts(a.hull->vertPos_.begin(), a.hull->vertPos_.end());
    verts.insert(verts.end(), b.hull->vertPos_.begin(), b.hull->vertPos_.end());
    auto hull = hullOf(verts);
    if (!hull) return merged;
    const double volume = LocalVolume(*hull);
    const double area = hull->GetProperty(Property::SurfaceArea);
    if (std::abs(volume - a.volume - b.volume) > tolerance * area)
      return merged;
    double error = std::max(a.error, b.error);
    if (!exact) {
      error += Gap(*hull, {a.hull.get(), b.hull.get()}, tolerance - error);
      if (!(error <= tolerance)) return merged;
    }

    std::vector<int> cutIDs;
    for (const Piece* p : {&a, &b}) {
      for (const Facet& facet : p->facets) cutIDs.push_back(facet.cut);
    }
    manifold::stable_sort(cutIDs.begin(), cutIDs.end());
    cutIDs.erase(std::unique(cutIDs.begin(), cutIDs.end()), cutIDs.end());
    merged = {hull, volume, error, facetsOf(*hull, cutIDs)};
    return merged;
  };

  // Undo the latest cuts first. Each facet is compared to those already found
  // on the other side of its cut, so each pair is only tested once.
  using FacetID = std::tuple<int, int, int>;  // cut, piece, facet
  std::priority_queue<FacetID> queue;
  const auto enqueue = [&](int piece) {
    const std::vector<Facet>& facets = pieces[piece].facets;
    for (size_t i = 0; i < facets.size(); ++i)
      queue.push({facets[i].cut, piece, static_cast<int>(i)});
  };
  for (size_t i = 0; i < pieces.size(); ++i) enqueue(i);

  // By cut, side, and min.x of the facet.
  std::multimap<std::tuple<int, bool, double>, std::pair<int, int>> found;
  while (!queue.empty()) {
    if (IsCancelled(ctx)) return {PropagateStatus(Error::Cancelled)};
    const auto [cut, i, facetI] = queue.top();
    queue.pop();
    if (!pieces[i].hull) continue;
    const Facet& facet = pieces[i].facets[facetI];
    const double minX = facet.box.min.x;
    const double inf = std::numeric_limits<double>::infinity();
    auto other =
        found.lower_bound({cut, !facet.isAbove, exact ? minX - snap : -inf});
    const auto end =
        found.upper_bound({cut, !facet.isAbove,
                           exact ? minX + snap : facet.box.max.x + tolerance});
    Piece merged;
    while (other != end && !merged.hull) {
      const auto [j, facetJ] = other->second;
      if (!pieces[j].hull) {
        other = found.erase(other);
        continue;
      }
      merged = merge(pieces[i], pieces[j], facet, pieces[j].facets[facetJ]);
      if (merged.hull) pieces[j].hull.reset();
      ++other;
    }
    if (merged.hull) {
      pieces[i].hull.reset();
      pieces.push_back(std::move(merged));
      enqueue(pieces.size() - 1);
    } else {
      found.insert({{cut, facet.isAbove, minX}, {i, facetI}});
    }
  }

  std::vector<Manifold> result;
  for (Piece& piece : pieces) {
    if (piece.hull) result.push_back(Manifold(std::move(piece.hull)));
  }
  return result;
}
}  // namespace manifold
