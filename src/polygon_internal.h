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

#include <cstdint>
#include <memory>
#include <vector>

#include "manifold/polygon.h"
#include "shared.h"

#if MANIFOLD_PAR == 1
#include <tbb/combinable.h>
#endif

namespace manifold {

struct HalfedgeTriangulation {
  std::vector<Halfedge> halfedges;
  size_t contourEnd = 0;
  double epsilon = -1;

  // Adds the exterior contour halfedges, opposite the filled contour. They get
  // their pairs from Pair().
  void AddContours(const PolygonsIdx& polys) {
    size_t numContourEdges = 0;
    for (const SimplePolygonIdx& poly : polys) numContourEdges += poly.size();
    halfedges.reserve(halfedges.size() + numContourEdges);
    for (const SimplePolygonIdx& poly : polys) {
      for (size_t i = 0; i < poly.size(); ++i) {
        const int start = poly[i].idx;
        const int end = poly[i + 1 < poly.size() ? i + 1 : 0].idx;
        halfedges.push_back({end, start, -1, -1});
      }
    }
    contourEnd = halfedges.size();
  }

  void ReserveTriangles(size_t numTri) {
    halfedges.reserve(contourEnd + 3 * numTri);
  }

  // Returns the first of the three new halfedges, which have no pairs yet.
  int AddTriangle(int first, int second, int third) {
    const int edge = halfedges.size();
    halfedges.push_back({first, second, -1, -1});
    halfedges.push_back({second, third, -1, -1});
    halfedges.push_back({third, first, -1, -1});
    return edge;
  }

  // Adds the triangle inside of two consecutive edges, given by the halfedges
  // on their outside. Returns the halfedge that is outside of the remaining
  // edge.
  int AddTriangle(int across01, int across12) {
    const int edge =
        AddTriangle(halfedges[across01].endVert, halfedges[across01].startVert,
                    halfedges[across12].startVert);
    Pair(edge, across01);
    Pair(edge + 1, across12);
    return edge + 2;
  }

  void Pair(int a, int b) {
    halfedges[a].pairedHalfedge = b;
    halfedges[b].pairedHalfedge = a;
  }

  size_t NumTri() const { return (halfedges.size() - contourEnd) / 3; }

  std::vector<ivec3> Triangles() const {
    std::vector<ivec3> triangles;
    triangles.reserve(NumTri());
    for (size_t edge = contourEnd; edge < halfedges.size(); edge += 3) {
      triangles.push_back({halfedges[edge].startVert,
                           halfedges[edge + 1].startVert,
                           halfedges[edge + 2].startVert});
    }
    return triangles;
  }

#ifdef MANIFOLD_DEBUG
  void CheckPairs() const {
    for (size_t i = 0; i < halfedges.size(); ++i) {
      const int pair = halfedges[i].pairedHalfedge;
      DEBUG_ASSERT(pair >= 0 && pair < static_cast<int>(halfedges.size()),
                   topologyErr, "invalid paired halfedge");
      DEBUG_ASSERT(halfedges[pair].pairedHalfedge == static_cast<int>(i),
                   topologyErr, "halfedge pair is not reciprocal");
      DEBUG_ASSERT(halfedges[i].startVert == halfedges[pair].endVert &&
                       halfedges[i].endVert == halfedges[pair].startVert,
                   topologyErr, "halfedge pair endpoints do not match");
    }
  }
#endif
};

// Reuses ear-clipping scratch allocations across sequential calls.
class PolygonTriangulator {
 public:
  PolygonTriangulator();
  ~PolygonTriangulator();

  PolygonTriangulator(const PolygonTriangulator&) = delete;
  PolygonTriangulator& operator=(const PolygonTriangulator&) = delete;

  HalfedgeTriangulation Triangulate(const PolygonsIdx& polys, double epsilon);
  double GetPrecision() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Supplies one reusable triangulator per worker in parallel builds and one per
// operation in sequential builds.
class PolygonTriangulatorStore {
 public:
  PolygonTriangulator& local() {
#if MANIFOLD_PAR == 1
    return store_.local();
#else
    return store_;
#endif
  }

 private:
#if MANIFOLD_PAR == 1
  tbb::combinable<PolygonTriangulator> store_;
#else
  PolygonTriangulator store_;
#endif
};

HalfedgeTriangulation TriangulateIdxHalfedges(const PolygonsIdx& polys,
                                              double epsilon = -1,
                                              bool allowConvex = true);

HalfedgeTriangulation TriangulateIdxHalfedges(const PolygonsIdx& polys,
                                              double epsilon, bool allowConvex,
                                              PolygonTriangulator& triangulator,
                                              bool checkCCW = true);

}  // namespace manifold
