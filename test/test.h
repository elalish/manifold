// Copyright 2022 The Manifold Authors.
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

#include "manifold/common.h"
#include "manifold/manifold.h"

using namespace manifold;

struct Options {
  bool exportModels = false;
  manifold::ExecutionParams params = {};
};

extern Options options;

struct MeshSize {
  int numVert, numTri;
  int numProp = 0;
  int numPropVert = numVert;
};

struct ManifoldParamGuard {
  manifold::ExecutionParams params;
  ManifoldParamGuard() { params = ManifoldParams(); }
  ~ManifoldParamGuard() { ManifoldParams() = params; }
};

inline double RawSignedArea(const manifold::SimplePolygon& ring) {
  if (ring.size() < 3) return 0.0;
  double sum = 0.0;
  for (size_t i = 0; i < ring.size(); ++i) {
    const manifold::vec2& a = ring[i];
    const manifold::vec2& b = ring[(i + 1) % ring.size()];
    sum += la::cross(a, b);
  }
  return 0.5 * sum;
}

inline double RawArea(const manifold::SimplePolygon& ring) {
  return std::fabs(RawSignedArea(ring));
}

// Returns the contours in lexicographic order, each rotated to start at its
// lexicographically least vertex. Two lists of the same contours give equal
// results whatever their order and starting vertices.
inline Polygons SortedContours(Polygons polys) {
  auto less = [](vec2 p, vec2 q) {
    return p.x < q.x || (p.x == q.x && p.y < q.y);
  };
  for (auto& loop : polys)
    std::rotate(loop.begin(), std::min_element(loop.begin(), loop.end(), less),
                loop.end());
  std::sort(polys.begin(), polys.end(),
            [&](const SimplePolygon& p, const SimplePolygon& q) {
              return std::lexicographical_compare(p.begin(), p.end(), q.begin(),
                                                  q.end(), less);
            });
  return polys;
}

Polygons SquareHole(double xOffset = 0.0);
Polygons SmoothBlob(int numVert, double radius = 10.0);
MeshGL Csaszar();
Manifold Gyroid();
MeshGL TetGL();
MeshGL CubeSTL();
MeshGL CubeUV();
Manifold WithPositionColors(const Manifold& in);
float GetMaxProperty(const MeshGL& mesh, int channel);
float GetMinProperty(const MeshGL& mesh, int channel);
void CheckFinite(const MeshGL& mesh);
void Identical(const MeshGL& mesh1, const MeshGL& mesh2);
void RelatedGL(const Manifold& out, const std::vector<MeshGL>& originals,
               bool checkNormals = false, bool updateNormals = false);
void ExpectMeshes(const Manifold& manifold,
                  const std::vector<MeshSize>& meshSize);
void CheckGL(const Manifold& manifold, bool noMerge = true);
void CheckGLEquiv(const MeshGL& mgl1, const MeshGL& mgl2);
Manifold ReadTestOBJ(const std::string& filename);
MeshGL64 ReadTestMeshGL64OBJ(const std::string& filename);
void WriteTestOBJ(const std::string& filename, Manifold m);
void RegisterPolygonTests();
