// Copyright 2023 The Manifold Authors.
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

#include "execution_impl.h"
#include "hashtable.h"
#include "impl.h"
#include "manifold/manifold.h"
#include "parallel.h"
#include "utils.h"
#include "vec.h"

namespace {
using namespace manifold;

constexpr int kCrossing = -2;
constexpr int kNone = -1;
constexpr ivec4 kVoxelOffset(1, 1, 1, 0);
// Maximum fraction of spacing that a vert can move.
constexpr double kS = 0.25;
// Corresponding approximate distance ratio bound.
constexpr double kD = 1 / kS - 1;
// Maximum number of opposed verts (of 7) to allow collapse.
constexpr int kMaxOpposed = 3;
// Grid points per callback in LevelSetBatch.
constexpr uint64_t kBatchChunk = 1 << 16;

ivec3 TetTri0(int i) {
  constexpr ivec3 tetTri0[16] = {{-1, -1, -1},  //
                                 {0, 3, 4},     //
                                 {0, 1, 5},     //
                                 {1, 5, 3},     //
                                 {1, 4, 2},     //
                                 {1, 0, 3},     //
                                 {2, 5, 0},     //
                                 {5, 3, 2},     //
                                 {2, 3, 5},     //
                                 {0, 5, 2},     //
                                 {3, 0, 1},     //
                                 {2, 4, 1},     //
                                 {3, 5, 1},     //
                                 {5, 1, 0},     //
                                 {4, 3, 0},     //
                                 {-1, -1, -1}};
  return tetTri0[i];
}

ivec3 TetTri1(int i) {
  constexpr ivec3 tetTri1[16] = {{-1, -1, -1},  //
                                 {-1, -1, -1},  //
                                 {-1, -1, -1},  //
                                 {3, 4, 1},     //
                                 {-1, -1, -1},  //
                                 {3, 2, 1},     //
                                 {0, 4, 2},     //
                                 {-1, -1, -1},  //
                                 {-1, -1, -1},  //
                                 {2, 4, 0},     //
                                 {1, 2, 3},     //
                                 {-1, -1, -1},  //
                                 {1, 4, 3},     //
                                 {-1, -1, -1},  //
                                 {-1, -1, -1},  //
                                 {-1, -1, -1}};
  return tetTri1[i];
}

ivec4 Neighbor(ivec4 base, int i) {
  constexpr ivec4 neighbors[14] = {{0, 0, 0, 1},     //
                                   {1, 0, 0, 0},     //
                                   {0, 1, 0, 0},     //
                                   {0, 0, 1, 0},     //
                                   {-1, 0, 0, 1},    //
                                   {0, -1, 0, 1},    //
                                   {0, 0, -1, 1},    //
                                   {-1, -1, -1, 1},  //
                                   {-1, 0, 0, 0},    //
                                   {0, -1, 0, 0},    //
                                   {0, 0, -1, 0},    //
                                   {0, -1, -1, 1},   //
                                   {-1, 0, -1, 1},   //
                                   {-1, -1, 0, 1}};
  ivec4 neighborIndex = base + neighbors[i];
  if (neighborIndex.w == 2) {
    neighborIndex += 1;
    neighborIndex.w = 0;
  }
  return neighborIndex;
}

uint64_t EncodeIndex(ivec4 gridPos, ivec3 gridPow) {
  return static_cast<uint64_t>(gridPos.w) |
         static_cast<uint64_t>(gridPos.z) << 1 |
         static_cast<uint64_t>(gridPos.y) << (1 + gridPow.z) |
         static_cast<uint64_t>(gridPos.x) << (1 + gridPow.z + gridPow.y);
}

ivec3 ComputeGridPow(ivec3 gridSize) {
  // Equivalent to floor(log2(gridSize + 2)) + 1 for positive inputs, using
  // integer-only and deterministic across platforms.
  auto axisPow = [](int n) {
    const size_t value = static_cast<size_t>(static_cast<uint32_t>(n + 2));
    return static_cast<int>(CeilLog2(value + 1_uz));
  };
  return {axisPow(gridSize.x), axisPow(gridSize.y), axisPow(gridSize.z)};
}

ivec4 DecodeIndex(uint64_t idx, ivec3 gridPow) {
  ivec4 gridPos;
  gridPos.w = idx & 1;
  idx = idx >> 1;
  gridPos.z = idx & ((1 << gridPow.z) - 1);
  idx = idx >> gridPow.z;
  gridPos.y = idx & ((1 << gridPow.y) - 1);
  idx = idx >> gridPow.y;
  gridPos.x = idx & ((1 << gridPow.x) - 1);
  return gridPos;
}

vec3 Position(ivec4 gridIndex, vec3 origin, vec3 spacing) {
  return origin + spacing * (vec3(gridIndex) + (gridIndex.w == 1 ? 0.0 : -0.5));
}

vec3 Bound(vec3 pos, vec3 origin, vec3 spacing, ivec3 gridSize) {
  return min(max(pos, origin), origin + spacing * (vec3(gridSize) - 1));
}

// Grid steps from gridIndex to the nearest face of the bounds. Negative means
// the point is outside the bounds, where the sdf is not sampled.
int BoundDist(ivec4 gridIndex, ivec3 gridSize) {
  const ivec3 xyz(gridIndex);
  const int lowerBoundDist = minelem(xyz);
  const int upperBoundDist = minelem(gridSize - xyz);
  return std::min(lowerBoundDist, upperBoundDist - gridIndex.w);
}

// Points on the bounds are kept outside the surface, closing it there.
double ClampToBounds(double d, int boundDist) {
  return boundDist == 0 ? std::min(d, 0.0) : d;
}

double BoundedSDF(ivec4 gridIndex, vec3 origin, vec3 spacing, ivec3 gridSize,
                  double level, std::function<double(vec3)> sdf) {
  const int boundDist = BoundDist(gridIndex, gridSize);
  if (boundDist < 0) {
    return 0.0;
  }
  const double d = sdf(Position(gridIndex, origin, spacing)) - level;
  return ClampToBounds(d, boundDist);
}

// Fills voxels like BoundedSDF does, but with one batchSdf call per chunk of
// grid points instead of one sdf call per point.
void BatchedVoxels(
    VecView<double> voxels,
    const std::function<void(VecView<const vec3>, VecView<double>)>& batchSdf,
    double level, vec3 origin, vec3 spacing, ivec3 gridSize, ivec3 gridPow,
    ExecutionContext::Impl* ctx) {
  const uint64_t maxIndex = voxels.size();
  std::vector<vec3> points;
  std::vector<uint64_t> pointIndex;
  std::vector<double> values;
  points.reserve(std::min(maxIndex, kBatchChunk));
  pointIndex.reserve(points.capacity());
  for (uint64_t start = 0; start < maxIndex; start += kBatchChunk) {
    if (IsCancelled(ctx)) return;
    const uint64_t end = std::min(maxIndex, start + kBatchChunk);
    points.clear();
    pointIndex.clear();
    for (uint64_t idx = start; idx < end; ++idx) {
      const ivec4 gridIndex = DecodeIndex(idx, gridPow) - kVoxelOffset;
      if (BoundDist(gridIndex, gridSize) < 0) {
        voxels[idx] = 0.0;
        continue;
      }
      points.push_back(Position(gridIndex, origin, spacing));
      pointIndex.push_back(idx);
    }
    if (points.empty()) continue;

    values.assign(points.size(), NAN);
    batchSdf(VecView<const vec3>(points.data(), points.size()),
             VecView<double>(values.data(), values.size()));
    for (size_t i = 0; i < points.size(); ++i) {
      const uint64_t idx = pointIndex[i];
      const ivec4 gridIndex = DecodeIndex(idx, gridPow) - kVoxelOffset;
      voxels[idx] =
          ClampToBounds(values[i] - level, BoundDist(gridIndex, gridSize));
    }
  }
}

double CrossingFraction(double d0, double d1) {
  const double delta = d0 - d1;
  if (std::isfinite(delta)) return d0 / delta;
  // Halving the finite endpoints keeps their difference representable.
  return (d0 / 2) / (d0 / 2 - d1 / 2);
}

// Simplified ITP root finding algorithm - same worst-case performance as
// bisection, better average performance. The search advances one sdf
// evaluation at a time, so LevelSetBatch can run many of them in lockstep and
// share each callback; FindSurface below runs a single one to completion.
class SurfaceSearch {
 public:
  SurfaceSearch() = default;
  SurfaceSearch(vec3 pos0, double d0, vec3 pos1, double d1, double tol)
      : pos0_(pos0),
        pos1_(pos1),
        d0_(d0),
        d1_(d1),
        onEnd_(d0 == 0 || d1 == 0),
        check_(2 * tol / la::length(pos0 - pos1)) {}

  bool Active() const { return !onEnd_ && frac_ > check_; }

  // The next point to evaluate. Call only while Active().
  vec3 Next() {
    // Sole tuning parameter, k: (0, 1) - smaller value gets better median
    // performance, but also hits the worst case more often.
    const double k = 0.1;
    const double t = la::lerp(CrossingFraction(d0_, d1_), 0.5, k);
    const double r = biFrac_ / frac_ - 0.5;
    x_ = la::abs(t - 0.5) < r ? t : 0.5 - r * (t < 0.5 ? 1 : -1);
    return la::lerp(pos0_, pos1_, x_);
  }

  // d is the sdf at mid, the point Next() returned, minus the level.
  void Update(vec3 mid, double d) {
    if ((d > 0) == (d0_ > 0)) {
      d0_ = d;
      pos0_ = mid;
      frac_ *= 1 - x_;
    } else {
      d1_ = d;
      pos1_ = mid;
      frac_ *= x_;
    }
    biFrac_ /= 2;
  }

  vec3 Result() const {
    if (onEnd_) return d0_ == 0 ? pos0_ : pos1_;
    return la::lerp(pos0_, pos1_, CrossingFraction(d0_, d1_));
  }

 private:
  vec3 pos0_, pos1_;
  double d0_ = 0, d1_ = 0;
  // An end already on the surface is the result, without a search.
  bool onEnd_ = true;
  double check_ = 0;
  double frac_ = 1;
  double biFrac_ = 1;
  double x_ = 0;
};

inline vec3 FindSurface(SurfaceSearch search, double level,
                        const std::function<double(vec3)>& sdf) {
  while (search.Active()) {
    const vec3 mid = search.Next();
    search.Update(mid, sdf(mid) - level);
  }
  return search.Result();
}

// Runs every search to completion, calling batchSdf once per round for up to
// kBatchChunk of the searches still active, from this thread only.
void SolveSearches(
    VecView<SurfaceSearch> searches, double level,
    const std::function<void(VecView<const vec3>, VecView<double>)>& batchSdf,
    ExecutionContext::Impl* ctx) {
  std::vector<size_t> active;
  for (size_t i = 0; i < searches.size(); ++i) {
    if (searches[i].Active()) active.push_back(i);
  }
  std::vector<vec3> points;
  std::vector<double> values;
  while (!active.empty()) {
    for (size_t start = 0; start < active.size(); start += kBatchChunk) {
      // The caller checks for a cancel after this returns.
      if (IsCancelled(ctx)) return;
      const size_t end = std::min<size_t>(active.size(), start + kBatchChunk);
      points.clear();
      for (size_t i = start; i < end; ++i) {
        points.push_back(searches[active[i]].Next());
      }
      values.assign(points.size(), NAN);
      batchSdf(VecView<const vec3>(points.data(), points.size()),
               VecView<double>(values.data(), values.size()));
      for (size_t i = start; i < end; ++i) {
        searches[active[i]].Update(points[i - start],
                                   values[i - start] - level);
      }
    }
    active.erase(
        std::remove_if(active.begin(), active.end(),
                       [&searches](size_t i) { return !searches[i].Active(); }),
        active.end());
  }
}

/**
 * Each GridVert is connected to 14 others, and in charge of 7 of these edges
 * (see Neighbor() above). Each edge that changes sign contributes one vert,
 * unless the GridVert is close enough to the surface, in which case it
 * contributes only a single movedVert and all crossing edgeVerts refer to that.
 */
struct GridVert {
  double distance = NAN;
  int movedVert = kNone;
  int edgeVerts[7] = {kNone, kNone, kNone, kNone, kNone, kNone, kNone};

  inline bool HasMoved() const { return movedVert >= 0; }

  inline bool SameSide(double dist) const {
    return (dist > 0) == (distance > 0);
  }

  inline int Inside() const { return distance > 0 ? 1 : -1; }

  inline int NeighborInside(int i) const {
    return Inside() * (edgeVerts[i] == kNone ? 1 : -1);
  }
};

// What NearSurface decides about one grid vert from the voxels alone: which of
// its edges cross the surface, whether it is kept, and whether its crossing
// edges collapse into a single vert, which `search` then places.
struct GridVertCandidate {
  uint64_t index = 0;
  GridVert gridVert;
  bool keep = false;
  bool collapse = false;
  vec3 gridPos;
  SurfaceSearch search;
};

struct NearSurfaceGrid {
  VecView<const double> voxels;
  const vec3 origin;
  const ivec3 gridSize;
  const ivec3 gridPow;
  const vec3 spacing;
  const double tol;

  // Returns false when index lies outside the grid.
  bool Classify(uint64_t index, GridVertCandidate& candidate) const {
    const ivec4 gridIndex = DecodeIndex(index, gridPow);

    if (la::any(la::greater(ivec3(gridIndex), gridSize))) return false;

    candidate.index = index;
    GridVert& gridVert = candidate.gridVert;
    gridVert.distance = voxels[EncodeIndex(gridIndex + kVoxelOffset, gridPow)];

    bool keep = false;
    double vMax = 0;
    int closestNeighbor = -1;
    int opposedVerts = 0;
    for (int i = 0; i < 7; ++i) {
      const double val =
          voxels[EncodeIndex(Neighbor(gridIndex, i) + kVoxelOffset, gridPow)];
      const double valOp = voxels[EncodeIndex(
          Neighbor(gridIndex, i + 7) + kVoxelOffset, gridPow)];

      if (!gridVert.SameSide(val)) {
        gridVert.edgeVerts[i] = kCrossing;
        keep = true;
        if (!gridVert.SameSide(valOp)) {
          ++opposedVerts;
        }
        // Approximate bound on vert movement.
        if (la::abs(val) > kD * la::abs(gridVert.distance) &&
            la::abs(val) > la::abs(vMax)) {
          vMax = val;
          closestNeighbor = i;
        }
      } else if (!gridVert.SameSide(valOp) &&
                 la::abs(valOp) > kD * la::abs(gridVert.distance) &&
                 la::abs(valOp) > la::abs(vMax)) {
        vMax = valOp;
        closestNeighbor = i + 7;
      }
    }
    candidate.keep = keep;

    // This is where we collapse all the crossing edge verts into this GridVert,
    // speeding up the algorithm and avoiding poor quality triangles. Without
    // this step the result is guaranteed 2-manifold, but with this step it can
    // become an even-manifold with kissing verts. These must be removed in a
    // post-process: CleanupTopology().
    candidate.collapse = closestNeighbor >= 0 && opposedVerts <= kMaxOpposed;
    if (candidate.collapse) {
      candidate.gridPos = Position(gridIndex, origin, spacing);
      const ivec4 neighborIndex = Neighbor(gridIndex, closestNeighbor);
      candidate.search =
          SurfaceSearch(candidate.gridPos, gridVert.distance,
                        Position(neighborIndex, origin, spacing), vMax, tol);
    } else {
      for (int j = 0; j < 7; ++j) gridVert.edgeVerts[j] = kNone;
    }
    return true;
  }

  // Moves a collapsing grid vert to pos, the surface point its search found.
  void Collapse(GridVertCandidate& candidate, vec3 pos, VecView<vec3> vertPos,
                VecView<int> vertIndex, VecView<uint64_t> vertKey) const {
    // Bound the delta of each vert to ensure the tetrahedron cannot invert.
    if (la::all(la::less(la::abs(pos - candidate.gridPos), kS * spacing))) {
      GridVert& gridVert = candidate.gridVert;
      const int idx = AtomicAdd(vertIndex[0], 1);
      vertPos[idx] = Bound(pos, origin, spacing, gridSize);
      vertKey[idx] = candidate.index * 8 + 7;
      gridVert.movedVert = idx;
      for (int j = 0; j < 7; ++j) {
        if (gridVert.edgeVerts[j] == kCrossing) gridVert.edgeVerts[j] = idx;
      }
      candidate.keep = true;
    }
  }
};

struct NearSurface {
  VecView<vec3> vertPos;
  VecView<int> vertIndex;
  VecView<uint64_t> vertKey;
  HashTableD<GridVert> gridVerts;
  const NearSurfaceGrid grid;
  const std::function<double(vec3)> sdf;
  const double level;

  inline void operator()(uint64_t index) {
    ZoneScoped;
    if (gridVerts.Full()) return;

    GridVertCandidate candidate;
    if (!grid.Classify(index, candidate)) return;

    if (candidate.collapse) {
      grid.Collapse(candidate, FindSurface(candidate.search, level, sdf),
                    vertPos, vertIndex, vertKey);
    }

    if (candidate.keep) gridVerts.Insert(index, candidate.gridVert);
  }
};

// Gives each crossing edge of the grid vert in table slot idx a new vert,
// unless the edge's far end has moved onto the surface. These seven edges are
// uniquely owned by this gridVert; any of them which intersect the surface
// create a vert. newVert(vert, search) is called after vert is allocated and
// recorded, and must set its position from search.
template <typename NewVert>
void EdgeVerts(int idx, HashTableD<GridVert>& gridVerts,
               const NearSurfaceGrid& grid, VecView<int> vertIndex,
               VecView<uint64_t> vertKey, NewVert newVert) {
  const uint64_t baseKey = gridVerts.KeyAt(idx);
  if (baseKey == kOpen) return;

  GridVert& gridVert = gridVerts.At(idx);

  if (gridVert.HasMoved()) return;

  const ivec4 gridIndex = DecodeIndex(baseKey, grid.gridPow);

  const vec3 position = Position(gridIndex, grid.origin, grid.spacing);

  for (int i = 0; i < 7; ++i) {
    const ivec4 neighborIndex = Neighbor(gridIndex, i);
    const GridVert& neighbor =
        gridVerts[EncodeIndex(neighborIndex, grid.gridPow)];

    const double val = std::isfinite(neighbor.distance)
                           ? neighbor.distance
                           : grid.voxels[EncodeIndex(
                                 neighborIndex + kVoxelOffset, grid.gridPow)];
    if (gridVert.SameSide(val)) continue;

    if (neighbor.HasMoved()) {
      gridVert.edgeVerts[i] = neighbor.movedVert;
      continue;
    }

    const int vert = AtomicAdd(vertIndex[0], 1);
    vertKey[vert] = baseKey * 8 + i;
    gridVert.edgeVerts[i] = vert;
    newVert(vert,
            SurfaceSearch(position, gridVert.distance,
                          Position(neighborIndex, grid.origin, grid.spacing),
                          val, grid.tol));
  }
}

struct ComputeVerts {
  VecView<vec3> vertPos;
  VecView<int> vertIndex;
  VecView<uint64_t> vertKey;
  HashTableD<GridVert> gridVerts;
  const NearSurfaceGrid grid;
  const std::function<double(vec3)> sdf;
  const double level;

  void operator()(int idx) {
    ZoneScoped;
    EdgeVerts(idx, gridVerts, grid, vertIndex, vertKey,
              [this](int vert, const SurfaceSearch& search) {
                vertPos[vert] = Bound(FindSurface(search, level, sdf),
                                      grid.origin, grid.spacing, grid.gridSize);
              });
  }
};

// LevelSetBatch's versions of the NearSurface and ComputeVerts passes do the
// same work, but every surface search of a pass runs in lockstep, so each step
// of all of them is one batchSdf call per chunk. Unlike NearSurface, this
// counts the grid verts it may keep first, so the table never fills and no
// pass, and so no sdf call, is repeated. Each returns false on a cancel.
bool BatchedNearSurface(
    ExecutionPolicy pol, const NearSurfaceGrid& grid, uint64_t numIndex,
    double level,
    const std::function<void(VecView<const vec3>, VecView<double>)>& batchSdf,
    ExecutionContext::Impl* ctx, HashTable<GridVert>& gridVerts,
    Vec<vec3>& vertPos, Vec<uint64_t>& vertKey, Vec<int>& index) {
  // Which grid verts NearSurface would consider, from the voxels alone.
  Vec<uint8_t> isCandidate(numIndex);
  for_each_n(pol, countAt(0_uz), numIndex, ctx,
             [&isCandidate, &grid](uint64_t i) {
               GridVertCandidate candidate;
               isCandidate[i] = grid.Classify(i, candidate) &&
                                (candidate.keep || candidate.collapse);
             });
  if (IsCancelled(ctx)) return false;
  std::vector<uint64_t> candidateIndex;
  for (uint64_t i = 0; i < numIndex; ++i) {
    if (isCandidate[i]) candidateIndex.push_back(i);
  }
  isCandidate = Vec<uint8_t>();

  const size_t numCandidate = candidateIndex.size();
  std::vector<GridVertCandidate> candidates(numCandidate);
  for_each_n(pol, countAt(0_uz), numCandidate,
             [&candidates, &candidateIndex, &grid](size_t i) {
               grid.Classify(candidateIndex[i], candidates[i]);
             });

  std::vector<SurfaceSearch> searches;
  std::vector<size_t> searchOwner;
  for (size_t i = 0; i < numCandidate; ++i) {
    if (!candidates[i].collapse) continue;
    searches.push_back(candidates[i].search);
    searchOwner.push_back(i);
  }
  SolveSearches(VecView<SurfaceSearch>(searches.data(), searches.size()), level,
                batchSdf, ctx);
  if (IsCancelled(ctx)) return false;

  // Full() needs more than half the table used, and each candidate uses at
  // most one entry.
  gridVerts = HashTable<GridVert>(std::max<size_t>(1, 2 * numCandidate));
  // Each kept grid vert makes one moved vert or up to 7 edge verts.
  vertPos = Vec<vec3>(std::max<size_t>(1, 7 * numCandidate));
  vertKey = Vec<uint64_t>(vertPos.size());
  index = Vec<int>(1, 0);
  for (size_t s = 0; s < searches.size(); ++s) {
    grid.Collapse(candidates[searchOwner[s]], searches[s].Result(), vertPos,
                  index, vertKey);
  }
  HashTableD<GridVert> table = gridVerts.D();
  for_each_n(pol, countAt(0_uz), numCandidate, [&candidates, &table](size_t i) {
    if (candidates[i].keep)
      table.Insert(candidates[i].index, candidates[i].gridVert);
  });
  return true;
}

bool BatchedComputeVerts(
    const NearSurfaceGrid& grid, double level,
    const std::function<void(VecView<const vec3>, VecView<double>)>& batchSdf,
    ExecutionContext::Impl* ctx, HashTable<GridVert>& gridVerts,
    VecView<vec3> vertPos, VecView<uint64_t> vertKey, VecView<int> vertIndex) {
  std::vector<SurfaceSearch> searches;
  std::vector<int> searchVert;
  HashTableD<GridVert> table = gridVerts.D();
  for (size_t idx = 0; idx < gridVerts.Size(); ++idx) {
    EdgeVerts(static_cast<int>(idx), table, grid, vertIndex, vertKey,
              [&searches, &searchVert](int vert, const SurfaceSearch& search) {
                searches.push_back(search);
                searchVert.push_back(vert);
              });
  }
  SolveSearches(VecView<SurfaceSearch>(searches.data(), searches.size()), level,
                batchSdf, ctx);
  if (IsCancelled(ctx)) return false;
  for (size_t s = 0; s < searches.size(); ++s) {
    vertPos[searchVert[s]] =
        Bound(searches[s].Result(), grid.origin, grid.spacing, grid.gridSize);
  }
  return true;
}

struct BuildTris {
  VecView<ivec3> triVerts;
  VecView<int> triIndex;
  const HashTableD<GridVert> gridVerts;
  const ivec3 gridPow;

  void CreateTri(const ivec3& tri, const int edges[6]) {
    if (tri[0] < 0) return;
    const ivec3 verts(edges[tri[0]], edges[tri[1]], edges[tri[2]]);
    if (verts[0] == verts[1] || verts[1] == verts[2] || verts[2] == verts[0])
      return;
    int idx = AtomicAdd(triIndex[0], 1);
    triVerts[idx] = verts;
  }

  void CreateTris(const ivec4& tet, const int edges[6]) {
    const int i = (tet[0] > 0 ? 1 : 0) + (tet[1] > 0 ? 2 : 0) +
                  (tet[2] > 0 ? 4 : 0) + (tet[3] > 0 ? 8 : 0);
    CreateTri(TetTri0(i), edges);
    CreateTri(TetTri1(i), edges);
  }

  void operator()(int idx) {
    ZoneScoped;
    uint64_t baseKey = gridVerts.KeyAt(idx);
    if (baseKey == kOpen) return;

    const GridVert& base = gridVerts.At(idx);
    const ivec4 baseIndex = DecodeIndex(baseKey, gridPow);

    ivec4 leadIndex = baseIndex;
    if (leadIndex.w == 0)
      leadIndex.w = 1;
    else {
      leadIndex += 1;
      leadIndex.w = 0;
    }

    // This GridVert is in charge of the 6 tetrahedra surrounding its edge in
    // the (1,1,1) direction (edge 0).
    ivec4 tet(base.NeighborInside(0), base.Inside(), -2, -2);
    ivec4 thisIndex = baseIndex;
    thisIndex.x += 1;

    GridVert thisVert = gridVerts[EncodeIndex(thisIndex, gridPow)];

    tet[2] = base.NeighborInside(1);
    for (const int i : {0, 1, 2}) {
      thisIndex = leadIndex;
      --thisIndex[Prev3(i)];
      // Indices take unsigned input, so check for negatives, given the
      // decrement. If negative, the vert is outside and only connected to other
      // outside verts - no edgeVerts.
      GridVert nextVert = thisIndex[Prev3(i)] < 0
                              ? GridVert()
                              : gridVerts[EncodeIndex(thisIndex, gridPow)];
      tet[3] = base.NeighborInside(Prev3(i) + 4);

      const int edges1[6] = {base.edgeVerts[0],
                             base.edgeVerts[i + 1],
                             nextVert.edgeVerts[Next3(i) + 4],
                             nextVert.edgeVerts[Prev3(i) + 1],
                             thisVert.edgeVerts[i + 4],
                             base.edgeVerts[Prev3(i) + 4]};
      thisVert = nextVert;
      CreateTris(tet, edges1);

      thisIndex = baseIndex;
      ++thisIndex[Next3(i)];
      nextVert = gridVerts[EncodeIndex(thisIndex, gridPow)];
      tet[2] = tet[3];
      tet[3] = base.NeighborInside(Next3(i) + 1);

      const int edges2[6] = {base.edgeVerts[0],
                             edges1[5],
                             thisVert.edgeVerts[i + 4],
                             nextVert.edgeVerts[Next3(i) + 4],
                             edges1[3],
                             base.edgeVerts[Next3(i) + 1]};
      thisVert = nextVert;
      CreateTris(tet, edges2);

      tet[2] = tet[3];
    }
  }
};
}  // namespace

namespace manifold {

/**
 * Constructs a level-set manifold from the input Signed-Distance Function
 * (SDF). This uses a form of Marching Tetrahedra (akin to Marching
 * Cubes, but better for manifoldness). Instead of using a cubic grid, it uses a
 * body-centered cubic grid (two shifted cubic grids). These grid points are
 * snapped to the surface where possible to keep short edges from forming.
 *
 * Invalid bounds or edgeLength give an empty Manifold with InvalidConstruction
 * status.
 *
 * @param sdf The signed-distance functor, containing this function signature:
 * `double operator()(vec3 point)`, which returns the
 * signed distance of a given point in R^3. Positive values are inside,
 * negative outside. There is no requirement that the function be a true
 * distance, or even continuous.
 * @param bounds An axis-aligned box that defines the extent of the grid. It
 * must be finite with min <= max, or be the default Box, which is the bounding
 * box of an empty Manifold and gives an empty Manifold with no error.
 * @param edgeLength Approximate maximum edge length of the triangles in the
 * final result. Must be positive and finite. This affects grid spacing, and
 * hence has a strong effect on performance. Every positive-length axis has at
 * least one grid interval, including when its extent is smaller than the edge
 * length.
 * @param level Extract the surface at this value of your sdf; defaults to
 * zero. You can inset your mesh by using a positive value, or outset it with a
 * negative value.
 * @param tolerance Ensure each vertex is within this distance of the true
 * surface. Defaults to -1, which will return the interpolated
 * crossing-point based on the two nearest grid points. Small positive values
 * will require more sdf evaluations per output vertex.
 * @param canParallel Parallel policies violate will crash language runtimes
 * with runtime locks that expect to not be called back by unregistered threads.
 * This allows bindings use LevelSet despite being compiled with MANIFOLD_PAR
 * active.
 */
Manifold Manifold::LevelSet(std::function<double(vec3)> sdf, Box bounds,
                            double edgeLength, double level, double tolerance,
                            bool canParallel) {
  auto pImpl = std::make_shared<Impl>();
  pImpl->CreateLevelSet(sdf, bounds, edgeLength, level, tolerance, canParallel);
  return Manifold(pImpl);
}

/**
 * The same as LevelSet(), but the sdf is evaluated on many points per call.
 * This is much faster for bindings, where each call into the host language
 * is expensive. The result is identical to LevelSet() with the equivalent
 * per-point function.
 *
 * @param sdf A function `void(VecView<const vec3> points,
 * VecView<double> values)`, which writes the signed distance of each point to
 * the matching entry of values. The grid is sampled in chunks of up to 65536
 * points, one call per chunk, and it is only ever called from the thread that
 * called LevelSetBatch. With a positive tolerance, the surface refinement that
 * follows runs all of its root searches in lockstep, so each of their steps is
 * again one call per chunk.
 * @param bounds See LevelSet().
 * @param edgeLength See LevelSet().
 * @param level See LevelSet().
 * @param tolerance See LevelSet().
 * @param canParallel Whether the work between calls may use parallel threads.
 * It never calls sdf from them.
 */
Manifold Manifold::LevelSetBatch(
    std::function<void(VecView<const vec3>, VecView<double>)> sdf, Box bounds,
    double edgeLength, double level, double tolerance, bool canParallel) {
  auto pImpl = std::make_shared<Impl>();
  pImpl->CreateLevelSet(nullptr, bounds, edgeLength, level, tolerance,
                        canParallel, nullptr, sdf);
  return Manifold(pImpl);
}

// Shared body of Manifold::LevelSet and ExecutionContext::LevelSet. Populates
// this (empty) Impl. When ctx is non-null, the grid loops check cancel per
// chunk and the ADVANCE_PHASE_OR_RETURN sites credit Progress(); their count
// must equal kPhasesPerLevelSet (whose docstring enumerates the phases).
void Manifold::Impl::CreateLevelSet(
    std::function<double(vec3)> sdf, Box bounds, double edgeLength,
    double level, double tolerance, bool canParallel,
    ExecutionContext::Impl* ctx,
    std::function<void(VecView<const vec3>, VecView<double>)> batchSdf) {
  MANIFOLD_BEGIN_PHASE_TIMING();
  // Pre-cancel wins over the (potentially large) voxel allocation and the
  // sampling pass below.
  if (IsCancelled(ctx)) {
    MakeEmpty(Error::Cancelled);
    return;
  }

  if (!std::isfinite(edgeLength) || edgeLength <= 0) {
    MakeEmpty(Error::InvalidConstruction);
    return;
  }
  // The default Box is the bounding box of empty geometry, so there is no work.
  if (bounds == Box()) {
    if (ctx) ctx->donePhases.store(ctx->totalPhases.load());
    return;
  }
  if (!bounds.IsFinite() || la::any(la::less(bounds.max, bounds.min))) {
    MakeEmpty(Error::InvalidConstruction);
    return;
  }

  if (tolerance <= 0) {
    tolerance = std::numeric_limits<double>::infinity();
  }

  auto& vertPos = vertPos_;

  const vec3 dim = bounds.Size();
  // Grid positions are decoded with int shifts. The voxel array holds
  // 2^(1 + sum of gridPow) doubles, and its size in bytes must fit in 64 bits.
  const vec3 gridSizeD = dim / edgeLength + 1.0;
  if (la::maxelem(gridSizeD) > (1 << 28)) {
    MakeEmpty(Error::ResultTooLarge);
    return;
  }
  ivec3 gridSize(gridSizeD);
  // A positive span needs both endpoints even when the requested spacing is
  // larger than that span. Otherwise gridSize is 1 and spacing becomes
  // infinite.
  for (const int axis : {0, 1, 2}) {
    if (dim[axis] > 0.0) gridSize[axis] = std::max(gridSize[axis], 2);
  }
  // A zero-span axis keeps its single point and zero spacing, so a degenerate
  // box remains empty without passing non-finite coordinates to the callback.
  const vec3 spacing = dim / vec3(la::max(gridSize - 1, ivec3(1)));

  const ivec3 gridPow = ComputeGridPow(gridSize);
  if (1 + gridPow.x + gridPow.y + gridPow.z + 3 > 64) {
    MakeEmpty(Error::ResultTooLarge);
    return;
  }
  const uint64_t maxIndex = EncodeIndex(ivec4(gridSize + 2, 1), gridPow);

  // Parallel policies violate will crash language runtimes with runtime locks
  // that expect to not be called back by unregistered threads. This allows
  // bindings use LevelSet despite being compiled with MANIFOLD_PAR
  // active.
  const auto pol = canParallel ? autoPolicy(maxIndex) : ExecutionPolicy::Seq;

  const vec3 origin = bounds.min;
  Vec<double> voxels(maxIndex);
  // Per-chunk cancel only: a cancel cannot interrupt a single in-flight user
  // sdf evaluation, same granularity as the other eager ops.
  if (batchSdf) {
    BatchedVoxels(voxels, batchSdf, level, origin, spacing, gridSize, gridPow,
                  ctx);
  } else {
    for_each_n(pol, countAt(0_uz), maxIndex, ctx,
               [&voxels, sdf, level, origin, spacing, gridSize,
                gridPow](uint64_t idx) {
                 voxels[idx] =
                     BoundedSDF(DecodeIndex(idx, gridPow) - kVoxelOffset,
                                origin, spacing, gridSize, level, sdf);
               });
  }
  ADVANCE_PHASE_OR_RETURN(ctx);

  const uint64_t tableSizeCap =
      static_cast<uint64_t>(std::numeric_limits<size_t>::max());
  const uint64_t denseTableSize64 =
      maxIndex > tableSizeCap / 2 ? tableSizeCap : 2 * maxIndex;
  // Level sets are sparse in the volume; cap dense sizing for large grids.
  const uint64_t sparseTableSize64 = std::min(
      tableSizeCap,
      static_cast<uint64_t>(10 * std::sqrt(static_cast<double>(maxIndex))));
  uint64_t tableSize64 = std::min(denseTableSize64, sparseTableSize64);
  tableSize64 = std::max<uint64_t>(1, tableSize64);
  size_t tableSize = static_cast<size_t>(tableSize64);
  const NearSurfaceGrid grid{voxels,  origin,  gridSize,
                             gridPow, spacing, tolerance};
  const uint64_t numIndex = EncodeIndex(ivec4(gridSize, 1), gridPow);
  HashTable<GridVert> gridVerts(batchSdf ? 1 : tableSize);
  Vec<uint64_t> vertKey;

  if (batchSdf) {
    Vec<int> index;
    if (!BatchedNearSurface(pol, grid, numIndex, level, batchSdf, ctx,
                            gridVerts, vertPos, vertKey, index)) {
      MakeEmpty(Error::Cancelled);
      return;
    }
    ADVANCE_PHASE_OR_RETURN(ctx);
    if (!BatchedComputeVerts(grid, level, batchSdf, ctx, gridVerts, vertPos,
                             vertKey, index)) {
      MakeEmpty(Error::Cancelled);
      return;
    }
    ADVANCE_PHASE_OR_RETURN(ctx);
    vertPos.resize(index[0]);
  } else {
    vertPos.resize_nofill(gridVerts.Size() * 7);
    vertKey = Vec<uint64_t>(gridVerts.Size() * 7);
  }

  while (!batchSdf) {
    Vec<int> index(1, 0);
    for_each_n(pol, countAt(0_uz), numIndex, ctx,
               NearSurface(
                   {vertPos, index, vertKey, gridVerts.D(), grid, sdf, level}));

    if (gridVerts.Full()) {  // Resize HashTable
      // Skip the reallocation and the NearSurface re-run if cancel landed
      // during this pass, before reading partial NearSurface output below.
      if (IsCancelled(ctx)) {
        MakeEmpty(Error::Cancelled);
        return;
      }
      const vec3 lastVert = vertPos[index[0] - 1];
      const uint64_t lastIndex =
          EncodeIndex(ivec4(ivec3((lastVert - origin) / spacing), 1), gridPow);
      const double ratio = static_cast<double>(maxIndex) / lastIndex;

      if (ratio > 1000)  // do not trust the ratio if it is too large
        tableSize *= 2;
      else
        tableSize *= ratio;
      gridVerts = HashTable<GridVert>(tableSize);
      vertPos = Vec<vec3>(gridVerts.Size() * 7);
      vertKey = Vec<uint64_t>(gridVerts.Size() * 7);
    } else {  // Success
      // NearSurface counts as one phase regardless of resize iterations.
      ADVANCE_PHASE_OR_RETURN(ctx);
      for_each_n(pol, countAt(0), gridVerts.Size(), ctx,
                 ComputeVerts({vertPos, index, vertKey, gridVerts.D(), grid,
                               sdf, level}));
      ADVANCE_PHASE_OR_RETURN(ctx);
      vertPos.resize(index[0]);
      break;
    }
  }

  Vec<ivec3> triVerts(gridVerts.Entries() * 12);  // worst case

  Vec<int> index(1, 0);
  for_each_n(pol, countAt(0), gridVerts.Size(), ctx,
             BuildTris({triVerts, index, gridVerts.D(), gridPow}));
  ADVANCE_PHASE_OR_RETURN(ctx);
  triVerts.resize(index[0]);

  {
    const int numVert = vertPos.size();
    Vec<int> vertNew2Old(numVert);
    sequence(vertNew2Old.begin(), vertNew2Old.end());
    stable_sort(vertNew2Old.begin(), vertNew2Old.end(),
                [&vertKey](const int a, const int b) {
                  return vertKey[a] < vertKey[b];
                });
    Vec<int> vertOld2New(numVert);
    Vec<vec3> sortedPos(numVert);
    for_each_n(pol, countAt(0), numVert,
               [&vertOld2New, &sortedPos, &vertNew2Old, &vertPos](const int i) {
                 vertOld2New[vertNew2Old[i]] = i;
                 sortedPos[i] = vertPos[vertNew2Old[i]];
               });
    vertPos = std::move(sortedPos);
    for_each_n(pol, countAt(0_uz), triVerts.size(),
               [&triVerts, &vertOld2New](const size_t t) {
                 const ivec3 tri(vertOld2New[triVerts[t][0]],
                                 vertOld2New[triVerts[t][1]],
                                 vertOld2New[triVerts[t][2]]);
                 const int first = tri[0] < tri[1] ? (tri[0] < tri[2] ? 0 : 2)
                                                   : (tri[1] < tri[2] ? 1 : 2);
                 triVerts[t] = ivec3(tri[first], tri[(first + 1) % 3],
                                     tri[(first + 2) % 3]);
               });
    stable_sort(triVerts.begin(), triVerts.end(),
                [](const ivec3& a, const ivec3& b) {
                  if (a[0] != b[0]) return a[0] < b[0];
                  if (a[1] != b[1]) return a[1] < b[1];
                  return a[2] < b[2];
                });
  }

  // Finalize, lumped as one phase. (This sequence differs from the
  // Manifold(MeshGL) ingest pipeline; do not route through that.) SortGeometry
  // is the heavy step, so it takes ctx for cancel responsiveness like the
  // sibling ops; its contract then requires a cancel check before its
  // partial-on-cancel output feeds an unconditional consumer.
  CreateHalfedges(triVerts);
  CleanupTopology();
  RemoveUnreferencedVerts();
  CalculateBBox();
  SortGeometry(ctx);
  if (IsCancelled(ctx)) {
    MakeEmpty(Error::Cancelled);
    return;
  }
  SetFaceAndVertNormals();
  InitializeOriginal();
  ADVANCE_PHASE_OR_RETURN(ctx);
}
}  // namespace manifold
