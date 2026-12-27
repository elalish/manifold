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

// Store both shifted grids in each tile. Skip tiles whose entire
// neighborhood lies on one side of the level.
class SparseSamples {
 public:
  explicit SparseSamples(ivec3 gridSize)
      : gridSize_(gridSize), dims_((gridSize + kTile) / kTile) {}

  bool Classify(ExecutionPolicy pol, const LevelSetRangeQuery& range,
                const std::function<double(vec3)>& sdf, double level,
                const Box& bounds, vec3 spacing, uint64_t denseSize,
                ExecutionContext::Impl* ctx) {
    if (!range) return false;

    const uint64_t tileCount =
        static_cast<uint64_t>(dims_.x) * dims_.y * dims_.z;
    if (tileCount > std::numeric_limits<size_t>::max() / sizeof(size_t))
      return false;
    tiles_.resize(static_cast<size_t>(tileCount), 0);
    ClassifyBox(pol, range, sdf, level, bounds, spacing, ivec3(0), dims_, ctx);
    if (IsCancelled(ctx)) return false;

    size_t slots = 0;
    size_t skipped = 0;
    for (size_t& tile : tiles_) {
      if (tile == kSkipped) {
        ++skipped;
      } else {
        tile = slots++;
      }
    }
    // Fall back to dense sampling if no tiles can be skipped or if
    // the tile index and remaining samples would use as much memory.
    const uint64_t valueCount = static_cast<uint64_t>(slots) * kValues;
    if (skipped == 0 ||
        valueCount > std::numeric_limits<size_t>::max() / sizeof(double) ||
        tileCount * sizeof(size_t) + valueCount * sizeof(double) >=
            denseSize * sizeof(double)) {
      tiles_ = Vec<size_t>();
      return false;
    }
    values_.resize_nofill(static_cast<size_t>(valueCount));
    return true;
  }

  void Sample(ExecutionPolicy pol, const std::function<double(vec3)>& sdf,
              vec3 origin, vec3 spacing, double level,
              ExecutionContext::Impl* ctx) {
    ForEachPoint(pol, ctx, [&](size_t slot, ivec4 p) {
      const int dist = BoundDist(p, gridSize_);
      values_[slot] =
          dist < 0
              ? 0.0
              : ClampToBounds(sdf(Position(p, origin, spacing)) - level, dist);
    });
  }

  size_t Size() const { return values_.size(); }

  double Read(ivec4 p, double from = 0.0) const {
    if (BoundDist(p, gridSize_) < 0) return 0.0;
    const size_t tile = tiles_[Index(ivec3(p) / kTile)];
    // Only a neighbor can be skipped. The expanded query covered both
    // ends of this edge, so it cannot cross the surface.
    if (tile == kSkipped) return from;
    return values_[tile * kValues + Offset(p)];
  }

  template <typename F>
  void ForEachPoint(ExecutionPolicy pol, ExecutionContext::Impl* ctx,
                    F f) const {
    for_each_n(pol, countAt(0_uz), tiles_.size(), ctx, [&](size_t i) {
      const size_t tile = tiles_[i];
      if (tile == kSkipped || IsCancelled(ctx)) return;
      const int tileZ = i % dims_.z;
      i /= dims_.z;
      const ivec3 begin = ivec3(i / dims_.y, i % dims_.y, tileZ) * kTile;
      const ivec3 end = la::min(begin + kTile, gridSize_ + 1);
      for (int x = begin.x; x < end.x; ++x)
        for (int y = begin.y; y < end.y; ++y)
          for (int z = begin.z; z < end.z; ++z)
            for (int shift : {0, 1}) {
              const ivec4 p(x, y, z, shift);
              f(tile * kValues + Offset(p), p);
            }
    });
  }

 private:
  static constexpr int kTile = 4;
  static constexpr size_t kValues = 2 * kTile * kTile * kTile;
  static constexpr size_t kSkipped = std::numeric_limits<size_t>::max();

  ivec3 gridSize_;
  ivec3 dims_;
  Vec<size_t> tiles_;
  Vec<double> values_;

  size_t Index(ivec3 tile) const {
    return (static_cast<size_t>(tile.x) * dims_.y + tile.y) * dims_.z + tile.z;
  }

  static size_t Offset(ivec4 p) {
    return (((p.x % kTile) * kTile + p.y % kTile) * kTile + p.z % kTile) * 2 +
           p.w;
  }

  void ClassifyBox(ExecutionPolicy pol, const LevelSetRangeQuery& range,
                   const std::function<double(vec3)>& sdf, double level,
                   const Box& bounds, vec3 spacing, ivec3 lo, ivec3 end,
                   ExecutionContext::Impl* ctx) {
    if (IsCancelled(ctx)) return;
    // Include the neighbors the mesher reads. Samples outside the bounds
    // are always nonpositive after clamping.
    const vec3 low = Position(ivec4(lo * kTile - 1, 0), bounds.min, spacing);
    const vec3 high = Position(ivec4(end * kTile, 1), bounds.min, spacing);
    const Box box(la::max(low, bounds.min), la::min(high, bounds.max));
    if (range(box)) {
      if (IsCancelled(ctx)) return;
      // The range query doesn't tell us which side of the level we're on.
      // If the field is above the level, clamping can create a crossing,
      // so keep the tiles that touch the cap or have neighbors on it.
      const ivec3 interiorEnd = (gridSize_ - 2) / kTile;
      const bool touchesCap =
          la::minelem(lo) == 0 || la::any(la::greater(end, interiorEnd));
      if (touchesCap && !(sdf(box.min) < level)) {
        lo = la::max(lo, ivec3(1));
        end = la::min(end, interiorEnd);
      }
      for (int x = lo.x; x < end.x; ++x)
        for (int y = lo.y; y < end.y; ++y)
          for (int z = lo.z; z < end.z; ++z)
            tiles_[Index(ivec3(x, y, z))] = kSkipped;
      return;
    }
    const ivec3 size = end - lo;
    if (la::maxelem(size) == 1) return;

    // Each child writes disjoint tiles. Keep small subtrees on the same
    // thread, using the grid sampling threshold in units of tiles.
    if (pol == ExecutionPolicy::Par) {
      const size_t tiles = static_cast<size_t>(size.x) * size.y * size.z;
      pol = autoPolicy(tiles, kSeqThreshold / kValues);
    }
    const ivec3 mid = lo + size / 2;
    for_each_n(pol, countAt(0), 8, ctx, [&](int i) {
      const ivec3 upper(i & 4, i & 2, i & 1);
      const ivec3 childLo = la::select(upper, mid, lo);
      const ivec3 childEnd = la::select(upper, end, mid);
      // An axis that is only one tile wide has no lower half.
      if (la::any(la::equal(childLo, childEnd))) return;
      ClassifyBox(pol, range, sdf, level, bounds, spacing, childLo, childEnd,
                  ctx);
    });
  }
};

// Samples the sdf, minus level, at every grid point, with one batchSdf call per
// chunk of them. Points outside the grid never reach batchSdf, and keep the
// value they have in voxels.
void SampleVoxels(
    ExecutionPolicy pol, VecView<double> voxels,
    const std::function<void(VecView<const vec3>, VecView<double>)>& batchSdf,
    double level, vec3 origin, vec3 spacing, ivec3 gridSize, ivec3 gridPow,
    ExecutionContext::Impl* ctx) {
  const uint64_t maxIndex = voxels.size();
  Vec<uint64_t> pointIndex(std::min(maxIndex, kBatchChunk));
  Vec<vec3> points(pointIndex.size());
  Vec<double> values(pointIndex.size());
  for (uint64_t start = 0; start < maxIndex; start += kBatchChunk) {
    if (IsCancelled(ctx)) return;
    const uint64_t end = std::min(maxIndex, start + kBatchChunk);
    const size_t numPoint =
        copy_if(pol, countAt(start), countAt(end), pointIndex.begin(),
                [gridSize, gridPow](uint64_t idx) {
                  return BoundDist(DecodeIndex(idx, gridPow) - kVoxelOffset,
                                   gridSize) >= 0;
                }) -
        pointIndex.begin();
    if (numPoint == 0) continue;
    for_each_n(
        pol, countAt(0_uz), numPoint,
        [&points, &values, &pointIndex, origin, spacing, gridPow](size_t i) {
          points[i] =
              Position(DecodeIndex(pointIndex[i], gridPow) - kVoxelOffset,
                       origin, spacing);
          values[i] = NAN;
        });
    batchSdf(VecView<const vec3>(points.data(), numPoint),
             VecView<double>(values.data(), numPoint));
    for_each_n(
        pol, countAt(0_uz), numPoint,
        [&voxels, &values, &pointIndex, level, gridSize, gridPow](size_t i) {
          const ivec4 gridIndex =
              DecodeIndex(pointIndex[i], gridPow) - kVoxelOffset;
          voxels[pointIndex[i]] =
              ClampToBounds(values[i] - level, BoundDist(gridIndex, gridSize));
        });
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
// evaluation at a time, so SolveSearches can run many of them in lockstep and
// share each callback.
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

// Runs every search in active to completion, calling batchSdf once per round
// for up to kBatchChunk of those not done yet, from this thread only.
void SolveSearches(
    ExecutionPolicy pol, std::vector<SurfaceSearch*> active, double level,
    const std::function<void(VecView<const vec3>, VecView<double>)>& batchSdf,
    ExecutionContext::Impl* ctx) {
  std::vector<vec3> points;
  std::vector<double> values;
  while (!active.empty()) {
    for (size_t start = 0; start < active.size(); start += kBatchChunk) {
      // The caller checks for a cancel after this returns.
      if (IsCancelled(ctx)) return;
      const size_t end = std::min<size_t>(active.size(), start + kBatchChunk);
      points.resize(end - start);
      for_each_n(pol, countAt(0_uz), points.size(),
                 [&points, &active, start](size_t i) {
                   points[i] = active[start + i]->Next();
                 });
      values.assign(points.size(), NAN);
      batchSdf(VecView<const vec3>(points.data(), points.size()),
               VecView<double>(values.data(), values.size()));
      for_each_n(pol, countAt(0_uz), points.size(),
                 [&points, &values, &active, start, level](size_t i) {
                   active[start + i]->Update(points[i], values[i] - level);
                 });
    }
    active.erase(std::remove_if(active.begin(), active.end(),
                                [](const SurfaceSearch* search) {
                                  return !search->Active();
                                }),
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

// What NearSurface() decides about one grid vert from the voxels alone: which
// of its edges cross the surface, whether it is kept, and whether its crossing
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
  const SparseSamples* sparse;
  const vec3 origin;
  const ivec3 gridSize;
  const ivec3 gridPow;
  const vec3 spacing;
  const double tol;

  double Read(ivec4 p, double from = 0.0) const {
    return sparse ? sparse->Read(p, from)
                  : voxels[EncodeIndex(p + kVoxelOffset, gridPow)];
  }

  // The distance at gridIndex, whose entry in the table, if any, is gridVert.
  double Distance(const GridVert& gridVert, ivec4 gridIndex,
                  double from) const {
    return std::isfinite(gridVert.distance) ? gridVert.distance
                                            : Read(gridIndex, from);
  }

  // Returns false when index lies outside the grid.
  bool Classify(uint64_t index, GridVertCandidate& candidate) const {
    const ivec4 gridIndex = DecodeIndex(index, gridPow);

    if (la::any(la::greater(ivec3(gridIndex), gridSize))) return false;

    candidate.index = index;
    GridVert& gridVert = candidate.gridVert;
    gridVert.distance = Read(gridIndex);

    bool keep = false;
    double vMax = 0;
    int closestNeighbor = -1;
    int opposedVerts = 0;
    for (int i = 0; i < 7; ++i) {
      const double val = Read(Neighbor(gridIndex, i), gridVert.distance);
      const double valOp = Read(Neighbor(gridIndex, i + 7), gridVert.distance);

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

// Gives each crossing edge of the grid vert in table slot idx a new vert at the
// interpolated crossing, unless the edge's far end has moved onto the surface.
// These seven edges are uniquely owned by this gridVert; any of them which
// intersect the surface create a vert.
void EdgeVerts(int idx, HashTableD<GridVert>& gridVerts,
               const NearSurfaceGrid& grid, VecView<int> vertIndex,
               VecView<uint64_t> vertKey, VecView<vec3> vertPos) {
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

    const double val =
        grid.Distance(neighbor, neighborIndex, gridVert.distance);
    if (gridVert.SameSide(val)) continue;

    if (neighbor.HasMoved()) {
      gridVert.edgeVerts[i] = neighbor.movedVert;
      continue;
    }

    const int vert = AtomicAdd(vertIndex[0], 1);
    vertKey[vert] = baseKey * 8 + i;
    gridVert.edgeVerts[i] = vert;
    const vec3 pos =
        SurfaceSearch(position, gridVert.distance,
                      Position(neighborIndex, grid.origin, grid.spacing), val,
                      grid.tol)
            .Result();
    vertPos[vert] = Bound(pos, grid.origin, grid.spacing, grid.gridSize);
  }
}

// Finds the grid verts near the surface and collapses those close enough to it.
// The verts that may be kept are counted first, so the table never fills and no
// sdf call is repeated. Returns false on a cancel.
bool NearSurface(
    ExecutionPolicy pol, const NearSurfaceGrid& grid, uint64_t numIndex,
    double level,
    const std::function<void(VecView<const vec3>, VecView<double>)>& batchSdf,
    ExecutionContext::Impl* ctx, HashTable<GridVert>& gridVerts,
    Vec<vec3>& vertPos, Vec<uint64_t>& vertKey, Vec<int>& index) {
  // Which grid verts are worth considering, from the voxels alone.
  std::vector<uint64_t> candidateIndex;
  auto isCandidate = [&](uint64_t i) {
    GridVertCandidate candidate;
    return grid.Classify(i, candidate) &&
           (candidate.keep || candidate.collapse);
  };
  if (grid.sparse) {
    // Keep the flags in the same compact layout as the samples.
    Vec<uint8_t> flags(grid.sparse->Size());
    grid.sparse->ForEachPoint(pol, ctx, [&](size_t slot, ivec4 p) {
      const uint64_t i = EncodeIndex(p, grid.gridPow);
      flags[slot] = i < numIndex && isCandidate(i);
    });
    if (IsCancelled(ctx)) return false;
    grid.sparse->ForEachPoint(
        ExecutionPolicy::Seq, ctx, [&](size_t slot, ivec4 p) {
          if (flags[slot])
            candidateIndex.push_back(EncodeIndex(p, grid.gridPow));
        });
  } else {
    Vec<uint8_t> flags(numIndex);
    for_each_n(pol, countAt(0_uz), numIndex, ctx,
               [&](uint64_t i) { flags[i] = isCandidate(i); });
    if (IsCancelled(ctx)) return false;
    for (uint64_t i = 0; i < numIndex; ++i) {
      if (flags[i]) candidateIndex.push_back(i);
    }
  }

  if (IsCancelled(ctx)) return false;
  const size_t numCandidate = candidateIndex.size();
  std::vector<GridVertCandidate> candidates(numCandidate);
  for_each_n(pol, countAt(0_uz), numCandidate,
             [&candidates, &candidateIndex, &grid](size_t i) {
               grid.Classify(candidateIndex[i], candidates[i]);
             });

  std::vector<SurfaceSearch*> active;
  for (GridVertCandidate& candidate : candidates) {
    if (candidate.collapse && candidate.search.Active())
      active.push_back(&candidate.search);
  }
  SolveSearches(pol, std::move(active), level, batchSdf, ctx);
  if (IsCancelled(ctx)) return false;

  // Full() needs more than half the table used, and each candidate uses at
  // most one entry.
  gridVerts = HashTable<GridVert>(std::max<size_t>(1, 2 * numCandidate));
  // Each kept grid vert makes one moved vert or up to 7 edge verts.
  vertPos = Vec<vec3>(std::max<size_t>(1, 7 * numCandidate));
  vertKey = Vec<uint64_t>(vertPos.size());
  index = Vec<int>(1, 0);
  VecView<vec3> vertPosView = vertPos;
  VecView<uint64_t> vertKeyView = vertKey;
  VecView<int> indexView = index;
  HashTableD<GridVert> table = gridVerts.D();
  for_each_n(pol, countAt(0_uz), numCandidate,
             [&candidates, &grid, &table, vertPosView, vertKeyView,
              indexView](size_t i) {
               GridVertCandidate& candidate = candidates[i];
               if (candidate.collapse) {
                 grid.Collapse(candidate, candidate.search.Result(),
                               vertPosView, indexView, vertKeyView);
               }
               if (candidate.keep)
                 table.Insert(candidate.index, candidate.gridVert);
             });
  return true;
}

// Places a vert on every crossing edge left. Returns false on a cancel.
bool ComputeVerts(
    ExecutionPolicy pol, const NearSurfaceGrid& grid, double level,
    const std::function<void(VecView<const vec3>, VecView<double>)>& batchSdf,
    ExecutionContext::Impl* ctx, HashTable<GridVert>& gridVerts,
    VecView<vec3> vertPos, VecView<uint64_t> vertKey, VecView<int> vertIndex) {
  HashTableD<GridVert> table = gridVerts.D();
  const int firstVert = vertIndex[0];
  for_each_n(pol, countAt(0), gridVerts.Size(), ctx,
             [&table, &grid, &vertPos, &vertKey, &vertIndex](int idx) {
               EdgeVerts(idx, table, grid, vertIndex, vertKey, vertPos);
             });
  if (IsCancelled(ctx)) return false;
  // Without a tolerance the interpolated positions above are the result.
  if (!std::isfinite(grid.tol)) return true;

  std::vector<SurfaceSearch> searches(vertIndex[0] - firstVert);
  for_each_n(pol, countAt(0_uz), searches.size(),
             [&searches, &table, &grid, &vertKey, firstVert](size_t i) {
               const uint64_t key = vertKey[firstVert + i];
               const ivec4 gridIndex = DecodeIndex(key / 8, grid.gridPow);
               const ivec4 neighborIndex = Neighbor(gridIndex, key % 8);
               const GridVert& neighbor =
                   table[EncodeIndex(neighborIndex, grid.gridPow)];
               const double distance = table[key / 8].distance;
               searches[i] = SurfaceSearch(
                   Position(gridIndex, grid.origin, grid.spacing), distance,
                   Position(neighborIndex, grid.origin, grid.spacing),
                   grid.Distance(neighbor, neighborIndex, distance), grid.tol);
             });
  std::vector<SurfaceSearch*> active;
  for (SurfaceSearch& search : searches) {
    if (search.Active()) active.push_back(&search);
  }
  SolveSearches(pol, std::move(active), level, batchSdf, ctx);
  if (IsCancelled(ctx)) return false;
  for_each_n(pol, countAt(0_uz), searches.size(),
             [&searches, &grid, &vertPos, firstVert](size_t i) {
               vertPos[firstVert + i] = Bound(searches[i].Result(), grid.origin,
                                              grid.spacing, grid.gridSize);
             });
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
 * LevelSet with an optional conservative range query to avoid sampling
 * regions that cannot intersect the surface.
 *
 * @param range Return true to skip a box only if all SDF values in it
 * are strictly above the requested level or all are strictly below it.
 * Return false if unsure or if the box touches the level. An empty callback
 * uses the ordinary LevelSet sampling path.
 * Skipping a box that intersects the surface can silently omit geometry.
 * If LevelSet detects inconsistent crossings, it returns an empty Manifold
 * with InvalidConstruction status.
 * When canParallel is true, both range and sdf may be called concurrently
 * and must be thread-safe. Set it to false to run both on the calling thread.
 *
 * The remaining parameters are the same as in the ordinary LevelSet.
 */
Manifold Manifold::LevelSet(std::function<double(vec3)> sdf,
                            LevelSetRangeQuery range, Box bounds,
                            double edgeLength, double level, double tolerance,
                            bool canParallel) {
  auto pImpl = std::make_shared<Impl>();
  pImpl->CreateLevelSet(std::move(sdf), bounds, edgeLength, level, tolerance,
                        canParallel, nullptr, nullptr, range);
  return Manifold(pImpl);
}

/**
 * The same as LevelSet(), but the sdf is evaluated on many points per call.
 * This is faster for bindings, where each call into the host language has a
 * cost. The result is identical to LevelSet() with the equivalent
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
    std::function<void(VecView<const vec3>, VecView<double>)> batchSdf,
    const LevelSetRangeQuery& range) {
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
  Vec<double> voxels;
  SparseSamples sparse(gridSize);
  const bool useSparse =
      sparse.Classify(pol, range, sdf, level, bounds, spacing, maxIndex, ctx);
  if (IsCancelled(ctx)) {
    MakeEmpty(Error::Cancelled);
    return;
  }
  // Per-chunk cancel only: a cancel cannot interrupt a single in-flight user
  // sdf evaluation, same granularity as the other eager ops.
  if (!batchSdf) {
    batchSdf = [&sdf, pol, ctx](VecView<const vec3> points,
                                VecView<double> values) {
      for_each_n(
          pol, countAt(0_uz), points.size(), ctx,
          [&sdf, points, &values](size_t i) { values[i] = sdf(points[i]); });
    };
  }
  if (useSparse) {
    sparse.Sample(pol, sdf, origin, spacing, level, ctx);
  } else {
    voxels = Vec<double>(maxIndex, 0.0);
    SampleVoxels(pol, voxels, batchSdf, level, origin, spacing, gridSize,
                 gridPow, ctx);
  }
  ADVANCE_PHASE_OR_RETURN(ctx);

  const NearSurfaceGrid grid{voxels,   useSparse ? &sparse : nullptr,
                             origin,   gridSize,
                             gridPow,  spacing,
                             tolerance};
  const uint64_t numIndex = EncodeIndex(ivec4(gridSize, 1), gridPow);
  HashTable<GridVert> gridVerts(1);
  Vec<uint64_t> vertKey;
  Vec<int> numVerts;
  if (!NearSurface(pol, grid, numIndex, level, batchSdf, ctx, gridVerts,
                   vertPos, vertKey, numVerts)) {
    MakeEmpty(Error::Cancelled);
    return;
  }
  ADVANCE_PHASE_OR_RETURN(ctx);
  if (!ComputeVerts(pol, grid, level, batchSdf, ctx, gridVerts, vertPos,
                    vertKey, numVerts)) {
    MakeEmpty(Error::Cancelled);
    return;
  }
  ADVANCE_PHASE_OR_RETURN(ctx);
  vertPos.resize(numVerts[0]);

  Vec<ivec3> triVerts(gridVerts.Entries() * 12);  // worst case

  Vec<int> index(1, 0);
  for_each_n(pol, countAt(0), gridVerts.Size(), ctx,
             BuildTris({triVerts, index, gridVerts.D(), gridPow}));
  ADVANCE_PHASE_OR_RETURN(ctx);
  triVerts.resize(index[0]);

  // A bad range query can skip a crossing and leave a triangle without
  // an edge vertex. Check before using its index in vertOld2New.
  if (useSparse &&
      !all_of(triVerts.begin(), triVerts.end(),
              [](const ivec3& tri) { return la::minelem(tri) >= 0; })) {
    MakeEmpty(Error::InvalidConstruction);
    return;
  }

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
  // Missing triangles can also leave unpaired edges even with valid indices.
  if (useSparse && !IsManifold()) {
    MakeEmpty(Error::InvalidConstruction);
    return;
  }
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
