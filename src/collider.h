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
#include <cmath>

#include "execution_impl.h"
#include "manifold/common.h"
#include "parallel.h"
#include "utils.h"
#include "vec.h"

#ifdef MANIFOLD_MSVC
#include <intrin.h>
#endif

#if (MANIFOLD_PAR == 1)
#include <tbb/combinable.h>
#endif

namespace manifold {

namespace collider_internal {
// Adjustable parameters
constexpr int kInitialLength = 128;
constexpr int kLengthMultiple = 4;
constexpr int kSequentialThreshold = 512;
// Fundamental constants
constexpr int kRoot = 1;

#ifdef MANIFOLD_MSVC

#ifndef _WINDEF_
using DWORD = unsigned long;
#endif

uint32_t inline ctz(uint32_t value) {
  DWORD trailing_zero = 0;

  if (_BitScanForward(&trailing_zero, value)) {
    return trailing_zero;
  } else {
    // This is undefined, I better choose 32 than 0
    return 32;
  }
}

uint32_t inline clz(uint32_t value) {
  DWORD leading_zero = 0;

  if (_BitScanReverse(&leading_zero, value)) {
    return 31 - leading_zero;
  } else {
    // Same remarks as above
    return 32;
  }
}
#endif

constexpr inline bool IsLeaf(int node) { return node % 2 == 0; }
constexpr inline bool IsInternal(int node) { return node % 2 == 1; }
constexpr inline int Node2Internal(int node) { return (node - 1) / 2; }
constexpr inline int Internal2Node(int internal) { return internal * 2 + 1; }
constexpr inline int Node2Leaf(int node) { return node / 2; }
constexpr inline int Leaf2Node(int leaf) { return leaf * 2; }

// A segment query keeps the same coarse bounds as a box query, then rejects
// nodes that the segment cannot reach. In particular, a diagonal segment's
// box can cover an entire mesh even though the segment crosses only a few
// faces. The padding preserves the caller's tolerance at grazing hits.
struct SegmentQuery {
  Box bounds;
  vec3 origin;
  vec3 direction;
  double padding;

  bool DoesOverlap(const Box& box) const {
    if (!box.DoesOverlap(bounds)) return false;
    double enter = 0.0;
    double exit = 1.0;
    for (const int axis : {0, 1, 2}) {
      const double low = box.min[axis] - padding;
      const double high = box.max[axis] + padding;
      if (direction[axis] == 0.0) {
        if (origin[axis] < low || origin[axis] > high) return false;
      } else {
        double tNear = (low - origin[axis]) / direction[axis];
        double tFar = (high - origin[axis]) / direction[axis];
        if (tNear > tFar) std::swap(tNear, tFar);
        if (!std::isfinite(tNear) || !std::isfinite(tFar)) continue;
        // Outward rounding covers the coordinate and direction subtractions
        // and division. Padding the box alone is insufficient for a very
        // distant origin: that padding can disappear in low - origin.
        constexpr double roundoff = 4 * std::numeric_limits<double>::epsilon();
        const double inf = std::numeric_limits<double>::infinity();
        tNear = std::nextafter(tNear - std::abs(tNear) * roundoff, -inf);
        tFar = std::nextafter(tFar + std::abs(tFar) * roundoff, inf);
        enter = std::max(enter, tNear);
        exit = std::min(exit, tFar);
        if (enter > exit) return false;
      }
    }
    return true;
  }
};

inline bool Overlaps(const Box& box, const Box& query) {
  return box.DoesOverlap(query);
}

inline bool Overlaps(const Box& box, const vec3& query) {
  return box.DoesOverlap(query);
}

inline bool Overlaps(const Box& box, const SegmentQuery& query) {
  return query.DoesOverlap(box);
}

struct CreateRadixTree {
  VecView<int> nodeParent_;
  VecView<std::pair<int, int>> internalChildren_;
  const VecView<const uint32_t> leafMorton_;

  int PrefixLength(uint32_t a, uint32_t b) const {
// count-leading-zeros is used to find the number of identical highest-order
// bits
#ifdef MANIFOLD_MSVC
    // return __lzcnt(a ^ b);
    return clz(a ^ b);
#else
    const uint32_t different = a ^ b;
    return different ? __builtin_clz(different) : 32;
#endif
  }

  int PrefixLength(int i, int j) const {
    if (j < 0 || j >= static_cast<int>(leafMorton_.size())) {
      return -1;
    } else {
      int out;
      if (leafMorton_[i] == leafMorton_[j])
        // use index to disambiguate
        out = 32 +
              PrefixLength(static_cast<uint32_t>(i), static_cast<uint32_t>(j));
      else
        out = PrefixLength(leafMorton_[i], leafMorton_[j]);
      return out;
    }
  }

  int RangeEnd(int i) const {
    // Determine direction of range (+1 or -1)
    int dir = PrefixLength(i, i + 1) - PrefixLength(i, i - 1);
    dir = (dir > 0) - (dir < 0);
    // Compute conservative range length with exponential increase
    int commonPrefix = PrefixLength(i, i - dir);
    int max_length = kInitialLength;
    while (PrefixLength(i, i + dir * max_length) > commonPrefix)
      max_length *= kLengthMultiple;
    // Compute precise range length with binary search
    int length = 0;
    for (int step = max_length / 2; step > 0; step /= 2) {
      if (PrefixLength(i, i + dir * (length + step)) > commonPrefix)
        length += step;
    }
    return i + dir * length;
  }

  int FindSplit(int first, int last) const {
    int commonPrefix = PrefixLength(first, last);
    // Find the furthest object that shares more than commonPrefix bits with the
    // first one, using binary search.
    int split = first;
    int step = last - first;
    do {
      step = (step + 1) >> 1;  // divide by 2, rounding up
      int newSplit = split + step;
      if (newSplit < last) {
        int splitPrefix = PrefixLength(first, newSplit);
        if (splitPrefix > commonPrefix) split = newSplit;
      }
    } while (step > 1);
    return split;
  }

  void operator()(int internal) {
    int first = internal;
    // Find the range of objects with a common prefix
    int last = RangeEnd(first);
    if (first > last) std::swap(first, last);
    // Determine where the next-highest difference occurs
    int split = FindSplit(first, last);
    int child1 = split == first ? Leaf2Node(split) : Internal2Node(split);
    ++split;
    int child2 = split == last ? Leaf2Node(split) : Internal2Node(split);
    // Record parent_child relationships.
    internalChildren_[internal].first = child1;
    internalChildren_[internal].second = child2;
    int node = Internal2Node(internal);
    nodeParent_[child1] = node;
    nodeParent_[child2] = node;
  }
};

template <typename F, const bool selfCollision, typename Recorder>
struct FindCollision {
  F& f;
  VecView<const Box> nodeBBox_;
  VecView<const std::pair<int, int>> internalChildren_;
  Recorder& recorder;

  using Local = typename Recorder::Local;

  inline int RecordCollision(std::invoke_result_t<F, const int> query, int node,
                             const int queryIdx, Local& local) {
    auto box = nodeBBox_[node];
    const bool overlaps = Overlaps(box, query);
    if (overlaps && IsLeaf(node)) {
      int leafIdx = Node2Leaf(node);
      if (!selfCollision || leafIdx != queryIdx) {
        recorder.record(queryIdx, leafIdx, local);
      }
    }
    return overlaps && IsInternal(node);  // Should traverse into node
  }

  void operator()(const int queryIdx) {
    auto query = f(queryIdx);

    // early exit for empty boxes
    if constexpr (std::is_same_v<std::remove_cv_t<decltype(query)>, Box>) {
      if (query.min.x == std::numeric_limits<double>::infinity()) return;
    }

    // stack cannot overflow because radix tree has max depth 30 (Morton code) +
    // 32 (index).
    int stack[64];
    int top = -1;
    // Depth-first search
    int node = kRoot;
    Local& local = recorder.local();
    if (internalChildren_.empty()) {
      RecordCollision(query, Leaf2Node(0), queryIdx, local);
      return;
    }
    while (1) {
      int internal = Node2Internal(node);
      int child1 = internalChildren_[internal].first;
      int child2 = internalChildren_[internal].second;

      int traverse1 = RecordCollision(query, child1, queryIdx, local);
      int traverse2 = RecordCollision(query, child2, queryIdx, local);

      if (!traverse1 && !traverse2) {
        if (top < 0) break;   // done
        node = stack[top--];  // get a saved node
      } else {
        node = traverse1 ? child1 : child2;  // go here next
        if (traverse1 && traverse2) {
          stack[++top] = child2;  // save the other for later
        }
      }
    }
  }
};

struct BuildInternalBoxes {
  VecView<Box> nodeBBox_;
  VecView<int> counter_;
  const VecView<int> nodeParent_;
  const VecView<std::pair<int, int>> internalChildren_;

  void operator()(int leaf) {
    int node = Leaf2Node(leaf);
    do {
      node = nodeParent_[node];
      int internal = Node2Internal(node);
      if (AtomicAdd(counter_[internal], 1) == 0) return;
      nodeBBox_[node] = nodeBBox_[internalChildren_[internal].first].Union(
          nodeBBox_[internalChildren_[internal].second]);
    } while (node != kRoot);
  }
};

constexpr inline uint32_t SpreadBits3(uint32_t v) {
  v = 0xFF0000FFu & (v * 0x00010001u);
  v = 0x0F00F00Fu & (v * 0x00000101u);
  v = 0xC30C30C3u & (v * 0x00000011u);
  v = 0x49249249u & (v * 0x00000005u);
  return v;
}
}  // namespace collider_internal

template <typename F>
struct SimpleRecorder {
  using Local = F;
  F& f;

  inline void record(int queryIdx, int leafIdx, F& f) const {
    f(queryIdx, leafIdx);
  }
  Local& local() { return f; }
};

template <typename F>
inline SimpleRecorder<F> MakeSimpleRecorder(F& f) {
  return SimpleRecorder<F>{f};
}

/** @ingroup Private */
class Collider {
 public:
  Collider() {};

  Collider(const VecView<const Box>& leafBB,
           const VecView<const uint32_t>& leafMorton) {
    ZoneScoped;
    DEBUG_ASSERT(leafBB.size() == leafMorton.size(), userErr,
                 "vectors must be the same length");
    if (leafBB.size() == 0) return;
    int num_nodes = 2 * leafBB.size() - 1;
    // assign and allocate members
    nodeBBox_.resize_nofill(num_nodes);
    nodeParent_.resize(num_nodes, -1);
    internalChildren_.resize(leafBB.size() - 1, std::make_pair(-1, -1));
    // organize tree
    for_each_n(autoPolicy(NumInternal(), 1e4), countAt(0), NumInternal(),
               collider_internal::CreateRadixTree(
                   {nodeParent_, internalChildren_, leafMorton}));
    UpdateBoxes(leafBB);
  }

  Box GetBoundingBox() const {
    if (nodeBBox_.empty()) return Box();
    if (internalChildren_.empty()) return nodeBBox_[0];
    return nodeBBox_[collider_internal::Internal2Node(0)];
  }

  Box GetLeafBox(int leaf) const {
    return nodeBBox_[collider_internal::Leaf2Node(leaf)];
  }

  void UpdateBoxes(const VecView<const Box>& leafBB) {
    ZoneScoped;
    DEBUG_ASSERT(leafBB.size() == NumLeaves(), userErr,
                 "must have the same number of updated boxes as original");
    // The tree topology stays shared with any copies; only the boxes change.
    nodeBBox_.MakeUnique();
    // copy in leaf node Boxes
    auto leaves = StridedRange(nodeBBox_.begin(), nodeBBox_.end(), 2);
    copy(leafBB.cbegin(), leafBB.cend(), leaves.begin());
    // A single leaf is already the root and has no parent box to update.
    if (internalChildren_.empty()) return;
    // create global counters
    Vec<int> counter(NumInternal(), 0);
    // kernel over leaves to save internal Boxes
    for_each_n(autoPolicy(NumInternal(), 1e3), countAt(0), NumLeaves(),
               collider_internal::BuildInternalBoxes(
                   {nodeBBox_, counter, nodeParent_, internalChildren_}));
  }

  void Transform(const mat3x4& transform) {
    ZoneScoped;
    DEBUG_ASSERT(IsAxisAligned(transform), userErr,
                 "transform must be axis-aligned");
    nodeBBox_.MakeUnique();
    for_each(autoPolicy(nodeBBox_.size()), countAt(0_uz),
             countAt(nodeBBox_.size()), [&transform, this](size_t i) {
               nodeBBox_[i] = nodeBBox_[i].Transform(transform);
             });
  }

  template <const bool selfCollision = false, typename F, typename Recorder>
  void Collisions(Recorder& recorder, F f, int n, bool parallel = true,
                  ExecutionContext::Impl* ctx = nullptr) const {
    ZoneScoped;
    using collider_internal::FindCollision;
    if (nodeBBox_.empty()) return;
    for_each_n(parallel ? autoPolicy(n, collider_internal::kSequentialThreshold)
                        : ExecutionPolicy::Seq,
               countAt(0), n, ctx,
               FindCollision<decltype(f), selfCollision, Recorder>{
                   f, nodeBBox_, internalChildren_, recorder});
  }

  // This function iterates over queriesIn and calls recorder.record(queryIdx,
  // leafIdx, local) for each collision it found.
  // If selfCollisionl is true, it will skip the case where queryIdx == leafIdx.
  // The recorder should provide a local() method that returns a Recorder::Local
  // type, representing thread local storage. By default, recorder.record can
  // run in parallel and the thread local storage can be combined at the end.
  // If parallel is false, the function will run in sequential mode.
  //
  // If thread local storage is not needed, use SimpleRecorder.
  template <const bool selfCollision = false, typename T, typename Recorder>
  void Collisions(Recorder& recorder, const VecView<const T>& queriesIn,
                  bool parallel = true,
                  ExecutionContext::Impl* ctx = nullptr) const {
    auto f = [queriesIn](const int i) { return queriesIn[i]; };
    Collisions<selfCollision>(recorder, f, queriesIn.size(), parallel, ctx);
  }

  // record updates bestSquared with the closest leaf seen so far.
  template <typename Record>
  void Nearest(vec3 point, double& bestSquared, Record record) const {
    using namespace collider_internal;
    if (nodeBBox_.empty()) return;
    const auto boundSquared = [&](int node) {
      const Box& box = nodeBBox_[node];
      const vec3 d =
          la::max(vec3(0.0), la::max(box.min - point, point - box.max));
      return la::length2(d);
    };

    struct Entry {
      int node;
      double distanceSquared;
    };
    const int root = internalChildren_.empty() ? Leaf2Node(0) : kRoot;
    // At most one deferred sibling per level of the 62-bit radix tree.
    Entry stack[64] = {{root, boundSquared(root)}};
    int size = 1;
    while (size > 0 && bestSquared > 0.0) {
      const Entry entry = stack[--size];
      if (entry.distanceSquared >= bestSquared) continue;
      if (IsLeaf(entry.node)) {
        record(Node2Leaf(entry.node));
        continue;
      }
      const auto [left, right] = internalChildren_[Node2Internal(entry.node)];
      Entry nearer = {left, boundSquared(left)};
      Entry farther = {right, boundSquared(right)};
      if (farther.distanceSquared < nearer.distanceSquared)
        std::swap(nearer, farther);
      if (farther.distanceSquared < bestSquared) stack[size++] = farther;
      if (nearer.distanceSquared < bestSquared) stack[size++] = nearer;
    }
  }

  static uint32_t MortonCode(vec3 position, Box bBox) {
    using collider_internal::SpreadBits3;
    vec3 xyz = (position - bBox.min) / (bBox.max - bBox.min);
    xyz = la::min(vec3(1023.0), la::max(vec3(0.0), 1024.0 * xyz));
    uint32_t x = SpreadBits3(static_cast<uint32_t>(xyz.x));
    uint32_t y = SpreadBits3(static_cast<uint32_t>(xyz.y));
    uint32_t z = SpreadBits3(static_cast<uint32_t>(xyz.z));
    return x * 4 + y * 2 + z;
  }

  static bool IsAxisAligned(const mat3x4& transform) {
    for (int row : {0, 1, 2}) {
      int count = 0;
      for (int col : {0, 1, 2}) {
        if (transform[col][row] == 0.0) ++count;
      }
      if (count != 2) return false;
    }
    return true;
  }

 private:
  // Shared on copy, since Impl copies usually keep or rebuild the collider.
  // UpdateBoxes and Transform detach nodeBBox_ before writing.
  SharedVec<Box> nodeBBox_;
  SharedVec<int> nodeParent_;
  // even nodes are leaves, odd nodes are internal, root is 1
  SharedVec<std::pair<int, int>> internalChildren_;

  size_t NumInternal() const { return internalChildren_.size(); };
  size_t NumLeaves() const {
    return nodeBBox_.empty() ? 0 : (NumInternal() + 1);
  };
};

}  // namespace manifold
