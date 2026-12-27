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
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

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

constexpr inline int Node2Internal(int node) { return (node - 1) / 2; }
constexpr inline int Internal2Node(int internal) { return internal * 2 + 1; }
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

struct InternalNode {
  Box childBox[2];
  // Internal children use their index. Leaves use the bitwise complement.
  int child[2];
};

struct CreateRadixTree {
  VecView<int> nodeParent_;
  VecView<InternalNode> internalNodes_;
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
    const bool isLeaf1 = (split == first);
    int child1 = isLeaf1 ? Leaf2Node(split) : Internal2Node(split);
    internalNodes_[internal].child[0] = isLeaf1 ? ~split : split;
    ++split;
    const bool isLeaf2 = (split == last);
    int child2 = isLeaf2 ? Leaf2Node(split) : Internal2Node(split);
    internalNodes_[internal].child[1] = isLeaf2 ? ~split : split;
    int node = Internal2Node(internal);
    nodeParent_[child1] = node;
    nodeParent_[child2] = node;
  }
};

template <typename F, const bool selfCollision, typename Recorder>
struct FindCollision {
  F& f;
  VecView<const InternalNode> internalNodes_;
  Box rootBox_;
  Recorder& recorder;

  using Local = typename Recorder::Local;

  void operator()(const int queryIdx) {
    // A reference lets the recorder shrink the query during the search.
    const auto& query = f(queryIdx);

    if constexpr (std::is_same_v<decltype(query), const Box&>) {
      if (query.min.x == std::numeric_limits<double>::infinity()) return;
    }

    // At most 62 levels from 30 Morton bits and 32 index bits.
    int stack[64];
    int top = -1;
    int internal = 0;
    Local& local = recorder.local();
    if (internalNodes_.empty()) {
      if (Overlaps(rootBox_, query) && (!selfCollision || queryIdx != 0)) {
        recorder.record(queryIdx, 0, local);
      }
      return;
    }
    while (1) {
      const InternalNode& n = internalNodes_[internal];
      const int c0 = n.child[0];
      const int c1 = n.child[1];
      const bool hit0 = Overlaps(n.childBox[0], query);
      const bool hit1 = Overlaps(n.childBox[1], query);

      bool trav0 = false;
      if (hit0) {
        if (c0 < 0) {
          const int leafIdx = ~c0;
          if (!selfCollision || leafIdx != queryIdx) {
            recorder.record(queryIdx, leafIdx, local);
          }
        } else {
          trav0 = true;
        }
      }

      bool trav1 = false;
      if (hit1) {
        if (c1 < 0) {
          const int leafIdx = ~c1;
          if (!selfCollision || leafIdx != queryIdx) {
            recorder.record(queryIdx, leafIdx, local);
          }
        } else {
          trav1 = true;
        }
      }

      if (!trav0 && !trav1) {
        if (top < 0) break;
        internal = stack[top--];
      } else {
        internal = trav0 ? c0 : c1;
        if (trav0 && trav1) {
          stack[++top] = c1;
        }
      }
    }
  }
};

struct BuildInternalBoxes {
  VecView<InternalNode> internalNodes_;
  VecView<int> counter_;
  const VecView<const int> nodeParent_;
  const VecView<const Box> leafBB_;
  Box* rootBox_;

  void operator()(int leaf) {
    int node = Leaf2Node(leaf);
    int encoded = ~leaf;
    Box box = leafBB_[leaf];
    do {
      const int parentNode = nodeParent_[node];
      const int internal = Node2Internal(parentNode);
      InternalNode& n = internalNodes_[internal];
      n.childBox[n.child[1] == encoded] = box;
      if (AtomicAdd(counter_[internal], 1) == 0) return;
      box = n.childBox[0].Union(n.childBox[1]);
      node = parentNode;
      encoded = internal;
    } while (node != kRoot);
    *rootBox_ = box;
  }
};

constexpr inline uint32_t SpreadBits3(uint32_t v) {
  v = 0xFF0000FFu & (v * 0x00010001u);
  v = 0x0F00F00Fu & (v * 0x00000101u);
  v = 0xC30C30C3u & (v * 0x00000011u);
  v = 0x49249249u & (v * 0x00000005u);
  return v;
}

// Stable LSD radix sort (11-11-10 bits) ordering `order` by ascending uint32_t
// `keys[idx]`. Matches `std::stable_sort` identically for any initial `order`.
template <typename OrderVec, typename KeyVec>
inline void RadixSortIndicesByKey(OrderVec& order, const KeyVec& keys) {
  const size_t n = order.size();
  if (n < 128) {
    std::stable_sort(order.begin(), order.end(),
                     [&keys](int a, int b) { return keys[a] < keys[b]; });
    return;
  }
  constexpr size_t kB0 = 2048;
  constexpr size_t kB1 = 2048;
  constexpr size_t kB2 = 1024;
  // Allocate counts on the heap so caller stacks stay small.
  std::vector<uint32_t> counts(kB0 + kB1 + kB2, 0);
  uint32_t* const c0 = counts.data();
  uint32_t* const c1 = c0 + kB0;
  uint32_t* const c2 = c1 + kB1;
  bool sorted = true;
  uint32_t prev = keys[order[0]];
  for (size_t i = 0; i < n; ++i) {
    const uint32_t k = keys[order[i]];
    if (k < prev) sorted = false;
    prev = k;
    c0[k & 0x7FFu]++;
    c1[(k >> 11) & 0x7FFu]++;
    c2[k >> 22]++;
  }
  if (sorted) return;

  auto runPass = [&](uint32_t* c, size_t numBuckets, int shift, uint32_t mask,
                     int*& src, int*& dst) {
    uint32_t sum = 0;
    for (size_t b = 0; b < numBuckets; ++b) {
      if (c[b] == n) return;
      const uint32_t cnt = c[b];
      c[b] = sum;
      sum += cnt;
    }
    for (size_t i = 0; i < n; ++i) {
      const int idx = src[i];
      dst[c[(keys[idx] >> shift) & mask]++] = idx;
    }
    std::swap(src, dst);
  };

  std::vector<int> tmp(n);
  int* src = order.data();
  int* dst = tmp.data();
  runPass(c0, kB0, 0, 0x7FFu, src, dst);
  runPass(c1, kB1, 11, 0x7FFu, src, dst);
  runPass(c2, kB2, 22, 0x3FFu, src, dst);
  if (src != order.data()) {
    std::copy(tmp.begin(), tmp.end(), order.begin());
  }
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
    nodeParent_.resize(num_nodes, -1);
    internalNodes_.resize_nofill(leafBB.size() - 1);
    for_each_n(autoPolicy(NumInternal(), 1e4), countAt(0), NumInternal(),
               collider_internal::CreateRadixTree(
                   {nodeParent_, internalNodes_, leafMorton}));
    UpdateBoxes(leafBB);
  }

  Box GetBoundingBox() const { return rootBox_; }

  Box GetLeafBox(int leaf) const {
    if (internalNodes_.empty()) return rootBox_;
    const int leafNode = collider_internal::Leaf2Node(leaf);
    const int p = collider_internal::Node2Internal(nodeParent_[leafNode]);
    const auto& n = internalNodes_[p];
    return n.childBox[n.child[1] == ~leaf];
  }

  void UpdateBoxes(const VecView<const Box>& leafBB) {
    ZoneScoped;
    DEBUG_ASSERT(leafBB.size() == NumLeaves(), userErr,
                 "must have the same number of updated boxes as original");
    if (nodeParent_.empty()) return;
    if (internalNodes_.empty()) {
      rootBox_ = leafBB[0];
      return;
    }
    internalNodes_.MakeUnique();
    Vec<int> counter(NumInternal(), 0);
    for_each_n(autoPolicy(NumInternal(), 1e3), countAt(0), NumLeaves(),
               collider_internal::BuildInternalBoxes(
                   {internalNodes_, counter, nodeParent_, leafBB, &rootBox_}));
  }

  // Expands the bounds of a leaf and its ancestors to include box.
  void ExpandLeaf(int leaf, const Box& box) {
    using namespace collider_internal;
    rootBox_ = rootBox_.Union(box);
    if (internalNodes_.empty()) return;
    internalNodes_.MakeUnique();
    int node = Leaf2Node(leaf);
    int encoded = ~leaf;
    do {
      node = nodeParent_[node];
      const int internal = Node2Internal(node);
      InternalNode& n = internalNodes_[internal];
      Box& childBox = n.childBox[n.child[1] == encoded];
      if (childBox.Contains(box)) return;
      childBox = childBox.Union(box);
      encoded = internal;
    } while (node != kRoot);
  }

  void Transform(const mat3x4& transform) {
    ZoneScoped;
    DEBUG_ASSERT(IsAxisAligned(transform), userErr,
                 "transform must be axis-aligned");
    if (nodeParent_.empty()) return;
    rootBox_ = rootBox_.Transform(transform);
    if (internalNodes_.empty()) return;
    internalNodes_.MakeUnique();
    for_each(autoPolicy(internalNodes_.size()), countAt(0_uz),
             countAt(internalNodes_.size()), [&transform, this](size_t i) {
               internalNodes_[i].childBox[0] =
                   internalNodes_[i].childBox[0].Transform(transform);
               internalNodes_[i].childBox[1] =
                   internalNodes_[i].childBox[1].Transform(transform);
             });
  }

  template <const bool selfCollision = false, typename F, typename Recorder>
  void Collisions(Recorder& recorder, F f, int n, bool parallel = true,
                  ExecutionContext::Impl* ctx = nullptr) const {
    ZoneScoped;
    using collider_internal::FindCollision;
    if (nodeParent_.empty()) return;
    for_each_n(parallel ? autoPolicy(n, collider_internal::kSequentialThreshold)
                        : ExecutionPolicy::Seq,
               countAt(0), n, ctx,
               FindCollision<decltype(f), selfCollision, Recorder>{
                   f, internalNodes_, rootBox_, recorder});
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
    if (nodeParent_.empty()) return;
    const auto boundSquared = [&](const Box& box) {
      const vec3 d =
          la::max(vec3(0.0), la::max(box.min - point, point - box.max));
      return la::length2(d);
    };

    struct Entry {
      int node;
      double distanceSquared;
    };
    const int root = internalNodes_.empty() ? ~0 : 0;
    // At most one deferred sibling per level of the 62-bit radix tree.
    Entry stack[64] = {{root, boundSquared(rootBox_)}};
    int size = 1;
    while (size > 0 && bestSquared > 0.0) {
      const Entry entry = stack[--size];
      if (entry.distanceSquared >= bestSquared) continue;
      if (entry.node < 0) {
        record(~entry.node);
        continue;
      }
      const auto& node = internalNodes_[entry.node];
      Entry nearer = {node.child[0], boundSquared(node.childBox[0])};
      Entry farther = {node.child[1], boundSquared(node.childBox[1])};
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
  SharedVec<collider_internal::InternalNode> internalNodes_;
  SharedVec<int> nodeParent_;
  Box rootBox_;

  size_t NumInternal() const { return internalNodes_.size(); };
  size_t NumLeaves() const {
    return nodeParent_.empty() ? 0 : (NumInternal() + 1);
  };
};

}  // namespace manifold
