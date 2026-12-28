// Copyright 2025 The Manifold Authors.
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

#include "tree2d.h"

#include <algorithm>

#ifndef ZoneScoped
#if __has_include(<tracy/Tracy.hpp>)
#include <tracy/Tracy.hpp>
#else
#define FrameMarkStart(x)
#define FrameMarkEnd(x)
// putting ZoneScoped in a function will instrument the function execution when
// TRACY_ENABLE is set, which allows the profiler to record more accurate
// timing.
#define ZoneScoped
#define ZoneScopedN(name)
#endif
#endif

namespace manifold {

// Not really a proper KD-tree, but a kd tree with k = 2 and alternating x/y
// partition.
// Each level only moves the middle point to its place, which guarantees a
// balanced tree.
void BuildTwoDTreeImpl(VecView<PolyVert> points, bool sortX) {
  // don't even bother...
  if (points.size() <= 8) return;
  const auto middle = points.begin() + points.size() / 2;
  std::nth_element(points.begin(), middle, points.end(),
                   [sortX](const PolyVert& a, const PolyVert& b) {
                     return sortX ? a.pos.x < b.pos.x : a.pos.y < b.pos.y;
                   });
  BuildTwoDTreeImpl(points.view(0, points.size() / 2), !sortX);
  BuildTwoDTreeImpl(points.view(points.size() / 2 + 1), !sortX);
}

void BuildTwoDTree(VecView<PolyVert> points) {
  ZoneScoped;
  BuildTwoDTreeImpl(points, true);
}
}  // namespace manifold
