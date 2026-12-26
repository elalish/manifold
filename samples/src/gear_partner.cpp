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

#include "samples.h"

namespace manifold {

/**
 * Makes the gear that runs together with a wheel of any shape, even a heart or
 * a letter. The wheel cuts it out of a disk while both of them turn. This is an
 * example of using the Manifold.Sweep() method.
 *
 * @param wheel Turns around the z-axis, which must be inside of it.
 * @param distance Between the axes of the two. The result is centered on the
 * z-axis too. To run, it stands at x = distance and turns by -angle / ratio
 * while the wheel turns by angle.
 * @param ratio How often the wheel turns while its partner turns once. The
 * wheel must look the same after that: any whole number is fine, and so is 1.4
 * for a star with five arms.
 * @param nPoses The number of steps in one turn of the partner.
 */
Manifold GearPartner(const Manifold& wheel, double distance, double ratio,
                     int nPoses) {
  // Seen from the partner, the wheel travels around it.
  std::vector<mat3x4> path;
  for (int i = 0; i <= nPoses; ++i) {
    const double around = kTwoPi * i / nPoses;
    const double angle = around * (1 + ratio);
    path.push_back({{cos(angle), sin(angle), 0},
                    {-sin(angle), cos(angle), 0},
                    {0, 0, 1},
                    {-distance * cos(around), -distance * sin(around), 0}});
  }
  const Box box = wheel.BoundingBox();
  const Manifold disk =
      Manifold::Cylinder(box.Size().z, distance, distance, {nPoses})
          .Translate({0, 0, box.min.z});
  // Large faces that turn would cut a bit too much.
  return disk - wheel.RefineToLength(distance / 5).Sweep(path);
}
}  // namespace manifold
