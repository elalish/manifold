// Copyright 2024 The Manifold Authors.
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

// Portions of this file are adapted from NVIDIA PhysX 5.3.1
// (https://github.com/NVIDIA-Omniverse/PhysX/tree/105.1-physx-5.3.1), under
// the following license:
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ''AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// Copyright (c) 2008-2023 NVIDIA Corporation. All rights reserved.
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.

#include <array>
#include <cmath>
#include <cstdint>

#include "manifold/common.h"

namespace manifold {

// Return the unnormalized barycentric weights of a strict face-interior
// projection. The weight at each vertex comes from its opposite edge.
inline bool PointProjectsInsideTriangle(vec3 point,
                                        const std::array<vec3, 3>& triangle,
                                        const std::array<vec3, 3>& edges,
                                        vec3 normal, vec3& weights) {
  for (int i = 0; i < 3; ++i) {
    const double weight =
        la::dot(point - triangle[i], la::cross(normal, edges[i]));
    if (!(weight > 0.0)) return false;
    weights[(i + 2) % 3] = weight;
  }
  return true;
}

inline double ClampedSegmentParameter(double projection, double lengthSquared) {
  return lengthSquared != 0.0 ? la::clamp(projection / lengthSquared, 0.0, 1.0)
                              : 0.0;
}

// Use the face projection inside the triangle and the closest edge otherwise.
// The edge path also handles degenerate triangles.
inline double PointTriangleDistanceSquared(vec3 p,
                                           const std::array<vec3, 3>& tri,
                                           vec3& closest) {
  const std::array<vec3, 3> edge = {tri[1] - tri[0], tri[2] - tri[1],
                                    tri[0] - tri[2]};
  const vec3 normal = la::cross(edge[0], edge[1]);
  const double normalLen2 = la::dot(normal, normal);

  vec3 weights;
  if (normalLen2 > 0.0 && std::isfinite(normalLen2) &&
      PointProjectsInsideTriangle(p, tri, edge, normal, weights)) {
    const double sum = weights.x + weights.y + weights.z;
    if (std::isfinite(sum)) {
      // Anchor the interpolation at the vertex with the largest weight.
      int k = weights.y > weights.x ? 1 : 0;
      if (weights.z > weights[k]) k = 2;
      const vec3 delta = edge[k] * (weights[(k + 1) % 3] / sum) -
                         edge[(k + 2) % 3] * (weights[(k + 2) % 3] / sum);
      closest = tri[k] + delta;
      const vec3 diff = (tri[k] - p) + delta;
      return la::length2(diff);
    }
  }

  double bestSquared = std::numeric_limits<double>::infinity();
  for (int i = 0; i < 3; ++i) {
    const vec3& v0 = tri[i];
    const vec3& v1 = tri[(i + 1) % 3];
    const vec3& e = edge[i];
    const vec3 ap = p - v0;
    const vec3 bp = p - v1;
    const double ee = la::dot(e, e);
    const double dotA = la::dot(ap, e);
    const double dotB = la::dot(bp, e);
    vec3 diff;
    vec3 cand;
    // Project relative to the nearer endpoint to preserve small residuals.
    if (!(ee > 0.0 && std::isfinite(ee)) || dotA <= 0.0) {
      diff = ap;
      cand = v0;
    } else if (dotB >= 0.0) {
      diff = bp;
      cand = v1;
    } else if (dotA <= -dotB) {
      const double t = ClampedSegmentParameter(dotA, ee);
      diff = ap - e * t;
      cand = v0 + e * t;
    } else {
      const double s = ClampedSegmentParameter(-dotB, ee);
      diff = bp + e * s;
      cand = v1 - e * s;
    }
    const double distanceSquared = la::length2(diff);
    if (i == 0 || distanceSquared < bestSquared) {
      bestSquared = distanceSquared;
      closest = cand;
    }
  }
  return bestSquared;
}

// Adapted from PhysX (see the notice above), with minor modifications:
// https://github.com/NVIDIA-Omniverse/PhysX/blob/105.1-physx-5.3.1/physx/source/geomutils/src/sweep/GuSweepCapsuleCapsule.cpp

/**
 * Returns the distance between two line segments.
 *
 * @param[out] x Closest point on line segment pa.
 * @param[out] y Closest point on line segment qb.
 * @param[in]  p  One endpoint of the first line segment.
 * @param[in]  a  Other endpoint of the first line segment.
 * @param[in]  p  One endpoint of the second line segment.
 * @param[in]  b  Other endpoint of the second line segment.
 */
inline void EdgeEdgeDist(vec3& x, vec3& y,  // closest points
                         const vec3& p,
                         const vec3& a,  // seg 1 origin, vector
                         const vec3& q,
                         const vec3& b)  // seg 2 origin, vector
{
  const vec3 T = q - p;
  const auto ADotA = la::dot(a, a);
  const auto BDotB = la::dot(b, b);
  const auto ADotB = la::dot(a, b);
  const auto ADotT = la::dot(a, T);
  const auto BDotT = la::dot(b, T);

  // t parameterizes ray (p, a)
  // u parameterizes ray (q, b)

  // Compute t for the closest point on ray (p, a) to ray (q, b)
  // The equivalent difference of dot products loses the angle between nearly
  // parallel edges to cancellation, incorrectly treating them as parallel.
  const vec3 normal = la::cross(a, b);
  const auto Denom = la::dot(normal, normal);

  double t;  // We will clamp result so t is on the segment (p, a)
  t = Denom != 0.0
          ? la::clamp(la::dot(la::cross(T, b), normal) / Denom, 0.0, 1.0)
          : 0.0;

  // find u for point on ray (q, b) closest to point at t
  double u;
  if (BDotB != 0.0) {
    u = (t * ADotB - BDotT) / BDotB;

    // if u is on segment (q, b), t and u correspond to closest points,
    // otherwise, clamp u, recompute and clamp t
    if (u < 0.0) {
      u = 0.0;
      t = ClampedSegmentParameter(ADotT, ADotA);
    } else if (u > 1.0) {
      u = 1.0;
      t = ClampedSegmentParameter(ADotB + ADotT, ADotA);
    }
  } else {
    u = 0.0;
    t = ClampedSegmentParameter(ADotT, ADotA);
  }
  x = p + a * t;
  y = q + b * u;
}

// Adapted from PhysX (see the notice above), with minor modifications:
// https://github.com/NVIDIA-Omniverse/PhysX/blob/105.1-physx-5.3.1/physx/source/geomutils/src/distance/GuDistanceTriangleTriangle.cpp

/**
 * Returns the minimum squared distance between two triangles.
 *
 * @param  p  First  triangle.
 * @param  q  Second triangle.
 */
inline auto DistanceTriangleTriangleSquared(const std::array<vec3, 3>& p,
                                            const std::array<vec3, 3>& q) {
  std::array<vec3, 3> Sv;
  Sv[0] = p[1] - p[0];
  Sv[1] = p[2] - p[1];
  Sv[2] = p[0] - p[2];

  std::array<vec3, 3> Tv;
  Tv[0] = q[1] - q[0];
  Tv[1] = q[2] - q[1];
  Tv[2] = q[0] - q[2];

  bool shown_disjoint = false;

  auto mindd = std::numeric_limits<double>::max();

  for (uint32_t i = 0; i < 3; i++) {
    for (uint32_t j = 0; j < 3; j++) {
      vec3 cp;
      vec3 cq;
      EdgeEdgeDist(cp, cq, p[i], Sv[i], q[j], Tv[j]);
      const vec3 V = cq - cp;
      const auto dd = la::dot(V, V);

      if (dd <= mindd) {
        mindd = dd;

        uint32_t id = i + 2;
        if (id >= 3) id -= 3;
        vec3 Z = p[id] - cp;
        auto a = la::dot(Z, V);
        id = j + 2;
        if (id >= 3) id -= 3;
        Z = q[id] - cq;
        auto b = la::dot(Z, V);

        if ((a <= 0.0) && (b >= 0.0)) {
          return la::dot(V, V);
        };

        if (a <= 0.0)
          a = 0.0;
        else if (b > 0.0)
          b = 0.0;

        if ((mindd - a + b) > 0.0) shown_disjoint = true;
      }
    }
  }

  vec3 Sn = la::cross(Sv[0], Sv[1]);
  auto Snl = la::dot(Sn, Sn);

  // Only an exactly degenerate face has no plane. An absolute area cutoff
  // makes valid small triangles lose their face-interior distance candidates.
  if (Snl > 0.0) {
    const vec3 Tp(la::dot(p[0] - q[0], Sn), la::dot(p[0] - q[1], Sn),
                  la::dot(p[0] - q[2], Sn));

    int index = -1;
    if ((Tp[0] > 0.0) && (Tp[1] > 0.0) && (Tp[2] > 0.0)) {
      index = Tp[0] < Tp[1] ? 0 : 1;
      if (Tp[2] < Tp[index]) index = 2;
    } else if ((Tp[0] < 0.0) && (Tp[1] < 0.0) && (Tp[2] < 0.0)) {
      index = Tp[0] > Tp[1] ? 0 : 1;
      if (Tp[2] > Tp[index]) index = 2;
    }

    if (index >= 0) {
      shown_disjoint = true;

      const vec3& qIndex = q[index];

      vec3 weights;
      if (PointProjectsInsideTriangle(qIndex, p, Sv, Sn, weights)) {
        vec3 cp = qIndex + Sn * Tp[index] / Snl;
        vec3 cq = qIndex;
        return la::dot(cp - cq, cp - cq);
      }
    }
  }

  vec3 Tn = la::cross(Tv[0], Tv[1]);
  auto Tnl = la::dot(Tn, Tn);

  if (Tnl > 0.0) {
    const vec3 Sp(la::dot(q[0] - p[0], Tn), la::dot(q[0] - p[1], Tn),
                  la::dot(q[0] - p[2], Tn));

    int index = -1;
    if ((Sp[0] > 0.0) && (Sp[1] > 0.0) && (Sp[2] > 0.0)) {
      index = Sp[0] < Sp[1] ? 0 : 1;
      if (Sp[2] < Sp[index]) index = 2;
    } else if ((Sp[0] < 0.0) && (Sp[1] < 0.0) && (Sp[2] < 0.0)) {
      index = Sp[0] > Sp[1] ? 0 : 1;
      if (Sp[2] > Sp[index]) index = 2;
    }

    if (index >= 0) {
      shown_disjoint = true;

      const vec3& pIndex = p[index];

      vec3 weights;
      if (PointProjectsInsideTriangle(pIndex, q, Tv, Tn, weights)) {
        vec3 cp = pIndex;
        vec3 cq = pIndex + Tn * Sp[index] / Tnl;
        return la::dot(cp - cq, cp - cq);
      }
    }
  }

  return shown_disjoint ? mindd : 0.0;
};
}  // namespace manifold
