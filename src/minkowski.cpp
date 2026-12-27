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

#include "csg_tree.h"
#include "execution_impl.h"
#include "impl.h"

namespace manifold {

/**
 * Compute the minkowski sum of two manifolds.
 *
 * @param other The other Impl to minkowski sum/diff with this one.
 * @param inset Whether it should subtract (erode) rather than add (dilate).
 */
Manifold Manifold::Impl::Minkowski(const Impl& other, bool inset,
                                   ExecutionContext::Impl* ctx) const {
  auto cancelled = [] {
    auto impl = std::make_shared<Impl>();
    impl->status_ = Error::Cancelled;
    return Manifold(impl);
  };
  if (IsCancelled(ctx)) return cancelled();

  // The result has the finer precision of the two operands, including an empty
  // result.
  const double relPrecision = std::min(relPrecision_, other.relPrecision_);

  // An empty operand changes nothing.
  if (IsEmpty() || other.IsEmpty()) {
    auto result = std::make_shared<Impl>(*this);
    if (IsEmpty()) result->relPrecision_ = relPrecision;
    return Manifold(result);
  }

  auto sum = std::make_shared<Impl>();
  sum->relPrecision_ = relPrecision;
  if (!inset && NumProp() == 0 && IsConvex() && other.IsConvex()) {
    // A single hull is faster than the convolution, but has no properties.
    Vec<vec3> verts;
    verts.reserve(NumVert() * other.NumVert());
    for (const vec3& v : vertPos_)
      for (const vec3& w : other.vertPos_) verts.push_back(v + w);
    sum->Hull(verts);
    // A vert on an edge makes a triangle that is too flat to have a normal.
    if (sum->NumDegenerateTris() > 0) {
      sum->RemoveDegenerates();
      sum->SortGeometry();
    }
  } else {
    sum->Convolve(*this, other, inset, ctx);
  }
  if (IsCancelled(ctx)) return cancelled();
  Manifold result(sum);
  if (inset) {
    // Verts within flat faces can keep the Boolean from removing all slivers.
    auto part = std::make_shared<Impl>(*this);
    part->InitializeOriginal(0);
    part->SetFaceAndVertNormals();
    part->RemoveDegenerates();
    part->SortGeometry();
    result = Manifold(part) - result;
    result.GetCsgLeafNode(ctx);
    if (IsCancelled(ctx)) return cancelled();
  }
  return result.AsOriginal(0);
}

}  // namespace manifold
